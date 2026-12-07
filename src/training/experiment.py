"""Run architecture-independent binary classification epochs."""
from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
import tempfile
from typing import Callable, Iterable, Optional, Sequence

import torch
from torch import nn
from torch.optim import Optimizer

from src.evaluation.metrics import evaluate, score_arrays, THRESHOLD
from src.utils.runtime import seed_everything, select_device


@dataclass(frozen=True)
class ExperimentConfig:
    """Training settings shared across representations."""

    seed: int = 42
    device: str = "auto"
    deterministic: bool = True
    epochs: int = 50
    batch_size: int = 128
    learning_rate: float = 0.001

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or not self.learning_rate > 0:
            raise ValueError("Epochs, batch size and learning rate must be positive")

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        """Load a JSON experiment configuration."""
        return cls(**json.loads(path.read_text()))


def run_epoch(
    model: nn.Module, batches: Iterable[dict], device: torch.device, criterion: nn.Module,
    optimizer: Optional[Optimizer] = None,
    forward: Optional[Callable] = None,
) -> dict:
    """Run one epoch with one logit per protein and sample-mean loss."""
    model.train(optimizer is not None)
    all_ids, all_labels, all_scores = [], [], []
    total_loss = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in batches:
            inputs = batch["inputs"]
            labels = batch["labels"].to(device, dtype=torch.float32).reshape(-1)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = forward(model, inputs, device) if forward else model(inputs.to(device))
            logits = logits.reshape(-1)
            if logits.shape != labels.shape or len(batch["ids"]) != labels.numel():
                raise ValueError("Expected one identifier, logit and label per item")
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.numel()
            all_ids.extend(batch["ids"])
            all_labels.extend(labels.detach().cpu().tolist())
            all_scores.extend(logits.detach().sigmoid().cpu().tolist())
    metrics = evaluate(all_labels, all_scores)
    return {"loss": total_loss / len(all_ids), "metrics": metrics,
            "ids": all_ids, "labels": all_labels, "scores": all_scores}


def save_checkpoint(path: Path, model: nn.Module, optimizer: Optimizer, epoch: int) -> None:
    """Atomically save model and optimizer states alongside the epoch number."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(
    path: Path, model: nn.Module, device: torch.device, optimizer: Optional[Optimizer] = None,
) -> int:
    """Restore model and optionally optimizer state and return the saved epoch."""
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state["epoch"]


def export_predictions(
    path: Path, ids: Sequence[str], labels: Sequence[int], scores: Sequence[float],
) -> None:
    """Write continuous scores, labels and thresholded predictions to CSV."""
    y, p = score_arrays(labels, scores)
    if len(ids) != len(y):
        raise ValueError("Expected one identifier per score")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["accession", "label", "score", "prediction"])
        writer.writerows(zip(ids, y.astype(int), p, (p > THRESHOLD).astype(int)))


def fit(
    config: ExperimentConfig, model: nn.Module, train: Iterable[dict], validation: Iterable[dict],
    output: Path, *, forward: Optional[Callable] = None,
) -> None:
    """Log epochs and save checkpoints, selecting the best by validation loss."""
    output.mkdir(parents=True, exist_ok=False)
    seed_everything(config.seed, config.deterministic)
    device = select_device(config.device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    (output / "config.json").write_text(json.dumps({**asdict(config), "resolved_device": str(device)}, indent=2))
    best_loss = float("inf")
    with (output / "epochs.jsonl").open("w") as log:
        for epoch in range(1, config.epochs + 1):
            training = run_epoch(model, train, device, criterion, optimizer, forward)
            valid = run_epoch(model, validation, device, criterion, forward=forward)
            entry = {"epoch": epoch}
            for role, result in (("train", training), ("validation", valid)):
                entry[role] = {"loss": result["loss"], "metrics": result["metrics"]}
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            log.flush()
            save_checkpoint(output / "last.pt", model, optimizer, epoch)
            if valid["loss"] < best_loss:
                best_loss = valid["loss"]
                save_checkpoint(output / "best.pt", model, optimizer, epoch)
