"""Exercise generic training, checkpoint restore and prediction export."""
import csv

import torch

from src.training.experiment import ExperimentConfig, export_predictions, fit, load_checkpoint, run_epoch
from src.utils.runtime import seed_everything


def test_train_save_restore_and_predict(tmp_path):
    seed_everything(42)
    model = torch.nn.Linear(1, 1)
    batches = [{"inputs": torch.tensor([[0.0], [1.0]]),
                "labels": torch.tensor([0.0, 1.0]), "ids": ["P12345", "Q01234"]}]
    config = ExperimentConfig(device="cpu", epochs=2)
    output = tmp_path / "run"
    fit(config, model, batches, batches, output)
    restored = torch.nn.Linear(1, 1)
    assert load_checkpoint(output / "last.pt", restored, torch.device("cpu")) == 2
    for original, loaded in zip(model.parameters(), restored.parameters()):
        assert torch.equal(original, loaded)
    assert (output / "best.pt").is_file()
    assert len((output / "epochs.jsonl").read_text().splitlines()) == 2
    result = run_epoch(restored, batches, torch.device("cpu"), torch.nn.BCEWithLogitsLoss())
    prediction_file = output / "predictions.csv"
    export_predictions(prediction_file, result["ids"], result["labels"], result["scores"])
    with prediction_file.open() as handle:
        assert [row["accession"] for row in csv.DictReader(handle)] == ["P12345", "Q01234"]
