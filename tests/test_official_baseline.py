"""Regression tests for official split verification and checkpoint inference."""
import json

import pandas as pd
import pytest
import torch

from scripts.baseline_cv import instrument
from scripts.evaluate import compare_published, main, verify_test_labels
from scripts.acquire_baseline import SOURCE
from src.data.splits import OFFICIAL_MANIFEST, load_manifest
from src.utils.runtime import seed_everything


def test_official_manifest():
    manifest = load_manifest(OFFICIAL_MANIFEST)
    assert len(manifest["labels"]) == 2540
    for fold in manifest["folds"]:
        assert len(fold["test"]) == 508
        assert sum(manifest["labels"][key] for key in fold["test"]) == 127


def test_evaluate_checks_explicit_fold_and_labels(tmp_path, monkeypatch):
    manifest = load_manifest(OFFICIAL_MANIFEST)
    fold = 3
    ids = manifest["folds"][fold]["test"]
    labels = [manifest["labels"][key] for key in ids]
    csv = tmp_path / "predictions.csv"
    frame = pd.DataFrame({"accession": ids, "label": labels, "score": 0.3})
    frame.iloc[::-1].to_csv(csv, index=False)
    output = tmp_path / "evaluation"
    monkeypatch.setattr("sys.argv", [
        "evaluate", str(output), str(csv), "--manifest", str(OFFICIAL_MANIFEST), "--fold", str(fold),
    ])
    monkeypatch.setattr("scripts.evaluate.plot_curves", lambda *args: None)
    main()
    assert json.loads((output / "metrics.json").read_text())["folds"][0]["fold"] == fold

    frame.loc[0, "label"] = 1 - labels[0]
    frame.to_csv(csv, index=False)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_membership_and_published_comparison():
    with pytest.raises(ValueError, match="missing IDs 1.*unexpected IDs 1"):
        verify_test_labels({"other": 1}, {"required": 1}, 0)
    frame = pd.DataFrame({"accession": ["B", "A"], "label": [0, 1], "score": [0.50001, 0.891]})
    report = compare_published(frame, {"A": (1, 0.8909, 1), "B": (0, 0.5000, 0)}, 0)
    assert report["class_mismatches"] == 1
    assert report["scores_outside_rounding_tolerance"] == 1


def test_upstream_hooks_select_checkpoint_by_fold():
    upstream = SOURCE / "strucTFactor" / "strucTFactor_CV.py"
    if not upstream.is_file():
        pytest.skip("Optional pinned upstream checkout unavailable")
    source = instrument(upstream.read_text(), single_fold=False, use_manifest=True)
    compile(source, str(upstream), "exec")
    paths = [f"own_model{fold}.pt" for fold in range(5)]
    load = next(line.strip() for line in source.splitlines() if "ckpt = torch.load" in line)
    class Torch:
        @staticmethod
        def load(checkpoint, *, map_location, weights_only):
            assert map_location == "cpu" and weights_only
            return checkpoint

    for fold, path in enumerate(paths):
        context = {"fold": fold, "device": "cpu", "checkpoint_for_fold": paths.__getitem__,
                   "torch": Torch}
        exec(load, context)
        assert context["ckpt"] == path


def test_seed_controls_torch_and_cudnn():
    previous = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
                torch.backends.cudnn.benchmark)
    try:
        seed_everything(123, True)
        first = torch.rand(3)
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cudnn.deterministic
        seed_everything(123, False)
        assert torch.equal(torch.rand(3), first)
        assert not torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cudnn.deterministic
    finally:
        torch.use_deterministic_algorithms(previous[0])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous[1:]
