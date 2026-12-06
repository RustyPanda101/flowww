"""End-to-end rehearsal of the server protocol on a synthetic dataset.

Every other test exercises a component. This one runs the actual entrypoints --
``flowww.train.main`` and ``flowww.evaluate.main`` -- over a FlyingChairs-shaped
directory built on the fly, because the real dataset is not available on this
machine and never will be.

The point is narrow and worth stating: it proves the *plumbing* works, not that
the model learns. Learning is covered by ``test_engine.py``. What breaks a server
run is an entrypoint that dies at the epoch boundary, a checkpoint that cannot be
reloaded, or a CLI flag that silently arrives with the wrong type -- none of
which any component test would catch, and all of which cost hours when they are
discovered on the GPU box instead of here.
"""

from __future__ import annotations

import json
import os
import struct

import cv2
import numpy as np
import pytest
import torch

from flowww.data import FLO_MAGIC


def _write_flo(path, flow):
    with open(path, "wb") as fh:
        fh.write(struct.pack("f", FLO_MAGIC))
        fh.write(struct.pack("ii", flow.shape[1], flow.shape[0]))
        fh.write(flow.astype(np.float32).tobytes())


@pytest.fixture(scope="module")
def fake_dataset(tmp_path_factory):
    """A FlyingChairs-shaped dataset of exact integer translations.

    ``img2[y, x] = img1[y - dy, x - dx]``, so ``warp(img2, flow) == img1`` and the
    ground truth is exact rather than approximate -- the same convention the real
    dataset follows and the package assumes.
    """
    root = tmp_path_factory.mktemp("chairs")
    data = root / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    size, n = 64, 12
    flags = []
    for i in range(n):
        coarse = rng.random((size // 8, size // 8, 3)).astype(np.float32)
        img1 = np.clip(
            cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC) * 255, 0, 255
        ).astype(np.uint8)
        dx, dy = int(rng.integers(-6, 7)), int(rng.integers(-6, 7))
        img2 = np.roll(img1, shift=(dy, dx), axis=(0, 1))
        flow = np.zeros((size, size, 2), np.float32)
        flow[..., 0], flow[..., 1] = dx, dy
        base = str(data / f"{i:05d}")
        cv2.imwrite(base + "_img1.ppm", img1)
        cv2.imwrite(base + "_img2.ppm", img2)
        _write_flo(base + "_flow.flo", flow)
        flags.append(1 if i < 8 else 2)
    split = root / "FlyingChairs_train_val.txt"
    split.write_text("\n".join(str(f) for f in flags) + "\n")
    return root, split


def _train_argv(root, split, out_dir, name, **extra):
    argv = [
        "--data-root", str(root), "--split-file", str(split),
        "--out-dir", str(out_dir), "--name", name,
        "--epochs", "2", "--batch-size", "4", "--resolution", "64",
        "--base-ch", "16", "--num-workers", "0", "--device", "cpu",
    ]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", *(str(x) for x in v)] if isinstance(v, tuple) \
            else [f"--{k.replace('_', '-')}", str(v)]
    return argv


@pytest.fixture(scope="module")
def trained_run(fake_dataset, tmp_path_factory):
    from flowww.train import main

    root, split = fake_dataset
    out = tmp_path_factory.mktemp("runs")
    result = main(_train_argv(root, split, out, "s0"))
    return result, out / "s0"


def test_training_produces_every_artifact_the_s0_gate_requires(trained_run):
    """S0's exit gate names config.json, history.json and best.pt explicitly."""
    _, run_dir = trained_run
    for artifact in ("config.json", "history.json", "best.pt", "final.pt"):
        assert (run_dir / artifact).exists(), f"missing {artifact}"


def test_history_is_complete_and_finite(trained_run):
    result, run_dir = trained_run
    history = json.loads((run_dir / "history.json").read_text())
    assert set(history) == {"train_loss", "train_epe", "val_loss", "val_epe"}
    for key, series in history.items():
        assert len(series) == 2, key
        assert all(np.isfinite(v) for v in series), key
    assert np.isfinite(result["best_val_epe"])


def test_saved_config_round_trips_and_records_the_run(trained_run):
    """The config written beside a checkpoint must describe the actual run.

    Not cosmetic: the project's inability to attribute the historical 1.3319 EPE
    to a known objective is exactly the cost of this not holding.
    """
    from flowww.config import Config

    _, run_dir = trained_run
    cfg = Config.load(run_dir / "config.json")
    assert cfg.name == "s0"
    assert cfg.base_ch == 16 and cfg.resolution == 64 and cfg.epochs == 2
    assert cfg.split_file is not None


def test_official_split_is_used_and_disjoint(fake_dataset):
    from flowww.data import discover_triplets, split_triplets

    root, split = fake_dataset
    triplets = discover_triplets(str(root), verbose=False)
    assert len(triplets) == 12
    train, val = split_triplets(triplets, split_file=str(split))
    assert len(train) == 8 and len(val) == 4
    assert not {t.base for t in train} & {t.base for t in val}


def test_checkpoint_reloads_into_an_evaluatable_model(trained_run):
    from flowww.evaluate import load_for_eval

    _, run_dir = trained_run
    model, arch, resolution = load_for_eval(str(run_dir / "best.pt"), torch.device("cpu"))
    assert arch["base_ch"] == 16 and resolution == 64
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64))
    assert out.final.shape == (1, 2, 64, 64)
    assert torch.isfinite(out.final).all()


def test_resume_restores_the_recorded_best_score(fake_dataset, trained_run, tmp_path, capsys):
    """Resume must carry the previous best EPE, not restart the comparison at inf."""
    from flowww.train import main

    root, split = fake_dataset
    result, run_dir = trained_run
    capsys.readouterr()
    main(_train_argv(root, split, tmp_path, "s0_resume",
                     resume=str(run_dir / "best.pt")))
    out = capsys.readouterr().out
    assert "Resumed" in out
    assert f"{result['best_val_epe']:.4f}" in out


def test_iteration_sweep_runs_and_serialises(fake_dataset, trained_run, tmp_path):
    """The E3 sweep path, exercised end to end including its JSON output."""
    from flowww.evaluate import main

    root, split = fake_dataset
    _, run_dir = trained_run
    dest = tmp_path / "sweep.json"
    results = main([
        "--checkpoint", str(run_dir / "best.pt"), "--data-root", str(root),
        "--split-file", str(split), "--num-workers", "0", "--batch-size", "4",
        "--device", "cpu", "--iter-sweep", "2,4,6", "--json-out", str(dest),
    ])
    assert sorted(results) == [2, 4, 6]
    assert all(np.isfinite(r["epe"]) for r in results.values())
    payload = json.loads(dest.read_text())
    assert sorted(payload["results"]) == ["2", "4", "6"]
    assert "stratified" in payload["results"]["4"]


def test_cli_types_optional_and_tuple_fields_correctly():
    """Guards three plumbing defects found by rehearsing the S0 protocol.

    The parser used to infer each flag's type from ``type(default_value)``, which
    is ``NoneType`` for the optional fields, so ``--subset-size 500`` arrived as
    the string ``"500"`` and crashed dataset discovery on the first comparison --
    that is, only once at least one triplet existed, so never on this machine.
    Separately, ``--decoder-widths`` was parsed as floats and could not build a
    model at all, because channel counts must be integers.
    """
    from flowww.train import build_parser

    args = build_parser().parse_args([
        "--subset-size", "500", "--decoder-widths", "64", "32", "16",
        "--scale-weights", "0.1", "0.3", "1.0", "--amp", "false",
        "--epochs", "7", "--split-file", "x.txt",
    ])
    assert args.subset_size == 500 and isinstance(args.subset_size, int)
    assert args.decoder_widths == [64, 32, 16]
    assert all(isinstance(v, int) for v in args.decoder_widths)
    assert all(isinstance(v, float) for v in args.scale_weights)
    assert args.amp is False
    assert args.split_file == "x.txt"


def test_non_default_decoder_widths_survive_a_checkpoint_round_trip(tmp_path):
    """``load_for_eval`` used to ignore ``decoder_widths`` in the stored config.

    It rebuilt the decoder at its default widths, so a checkpoint trained with
    any other widths could not be evaluated -- the run would complete on the
    server and then be impossible to score.
    """
    from flowww import checkpoint as ckpt_io
    from flowww.config import Config
    from flowww.evaluate import load_for_eval
    from flowww.model import OpticalFlowNet

    widths = (32, 16, 8)
    cfg = Config(base_ch=16, decoder_widths=widths, resolution=64)
    model = OpticalFlowNet(base_ch=16, max_disp=4, n_iters=6, decoder_widths=widths)
    path = tmp_path / "c.pt"
    ckpt_io.save(path, model, epoch=1, config=cfg.to_dict(), val_epe=1.0)

    rebuilt, arch, _ = load_for_eval(str(path), torch.device("cpu"))
    assert arch["decoder_widths"] == widths
    assert sum(p.numel() for p in rebuilt.parameters()) == sum(
        p.numel() for p in model.parameters()
    )
