"""The main notebook's path: download -> unzip -> check -> tune -> train -> report."""

from __future__ import annotations

import http.server
import json
import os
import re
import struct
import sys
import threading
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from flowww import prepare, runtime, tune
from flowww.config import Config
from flowww.data import FLO_MAGIC, OpticalFlowAugmentor, seed_worker
from flowww.model import CostVolume

REPO = Path(__file__).resolve().parents[1]
N, N_TRAIN = 24, 16


# --- fixtures -----------------------------------------------------------------

def _sample(rng, size=64):
    coarse = rng.random((size // 8, size // 8, 3)).astype(np.float32)
    img1 = np.clip(cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
                   * 255, 0, 255).astype(np.uint8)
    dx, dy = int(rng.integers(3, 7)), int(rng.integers(3, 7))
    flow = np.full((size, size, 2), (dx, dy), np.float32)
    return img1, np.roll(img1, (dy, dx), axis=(0, 1)), flow


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """A local web server holding a FlyingChairs-shaped zip and split file."""
    root = tmp_path_factory.mktemp("site")
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(root / "chairs.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for i in range(N):
            img1, img2, flow = _sample(rng)
            base = f"FlyingChairs_release/data/{i + 1:05d}"
            for tag, img in (("img1", img1), ("img2", img2)):
                zf.writestr(f"{base}_{tag}.ppm", cv2.imencode(".ppm", img)[1].tobytes())
            zf.writestr(f"{base}_flow.flo", struct.pack("f", FLO_MAGIC)
                        + struct.pack("ii", 64, 64) + flow.tobytes())
    (root / "split.txt").write_text("1\n" * N_TRAIN + "2\n" * (N - N_TRAIN))

    class Handler(http.server.BaseHTTPRequestHandler):
        requests: list = []

        def do_GET(self):
            path = root / self.path.lstrip("/")
            if not path.exists():
                self.send_error(404)
                return
            data = path.read_bytes()
            found = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            if found:
                first, last = int(found[1]), min(int(found[2]), len(data) - 1)
                Handler.requests.append((first, last))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
                data = data[first : last + 1]
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", root, Handler
    server.shutdown()


@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(prepare, "CHUNK", 4096)
    monkeypatch.setattr(prepare.time, "sleep", lambda s: None)


# --- speed changes must not change results ------------------------------------

def _reference_correlation(f1, f2, r):
    """The original offset-by-offset loop."""
    h, w = f1.shape[-2:]
    f2p = F.pad(f2, [r] * 4)
    return torch.stack([
        (f1 * f2p[:, :, r + dy : r + dy + h, r + dx : r + dx + w]).sum(1)
        for dy in range(-r, r + 1) for dx in range(-r, r + 1)], dim=1)


@pytest.mark.parametrize("r,h,w", [(4, 64, 64), (4, 17, 30), (2, 16, 16), (1, 5, 7), (8, 20, 33)])
def test_tiled_correlation_matches_the_original_loop(r, h, w):
    f1 = torch.randn(2, 12, h, w, requires_grad=True)
    f2 = torch.randn(2, 12, h, w, requires_grad=True)
    new, old = CostVolume(max_disp=r)._single(f1, f2), _reference_correlation(f1, f2, r)
    assert torch.allclose(new, old, atol=1e-5)
    weights = torch.randn_like(old)
    for a, b in zip(torch.autograd.grad((new * weights).sum(), (f1, f2)),
                    torch.autograd.grad((old * weights).sum(), (f1, f2))):
        assert torch.allclose(a, b, atol=1e-4)


class _Draws(Dataset):
    def __init__(self):
        self.augmentor = OpticalFlowAugmentor()

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return self.augmentor.rng.random()


def test_each_worker_draws_different_augmentations():
    """REGRESSION: every worker used a copy of the same random generator."""
    values = list(DataLoader(_Draws(), batch_size=None, num_workers=4,
                             worker_init_fn=seed_worker))
    assert len({float(v) for v in values}) == 4


# --- download and unzip -------------------------------------------------------

def test_interrupted_download_resumes_without_refetching(site, tmp_path, small_chunks,
                                                         monkeypatch):
    url, root, handler = site
    dest = str(tmp_path / "chairs.zip")
    real, calls = prepare._fetch_range, []

    def flaky(u, first, last):
        calls.append(first)
        if len(calls) > 4:
            raise OSError("connection lost")
        return real(u, first, last)

    monkeypatch.setattr(prepare, "_fetch_range", flaky)
    with pytest.raises(OSError, match="connection lost"):
        prepare.download(f"{url}/chairs.zip", dest, connections=1)
    assert not os.path.exists(dest), "a partial file must not look complete"
    done = json.loads(Path(dest + ".state.json").read_text())["done"]
    assert len(done) == 3  # 4 successful calls, one of which only read the size

    monkeypatch.setattr(prepare, "_fetch_range", real)
    handler.requests.clear()
    prepare.download(f"{url}/chairs.zip", dest, connections=4)
    assert Path(dest).read_bytes() == (root / "chairs.zip").read_bytes()
    assert not {i * 4096 for i in done if i} & {first for first, _ in handler.requests}


def test_download_checks_disk_space_first(site, tmp_path):
    with pytest.raises(OSError, match="not enough disk"):
        prepare.download(f"{site[0]}/chairs.zip", str(tmp_path / "c.zip"),
                         reserve_bytes=10**18)


def test_corrupt_zip_is_detected_and_leaves_no_finished_file(site, tmp_path):
    data = bytearray((site[1] / "chairs.zip").read_bytes())
    data[200:260] = bytes(60)
    (tmp_path / "bad.zip").write_bytes(data)
    with pytest.raises(Exception):
        prepare.extract(str(tmp_path / "bad.zip"), str(tmp_path / "out"), workers=1)
    assert not list((tmp_path / "out").rglob("00001_img1.ppm"))


def test_unzip_refuses_paths_outside_the_target(tmp_path):
    with zipfile.ZipFile(tmp_path / "evil.zip", "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="unsafe path"):
        prepare.extract(str(tmp_path / "evil.zip"), str(tmp_path / "out"), workers=1)


def test_prepare_dataset_is_repeatable_and_uses_the_backup_split(site, tmp_path):
    url = site[0]
    args = dict(url=f"{url}/chairs.zip", expected=N, unzipped_bytes=0,
                split_urls=(f"{url}/missing.txt", f"{url}/split.txt"))
    first = prepare.prepare_dataset(str(tmp_path), **args)
    assert (first["train"], first["val"]) == (N_TRAIN, N - N_TRAIN)
    assert first["warp_error"]["warped"] < first["warp_error"]["unwarped"]

    (tmp_path / "FlyingChairs.zip").unlink()  # no longer needed once unzipped
    again = prepare.prepare_dataset(str(tmp_path), **{**args, "url": "http://127.0.0.1:9/x"})
    assert again["samples"] == N


# --- tuning -------------------------------------------------------------------

def _trial(batch, speed, gb=10.0):
    return {"batch_size": batch, "img_per_s": speed, "peak_gb": gb, "channels_last": False}


def test_tuning_prefers_the_smallest_batch_near_top_speed():
    trials = [_trial(32, 500), _trial(48, 580), _trial(64, 600), _trial(128, 900)]
    assert tune.choose(trials, 64, 100)["batch_size"] == 48
    assert tune.choose(trials, 128, 100)["batch_size"] == 128


def test_tuning_skips_batches_that_do_not_fit():
    trials = [_trial(32, 500), _trial(64, 900, gb=95), {"batch_size": 128, "oom": True}]
    assert tune.choose(trials, 128, 100)["batch_size"] == 32
    with pytest.raises(RuntimeError, match="no batch size fits"):
        tune.choose([{"batch_size": 1, "oom": True}], 64, 100)


def test_loader_settings_use_cpus_but_respect_shared_memory():
    assert tune.loader_settings(64, 256, 28, 100 * 10**9) == (26, 4)
    for shm in (64 * 2**20, 2 * 10**9, 8 * 10**9, 20 * 10**9):
        workers, prefetch = tune.loader_settings(64, 256, 28, shm)
        queued = (workers + min(workers, 4)) * (prefetch + 1) * 64 * 8 * 256**2 * 4
        assert queued <= 0.6 * shm
    assert tune.loader_settings(64, 256, 28, 64 * 2**20)[0] == 0


# --- continuing a run ---------------------------------------------------------

def _config(data, out_dir, **kw):
    return Config(**{**dict(
        name="r", data_root=data["data_root"], split_file=data["split_file"],
        out_dir=str(out_dir), resolution=32, base_ch=8, max_disp=2, n_iters=2,
        batch_size=4, epochs=3, num_workers=0, device="cpu", auto_resume=True), **kw})


@pytest.fixture
def data(site, tmp_path):
    return prepare.prepare_dataset(
        str(tmp_path / "data"), url=f"{site[0]}/chairs.zip", expected=N,
        unzipped_bytes=0, split_urls=(f"{site[0]}/split.txt",))


def test_a_killed_run_continues_with_its_schedule(data, tmp_path, monkeypatch):
    from flowww import train

    full = train.run(_config(data, tmp_path / "full"))
    real = train.train_epoch

    def killed(*args):
        if args[-1] == 3:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(train, "train_epoch", killed)
    with pytest.raises(KeyboardInterrupt):
        train.run(_config(data, tmp_path / "cut"))
    monkeypatch.setattr(train, "train_epoch", real)
    resumed = train.run(_config(data, tmp_path / "cut"))

    def rows(name):
        return json.loads((tmp_path / name / "r" / "epochs.json").read_text())

    assert [e["epoch"] for e in rows("cut")] == [1, 2, 3]
    assert [e["lr"] for e in rows("cut")] == [e["lr"] for e in rows("full")]
    assert resumed["history"]["val_epe"][:2] == full["history"]["val_epe"][:2]
    assert len(resumed["history"]["val_epe"]) == 3


def test_continuing_with_different_settings_is_refused(data, tmp_path):
    from flowww import train

    train.run(_config(data, tmp_path, epochs=2))
    saved = (tmp_path / "r" / "config.json").read_text()
    with pytest.raises(ValueError, match="weight_decay"):
        train.run(_config(data, tmp_path, epochs=2, weight_decay=0.5))
    assert (tmp_path / "r" / "config.json").read_text() == saved
    train.run(_config(data, tmp_path, epochs=2, channels_last=True))  # speed only


def test_training_stops_early_when_every_loss_is_nan(data, tmp_path, monkeypatch):
    from flowww import train

    nan = torch.tensor(float("nan"))
    monkeypatch.setattr(train, "train_step", lambda *a, **k: (nan, nan, nan))
    for batch_size in (1, 8):  # 16 steps, and an epoch of only 2
        with pytest.raises(FloatingPointError, match="every step"):
            train.run(_config(data, tmp_path / str(batch_size), batch_size=batch_size))


def _break_layer(model, name):
    def poison(module, inputs, output):
        return output * float("nan")
    return model.get_submodule(name).register_forward_hook(poison)


def test_explain_nonfinite_names_the_first_bad_layer():
    from flowww.engine import explain_nonfinite
    from flowww.model import OpticalFlowNet

    model = OpticalFlowNet(base_ch=8, max_disp=2, n_iters=1)
    _break_layer(model, "cv_enc.net.0")
    batch = (torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32), torch.zeros(2, 2, 32, 32))
    text = explain_nonfinite(model, batch, Config(), torch.device("cpu"))
    assert text.count("first bad layer: cv_enc.net.0 (Conv2d): input") == 2
    assert "finite=True" in text and "inputs finite (img1, img2, flow): [True" in text


def test_nan_validation_is_fully_described_in_the_report(data, tmp_path, monkeypatch):
    """REGRESSION: a NaN run on a real GPU reported no problems and loss 0.000."""
    from flowww import train

    real = train.build_model

    def broken(cfg, device):
        model = real(cfg, device)

        def poison(module, inputs, output):  # training works, validation does not
            return output if module.training else output * float("nan")
        model.get_submodule("gru.update").register_forward_hook(poison)
        return model

    monkeypatch.setattr(train, "build_model", broken)
    rt = runtime.Runtime(str(tmp_path), "r")
    rt.run("train", lambda: train.run(_config(data, tmp_path / "runs")))
    report = rt.report()
    assert "STAGE FAILED: train" in report and "NON-FINITE VALIDATION" in report
    assert "first bad layer: gru.update" in report
    assert "TRAINING (1 epochs recorded)" in report
    assert not (tmp_path / "runs" / "r" / "last.pt").exists(), "never save a NaN epoch"


def test_the_speed_test_stops_on_nan_and_remembers_oom_sizes(tmp_path, monkeypatch):
    cfg = Config(resolution=32, base_ch=8, max_disp=2, n_iters=1, device="cpu")

    def fake(c, device, **kw):
        if c.batch_size > 8:
            return {"batch_size": c.batch_size, "channels_last": c.channels_last, "oom": True}
        return {**_trial(c.batch_size, 10), "channels_last": c.channels_last}

    monkeypatch.setattr(tune, "measure", fake)
    tune.tune(cfg, str(tmp_path / "t.json"))
    trials = json.loads((tmp_path / "t.json").read_text())["trials"]
    assert [t["batch_size"] for t in trials] == [32, 32, 16, 16, 8, 8]
    monkeypatch.undo()

    real = tune.build_model

    def broken(c, device):
        model = real(c, device)
        _break_layer(model, "encoder.block1.0")
        return model

    monkeypatch.setattr(tune, "build_model", broken)
    with pytest.raises(FloatingPointError, match="first bad layer: encoder.block1.0"):
        tune.measure(Config(**{**cfg.to_dict(), "batch_size": 2}), torch.device("cpu"),
                     warmup=1, steps=1)


# --- stages and report --------------------------------------------------------

def test_a_failed_stage_is_reported_and_later_stages_are_skipped(tmp_path):
    rt = runtime.Runtime(str(tmp_path), "x")
    assert rt.run("one", lambda: 5) == 5

    def boom():
        print("clue before the crash")
        raise ValueError("the real reason")

    stdout = sys.stdout
    assert rt.run("two", boom) is None
    assert sys.stdout is stdout
    ran = []
    rt.run("three", lambda: ran.append(1))
    assert not ran

    text = rt.report()
    assert "ValueError: the real reason" in text and "in boom" in text
    assert "clue before the crash" in text
    assert re.search(r"three\s+skipped", text)
    assert (tmp_path / "report.txt").read_text() == text

    rt.run("two", lambda: None)  # fixing and re-running one cell clears the failure
    rt.run("three", lambda: ran.append(1))
    assert ran and "the real reason" not in rt.report()


def test_report_says_when_the_kernel_died(tmp_path):
    rt = runtime.Runtime(str(tmp_path), "x")
    rt.state["stages"].append({"name": "train", "status": "running", "seconds": 0})
    rt._save()
    assert "stopped during 'train'" in runtime.Runtime(str(tmp_path), "x").report()


def test_long_reports_keep_the_error_and_both_markers(tmp_path):
    rt = runtime.Runtime(str(tmp_path), "x")

    def noisy():
        for _ in range(500):
            print("y" * 5000)
        raise RuntimeError("needle")

    stdout, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        rt.run("noisy", noisy)
    finally:
        sys.stdout.close()
        sys.stdout = stdout
    text = rt.report()
    assert len(text) < runtime.MAX_REPORT_CHARS + 200
    assert "needle" in text
    assert "REPORT START" in text and text.endswith("REPORT END =====")


# --- the notebook itself ------------------------------------------------------

def _run_notebook(settings: str, cwd, monkeypatch, patch: str = "") -> dict:
    """Run every code cell. ``settings`` runs after the settings cell, and
    ``patch`` after the cell that loads the code, so it can replace a function."""
    nb = json.loads((REPO / "Notebooks" / "optical_flow.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "flowww"}
    ns = {"__name__": "__main__"}
    try:
        for i, source in enumerate(cells):
            exec(compile(source, f"cell{i}", "exec"), ns)
            if i == 0:
                exec(settings, ns)
            if i == 1 and patch:
                exec(patch, ns)
    finally:
        for name in [m for m in sys.modules if m.split(".")[0] == "flowww"]:
            del sys.modules[name]
        sys.modules.update(before)
    return ns


def _settings(site, work_dir, **overrides):
    device = "auto" if torch.cuda.is_available() else "cpu"
    fields = dict(resolution=64, base_ch=8, max_disp=2, n_iters=2, batch_size=4,
                  num_workers=2, device=device, **overrides)
    return ("EXPERIMENT, RUN_NAME = 'baseline', 's0_reference'\n"
            "BATCHES, COMPARE, ITER_AGAINST = (4,), [], None\n"
            f"WORK_DIR = {str(work_dir)!r}\nEPOCHS = 2\nREQUIRE_GPU = False\n"
            f"OVERRIDES = {fields!r}\n"
            f"DATASET = dict(url='{site[0]}/chairs.zip', expected={N}, "
            f"unzipped_bytes=0, split_urls=('{site[0]}/split.txt',))\n")


def test_run_all_produces_a_complete_report_and_can_be_repeated(
        site, tmp_path, monkeypatch, capsys):
    settings = _settings(site, tmp_path / "work")
    _run_notebook(settings, REPO / "Notebooks", monkeypatch)
    out = capsys.readouterr().out
    report = out[out.index("===== FLOWWW REPORT START"):]
    for name in ("environment", "dataset", "reference", "tune", "train", "evaluate",
                 "compare"):
        assert re.search(rf"^{name}\s+ok\s", report, re.M), report
    assert "TRAINING (2 epochs recorded)" in report
    assert "EPE by iterations" in report and "chosen: batch" in report
    assert "CHECKPOINT MISMATCH" not in report
    assert report.rstrip().endswith("REPORT END =====")

    _run_notebook(settings, REPO / "Notebooks", monkeypatch)
    out = capsys.readouterr().out
    assert "2/2 epochs already done" in out and "Reusing saved tuning" in out
    assert "Downloading" not in out


def test_run_all_still_reports_when_the_download_fails(site, tmp_path, monkeypatch,
                                                       capsys):
    settings = _settings(site, tmp_path / "work") + "DATASET['url'] += '.missing'\n"
    monkeypatch.setattr(prepare.time, "sleep", lambda s: None)
    _run_notebook(settings, REPO / "Notebooks", monkeypatch)
    report = capsys.readouterr().out.split("REPORT START")[1]
    assert re.search(r"dataset\s+failed", report) and "404" in report
    assert re.search(r"train\s+skipped", report)


def test_run_all_still_reports_when_the_code_is_missing(site, tmp_path, monkeypatch,
                                                        capsys):
    folder = tmp_path / "upload" / "nb"
    folder.mkdir(parents=True)
    _run_notebook(_settings(site, tmp_path / "work"), folder, monkeypatch)
    report = capsys.readouterr().out.split("REPORT START")[1]
    assert "Put flowww_code.tar.gz next to this notebook" in report
    assert "REPORT END" in report


# --- a subset for local checks (v0.9) --------------------------------------------

def test_a_subset_fetches_only_the_chosen_pairs_and_its_own_split(site, tmp_path):
    kw = dict(url=f"{site[0]}/chairs.zip", split_urls=(f"{site[0]}/split.txt",),
              expected=N, connections=4)
    out = prepare.prepare_subset(str(tmp_path / "d"), n_train=4, **kw)
    assert out["samples"] == 4 + (N - N_TRAIN)
    assert out["train"] == 4 and out["val"] == N - N_TRAIN
    files = sorted(os.listdir(os.path.join(out["data_root"], "data")))
    assert len(files) == 3 * out["samples"]
    # Validation pairs keep their original numbers.
    assert f"{N:05d}_flow.flo" in files
    # A second call finds everything in place and gives the same result.
    again = prepare.prepare_subset(str(tmp_path / "d"), n_train=4, **kw)
    assert again == out


def test_a_corrupt_member_is_refused(site, tmp_path, monkeypatch):
    real = prepare._fetch_range

    def flip(url, first, last):
        data, size = real(url, first, last)
        if last - first > 1000:                 # a member, not the directory probe
            mid = len(data) // 2
            data = data[:mid] + bytes([data[mid] ^ 0xFF]) + data[mid + 1:]
        return data, size

    infos = zipfile.ZipFile(prepare.io.BufferedReader(
        prepare._RangeReader(f"{site[0]}/chairs.zip"))).infolist()
    info = max(infos, key=lambda i: i.compress_size)   # so the flip lands in its data
    monkeypatch.setattr(prepare, "_fetch_range", flip)
    with pytest.raises(ValueError, match="CRC|corrupt"):
        prepare._fetch_member(f"{site[0]}/chairs.zip", info, str(tmp_path / "x"))
    assert not os.path.exists(tmp_path / "x")
