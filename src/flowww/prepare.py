"""Fetch FlyingChairs onto the training machine: download, unzip, check.

Every step is safe to repeat. An interrupted download or unzip picks up where it
stopped, and a finished dataset is only re-checked.
"""

from __future__ import annotations

import io
import json
import os
import re
import struct
import shutil
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

from .data import FlyingChairsDataset, discover_triplets, split_triplets
from .ops import warp
from .runtime import available_cpus

CHAIRS_URL = "https://lmb.informatik.uni-freiburg.de/data/FlyingChairs/FlyingChairs.zip"
SPLIT_URLS = (
    "https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs/FlyingChairs_train_val.txt",
    "https://raw.githubusercontent.com/princeton-vl/RAFT/master/chairs_split.txt",
)
CHUNK = 64 * 1024 * 1024
RETRIES = 8


def _fetch_range(url: str, first: int, last: int) -> tuple[bytes, int]:
    """Download bytes ``first..last`` and return them with the full file size."""
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                found = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                     resp.headers.get("Content-Range", ""))
                if resp.status != 206 or not found or int(found[1]) != first:
                    raise OSError(f"server ignored the byte range (HTTP {resp.status})")
                data = resp.read()
            if len(data) != int(found[2]) - first + 1:
                raise OSError("connection closed early")
            return data, int(found[3])
        except OSError as exc:  # URLError, HTTPError and timeouts are all OSErrors
            if attempt == RETRIES - 1:
                raise
            print(f"  retry {attempt + 1} at byte {first}: {exc}", flush=True)
            time.sleep(min(2**attempt, 30))
    raise AssertionError("unreachable")


def download(url: str, dest: str, connections: int = 8, reserve_bytes: int = 0) -> str:
    """Download ``url`` over several connections, resuming a partial file.

    ``reserve_bytes`` is extra free space required for later (the unzipped data).
    """
    size = _fetch_range(url, 0, 0)[1]
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        print(f"{dest} is already complete ({size / 1e9:.1f} GB)")
        return dest

    part, state_path = dest + ".part", dest + ".state.json"
    done: set[int] = set()
    if os.path.exists(part) and os.path.exists(state_path):
        with open(state_path) as fh:
            state = json.load(fh)
        if state["size"] == size and state["chunk"] == CHUNK:
            done = set(state["done"])
    chunks = range(-(-size // CHUNK))
    todo = [i for i in chunks if i not in done]
    need = len(todo) * CHUNK + reserve_bytes
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(dest))).free
    if free < need:
        raise OSError(f"not enough disk: {free / 1e9:.0f} GB free, "
                      f"about {need / 1e9:.0f} GB still needed")
    if not done:
        with open(part, "wb"):
            pass
    print(f"Downloading {size / 1e9:.1f} GB ({len(done)}/{len(chunks)} chunks "
          "already done)", flush=True)

    lock = threading.Lock()
    fetched, start, last_log = 0, time.time(), time.time()

    def fetch(i: int) -> int:
        first = i * CHUNK
        data, _ = _fetch_range(url, first, min(first + CHUNK, size) - 1)
        with open(part, "r+b") as fh:
            fh.seek(first)
            fh.write(data)
        with lock:  # record the chunk only after its bytes are written
            done.add(i)
            with open(state_path + ".tmp", "w") as fh:
                json.dump({"size": size, "chunk": CHUNK, "done": sorted(done)}, fh)
            os.replace(state_path + ".tmp", state_path)
        return len(data)

    pool = ThreadPoolExecutor(connections)
    try:
        for future in as_completed([pool.submit(fetch, i) for i in todo]):
            fetched += future.result()
            if time.time() - last_log > 20:
                last_log = time.time()
                rate = fetched / (last_log - start)
                left = (len(chunks) - len(done)) * CHUNK / rate / 60
                print(f"  {len(done) / len(chunks):.0%}  {rate / 1e6:.0f} MB/s  "
                      f"~{left:.0f} min left", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    if os.path.getsize(part) != size:
        raise OSError(f"{part} is {os.path.getsize(part)} bytes, expected {size}")
    os.replace(part, dest)
    os.remove(state_path)
    print(f"Downloaded {dest} in {(time.time() - start) / 60:.1f} min")
    return dest


def _extract_some(zip_path: str, dest: str, names: list[str]) -> int:
    with zipfile.ZipFile(zip_path) as zf:
        for name in names:
            target = os.path.join(dest, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            # Reading to the end checks the CRC; rename only if that passed.
            with zf.open(name) as src, open(target + ".tmp", "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            os.replace(target + ".tmp", target)
    return len(names)


def extract(zip_path: str, dest: str, workers: int | None = None) -> None:
    """Unzip in parallel, checking every file's CRC and skipping finished files."""
    base = os.path.realpath(dest)
    todo = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = os.path.realpath(os.path.join(base, info.filename))
            if not target.startswith(base + os.sep):
                raise ValueError(f"unsafe path in zip: {info.filename!r}")
            if not (os.path.exists(target) and os.path.getsize(target) == info.file_size):
                todo.append(info.filename)
    if not todo:
        print("Already unzipped")
        return
    workers = workers or min(available_cpus(), 16)
    print(f"Unzipping {len(todo):,} files with {workers} processes", flush=True)
    groups = [todo[i : i + 500] for i in range(0, len(todo), 500)]
    count, start, last_log = 0, time.time(), time.time()
    with ProcessPoolExecutor(workers) as pool:
        for future in as_completed(
                [pool.submit(_extract_some, zip_path, dest, g) for g in groups]):
            count += future.result()
            if time.time() - last_log > 20:
                last_log = time.time()
                print(f"  {count / len(todo):.0%}", flush=True)
    print(f"Unzipped in {(time.time() - start) / 60:.1f} min")


def download_split(dest: str, expected: int, urls=SPLIT_URLS) -> str:
    """Fetch the official split file (it is not inside the zip)."""
    if os.path.exists(dest):
        return dest
    errors = []
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                text = resp.read().decode()
            flags = text.split()
            if len(flags) != expected or set(flags) != {"1", "2"}:
                raise ValueError(f"unexpected contents ({len(flags)} entries)")
            with open(dest + ".tmp", "w") as fh:
                fh.write(text)
            os.replace(dest + ".tmp", dest)
            return dest
        except (OSError, ValueError) as exc:
            errors.append(f"{url}: {exc}")
    raise OSError("could not download the split file:\n" + "\n".join(errors))


def check_dataset(root: str, split_file: str, expected: int) -> dict:
    """Check counts, file sizes, and that the flow really maps img1 to img2."""
    triplets = discover_triplets(root)
    if len(triplets) != expected:
        raise RuntimeError(f"found {len(triplets)} samples, expected {expected}")
    train, val = split_triplets(triplets, split_file=split_file)

    sizes: dict[str, dict[int, int]] = {"images": {}, "flow": {}}
    for t in triplets:
        for kind, path in (("images", t.img1), ("images", t.img2), ("flow", t.flow)):
            n = os.path.getsize(path)
            sizes[kind][n] = sizes[kind].get(n, 0) + 1
    if any(0 in s for s in sizes.values()):
        raise RuntimeError(f"dataset contains empty files: {sizes}")

    # Warping img2 by the true flow must match img1 better than doing nothing
    # or going the wrong way. This catches scrambled or mislabelled data.
    errors = {"warped": 0.0, "unwarped": 0.0, "wrong_direction": 0.0}
    sample = val[:16]
    dataset = FlyingChairsDataset(sample)
    for i in range(len(sample)):
        img1, img2, flow = (x[None] for x in dataset[i])
        for key, f in (("warped", flow), ("unwarped", flow * 0),
                       ("wrong_direction", -flow)):
            errors[key] += (warp(img2, f) - img1).abs().mean().item() / len(sample)
    result = {"samples": len(triplets), "train": len(train), "val": len(val),
              "file_sizes": sizes, "warp_error": errors}
    print(json.dumps(result))
    if errors["warped"] >= min(errors["unwarped"], errors["wrong_direction"]):
        raise RuntimeError(f"ground-truth flow does not align the frames: {errors}")
    return result


def prepare_dataset(data_dir: str, url: str = CHAIRS_URL, split_urls=SPLIT_URLS,
                    expected: int = 22872, unzipped_bytes: int = 63_000_000_000,
                    connections: int = 8) -> dict:
    """Make ``data_dir/FlyingChairs_release`` ready to train on."""
    os.makedirs(data_dir, exist_ok=True)
    root = os.path.join(data_dir, "FlyingChairs_release")
    split_file = os.path.join(data_dir, "FlyingChairs_train_val.txt")
    marker = os.path.join(data_dir, "unzipped.ok")
    if not os.path.exists(marker):
        zip_path = os.path.join(data_dir, "FlyingChairs.zip")
        on_disk = 0
        if os.path.isdir(os.path.join(root, "data")):
            on_disk = sum(e.stat().st_size for e in os.scandir(os.path.join(root, "data")))
        download(url, zip_path, connections, max(0, unzipped_bytes - on_disk))
        extract(zip_path, data_dir)
        with open(marker, "w"):
            pass
    download_split(split_file, expected, split_urls)
    result = check_dataset(root, split_file, expected)
    with open(os.path.join(data_dir, "data_check.json"), "w") as fh:
        json.dump(result, fh)
    return {"data_root": root, "split_file": split_file, **result}


# --- a subset, for local checks (v0.9) ---------------------------------------------

class _RangeReader(io.RawIOBase):
    """A read-only, seekable view of a remote file, fetched by HTTP byte ranges."""

    def __init__(self, url: str, size: int | None = None):
        self.url = url
        self.size = size if size is not None else _fetch_range(url, 0, 0)[1]
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or len(buf) == 0:
            return 0
        last = min(self.pos + len(buf), self.size) - 1
        data, _ = _fetch_range(self.url, self.pos, last)
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _fetch_member(url: str, info: zipfile.ZipInfo, target: str) -> int:
    """Download one zip member with a single byte-range request and check its CRC."""
    if os.path.exists(target) and os.path.getsize(target) == info.file_size:
        return 0
    name_len = len(info.filename.encode())
    first = info.header_offset
    guess = 30 + name_len + 64 + info.compress_size    # local extra fields are short
    data, size = _fetch_range(url, first, first + guess - 1)
    if data[:4] != b"PK\x03\x04":
        raise ValueError(f"no local header for {info.filename}")
    local_name, local_extra = struct.unpack("<HH", data[26:30])
    start = 30 + local_name + local_extra
    end = start + info.compress_size
    if end > len(data):                               # a longer extra field
        more, _ = _fetch_range(url, first + len(data), first + end - 1)
        data += more
    payload = data[start:end]
    if info.compress_type == zipfile.ZIP_STORED:
        content = payload
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        try:
            content = zlib.decompressobj(-15).decompress(payload)
        except zlib.error as exc:
            raise ValueError(f"corrupt data for {info.filename}: {exc}") from exc
    else:
        raise ValueError(f"unsupported compression {info.compress_type} in {info.filename}")
    if len(content) != info.file_size or zlib.crc32(content) != info.CRC:
        raise ValueError(f"CRC check failed for {info.filename}")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target + ".tmp", "wb") as fh:
        fh.write(content)
    os.replace(target + ".tmp", target)
    return len(content)


def prepare_subset(data_dir: str, n_train: int = 4000, url: str = CHAIRS_URL,
                   split_urls=SPLIT_URLS, expected: int = 22872,
                   connections: int = 16) -> dict:
    """Fetch every validation pair and ``n_train`` training pairs, nothing else.

    For local checks on a machine without room for the whole dataset (63 GB).
    Reads the zip's directory, then each wanted file with one byte-range request,
    so about 13 GB moves for the default 4000 + 640 pairs. The training pairs are
    spread evenly over the official training split. Files keep their original
    numbers, and a split file is written for the subset. Safe to repeat.
    """
    os.makedirs(data_dir, exist_ok=True)
    flags = [int(x) for x in open(download_split(
        os.path.join(data_dir, "FlyingChairs_train_val.txt"), expected, split_urls)).read().split()]
    train = [i for i, f in enumerate(flags) if f == 1]
    val = [i for i, f in enumerate(flags) if f == 2]
    n_train = min(n_train, len(train))
    step = len(train) / n_train
    chosen_train = {train[int(k * step)] for k in range(n_train)}
    chosen = sorted(chosen_train | set(val))

    reader = io.BufferedReader(_RangeReader(url), buffer_size=1 << 20)
    with zipfile.ZipFile(reader) as zf:
        infos = {i.filename: i for i in zf.infolist()}
    root = os.path.join(data_dir, "FlyingChairs_subset")
    jobs = []
    for i in chosen:
        for suffix in ("img1.ppm", "img2.ppm", "flow.flo"):
            name = f"FlyingChairs_release/data/{i + 1:05d}_{suffix}"
            if name not in infos:
                raise ValueError(f"{name} is not in the zip")
            jobs.append((infos[name], os.path.join(root, "data", os.path.basename(name))))

    print(f"Fetching {len(chosen):,} pairs ({len(chosen_train):,} training, "
          f"{len(val):,} validation)", flush=True)
    start, last_log, fetched, done = time.time(), time.time(), 0, 0
    with ThreadPoolExecutor(connections) as pool:
        for future in as_completed([pool.submit(_fetch_member, url, info, target)
                                    for info, target in jobs]):
            fetched += future.result()
            done += 1
            if time.time() - last_log > 20:
                last_log = time.time()
                print(f"  {done / len(jobs):.0%}  {fetched / 1e9:.1f} GB", flush=True)
    print(f"Fetched {fetched / 1e9:.1f} GB in {(time.time() - start) / 60:.1f} min")

    split_file = os.path.join(data_dir, "FlyingChairs_subset_train_val.txt")
    with open(split_file + ".tmp", "w") as fh:
        fh.write("\n".join(str(flags[i]) for i in chosen) + "\n")
    os.replace(split_file + ".tmp", split_file)
    result = check_dataset(root, split_file, len(chosen))
    with open(os.path.join(data_dir, "subset_check.json"), "w") as fh:
        json.dump(result, fh)
    return {"data_root": root, "split_file": split_file, **result}
