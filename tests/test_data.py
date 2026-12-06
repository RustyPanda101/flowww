"""Dataset, .flo I/O and augmentation invariants."""

import struct

import numpy as np
import pytest
import torch

from flowww.data import (
    FLO_MAGIC,
    FlyingChairsDataset,
    OpticalFlowAugmentor,
    Triplet,
    read_flo,
    split_triplets,
    to_tensors,
)


def _write_flo(path, flow):
    h, w = flow.shape[:2]
    with open(path, "wb") as fh:
        fh.write(struct.pack("f", FLO_MAGIC))
        fh.write(struct.pack("ii", w, h))
        fh.write(flow.astype(np.float32).tobytes())


def test_flo_roundtrip(tmp_path):
    flow = np.random.randn(12, 20, 2).astype(np.float32)
    p = tmp_path / "a.flo"
    _write_flo(p, flow)
    assert np.allclose(read_flo(str(p)), flow)


def test_flo_result_is_writable(tmp_path):
    """REGRESSION: np.frombuffer returns a read-only view."""
    p = tmp_path / "a.flo"
    _write_flo(p, np.zeros((4, 4, 2), np.float32))
    out = read_flo(str(p))
    out[..., 0] *= 2.0          # would raise ValueError on a read-only array
    assert out.flags.writeable


def test_flo_rejects_bad_magic(tmp_path):
    p = tmp_path / "bad.flo"
    p.write_bytes(struct.pack("f", 1.0) + struct.pack("ii", 2, 2) + b"\0" * 32)
    with pytest.raises(ValueError, match="magic"):
        read_flo(str(p))


def test_flo_rejects_truncated_file(tmp_path):
    p = tmp_path / "short.flo"
    p.write_bytes(struct.pack("f", FLO_MAGIC) + struct.pack("ii", 8, 8) + b"\0" * 16)
    with pytest.raises(ValueError, match="[Tt]runcated"):
        read_flo(str(p))


def _fake(n):
    return [Triplet(f"{i:05d}", "a", "b", "c") for i in range(n)]


def test_legacy_split_takes_the_last_fraction():
    train, val = split_triplets(_fake(100), val_fraction=0.1)
    assert (len(train), len(val)) == (90, 10)
    assert val[0].base == "00090"


def test_official_split_file_is_honoured(tmp_path):
    p = tmp_path / "split.txt"
    p.write_text("1\n2\n1\n2\n1\n")
    train, val = split_triplets(_fake(5), split_file=str(p))
    assert [t.base for t in train] == ["00000", "00002", "00004"]
    assert [t.base for t in val] == ["00001", "00003"]


def test_official_split_length_mismatch_is_loud(tmp_path):
    p = tmp_path / "split.txt"
    p.write_text("1 2 1")
    with pytest.raises(ValueError, match="one-to-one"):
        split_triplets(_fake(10), split_file=str(p))


def test_splits_are_disjoint():
    train, val = split_triplets(_fake(50), val_fraction=0.2)
    assert not {t.base for t in train} & {t.base for t in val}


def test_to_tensors_layout_and_range():
    img = np.full((8, 6, 3), 255, np.uint8)
    flow = np.zeros((8, 6, 2), np.float32)
    t1, t2, tf = to_tensors(img, img, flow)
    assert t1.shape == (3, 8, 6) and tf.shape == (2, 8, 6)
    assert torch.allclose(t1, torch.ones_like(t1))     # 255 -> 1.0


def _augment_once(**kw):
    """Run the augmentor deterministically: fixed image *and* fixed augmentor RNG.

    The image must come from its own seeded generator, otherwise two calls get
    different inputs and comparisons between them are meaningless.
    """
    aug = OpticalFlowAugmentor(
        output_size=32, rng=np.random.default_rng(0),
        color_prob=0.0, blur_prob=0.0, noise_prob=0.0, min_scale=1.0, **kw
    )
    img = (np.random.default_rng(7).random((48, 64, 3)) * 255).astype(np.uint8)
    flow = np.ones((48, 64, 2), np.float32)
    return aug(img, img.copy(), flow)


def test_hflip_negates_u_only():
    """Horizontal flip must negate u and leave v alone."""
    _, _, flow = _augment_once(hflip_prob=1.0, vflip_prob=0.0)
    assert flow[0].mean() < 0, "u should be negated"
    assert flow[1].mean() > 0, "v must be untouched"


def test_vflip_negates_v_only():
    _, _, flow = _augment_once(hflip_prob=0.0, vflip_prob=1.0)
    assert flow[0].mean() > 0, "u must be untouched"
    assert flow[1].mean() < 0, "v should be negated"


def test_augmentor_rescales_flow_for_the_resize():
    """48x64 -> 32x32 scales u by 32/64=0.5 and v by 32/48=0.667."""
    _, _, flow = _augment_once(hflip_prob=0.0, vflip_prob=0.0)
    assert abs(flow[0].mean().item() - 0.5) < 1e-4
    assert abs(flow[1].mean().item() - 32 / 48) < 1e-4


def test_augmentor_output_shapes():
    i1, i2, flow = _augment_once()
    assert i1.shape == (3, 32, 32) and flow.shape == (2, 32, 32)
    assert 0.0 <= i1.min() and i1.max() <= 1.0


def test_eraser_defaults_off_and_alters_only_img2():
    i1_a, i2_a, _ = _augment_once(eraser_prob=0.0)
    i1_b, i2_b, _ = _augment_once(eraser_prob=1.0)
    assert torch.allclose(i1_a, i1_b), "eraser must not touch img1"
    assert not torch.allclose(i2_a, i2_b), "eraser must modify img2"


def test_dataset_validation_path_shapes(tmp_path):
    import cv2
    base = tmp_path / "0001"
    for suffix in ("_img1.ppm", "_img2.ppm"):
        cv2.imwrite(str(tmp_path / f"0001{suffix}"),
                    (np.random.rand(48, 64, 3) * 255).astype(np.uint8))
    _write_flo(tmp_path / "0001_flow.flo", np.ones((48, 64, 2), np.float32))
    t = Triplet("0001", str(tmp_path / "0001_img1.ppm"),
                str(tmp_path / "0001_img2.ppm"), str(tmp_path / "0001_flow.flo"))
    i1, i2, flow = FlyingChairsDataset([t], resolution=32)[0]
    assert i1.shape == (3, 32, 32) and flow.shape == (2, 32, 32)
    assert abs(flow[0].mean().item() - 0.5) < 1e-4      # u scaled by 32/64
    assert abs(flow[1].mean().item() - 32 / 48) < 1e-4  # v scaled by 32/48
