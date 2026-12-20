"""Experiment configuration.

A single dataclass replaces the previous module-level constants. Every field
actually reaches the code that uses it -- notably ``lr``, which the baseline
declared but which ``OneCycleLR`` silently overwrote at construction.

Defaults reproduce the trained baseline **except** ``photo_weight``, which is
0.0 because the photometric term it controlled was degenerate (it was minimised
by zero flow). Experiment knobs (``corr_levels``,
``norm``, ``seq_weight``, ``eraser_prob``, ``asymmetric_color_prob``,
``vflip_prob``, ``crop_size``, ``residual_flow``) all default to their
baseline / disabled values.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields


@dataclass
class Config:
    # --- experiment identity -------------------------------------------------
    name: str = "baseline"

    # --- data ----------------------------------------------------------------
    # "chairs", or "toy" for the synthetic pairs in flowww.toy (local checks;
    # subset_size is then the number of training pairs, default 8000).
    dataset: str = "chairs"
    toy_max_motion: float = 96.0
    toy_motion: str = "disc"           # or "mix": toy_fast_prob of layers move >= 40 px
    toy_fast_prob: float = 0.5
    toy_object_scale: float = 1.0
    data_root: str = "FlyingChairs_release"
    split_file: str | None = None      # official FlyingChairs_train_val.txt
    val_fraction: float = 0.1          # used only when split_file is None
    subset_size: int | None = None
    resolution: int = 256
    # (H, W) to train on without squashing; validation then uses full-size frames.
    # None squashes both to ``resolution`` square, as every run before C1 did.
    crop_size: tuple[int, int] | None = None
    num_workers: int = 8
    prefetch_factor: int = 2           # batches queued per worker

    # --- architecture (changing any of these invalidates checkpoints) --------
    base_ch: int = 96
    max_disp: int = 4
    n_iters: int = 6
    corr_levels: int = 1               # E5: >1 widens the search range
    norm: str = "batch"                # E6: "instance" matches RAFT
    decoder_widths: tuple[int, int, int] = (64, 32, 16)
    residual_flow: bool = False        # output = running flow + decoder correction
    corr_mode: str = "legacy"          # v0.9: "full_f1" keeps f1 at full detail
    loop_norm: str | None = None       # v0.9: in-loop cost-volume encoder; None = norm
    decoder_norm: str | None = None    # v0.9: decoder; None = norm
    init_mode: str = "zero"            # v0.9: "global16"/"global8" start from a global match
    init_window: int = 0               # v0.9: soft-argmax within this many cells of the best
    init_confidence: bool = False      # v0.9: the GRU sees how sure the global match was
    init_margin: float | None = None   # v0.9: use the match only where it beats zero motion
    fb_occlusion: bool = False         # v0.9: forward-backward check fed to the GRU

    # --- training-only model behaviour (no effect on weights or inference) ----
    joint_encoder: bool = False        # v0.9: one encoder call for both frames
    fb_dropout: float = 0.0            # v0.9: share of samples with the check hidden

    # --- optimisation --------------------------------------------------------
    batch_size: int = 32
    epochs: int = 60
    lr: float = 3e-4                   # OneCycleLR max_lr; 1.5e-4 when fine-tuning
    weight_decay: float = 1e-6         # E9: RAFT uses 1e-4
    pct_start: float = 0.1             # 0.05 when fine-tuning
    div_factor: float = 10.0
    final_div_factor: float = 1000.0
    grad_clip: float = 1.0

    # --- loss ----------------------------------------------------------------
    scale_weights: tuple[float, float, float] = (1.00, 0.50, 0.25)
    smooth_weight: float = 1e-4
    grad_weight: float = 0.02
    photo_weight: float = 0.0          # was 0.25 and degenerate
    seq_weight: float = 0.0            # E2: RAFT-style per-iteration supervision
    seq_gamma: float = 0.8
    init_weight: float = 0.0           # v0.9: L1 on the 1/16 starting flow

    # --- augmentation --------------------------------------------------------
    # Crop side as a fraction of the largest crop with the output's shape; the
    # crop is then resized to the output, so 0.5 doubles the motion.
    crop_scale_range: tuple[float, float] = (0.7, 1.0)
    hflip_prob: float = 0.5
    vflip_prob: float = 0.0            # E7: RAFT uses 0.1
    eraser_prob: float = 0.0           # E7: RAFT uses 0.5
    asymmetric_color_prob: float = 0.0  # E7: RAFT uses 0.2

    # --- runtime -------------------------------------------------------------
    device: str = "auto"               # auto | cpu | cuda
    amp: bool = True                   # ignored on CPU
    compile: bool = False              # opt-in; stamps _orig_mod. into keys
    channels_last: bool = False        # conv memory layout; speed only
    seed: int = 42
    out_dir: str = "runs"
    resume: str | None = None          # warm start: weights + optimizer, new schedule
    auto_resume: bool = False          # continue an interrupted run from last.pt

    @property
    def train_size(self) -> tuple[int, int]:
        """The (H, W) of a training input."""
        return tuple(self.crop_size) if self.crop_size else (self.resolution,) * 2

    @property
    def val_resolution(self) -> int | None:
        """Square validation size, or ``None`` for full-size frames."""
        return None if self.crop_size else self.resolution

    def architecture(self) -> dict:
        """The subset that must match for a checkpoint to load."""
        return {
            "base_ch": self.base_ch,
            "max_disp": self.max_disp,
            "n_iters": self.n_iters,
            "corr_levels": self.corr_levels,
            "norm": self.norm,
            "decoder_widths": tuple(self.decoder_widths),
            "resolution": self.resolution,
            "residual_flow": self.residual_flow,
            "corr_mode": self.corr_mode,
            "loop_norm": self.loop_norm or self.norm,
            "decoder_norm": self.decoder_norm or self.norm,
            "init_mode": self.init_mode,
            "init_window": self.init_window,
            "init_confidence": self.init_confidence,
            "init_margin": self.init_margin,
            "fb_occlusion": self.fb_occlusion,
        }

    def model_kwargs(self) -> dict:
        """Keyword arguments for ``OpticalFlowNet`` (architecture and training-only)."""
        arch = {k: v for k, v in self.architecture().items() if k != "resolution"}
        return {**arch, "joint_encoder": self.joint_encoder,
                "fb_dropout": self.fb_dropout}

    def training_recipe(self) -> dict:
        """Everything that affects the result; must match to continue a run."""
        speed_only = {"name", "data_root", "split_file", "num_workers",
                      "prefetch_factor", "device", "compile", "channels_last",
                      "out_dir", "resume", "auto_resume"}
        # Through JSON so tuples and lists compare equal.
        return json.loads(json.dumps(
            {k: v for k, v in self.to_dict().items() if k not in speed_only}))

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=list)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def load(cls, path) -> "Config":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


# Named presets for the training experiments.
PRESETS: dict[str, dict] = {
    "e1_no_photo":     {"name": "e1_no_photo", "photo_weight": 0.0},
    "e1b_photo_fixed": {"name": "e1b_photo_fixed", "photo_weight": 0.25},
    # 0.1 keeps the auxiliary term near 8% of the objective at initialisation;
    # 0.2 and 0.5 are the documented escalation steps if the recurrence does
    # not respond.
    "e2_seqloss":      {"name": "e2_seqloss", "seq_weight": 0.1},
    "e2b_seqloss_hi":  {"name": "e2b_seqloss_hi", "seq_weight": 0.5},
    "e4_fine_weights": {"name": "e4_fine_weights", "scale_weights": (0.10, 0.30, 1.00)},
    "e5_corr_pyramid": {"name": "e5_corr_pyramid", "corr_levels": 3},
    "e6_instancenorm": {"name": "e6_instancenorm", "norm": "instance"},
    "e7_raft_aug":     {"name": "e7_raft_aug", "eraser_prob": 0.5,
                        "asymmetric_color_prob": 0.2, "vflip_prob": 0.1},
    "e8_no_aux":       {"name": "e8_no_aux", "smooth_weight": 0.0, "grad_weight": 0.0},
    "e9_wd":           {"name": "e9_wd", "weight_decay": 1e-4},
    # E5 with E2's sequence loss (the best squashed run), trained without squashing.
    # Both sizes divide by 16, so the correlation pyramid needs no padding.
    "c1_crops":        {"name": "c1_crops", "corr_levels": 3, "seq_weight": 0.1,
                        "crop_size": (368, 496)},
    # Residual output, with every step trained directly. Compare
    # r1 with e5_corr_pyramid at seq_weight 0.1, and c2 with c1_crops.
    "r1_residual":       {"name": "r1_residual", "corr_levels": 3, "seq_weight": 1.0,
                          "residual_flow": True},
    "c2_residual_crops": {"name": "c2_residual_crops", "corr_levels": 3,
                          "seq_weight": 1.0, "residual_flow": True,
                          "crop_size": (368, 496)},
    # C2 with a fourth correlation level (about +-128 px per lookup). The 368x496 crop
    # is not divisible by 32, so the pyramid pads its 92x124 features to 96x128.
    "c3_four_levels":    {"name": "c3_four_levels", "corr_levels": 4,
                          "seq_weight": 1.0, "residual_flow": True,
                          "crop_size": (368, 496)},
}

# v0.9, stacked: each preset is the previous one plus its own changes.
# S1: the correlation pyramid with full-detail f1, one encoder call for both
# frames, InstanceNorm in the encoder and no normalisation inside the loop.
PRESETS["p1_pyramid_norm"] = {
    **PRESETS["c2_residual_crops"], "name": "p1_pyramid_norm",
    "corr_mode": "full_f1", "joint_encoder": True, "norm": "instance",
    "loop_norm": "none", "decoder_norm": "batch",
}
# S2: S1 + a global 1/16 starting flow + zoom up to 2x in augmentation.
PRESETS["r2_range"] = {
    **PRESETS["p1_pyramid_norm"], "name": "r2_range",
    "init_mode": "global16", "init_weight": 1.0, "crop_scale_range": (0.5, 1.0),
}
# S3: S2 + the forward-backward occlusion check. The release candidate.
PRESETS["o3_occlusion"] = {
    **PRESETS["r2_range"], "name": "o3_occlusion",
    "fb_occlusion": True, "fb_dropout": 0.2,
}


def preset(name: str, **overrides) -> Config:
    """Build a Config from a named experiment preset."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; have {sorted(PRESETS)}")
    return Config(**{**PRESETS[name], **overrides})
