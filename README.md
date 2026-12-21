```text
# You are on the active-development branch: work in progress towards Flowww v0.9.
# No model has been trained on the full dataset yet, only test models on a laptop,
# on synthetic pairs and on part of FlyingChairs. Every result further down this
# page is still the released C2 model (v0.8.0, on the main branch).
#
# Why this branch exists: on Sintel, most of C2's error comes from fast motion
# (pixels moving more than 40 px cause about 74% of it) and from pixels that are
# hidden in the second frame (about 49%; the two groups overlap).
#
# What has changed so far. Every change is switched off by default, so the released
# C2 checkpoint still loads and gives exactly the same output as before.
#
# Correlation pyramid: frame 1's features now stay at full detail at every level,
# and frame 2's are averaged then re-normalised, so every level compares the two
# frames fairly (a true cosine similarity) instead of shrinking both.
#
# Normalisation: InstanceNorm in the encoder, none inside the refinement loop,
# and both frames now go through the encoder together.
#
# Coarse start: the refinement loop can start from a global match at 1/16 scale
# instead of zero motion, so its first step is no longer blind to large motion.
#
# Three optional variants of that coarse match were tried, each one switch:
# match at 1/8 scale instead of 1/16 (a four times finer grid), average only near
# the best match instead of over the whole frame, and tell the refinement loop how
# confident the match was so it can learn where to ignore it.
#
# Per-pixel choice of start (init_margin): the coarse start is used only where it
# matches the second frame at least as well as zero motion; elsewhere the loop
# starts from zero. Without it, the coarse start pushed slow-moving pixels in
# enlarged frames the wrong way.
#
# Zoom augmentation: training crops can be enlarged up to 2x, so the model sees
# larger motions than FlyingChairs alone gives it.
#
# Occlusion check: the flow can also be estimated backwards. Where the two
# directions disagree, the refinement loop is told the pixel is probably hidden
# and fills it in from its neighbours.
#
# New presets, each adding one group of changes to C2:
# p1_pyramid_norm, then r2_range, then o3_occlusion.
#
# Tools for checking changes on a laptop before a server run: synthetic frame
# pairs with exact motion and occlusion (flowww.toy; a "mix" mode sets how much of
# the motion is fast), a download of part of
# FlyingChairs (prepare_subset), a large-motion score on 2x-enlarged pairs, and
# scripts/local_ab.py to train and compare variants.
#
# Tests for every change, including one that checks C2's output is unchanged
# bit for bit.
#
# The notebooks now all use one code bundle name: flowww_code.tar.gz.
#
# Status, from small test models on synthetic pairs (one to three seeds each):
# - The new pyramid and normalisation scored better than C2's design in every
#   pixel group, though by less than our own bar for calling it proven.
# - Beyond 64 px the coarse start is needed, but a refinement loop that rarely saw
#   such motion in training makes a good start worse.
# - Much of the remaining error beyond 64 px is on pixels hidden in frame 2.
# - None of the three coarse-match variants is adopted.
#
# Status, from part of FlyingChairs (8,000 training pairs, 10 epochs, one seed each),
# scored on all 640 validation pairs at normal size and enlarged 2x:
# - Best so far: r2_range with the per-pixel choice. Against C2's design trained the
#   same way it has 13% less error at normal size and 10% less on enlarged pairs.
# - The coarse start and zoom augmentation both help with fast motion. Zoom alone
#   gets part of the way, so both stay.
# - Without the per-pixel choice, the coarse start badly hurt slow motion on
#   enlarged pairs. With it that cost is much smaller, but slow motion there is
#   still worse than with C2's design.
# - p1_pyramid_norm alone was about 4% behind C2's design; that may be noise.
# Next: a second seed to confirm the per-pixel choice, then the occlusion check,
# then the first server run.
```

# Flowww

A 4.46M-parameter optical flow network in PyTorch, inspired by [RAFT](https://arxiv.org/abs/2003.12039). It takes two video frames and predicts how far every pixel moves between them.

Trained only on the synthetic FlyingChairs dataset, it reaches an end-point error (EPE) of **2.91 px on Sintel clean** and **4.26 px on Sintel final**, with no fine-tuning.

![Flowww on Sintel market_2: input frame, true motion, predicted motion and error](docs/demo.gif)

*Sintel `market_2`, final pass, 12 steps. Top: the input frame and the true motion. Bottom: Flowww's prediction and its error. Colours are explained [below](#what-it-looks-like).*

## Results

EPE is the average distance in pixels between predicted and true motion. Lower is better. Every model below was trained on FlyingChairs only and tested on the Sintel training set (1,041 pairs).

| Model | Sintel clean | Sintel final | Source of the numbers |
| --- | --- | --- | --- |
| PWC-Net | 3.33 | 4.59 | [Sun et al., 2018](https://arxiv.org/abs/1809.05571) |
| PWC-Net, 3.2M iterations | 2.99 | 4.21 | [Sun et al., 2022](https://arxiv.org/abs/2203.10712) |
| **Flowww (C2, 12 steps)** | **2.91** | **4.26** | [`server_results`](server_results/2026-12-06/sintel/report.txt) |
| RAFT, 0.2M iterations | 2.64 | 4.04 | [Sun et al., 2022](https://arxiv.org/abs/2203.10712) |
| RAFT | 2.27 | 3.76 | [AutoFlow, 2021](https://arxiv.org/abs/2104.14544) |
| RAFT | 2.26 | 4.51 | [Wälchli and Favaro, 2021](https://arxiv.org/abs/2104.02615) |

Flowww beats the original PWC-Net on both passes. RAFT is better on clean in every source. On final, published RAFT numbers vary from 3.76 to 4.51, so Flowww is ahead of one and behind two.

On the 640 official FlyingChairs validation pairs, EPE is 1.67 with 6 refinement steps and 1.52 with 12.

### What it looks like

Six Sintel scenes on the clean pass, 12 steps. The model never trained on Sintel.

![First frame, true motion, predicted motion and error for six Sintel scenes](docs/gallery.png)

Most of these pairs match closely. `temple_2` is a clear failure: motion there reaches 312 px, and the model (C2) mostly misses the dragon's wing. Thin objects can be lost too, such as the pole in `bamboo_2`.

![Colour keys for motion and error](docs/colour_keys.png)

In the motion images, colour shows direction and stronger colour means faster, on one scale per row. In the error images, blue is accurate, and yellow to red is off by more than 3 px and 5% of the true motion.

[`Notebooks/visualise.ipynb`](Notebooks/visualise.ipynb) draws these figures and runs on a free Colab GPU.

## How it works

```mermaid
flowchart TD
    A["Frame 1 and frame 2"] --> B["Shared encoder<br/>192 channels at 1/4 resolution"]
    B --> L
    subgraph L["Refinement loop: 6 steps in training, 12 at inference"]
        W["Warp frame-2 features<br/>by the running flow"] --> C["Local correlation<br/>9 x 9 window at 3 scales"]
        C --> G["ConvGRU"]
        G --> F["Add the predicted update<br/>to the running flow"]
        F --> W
    end
    F -- "running flow" --> D["Decoder with frame-1 skip connections"]
    G -- "final state" --> D
    D --> O["Flow = enlarged running flow + learned correction"]
```

- **Local correlation, not all pairs.** At 1/4 resolution, RAFT-style all-pairs matching would need about 604 MB for one 384x512 pair. The local volume needs about 12 MB. The cost is reach: at most ±64 px per step.
- **Warping before matching.** Each step removes the motion found so far, so a small window only has to find what is left.
- **Residual output.** The decoder corrects the running flow instead of rebuilding it, which is what lets extra steps help.

The model is in [`src/flowww/model.py`](src/flowww/model.py). The flow direction rule used everywhere is in [`src/flowww/ops.py`](src/flowww/ops.py): `warp(img2, flow) ≈ img1`.

## Experiments

Each run tested a fix for a measured failure. Sintel numbers use 6 steps at full size. "Large motion" is predicted motion divided by true motion above 40 px on the clean pass, where 100% is ideal.

| Run | Change | Clean | Final | Large motion |
| --- | --- | --- | --- | --- |
| S0 | Baseline: one correlation scale, frames squashed to 256x256 | 5.96 | 6.92 | 56% |
| E2 | S0 + a loss on every refinement step (weight 0.1) | 5.97 | 6.85 | 58% |
| E5 | E2 + three correlation scales | 5.26 | 6.29 | 59% |
| R1 | E5 + residual output, step-loss weight 1.0 | 5.28 | 6.05 | 53% |
| C1 | E5 + crops that keep the aspect ratio | 3.78 | 5.09 | 78% |
| **C2** | C1 + residual output, step-loss weight 1.0 | **3.65** | **4.83** | 76% |

A fourth correlation scale (C3) improved FlyingChairs EPE by only 0.5% at 12 steps, so it was not adopted or tested on Sintel.

**Main finding.** The early models trained on shrunken frames and then underestimated motion at full size. Training on crops fixed most of that. Part of the gain from S0 to C2 is therefore a better match between training and test scale: when the input is shrunk to suit the early models, the clean EPE gap is 4.12 to 3.05 (26%), against 5.96 to 3.65 (39%) at full size.

![Sintel clean error by number of refinement steps](docs/iterations.png)

**Choosing 12 steps.** The count was picked on FlyingChairs validation with a rule set before the results ([`iters.py`](src/flowww/iters.py)). Sixteen steps scores slightly better on Sintel clean (2.84), but choosing it would mean tuning on the test data.

All reports, logs and raw numbers are in [`server_results/`](server_results/).

## Quick start

Needs Python 3.10 or newer.

```bash
git clone https://github.com/RustyPanda101/flowww.git
cd flowww
pip install -e ".[dev]"
pytest
```

### Get the trained weights

[`best.pt`](https://github.com/RustyPanda101/flowww/releases/download/v0.8.0/best.pt) (54 MB) is the C2 checkpoint behind the Sintel numbers above. It is attached to the [v0.8.0 release](https://github.com/RustyPanda101/flowww/releases/tag/v0.8.0). Save it where the commands below expect it:

```bash
mkdir -p runs/c2_residual_crops
curl -L -o runs/c2_residual_crops/best.pt https://github.com/RustyPanda101/flowww/releases/download/v0.8.0/best.pt
sha256sum runs/c2_residual_crops/best.pt   # starts with 6eb9275623ab
```

The weights were trained on FlyingChairs, so use them for non-commercial research only.

### Get the data

This downloads FlyingChairs (33 GB), unzips it (63 GB) and checks it. It resumes if interrupted.

```bash
python -c "from flowww.prepare import prepare_dataset; prepare_dataset('data')"
```

### Train

These are the settings of the final model. It took about four hours on one NVIDIA H200.

```bash
python -m flowww.train --preset c2_residual_crops \
  --data-root data/FlyingChairs_release \
  --split-file data/FlyingChairs_train_val.txt \
  --batch-size 48 --lr 3.674e-4 --channels-last true
```

Checkpoints are saved in `runs/c2_residual_crops/`. Every setting in [`config.py`](src/flowww/config.py) is also a command-line option.

### Evaluate

```bash
python -m flowww.evaluate --checkpoint runs/c2_residual_crops/best.pt \
  --data-root data/FlyingChairs_release \
  --split-file data/FlyingChairs_train_val.txt \
  --iter-sweep 6,8,12,16
```

For Sintel, run [`Notebooks/sintel_test.ipynb`](Notebooks/sintel_test.ipynb), which also downloads the data (5.6 GB).

### Predict flow for two images

This uses the weights from [Get the trained weights](#get-the-trained-weights), or your own after training.

```python
import cv2
from flowww.evaluate import load_for_eval
from flowww.inference import frame_size, predict_flow, preprocess_frame
from flowww.viz import flow_to_color

checkpoint = "runs/c2_residual_crops/best.pt"
model, _, _ = load_for_eval(checkpoint, "cpu")        # or "cuda"

frames = [cv2.imread(p) for p in ("frame1.png", "frame2.png")]
size = frame_size(checkpoint, *frames[0].shape[:2])   # keeps the aspect ratio
img1, img2 = (preprocess_frame(f, size) for f in frames)

flow = predict_flow(model, img1, img2, n_iters=12)    # [1, 2, H, W], in pixels
picture = flow_to_color(flow[0].permute(1, 2, 0).numpy())
cv2.imwrite("flow.png", picture[..., ::-1])
```

For video, see [`Notebooks/inference_test.ipynb`](Notebooks/inference_test.ipynb).

## Limits

- **Hidden pixels.** On Sintel clean at 6 steps, error is 24.3 px where a pixel is hidden in the second frame, against 2.0 px where it is visible.
- **Fast motion.** Error is 27.7 px on pixels that move more than 40 px.
- **No real-world benchmark.** The model has seen only synthetic training data and has not been tested on KITTI.
- **Speed.** 12 steps take 8.3 ms per 384x512 pair on an H200, measured in batches of 16. Single-frame and edge-device speed are not measured.
- **One seed per run.** Differences of 1–2% between runs may be noise. R1 and C2 also changed the output design and the step-loss weight together, so those two effects are not separated.

A few scenes cause most of the error. `ambush_2` is the worst, at 21.9 px clean and 37.2 px final, while 13 of the 23 scenes stay below 1 px on both passes (6 steps).

![Error for each Sintel scene, and error by number of refinement steps](docs/error_by_scene.png)

## Repository layout

```text
src/flowww/       model, losses, data, training and evaluation
Notebooks/        drivers for training, step-count selection, Sintel, video and figures
tests/            test suite
server_results/   reports and raw numbers for every run
scripts/          code that draws the chart above
docs/             images
```

## Credits

The recurrent refinement and per-step loss follow [RAFT](https://arxiv.org/abs/2003.12039) (Teed and Deng, 2020). Training uses [FlyingChairs](https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs.en.html) and evaluation uses [MPI Sintel](http://sintel.is.tue.mpg.de/) (Butler et al., *A naturalistic open source movie for optical flow evaluation*, ECCV 2012). The Sintel frames shown above come from that dataset, which is based on the film *Sintel* (© Blender Foundation, [durian.blender.org](https://durian.blender.org)). FlyingChairs is for non-commercial research only, so check both datasets' terms before using them or any weights trained on them.

## License

[MIT](LICENSE)
