"""Colour codes in flowww.viz: Middlebury flow colours and KITTI error colours."""

import numpy as np

from flowww.viz import (KITTI_ERROR_BINS, colorwheel_legend, error_to_rgb,
                        flow_to_rgb, make_colorwheel)


def _flow(u, v, shape=(4, 4)):
    return np.stack([np.full(shape, u, float), np.full(shape, v, float)], -1)


def test_colorwheel_matches_middlebury_layout():
    wheel = make_colorwheel()
    assert wheel.shape == (55, 3)
    assert wheel.min() >= 0 and wheel.max() <= 255
    np.testing.assert_array_equal(wheel[0], [255, 0, 0])      # red
    np.testing.assert_array_equal(wheel[15], [255, 255, 0])   # yellow
    np.testing.assert_array_equal(wheel[21], [0, 255, 0])     # green
    np.testing.assert_array_equal(wheel[25], [0, 255, 255])   # cyan
    np.testing.assert_array_equal(wheel[36], [0, 0, 255])     # blue
    np.testing.assert_array_equal(wheel[49], [255, 0, 255])   # magenta
    # A falling channel steps down from 255 the way the reference code does.
    assert wheel[16, 0] == 255 - np.floor(255 / 6)


def test_no_motion_is_white_and_full_speed_is_saturated():
    flow = np.zeros((3, 3, 2))
    flow[0, 0] = (5.0, 0.0)
    img = flow_to_rgb(flow)
    assert img.dtype == np.uint8 and img.shape == (3, 3, 3)
    np.testing.assert_array_equal(img[1, 1], [255, 255, 255])
    assert img[0, 0].min() < 10  # the fastest pixel has a fully saturated hue


def test_directions_follow_the_middlebury_key():
    right = flow_to_rgb(_flow(1, 0), max_mag=1)[0, 0].astype(int)
    left = flow_to_rgb(_flow(-1, 0), max_mag=1)[0, 0].astype(int)
    up = flow_to_rgb(_flow(0, -1), max_mag=1)[0, 0].astype(int)
    assert right[0] > 200 and right[1] < 60                   # red
    assert left[1] > 200 and left[0] < 60                     # green-cyan
    assert up[2] > 200 and up[1] < 60                         # blue-violet


def test_shared_scale_keeps_colours_comparable():
    slow, fast = _flow(1, 0), _flow(4, 0)
    # Each scaled by itself, a slow and a fast flow look identical...
    np.testing.assert_array_equal(flow_to_rgb(slow), flow_to_rgb(fast))
    # ...on a shared scale the slow one is paler.
    assert flow_to_rgb(slow, 4).astype(int).sum() > flow_to_rgb(fast, 4).astype(int).sum()


def test_faster_than_max_is_darkened_not_wrapped():
    over = flow_to_rgb(_flow(2, 0), max_mag=1)[0, 0].astype(int)
    full = flow_to_rgb(_flow(1, 0), max_mag=1)[0, 0].astype(int)
    assert over.max() < full.max()
    assert over.argmax() == full.argmax()                     # same hue


def test_legend_is_a_disc_on_white():
    key = colorwheel_legend(51)
    assert key.shape == (51, 51, 3)
    np.testing.assert_array_equal(key[0, 0], [255, 255, 255])  # outside the disc
    np.testing.assert_array_equal(key[25, 25], [255, 255, 255])  # centre: no motion


def test_error_colours_use_the_kitti_thresholds():
    gt = _flow(100, 0, (1, 4))
    pred = gt.copy()
    pred[0, 1, 0] += 0.01      # tiny error
    pred[0, 2, 0] += 4.0       # above 3 px but below 5% of 100 px: not an outlier
    pred[0, 3, 0] += 500.0     # far off
    img = error_to_rgb(pred, gt)
    first, last = KITTI_ERROR_BINS[0][2], KITTI_ERROR_BINS[-1][2]
    np.testing.assert_array_equal(img[0, 0], first)
    np.testing.assert_array_equal(img[0, 1], first)
    np.testing.assert_array_equal(img[0, 2], KITTI_ERROR_BINS[4][2])  # 0.5-1x threshold
    np.testing.assert_array_equal(img[0, 3], last)


def test_error_on_still_pixels_uses_the_pixel_threshold():
    gt = _flow(0, 0, (1, 2))
    pred = gt.copy()
    pred[0, 1, 0] = 6.0        # 2x the 3 px threshold; no division by zero
    img = error_to_rgb(pred, gt)
    np.testing.assert_array_equal(img[0, 0], KITTI_ERROR_BINS[0][2])
    np.testing.assert_array_equal(img[0, 1], KITTI_ERROR_BINS[6][2])
