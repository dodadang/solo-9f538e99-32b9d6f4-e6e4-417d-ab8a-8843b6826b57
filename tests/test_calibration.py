"""Calibration tests: threshold selection, strict greater-than semantics and
bounded-memory streaming, cross-checked against the whole-image reference.
"""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest

from app.inference import (
    CalibrationResult,
    _float32_order_keys,
    _order_key_to_float32,
    calibrate_threshold,
    parse_model_params,
    reference_scores,
    tiled_segment,
)


def _make_layers(seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    return parse_model_params(
        json.dumps(
            {
                "layers": [
                    {"kernel": rng.normal(scale=2.0, size=(3, 3)).tolist(),
                     "bias": float(rng.normal(scale=0.5))},
                    {"kernel": rng.normal(scale=2.0, size=(3, 3)).tolist(),
                     "bias": float(rng.normal(scale=0.5))},
                ]
            }
        )
    )


def _bruteforce_threshold(scores: np.ndarray, gt: np.ndarray, limit: int) -> float:
    bg = np.sort(scores[gt == 0])
    n_neg = bg.size
    return float(bg[n_neg - limit - 1])


def _run(image, gt, layers, limit, tile):
    with tempfile.TemporaryDirectory() as d:
        img_path = os.path.join(d, "in.npy")
        gt_path = os.path.join(d, "gt.npy")
        feat_path = os.path.join(d, "feat.npy")
        scores_path = os.path.join(d, "scores.npy")
        mask_path = os.path.join(d, "mask.npy")
        np.save(img_path, image)
        np.save(gt_path, gt)
        result = calibrate_threshold(
            img_path, gt_path, layers, limit, feat_path, scores_path, tile=tile
        )
        # The calibrated threshold must reproduce the exact same mask via the
        # regular /segment code path.
        tiled_segment(
            img_path, layers, feat_path, mask_path,
            tile=tile, threshold=result.threshold,
        )
        mask = np.load(mask_path)
    return result, mask


def test_float_order_key_roundtrip():
    values = np.array(
        [-np.inf, -1e30, -1.5, -1e-30, -0.0, 0.0, 1e-30, 1.5, 1e30, np.inf],
        dtype=np.float32,
    )
    keys = _float32_order_keys(values)
    assert np.all(keys[1:] > keys[:-1])
    for value in values:
        key = int(_float32_order_keys(np.array([value], dtype=np.float32))[0])
        assert _order_key_to_float32(key) == value


@pytest.mark.parametrize(
    "shape,tile",
    [((5, 7), 2), ((17, 19), 4), ((33, 31), 8), ((64, 48), 16), ((100, 77), 32)],
)
def test_calibration_matches_bruteforce(shape, tile):
    rng = np.random.default_rng(shape[0] * 17 + shape[1])
    image = rng.integers(0, 256, size=shape, dtype=np.uint8)
    layers = _make_layers(seed=shape[0])
    scores = reference_scores(image, layers)
    out_shape = scores.shape
    gt = (rng.random(out_shape) < 0.3).astype(np.uint8)
    n_neg = int((gt == 0).sum())

    for limit in (0, 1, 3, n_neg // 2, n_neg - 1):
        result, mask = _run(image, gt, layers, limit, tile)
        assert isinstance(result, CalibrationResult)
        expected = _bruteforce_threshold(scores, gt, limit)
        assert result.threshold == expected
        # threshold is an actual score value present in the data
        assert np.any(scores == np.float32(result.threshold))

        predicted = scores > np.float32(result.threshold)
        fp = int((predicted & (gt == 0)).sum())
        fn = int(((~predicted) & (gt == 1)).sum())
        assert fp <= limit
        assert result.false_positives == fp
        assert result.false_negatives == fn
        assert result.total_pixels == gt.size
        assert result.positive_pixels == int(gt.sum())
        assert result.negative_pixels == n_neg
        # /segment with the threshold yields identical pixels and counts
        assert np.array_equal(mask, predicted)
        assert int((mask & (gt == 0)).sum()) == fp
        assert int(((1 - mask) & (gt == 1)).sum()) == fn


def test_lowest_threshold_property():
    """No lower actual score could still satisfy the false-positive budget."""
    rng = np.random.default_rng(9)
    image = rng.integers(0, 256, size=(40, 40), dtype=np.uint8)
    layers = _make_layers(seed=4)
    scores = reference_scores(image, layers)
    gt = (rng.random(scores.shape) < 0.4).astype(np.uint8)
    limit = 5
    result, _ = _run(image, gt, layers, limit, tile=7)

    bg_scores = scores[gt == 0]
    lower = bg_scores[bg_scores < np.float32(result.threshold)]
    assert lower.size > 0
    # The next-lower actual score strictly exceeds the budget.
    next_lower = float(lower.max())
    assert int((bg_scores > np.float32(next_lower)).sum()) > limit


def test_limit_zero_picks_max_background_score():
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, size=(23, 29), dtype=np.uint8)
    layers = _make_layers(seed=8)
    scores = reference_scores(image, layers)
    gt = (rng.random(scores.shape) < 0.5).astype(np.uint8)
    result, mask = _run(image, gt, layers, 0, tile=5)
    assert result.threshold == float(scores[gt == 0].max())
    assert result.false_positives == 0
    assert int((mask & (gt == 0)).sum()) == 0


def test_repeated_scores_share_one_threshold():
    # A constant image with zero kernels and a fixed bias makes every
    # interior score identical, so the background contains heavy ties: the
    # chosen rank statistic is still a real score and the FP count must stay
    # within the budget.
    params = {
        "layers": [
            {"kernel": [[0, 0, 0], [0, 0, 0], [0, 0, 0]], "bias": 1.0},
            {"kernel": [[1, 1, 1], [1, 1, 1], [1, 1, 1]], "bias": -5.0},
        ]
    }
    layers = parse_model_params(json.dumps(params))
    image = np.full((16, 16), 10, dtype=np.uint8)
    scores = reference_scores(image, layers)
    # Interior 9-5=4, borders 6-5=1, corners 4-5=-1: only three distinct
    # values, each repeated many times.
    assert np.unique(scores).size == 3
    gt = np.zeros(scores.shape, dtype=np.uint8)
    gt[:4] = 1
    n_neg = int((gt == 0).sum())
    for limit in (0, 1, n_neg // 4, n_neg - 1):
        result, mask = _run(image, gt, layers, limit, tile=4)
        predicted = scores > np.float32(result.threshold)
        fp = int((predicted & (gt == 0)).sum())
        assert fp <= limit
        assert result.false_positives == fp
        assert result.false_negatives == int(((~predicted) & (gt == 1)).sum())
        assert np.any(scores == np.float32(result.threshold))
        assert np.array_equal(mask, predicted)


def test_rejects_limit_out_of_range():
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, size=(12, 12), dtype=np.uint8)
    layers = _make_layers()
    scores = reference_scores(image, layers)
    gt = (rng.random(scores.shape) < 0.3).astype(np.uint8)
    n_neg = int((gt == 0).sum())
    with tempfile.TemporaryDirectory() as d:
        img_path = os.path.join(d, "in.npy")
        gt_path = os.path.join(d, "gt.npy")
        np.save(img_path, image)
        np.save(gt_path, gt)
        for bad in (-1, n_neg, n_neg + 10):
            with pytest.raises(ValueError):
                calibrate_threshold(
                    img_path, gt_path, layers, bad,
                    os.path.join(d, "f.npy"), os.path.join(d, "s.npy"),
                )
        # bool is not accepted even though it is an int subclass
        with pytest.raises(ValueError):
            calibrate_threshold(
                img_path, gt_path, layers, True,
                os.path.join(d, "f.npy"), os.path.join(d, "s.npy"),
            )


def test_all_positive_ground_truth_rejects_any_limit():
    rng = np.random.default_rng(6)
    image = rng.integers(0, 256, size=(10, 10), dtype=np.uint8)
    layers = _make_layers()
    scores = reference_scores(image, layers)
    gt = np.ones(scores.shape, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
        img_path = os.path.join(d, "in.npy")
        gt_path = os.path.join(d, "gt.npy")
        np.save(img_path, image)
        np.save(gt_path, gt)
        with pytest.raises(ValueError, match="smaller"):
            calibrate_threshold(
                img_path, gt_path, layers, 0,
                os.path.join(d, "f.npy"), os.path.join(d, "s.npy"),
            )


def test_rejects_invalid_ground_truth_files():
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(12, 14), dtype=np.uint8)
    layers = _make_layers()
    scores = reference_scores(image, layers)
    with tempfile.TemporaryDirectory() as d:
        img_path = os.path.join(d, "in.npy")
        np.save(img_path, image)

        gt_wrong_dtype = os.path.join(d, "gt1.npy")
        np.save(gt_wrong_dtype, np.zeros(scores.shape, dtype=np.uint16))
        with pytest.raises(ValueError, match="uint8"):
            calibrate_threshold(
                img_path, gt_wrong_dtype, layers, 0,
                os.path.join(d, "f.npy"), os.path.join(d, "s.npy"),
            )

        gt_wrong_shape = os.path.join(d, "gt2.npy")
        np.save(gt_wrong_shape, np.zeros((scores.shape[0] + 1, scores.shape[1]),
                                        dtype=np.uint8))
        with pytest.raises(ValueError, match="shape"):
            calibrate_threshold(
                img_path, gt_wrong_shape, layers, 0,
                os.path.join(d, "f.npy"), os.path.join(d, "s.npy"),
            )

        gt_bad_value = os.path.join(d, "gt3.npy")
        bad = np.zeros(scores.shape, dtype=np.uint8)
        bad[1, 1] = 2
        np.save(gt_bad_value, bad)
        with pytest.raises(ValueError, match="0/1"):
            calibrate_threshold(
                img_path, gt_bad_value, layers, 0,
                os.path.join(d, "f.npy"), os.path.join(d, "s.npy"),
            )


def test_non_finite_scores_rejected():
    # Valid finite model parameters can still produce +inf: a large positive
    # bias through ReLU followed by a wide positive kernel accumulates past
    # the float32 range.
    image = np.full((8, 8), 255, dtype=np.uint8)
    params = {
        "layers": [
            {"kernel": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
             "bias": float(np.finfo(np.float32).max)},
            {"kernel": [[1e30, 1e30, 1e30], [1e30, 1e30, 1e30],
                        [1e30, 1e30, 1e30]], "bias": 0.0},
        ]
    }
    layers = parse_model_params(json.dumps(params))
    scores = reference_scores(image, layers)
    assert not np.isfinite(scores).all()
    gt = np.zeros(scores.shape, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
        img_path = os.path.join(d, "in.npy")
        gt_path = os.path.join(d, "gt.npy")
        np.save(img_path, image)
        np.save(gt_path, gt)
        with pytest.raises(ValueError, match="non-finite"):
            calibrate_threshold(
                img_path, gt_path, layers, 0,
                os.path.join(d, "f.npy"), os.path.join(d, "s.npy"),
            )


def test_segment_threshold_default_and_custom():
    rng = np.random.default_rng(13)
    image = rng.integers(0, 256, size=(21, 17), dtype=np.uint8)
    layers = _make_layers(seed=3)
    scores = reference_scores(image, layers)
    with tempfile.TemporaryDirectory() as d:
        img_path = os.path.join(d, "in.npy")
        np.save(img_path, image)
        tiled_segment(
            img_path, layers,
            os.path.join(d, "f0.npy"), os.path.join(d, "m0.npy"),
        )
        default_mask = np.load(os.path.join(d, "m0.npy"))
        assert np.array_equal(default_mask, (scores > 0).astype(np.uint8))

        thr = float(np.median(scores))
        tiled_segment(
            img_path, layers,
            os.path.join(d, "f1.npy"), os.path.join(d, "m1.npy"),
            threshold=thr,
        )
        custom_mask = np.load(os.path.join(d, "m1.npy"))
        assert np.array_equal(custom_mask, (scores > np.float32(thr)).astype(np.uint8))
        # strict greater-than: pixels equal to the threshold stay 0
        equal = scores == np.float32(thr)
        assert not np.any(custom_mask[equal])

        with pytest.raises(ValueError):
            tiled_segment(
                img_path, layers,
                os.path.join(d, "f2.npy"), os.path.join(d, "m2.npy"),
                threshold=float("inf"),
            )
