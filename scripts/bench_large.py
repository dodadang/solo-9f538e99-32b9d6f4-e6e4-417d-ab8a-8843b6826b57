"""Standalone benchmark: full 16384x16384 tiled inference with RSS tracking.

Run with isolated mode; all large artefacts live in a data directory passed
as the first argument::

    python -I scripts/bench_large.py /path/to/data-dir
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time

# Under `python -I` neither PYTHONPATH nor the user site is auto-added; allow
# an explicit site directory via env so isolated runs still find NumPy.
_site = os.environ.get("BENCH_SITE_PACKAGES")
if _site and _site not in sys.path:
    sys.path.insert(0, _site)

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.inference import (  # noqa: E402
    calibrate_threshold,
    parse_model_params,
    reference_full_inference,
    tiled_segment,
)

SIZE = int(os.environ.get("BENCH_SIZE", "16384"))
TILE = int(os.environ.get("TILE_SIZE", "512"))
# Cross-check against the whole-image reference only for smaller sizes
# (the reference is deliberately dense and would blow the memory budget).
REFERENCE_LIMIT = 1100


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main(data_dir: str) -> None:
    os.makedirs(data_dir, exist_ok=True)
    img_path = os.path.join(data_dir, f"image_{SIZE}.npy")
    feat_path = os.path.join(data_dir, f"feat_{SIZE}.npy")
    mask_path = os.path.join(data_dir, f"mask_{SIZE}.npy")

    rng = np.random.default_rng(2026)
    params = {
        "layers": [
            {"kernel": rng.normal(scale=0.1, size=(3, 3)).tolist(),
             "bias": 0.05},
            {"kernel": rng.normal(scale=0.1, size=(3, 3)).tolist(),
             "bias": -0.02},
        ]
    }
    layers = parse_model_params(json.dumps(params))

    if not os.path.exists(img_path):
        print(f"generating {SIZE}x{SIZE} uint8 image ...", flush=True)
        t0 = time.time()
        img = np.lib.format.open_memmap(
            img_path, mode="w+", dtype=np.uint8, shape=(SIZE, SIZE)
        )
        # Fill in row blocks so no large temporary exists.
        block = 1024
        rng2 = np.random.default_rng(11)
        for r0 in range(0, SIZE, block):
            img[r0 : r0 + block] = rng2.integers(
                0, 256, size=(min(block, SIZE - r0), SIZE), dtype=np.uint8
            )
        img.flush()
        del img
        print(f"  image ready in {time.time() - t0:.1f}s", flush=True)

    print(f"peak RSS before inference: {rss_mib():.1f} MiB", flush=True)
    t0 = time.time()
    h2, w2 = tiled_segment(img_path, layers, feat_path, mask_path, tile=TILE)
    elapsed = time.time() - t0
    print(f"tiled inference done in {elapsed:.1f}s", flush=True)
    print(f"peak RSS after inference:  {rss_mib():.1f} MiB", flush=True)

    # Verify the mask through bounded-memory row bands (no mmap, to stay
    # inside the 256 MiB virtual-address budget).
    from app.inference import DiskArray

    expected_shape = ((SIZE + 1) // 2, (SIZE + 1) // 2)
    mask_da = DiskArray(mask_path, np.uint8, expected_shape, create=False)
    assert (h2, w2) == mask_da.shape == expected_shape
    ones = 0
    for r0 in range(0, expected_shape[0], 1024):
        ones += int(np.count_nonzero(mask_da.read_rows(r0, min(r0 + 1024, expected_shape[0]))))
    print(f"mask shape={expected_shape} dtype=uint8 "
          f"ones={ones} total={expected_shape[0] * expected_shape[1]}", flush=True)
    mask_da.close()

    if SIZE <= REFERENCE_LIMIT:
        image = np.load(img_path)
        ref = reference_full_inference(image, layers)
        got = np.load(mask_path)
        assert np.array_equal(got, ref), "tiled result differs from reference!"
        print("reference cross-check: EXACT MATCH", flush=True)
    else:
        print("size above reference limit; correctness covered by test-suite",
              flush=True)

    for p in (feat_path, mask_path):
        print(f"{os.path.basename(p)} on-disk size: "
              f"{os.path.getsize(p) / 1024**2:.1f} MiB", flush=True)

    if os.environ.get("BENCH_CALIBRATE") == "1":
        # Build a ground-truth mask on disk (block-wise, no dense temp) and
        # run the full calibration path with the same memory instrumentation.
        gt_path = os.path.join(data_dir, f"gt_{SIZE}.npy")
        if not os.path.exists(gt_path):
            print("generating ground-truth mask ...", flush=True)
            gt = np.lib.format.open_memmap(
                gt_path, mode="w+", dtype=np.uint8,
                shape=((SIZE + 1) // 2, (SIZE + 1) // 2),
            )
            rng3 = np.random.default_rng(33)
            block = 1024
            for r0 in range(0, gt.shape[0], block):
                gt[r0 : r0 + block] = rng3.integers(
                    0, 2, size=(min(block, gt.shape[0] - r0), gt.shape[1]),
                    dtype=np.uint8,
                )
            gt.flush()
            del gt

        cal_feat = os.path.join(data_dir, f"cal_feat_{SIZE}.npy")
        cal_scores = os.path.join(data_dir, f"cal_scores_{SIZE}.npy")
        t0 = time.time()
        result = calibrate_threshold(
            img_path, gt_path, layers, 1000, cal_feat, cal_scores, tile=TILE
        )
        print(f"calibration done in {time.time() - t0:.1f}s", flush=True)
        print(f"peak RSS after calibration: {rss_mib():.1f} MiB", flush=True)
        print(
            f"threshold={result.threshold} fp={result.false_positives} "
            f"fn={result.false_negatives} neg={result.negative_pixels}",
            flush=True,
        )
        assert result.false_positives <= 1000

        # The returned threshold must reproduce those counts through the
        # regular tiled_segment code path (disk-backed, bounded memory).
        cal_mask = os.path.join(data_dir, f"cal_mask_{SIZE}.npy")
        tiled_segment(img_path, layers, cal_feat, cal_mask,
                      tile=TILE, threshold=result.threshold)
        # Count via bounded-memory row bands (no mmap: a mapped 64 MiB file
        # would itself break the 256 MiB virtual-address budget).
        from app.inference import DiskArray

        out_shape = ((SIZE + 1) // 2, (SIZE + 1) // 2)
        mask_da = DiskArray(cal_mask, np.uint8, out_shape, create=False)
        gt_da = DiskArray(gt_path, np.uint8, out_shape, create=False)
        block = 1024
        fp = fn = 0
        for r0 in range(0, out_shape[0], block):
            r1 = min(r0 + block, out_shape[0])
            m = mask_da.read_rows(r0, r1)
            g = gt_da.read_rows(r0, r1)
            fp += int(np.count_nonzero(m & (g == 0)))
            fn += int(np.count_nonzero((1 - m) & (g == 1)))
        mask_da.close()
        gt_da.close()
        print(f"segment-with-threshold cross-check: fp={fp} fn={fn}", flush=True)
        assert fp == result.false_positives
        assert fn == result.false_negatives
        print(f"peak RSS after cross-check: {rss_mib():.1f} MiB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/seg-bench")
