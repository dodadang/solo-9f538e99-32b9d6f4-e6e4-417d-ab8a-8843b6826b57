"""End-to-end HTTP tests against the FastAPI app."""

from __future__ import annotations

import io
import json

import numpy as np
from fastapi.testclient import TestClient

from app.inference import reference_full_inference, reference_scores, parse_model_params
from app.main import app


client = TestClient(app)


def _params_bytes(seed: int = 5) -> bytes:
    rng = np.random.default_rng(seed)
    return json.dumps(
        {
            "layers": [
                {"kernel": rng.normal(size=(3, 3)).tolist(), "bias": 0.25},
                {"kernel": rng.normal(size=(3, 3)).tolist(), "bias": -0.25},
            ]
        }
    ).encode()


def _post(image: np.ndarray, params: bytes | None = None, filename="img.npy",
          data: dict | None = None):
    buf = io.BytesIO()
    np.save(buf, image)
    buf.seek(0)
    return client.post(
        "/segment",
        files={
            "image": (filename, buf, "application/octet-stream"),
            "params": ("params.json", params or _params_bytes(), "application/json"),
        },
        data=data,
    )


def _post_calibrate(image: np.ndarray, ground_truth: np.ndarray,
                    limit, params: bytes | None = None):
    img_buf, gt_buf = io.BytesIO(), io.BytesIO()
    np.save(img_buf, image)
    img_buf.seek(0)
    np.save(gt_buf, ground_truth)
    gt_buf.seek(0)
    return client.post(
        "/segment/calibrate",
        files={
            "image": ("img.npy", img_buf, "application/octet-stream"),
            "params": ("params.json", params or _params_bytes(), "application/json"),
            "ground_truth": ("gt.npy", gt_buf, "application/octet-stream"),
        },
        data={"false_positive_limit": str(limit)},
    )


def test_healthz():
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_segment_endpoint_matches_reference():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(37, 29), dtype=np.uint8)
    resp = _post(image)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/octet-stream"
    assert "mask.npy" in resp.headers["content-disposition"]
    mask = np.load(io.BytesIO(resp.content))
    assert mask.dtype == np.uint8
    layers = parse_model_params(_params_bytes())
    assert np.array_equal(mask, reference_full_inference(image, layers))
    assert mask.shape == (19, 15)  # ceil(37/2), ceil(29/2)


def test_odd_one_pixel_image():
    resp = _post(np.array([[7]], dtype=np.uint8))
    assert resp.status_code == 200
    mask = np.load(io.BytesIO(resp.content))
    assert mask.shape == (1, 1)


def test_rejects_bad_dtype():
    resp = _post(np.zeros((4, 4), dtype=np.uint16))
    assert resp.status_code == 400
    assert "uint8" in resp.json()["detail"]


def test_rejects_3d_image():
    resp = _post(np.zeros((4, 4, 3), dtype=np.uint8))
    assert resp.status_code == 400


def test_rejects_garbage_npy():
    buf = io.BytesIO(b"not a npy file at all")
    resp = client.post(
        "/segment",
        files={
            "image": ("x.npy", buf, "application/octet-stream"),
            "params": ("p.json", _params_bytes(), "application/json"),
        },
    )
    assert resp.status_code == 400


def test_rejects_bad_params_json():
    resp = _post(np.zeros((4, 4), dtype=np.uint8), params=b"{broken")
    assert resp.status_code == 400


def test_rejects_params_wrong_schema():
    bad = json.dumps({"layers": [{"kernel": [[0] * 3] * 3, "bias": 0}]}).encode()
    resp = _post(np.zeros((4, 4), dtype=np.uint8), params=bad)
    assert resp.status_code == 400


def test_docs_available():
    resp = client.get("/docs")
    assert resp.status_code == 200
    resp = client.get("/openapi.json")
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Threshold calibration endpoint
# ---------------------------------------------------------------------------


def test_calibrate_returns_threshold_and_counts():
    rng = np.random.default_rng(77)
    image = rng.integers(0, 256, size=(37, 29), dtype=np.uint8)
    layers = parse_model_params(_params_bytes())
    scores = reference_scores(image, layers)
    gt = (rng.random(scores.shape) < 0.3).astype(np.uint8)
    n_neg = int((gt == 0).sum())

    resp = _post_calibrate(image, gt, 3)
    assert resp.status_code == 200
    body = resp.json()
    expected = float(np.sort(scores[gt == 0])[n_neg - 3 - 1])
    assert body["threshold"] == expected
    predicted = scores > np.float32(body["threshold"])
    assert body["false_positives"] == int((predicted & (gt == 0)).sum())
    assert body["false_negatives"] == int(((~predicted) & (gt == 1)).sum())
    assert body["false_positives"] <= 3
    assert body["total_pixels"] == gt.size
    assert body["positive_pixels"] == int(gt.sum())
    assert body["negative_pixels"] == n_neg

    # The threshold from /segment/calibrate reproduces the same counts via
    # /segment with the same image and parameters.
    resp_seg = _post(image, data={"threshold": repr(body["threshold"])})
    assert resp_seg.status_code == 200
    mask = np.load(io.BytesIO(resp_seg.content))
    assert np.array_equal(mask, predicted)
    assert int((mask & (gt == 0)).sum()) == body["false_positives"]
    assert int(((1 - mask) & (gt == 1)).sum()) == body["false_negatives"]


def test_calibrate_limit_zero():
    rng = np.random.default_rng(78)
    image = rng.integers(0, 256, size=(20, 20), dtype=np.uint8)
    layers = parse_model_params(_params_bytes())
    scores = reference_scores(image, layers)
    gt = (rng.random(scores.shape) < 0.5).astype(np.uint8)
    resp = _post_calibrate(image, gt, 0)
    assert resp.status_code == 200
    body = resp.json()
    assert body["threshold"] == float(scores[gt == 0].max())
    assert body["false_positives"] == 0


def test_calibrate_rejects_bad_limits():
    rng = np.random.default_rng(79)
    image = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)
    layers = parse_model_params(_params_bytes())
    scores = reference_scores(image, layers)
    gt = (rng.random(scores.shape) < 0.4).astype(np.uint8)
    n_neg = int((gt == 0).sum())
    for bad in (-1, n_neg, n_neg + 5):
        assert _post_calibrate(image, gt, bad).status_code == 400
    # Non-integer / missing field are 400 as well, never a 422.
    for bad in ("1.0", "abc", ""):
        img_buf, gt_buf = io.BytesIO(), io.BytesIO()
        np.save(img_buf, image); img_buf.seek(0)
        np.save(gt_buf, gt); gt_buf.seek(0)
        resp = client.post(
            "/segment/calibrate",
            files={
                "image": ("img.npy", img_buf, "application/octet-stream"),
                "params": ("p.json", _params_bytes(), "application/json"),
                "ground_truth": ("gt.npy", gt_buf, "application/octet-stream"),
            },
            data={"false_positive_limit": bad},
        )
        assert resp.status_code == 400


def test_calibrate_rejects_bad_ground_truth():
    rng = np.random.default_rng(80)
    image = rng.integers(0, 256, size=(16, 18), dtype=np.uint8)
    scores = reference_scores(image, parse_model_params(_params_bytes()))

    # wrong dtype
    resp = _post_calibrate(image, np.zeros(scores.shape, np.uint16), 0)
    assert resp.status_code == 400
    # wrong shape
    resp = _post_calibrate(
        image, np.zeros((scores.shape[0] + 1, scores.shape[1]), np.uint8), 0
    )
    assert resp.status_code == 400
    # value outside {0, 1}
    bad_gt = np.zeros(scores.shape, np.uint8)
    bad_gt[0, 0] = 7
    resp = _post_calibrate(image, bad_gt, 0)
    assert resp.status_code == 400


def test_calibrate_rejects_bad_image_and_params():
    rng = np.random.default_rng(81)
    image = rng.integers(0, 256, size=(12, 12), dtype=np.uint8)
    gt = np.zeros((6, 6), np.uint8)
    assert _post_calibrate(np.zeros((12, 12), np.float32), gt, 0).status_code == 400
    assert _post_calibrate(image, gt, 0, params=b"{broken").status_code == 400


def test_segment_threshold_form_field():
    rng = np.random.default_rng(82)
    image = rng.integers(0, 256, size=(23, 19), dtype=np.uint8)
    layers = parse_model_params(_params_bytes())
    scores = reference_scores(image, layers)

    # explicit threshold
    thr = float(np.median(scores))
    resp = _post(image, data={"threshold": repr(thr)})
    assert resp.status_code == 200
    mask = np.load(io.BytesIO(resp.content))
    assert np.array_equal(mask, (scores > np.float32(thr)).astype(np.uint8))

    # omitted threshold keeps the score > 0 behaviour
    resp_default = _post(image)
    assert resp_default.status_code == 200
    assert np.array_equal(
        np.load(io.BytesIO(resp_default.content)),
        (scores > 0).astype(np.uint8),
    )

    # empty threshold string behaves like omitted
    resp_empty = _post(image, data={"threshold": ""})
    assert resp_empty.status_code == 200
    assert np.array_equal(
        np.load(io.BytesIO(resp_empty.content)),
        (scores > 0).astype(np.uint8),
    )

    # non-finite / non-numeric threshold -> 400
    assert _post(image, data={"threshold": "nan"}).status_code == 400
    assert _post(image, data={"threshold": "inf"}).status_code == 400
    assert _post(image, data={"threshold": "abc"}).status_code == 400


def test_missing_multipart_fields_return_400():
    rng = np.random.default_rng(83)
    image = rng.integers(0, 256, size=(10, 10), dtype=np.uint8)
    buf = io.BytesIO()
    np.save(buf, image)
    buf.seek(0)
    # missing params and ground_truth
    resp = client.post(
        "/segment/calibrate",
        files={"image": ("img.npy", buf, "application/octet-stream")},
        data={"false_positive_limit": "0"},
    )
    assert resp.status_code == 400

    buf.seek(0)
    resp = client.post(
        "/segment",
        files={"image": ("img.npy", buf, "application/octet-stream")},
    )
    assert resp.status_code == 400
