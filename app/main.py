"""FastAPI service: upload a single-channel uint8 .npy image plus model
parameter JSON, get the binary defect mask back as a .npy file.

Two endpoints are exposed:

* ``POST /segment`` -- tiled two-layer inference returning the uint8 mask;
  an optional decision threshold (default 0) follows the strict
  greater-than rule ``score > threshold``.
* ``POST /segment/calibrate`` -- given an annotated image (0/1 uint8 .npy
  ground truth) and a false-positive pixel budget, return the lowest actual
  layer-2 score threshold that respects the budget, together with the
  resulting false-positive / false-negative pixel counts.

Run locally::

    uvicorn app.main:app --host 0.0.0.0 --port 8000

Interactive docs (upload form included) are served at ``/docs``.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask

from .inference import (
    DEFAULT_TILE,
    CalibrationResult,
    ModelParamError,
    calibrate_threshold,
    open_input_image,
    parse_model_params,
    tiled_segment,
)

app = FastAPI(
    title="Steel Plate Defect Segmentation",
    description=(
        "Tiled two-layer 3x3 conv inference over single-channel uint8 .npy "
        "images. Processes 16384x16384 inputs inside a 256 MiB memory budget "
        "using disk-backed tiled I/O (pread/pwrite), never dense arrays."
    ),
    version="1.0.0",
)

# Spool every upload to its own temp directory (never into RAM).
_TMP_ROOT = os.environ.get("TMPDIR", "/tmp")
_MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(2 * 1024 ** 3)))
_CHUNK = 8 * 1024 * 1024

# Serialise inference so concurrent uploads cannot stack their working
# buffers and break the 256 MiB container memory ceiling. Uploads still
# spool concurrently; only the compute phase is gated.
_inference_gate = threading.Semaphore(1)


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(_request, exc: RequestValidationError):
    # Every invalid-input case answers with a plain 400 + {"detail": ...},
    # including missing multipart fields (FastAPI's default would be 422).
    return JSONResponse(status_code=400, content=jsonable_encoder({"detail": exc.errors()}))


def _spool_upload(upload: UploadFile, dst_path: str) -> None:
    """Stream an UploadFile to disk, bounding the accepted request size."""
    total = 0
    with open(dst_path, "wb") as dst:
        while True:
            chunk = upload.file.read(_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"uploaded file exceeds {_MAX_UPLOAD_BYTES} bytes",
                )
            dst.write(chunk)


def _parse_non_negative_int(raw: str | None, field: str) -> int:
    """Parse a form field that must be a non-negative decimal integer.

    Done manually (rather than relying on FastAPI's 422 validation) so every
    invalid-input case of the documented contract answers with HTTP 400.
    """
    if raw is None or not re.fullmatch(r"[0-9]+", raw.strip()):
        raise HTTPException(
            status_code=400,
            detail=f"{field} must be a non-negative integer",
        )
    return int(raw.strip())


def _parse_threshold(raw: str | None) -> np.float32:
    """Parse the optional finite decision threshold (default 0.0)."""
    if raw is None or raw.strip() == "":
        return np.float32(0.0)
    try:
        value = np.float32(raw.strip())
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=400, detail="threshold must be a finite number"
        )
    if not np.isfinite(value):
        raise HTTPException(
            status_code=400, detail="threshold must be a finite number"
        )
    return value


def _spool_and_parse_params(workdir: str, image: UploadFile,
                            params: UploadFile) -> tuple[str, str, list]:
    """Spool image + params uploads and parse/validate the model parameters."""
    image_path = os.path.join(workdir, "input.npy")
    params_path = os.path.join(workdir, "params.json")
    try:
        _spool_upload(image, image_path)
        _spool_upload(params, params_path)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - transport failures
        raise HTTPException(status_code=400, detail=f"failed to read upload: {exc}")

    try:
        with open(params_path, "rb") as fh:
            layers = parse_model_params(fh.read())
    except ModelParamError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return image_path, params_path, layers


def _validate_image_header(image_path: str) -> None:
    """Validate the .npy header through pread only (no data pages touched)."""
    try:
        probe = open_input_image(image_path)
    except (ValueError, OSError) as exc:
        raise HTTPException(
            status_code=400, detail=f"invalid .npy image: {exc}"
        )
    probe.close()


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "tile_size": DEFAULT_TILE}


@app.post(
    "/segment",
    responses={
        200: {
            "content": {"application/octet-stream": {}},
            "description": "Binary defect mask, uint8 .npy, values in {0, 1}.",
        }
    },
    response_class=FileResponse,
    summary="Segment defects in an .npy image",
)
def segment(
    image: UploadFile = File(..., description="Single-channel uint8 .npy image (2-D)."),
    params: UploadFile = File(
        ...,
        description=(
            "JSON model parameters: "
            '{"layers": [{"kernel": 3x3 numbers, "bias": number}, ...]} '
            "exactly two layers."
        ),
    ),
    threshold: Annotated[
        str | None,
        Form(
            description=(
                "Optional decision threshold; a pixel is a defect iff its "
                "float32 layer-2 score is strictly greater than it. "
                "Defaults to 0 when omitted."
            )
        ),
    ] = None,
) -> FileResponse:
    workdir = tempfile.mkdtemp(prefix="seg-", dir=_TMP_ROOT)
    try:
        image_path, _params_path, layers = _spool_and_parse_params(
            workdir, image, params
        )
        decision_threshold = _parse_threshold(threshold)
        _validate_image_header(image_path)

        feat_path = os.path.join(workdir, "feat.npy")
        mask_path = os.path.join(workdir, "mask.npy")
        try:
            # Only one inference runs at a time: keeps peak resident memory
            # bounded regardless of how many clients upload concurrently.
            with _inference_gate:
                tiled_segment(
                    image_path,
                    layers,
                    feat_path,
                    mask_path,
                    threshold=float(decision_threshold),
                )
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"inference failed: {exc}")
        except Exception as exc:  # pragma: no cover - unexpected failure
            raise HTTPException(status_code=500, detail=f"inference failed: {exc}")

        if not os.path.exists(mask_path) or os.path.getsize(mask_path) == 0:
            raise HTTPException(status_code=500, detail="inference produced no output")

        # The whole image must be processed before the response is sent;
        # cleanup happens only after the file has been streamed out.
        return FileResponse(
            mask_path,
            media_type="application/octet-stream",
            filename="mask.npy",
            background=BackgroundTask(_cleanup, workdir),
        )
    except HTTPException:
        _cleanup(workdir)
        raise
    except Exception as exc:  # pragma: no cover - defensive
        _cleanup(workdir)
        return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.post(
    "/segment/calibrate",
    summary="Calibrate the decision threshold against an annotated image",
    response_model=CalibrationResult,
)
def segment_calibrate(
    image: UploadFile = File(..., description="Single-channel uint8 .npy image (2-D)."),
    params: UploadFile = File(..., description="JSON model parameters (two layers)."),
    ground_truth: UploadFile = File(
        ...,
        description=(
            "Ground-truth mask: 0/1 uint8 .npy with the same shape as the "
            "segmentation output (ceil(H/2), ceil(W/2))."
        ),
    ),
    false_positive_limit: Annotated[
        str,
        Form(
            alias="false_positive_limit",
            description=(
                "Upper bound on false-positive pixels: a non-negative integer "
                "strictly smaller than the number of ground-truth-zero pixels."
            ),
        ),
    ] = "",
) -> dict:
    fp_limit = _parse_non_negative_int(false_positive_limit, "false_positive_limit")

    workdir = tempfile.mkdtemp(prefix="cal-", dir=_TMP_ROOT)
    try:
        image_path, _params_path, layers = _spool_and_parse_params(
            workdir, image, params
        )
        _validate_image_header(image_path)

        gt_path = os.path.join(workdir, "ground_truth.npy")
        try:
            _spool_upload(ground_truth, gt_path)
        except HTTPException:
            raise
        except Exception as exc:  # pragma: no cover - transport failures
            raise HTTPException(
                status_code=400, detail=f"failed to read upload: {exc}"
            )

        feat_path = os.path.join(workdir, "feat.npy")
        scores_path = os.path.join(workdir, "scores.npy")
        try:
            with _inference_gate:
                result = calibrate_threshold(
                    image_path,
                    gt_path,
                    layers,
                    fp_limit,
                    feat_path,
                    scores_path,
                )
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"calibration failed: {exc}")
        except Exception as exc:  # pragma: no cover - unexpected failure
            raise HTTPException(status_code=500, detail=f"calibration failed: {exc}")

        return {
            "threshold": result.threshold,
            "false_positives": result.false_positives,
            "false_negatives": result.false_negatives,
            "total_pixels": result.total_pixels,
            "positive_pixels": result.positive_pixels,
            "negative_pixels": result.negative_pixels,
        }
    except HTTPException:
        _cleanup(workdir)
        raise
    except Exception as exc:  # pragma: no cover - defensive
        _cleanup(workdir)
        return JSONResponse(status_code=500, content={"detail": str(exc)})


def _cleanup(workdir: str) -> None:
    shutil.rmtree(workdir, ignore_errors=True)
