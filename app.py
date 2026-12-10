import base64
import io
import os
import tempfile
import traceback
from typing import Any

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

app = FastAPI(title="ai dectetct Backend")

DEFAULT_ORIGINS = [
    "https://airealconverter.netlify.app",
    "https://ai-deciever-tool.vercel.app",
    "http://127.0.0.1:3001",
    "http://localhost:3001",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8889",
    "http://127.0.0.1:8889",
]
EXTRA_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
ALLOWED_ORIGINS = list(dict.fromkeys(DEFAULT_ORIGINS + EXTRA_ORIGINS))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DETECTOR_MODEL_ID = (
    os.getenv("DETECTOR_MODEL_ID")
    or os.getenv("AI_DETECTOR_MODEL_ID")
    or "dima806/ai_vs_real_image_detection"
).strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_API_URL = f"https://router.huggingface.co/hf-inference/models/{DETECTOR_MODEL_ID}"

HTML_UI = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ai dectetct Backend</title>
<style>
body { font-family: system-ui, -apple-system, sans-serif; background: #090d16; color: #e2e8f0; padding: 2rem; line-height: 1.5; }
    .card { max-width: 720px; margin: 0 auto; background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 1.5rem; }
        code { background: #1e293b; padding: 0.15rem 0.4rem; border-radius: 4px; color: #93c5fd; }
            </style>
            </head>
            <body>
            <div class="card">
            <h1>ai dectetct Backend</h1>
            <p>FastAPI forensic image &amp; video analysis service running on lightweight dependencies.</p>
            <ul>
            <li><code>GET /health</code> — health &amp; endpoint list</li>
            <li><code>POST /detect</code> — image AI-generation score</li>
            <li><code>POST /detect-video</code> — sampled video frame AI-generation score</li>
            <li><code>POST /process</code> — metadata scrub, perturbation &amp; PSNR/SSIM audit</li>
            </ul>
            </div>
            </body>
            </html>
            """

PROVENANCE_SIGNATURES: list[tuple[bytes, str]] = [
    (b"c2pa", "C2PA Manifest"),
    (b"jumb", "JUMBF Box"),
    (b"http://ns.adobe.com/xap/1.0/", "Adobe XMP"),
    (b"Exif\x00\x00", "EXIF Header"),
    (b"Made with Google AI", "Google AI Tag"),
    (b"parameters\x00", "SD/ComfyUI Params"),
    (b"ICC_PROFILE", "ICC Profile"),
]


def _scan_raw_provenance(raw_bytes: bytes) -> list[str]:
    head = raw_bytes[:262144]
    tail = raw_bytes[-65536:] if len(raw_bytes) > 262144 else b""
    corpus = head + tail
    return [label for sig, label in PROVENANCE_SIGNATURES if sig in corpus]


def _audit_image_bytes(image_bytes: bytes) -> dict[str, Any]:
    flags = _scan_raw_provenance(image_bytes)
    exif_tags: dict[str, str] = {}
    text_chunks: dict[str, str] = {}
    width, height, mode = 0, 0, "UNKNOWN"

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            mode = img.mode
            exif = img.getexif()
            if exif:
                for tag_id, val in exif.items():
                    exif_tags[str(tag_id)] = str(val)[:120]
                    if isinstance(img.info, dict):
                        for k, v in img.info.items():
                            if k == "exif":
                                continue
                            text_chunks[str(k)] = str(v)[:160]
    except Exception:
        pass

    return {
        "width": width,
        "height": height,
        "mode": mode,
        "size_kb": round(len(image_bytes) / 1024.0, 2),
        "provenance_flags": flags,
        "exif_tags": exif_tags,
        "text_chunks": text_chunks,
    }


def _heuristic_ai_score(image_bytes: bytes) -> dict[str, Any]:
    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        img = raw_img.convert("RGB")
        arr = np.asarray(img, dtype=np.float32)

    if arr.shape[0] > 2 and arr.shape[1] > 2:
        center = arr[1:-1, 1:-1]
        lap = np.abs(
            4.0 * center
            - arr[:-2, 1:-1]
            - arr[2:, 1:-1]
            - arr[1:-1, :-2]
            - arr[1:-1, 2:]
        )
        hf_mean = float(np.mean(lap))
    else:
        hf_mean = 0.0

    # Fallback heuristic only: keep scores moderate (0.12 - 0.42) so smooth real
    # photos or cleaned images are not falsely flagged as 70-100% synthetic.
    norm_hf = min(max(hf_mean / 50.0, 0.0), 1.0)
    raw_score = round(0.42 - (0.30 * norm_hf), 3)
    return {
        "ai_likelihood": raw_score,
        "label": "likely_authentic_or_noisy",
        "method": "fallback_frequency_heuristic_v1",
        "hf_residual_mean": round(hf_mean, 3),
    }


def _real_ai_score(image_bytes: bytes) -> dict[str, Any]:
    headers: dict[str, str] = {"Content-Type": "application/octet-stream"}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"

    try:
        resp = httpx.post(HF_API_URL, headers=headers, content=image_bytes, timeout=25.0)
        if resp.status_code == 200:
            preds = resp.json()
            if isinstance(preds, list) and preds:
                candidates = preds[0] if isinstance(preds[0], list) else preds
                ai_prob: float | None = None
                human_prob: float | None = None
                for item in candidates:
                    if not isinstance(item, dict):
                        continue
                    lbl = str(item.get("label", "")).lower().strip()
                    score_val = float(item.get("score", 0.0))
                    if any(k in lbl for k in ("ai", "fake", "synthetic", "generated", "artificial")):
                        ai_prob = score_val
                    elif any(k in lbl for k in ("human", "real", "authentic", "natural")):
                        human_prob = score_val

                if ai_prob is None and human_prob is not None:
                    ai_prob = 1.0 - human_prob
                elif ai_prob is None and len(candidates) >= 2 and isinstance(candidates[1], dict):
                    ai_prob = float(candidates[1].get("score", 0.0))

                if ai_prob is not None:
                    ai_score = round(max(0.0, min(1.0, ai_prob)), 4)
                    return {
                        "ai_likelihood": ai_score,
                        "label": "likely_synthetic" if ai_score >= 0.5 else "likely_authentic",
                        "method": f"hf_inference:{DETECTOR_MODEL_ID}",
                        "inference_mode": "hf_inference",
                    }
    except Exception:
        pass

    fallback = _heuristic_ai_score(image_bytes) or {
        "ai_likelihood": 0.15,
        "label": "likely_authentic_or_noisy",
        "hf_residual_mean": 0.0,
    }
    fallback["method"] = "fallback_frequency_heuristic_v1"
    fallback["inference_mode"] = "free_local_heuristic"
    return fallback


def _sample_video_frames(video_bytes: bytes, max_frames: int = 8) -> tuple[list[bytes], dict[str, Any]]:
    tmp_path = ""
    cap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp_path = tmp.name
            tmp.write(video_bytes)

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return [], {"frames_sampled": 0, "error": "Unable to open video stream"}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        duration_sec = round(total_frames / fps, 2) if total_frames > 0 and fps > 0 else None

        if total_frames > 0:
            sample_count = min(max_frames, total_frames)
            indices = np.linspace(0, total_frames - 1, num=sample_count, dtype=int).tolist()
        else:
            indices = list(range(max_frames))

        frames_jpg: list[bytes] = []
        for index in indices:
            if total_frames > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok or frame is None:
                if total_frames <= 0:
                    break
                continue
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok_enc:
                frames_jpg.append(buf.tobytes())

        return frames_jpg, {
            "total_frames": total_frames,
            "fps": round(fps, 2) if fps > 0 else None,
            "duration_sec": duration_sec,
            "frames_sampled": len(frames_jpg),
        }
    finally:
        if cap is not None:
            cap.release()
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _compute_metrics(orig_rgb: Image.Image, clean_rgb: Image.Image, out_bytes: bytes) -> dict[str, Any]:
    a = np.asarray(orig_rgb.convert("RGB"), dtype=np.float32)
    b = np.asarray(clean_rgb.convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        clean_resized = clean_rgb.convert("RGB").resize(orig_rgb.size, Image.Resampling.BILINEAR)
        b = np.asarray(clean_resized, dtype=np.float32)

    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        psnr_val = 99.99
        ssim_val = 1.0
    else:
        psnr_val = float(10.0 * np.log10((255.0 * 255.0) / mse))
        mu_x = float(np.mean(a))
        mu_y = float(np.mean(b))
        var_x = float(np.var(a))
        var_y = float(np.var(b))
        cov_xy = float(np.mean((a - mu_x) * (b - mu_y)))
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
        denominator = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
        ssim_val = max(0.0, min(1.0, numerator / denominator)) if denominator > 0 else 0.0

    return {
        "psnr_db": round(psnr_val, 2) if np.isfinite(psnr_val) else 99.99,
        "ssim": round(ssim_val, 4),
        "output_size_kb": round(len(out_bytes) / 1024.0, 2),
    }


def _clean_image(
    image_bytes: bytes,
    strength: float,
    output_format: str,
    quality: int,
) -> tuple[bytes, Image.Image, Image.Image, str]:
    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        orig_rgb = raw_img.convert("RGB").copy()

    w, h = orig_rgb.size
    clamped_strength = max(0.0, min(1.0, float(strength)))
    work = orig_rgb.copy()

    if clamped_strength > 0.0:
        scale = max(0.5, 1.0 - 0.015 * clamped_strength)
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        down = work.resize((sw, sh), Image.Resampling.BICUBIC)
        work = down.resize((w, h), Image.Resampling.BICUBIC)

        arr = np.asarray(work, dtype=np.float32)
        rng = np.random.default_rng()
        sigma = 1.8 * clamped_strength
        gamma = 1.0 + 0.015 * clamped_strength
        noise = rng.normal(loc=0.0, scale=sigma, size=arr.shape).astype(np.float32)
        perturbed = np.clip(arr + noise, 0.0, 255.0) / 255.0
        perturbed = np.clip((perturbed ** gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
        work = Image.fromarray(perturbed, mode="RGB")

    fmt = (output_format or "JPEG").strip().upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt not in {"JPEG", "WEBP", "PNG"}:
        fmt = "JPEG"

    q = max(1, min(100, int(quality)))
    buf = io.BytesIO()
    if fmt == "PNG":
        work.save(buf, format="PNG", optimize=True)
    elif fmt == "WEBP":
        work.save(buf, format="WEBP", quality=q, method=4)
    else:
        work.save(buf, format="JPEG", quality=q, optimize=True)

    out_bytes = buf.getvalue()
    with Image.open(io.BytesIO(out_bytes)) as saved_img:
        clean_rgb = saved_img.convert("RGB").copy()

    return out_bytes, orig_rgb, clean_rgb, fmt


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return HTML_UI


@app.get("/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "ai-dectect-backend",
        "detector_model": DETECTOR_MODEL_ID,
        "hf_token_configured": bool(HF_TOKEN),
        "endpoints": ["/", "/health", "/detect", "/detect-video", "/process"],
    }


@app.post("/detect")
async def detect_image(file: UploadFile = File(...)) -> JSONResponse:
    content = await file.read()
    if not content:
        return JSONResponse(status_code=400, content={"error": "Empty file"})
    try:
        result = _real_ai_score(content)
        return JSONResponse(content={"filename": file.filename, **result})
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(status_code=400, content={"error": f"Unable to score image: {exc}"})


@app.post("/detect-video")
async def detect_video(
    file: UploadFile = File(...),
    max_frames: int = Form(8),
) -> JSONResponse:
    content = await file.read()
    if not content:
        return JSONResponse(status_code=400, content={"error": "Empty video file"})

    frames_jpg, meta = _sample_video_frames(content, max_frames=max(1, min(32, int(max_frames))))
    if not frames_jpg:
        return JSONResponse(
            status_code=400,
            content={"error": meta.get("error", "No frames could be decoded from video"), **meta},
        )

    frame_scores: list[dict[str, Any]] = []
    method = "fallback_frequency_heuristic_v1"
    for idx, frame_bytes in enumerate(frames_jpg):
        scored = _real_ai_score(frame_bytes)
        if idx == 0:
            method = scored["method"]
        frame_scores.append(
            {
                "frame_index": idx,
                "ai_likelihood": scored["ai_likelihood"],
                "label": scored["label"],
            }
        )

    probs = [item["ai_likelihood"] for item in frame_scores]
    mean_score = round(float(np.mean(probs)), 4)
    max_score = round(float(np.max(probs)), 4)

    return JSONResponse(
        content={
            "filename": file.filename,
            "ai_likelihood": mean_score,
            "max_frame_ai_likelihood": max_score,
            "label": "likely_synthetic" if mean_score >= 0.5 else "likely_authentic",
            "method": method,
            **meta,
            "frames": frame_scores,
        }
    )


@app.post("/process")
async def process_image(
    file: UploadFile = File(...),
    strength: float = Form(0.35),
    output_format: str = Form("JPEG"),
    quality: int = Form(92),
) -> JSONResponse:
    content = await file.read()
    if not content:
        return JSONResponse(status_code=400, content={"error": "Empty file"})

    try:
        before_audit = _audit_image_bytes(content)
        out_bytes, orig_rgb, clean_rgb, resolved_fmt = _clean_image(
            image_bytes=content,
            strength=strength,
            output_format=output_format,
            quality=quality,
        )
        after_audit = _audit_image_bytes(out_bytes)
        metrics = _compute_metrics(orig_rgb, clean_rgb, out_bytes)
        b64_img = base64.b64encode(out_bytes).decode("ascii")

        return JSONResponse(
            content={
                "filename": file.filename,
                "output_format": resolved_fmt,
                "image_base64": b64_img,
                "before_audit": before_audit,
                "after_audit": after_audit,
                "metrics": metrics,
            }
        )
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(status_code=400, content={"error": f"Image processing failed: {exc}"})

@app.post("/clean")
async def clean_image_endpoint(
    file: UploadFile = File(...),
    mode: str = Form("quality"),
    output_format: str = Form("JPEG"),
) -> JSONResponse:
    content = await file.read()
    if not content:
        return JSONResponse(status_code=400, content={"error": "Empty file"})

    normalized_mode = (mode or "quality").strip().lower()
    if normalized_mode == "strong":
        strength = 0.72
        quality = 78
    else:
        normalized_mode = "quality"
        strength = 0.25
        quality = 92

    try:
        before_score = _real_ai_score(content)
        before_audit = _audit_image_bytes(content)
        out_bytes, orig_rgb, clean_rgb, resolved_fmt = _clean_image(
            image_bytes=content,
            strength=strength,
            output_format=output_format,
            quality=quality,
        )
        after_score = _real_ai_score(out_bytes)
        after_audit = _audit_image_bytes(out_bytes)
        metrics = _compute_metrics(orig_rgb, clean_rgb, out_bytes)
        b64_img = base64.b64encode(out_bytes).decode("ascii")

        delta = round(
            float(after_score.get("ai_likelihood", 0.0)) - float(before_score.get("ai_likelihood", 0.0)),
            4,
        )

        return JSONResponse(
            content={
                "filename": file.filename,
                "mode": normalized_mode,
                "strength": strength,
                "quality": quality,
                "metadata_stripped": True,
                "output_format": resolved_fmt,
                "image_base64": b64_img,
                "before_score": before_score,
                "after_score": after_score,
                "score_delta": delta,
                "before_audit": before_audit,
                "after_audit": after_audit,
                "metrics": metrics,
            }
        )
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(status_code=400, content={"error": f"Clean failed: {exc}"})
