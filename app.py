import base64
import io
import os
import tempfile
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, ImageFilter

try:
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

_HF_AVAILABLE = True
except Exception:
    torch = None  # type: ignore[assignment]
    AutoImageProcessor = None  # type: ignore[assignment]
    AutoModelForImageClassification = None  # type: ignore[assignment]
    _HF_AVAILABLE = False

    try:
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim

_SKIMAGE_AVAILABLE = True
except Exception:
    _SKIMAGE_AVAILABLE = False

    app = FastAPI(title="ai dectetct Backend")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    DETECTOR_MODEL_ID = os.getenv("AI_DETECTOR_MODEL_ID", "Ateeqq/ai-vs-human-image-detector")
    _processor: Any = None
    _model: Any = None
    _device = "cuda" if (_HF_AVAILABLE and torch is not None and torch.cuda.is_available()) else "cpu"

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
                <p>FastAPI forensic image &amp; video analysis service running on port <code>8000</code>.</p>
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

            raw_score = max(0.05, min(0.95, round(1.0 - min(hf_mean / 45.0, 0.85), 3)))
            return {
                "ai_likelihood": raw_score,
                "label": "likely_synthetic" if raw_score >= 0.5 else "likely_authentic_or_noisy",
                "method": "frequency_roughness_heuristic_v1",
                "hf_residual_mean": round(hf_mean, 3),
            }


def _load_detector() -> bool:
    global _processor, _model
    if not _HF_AVAILABLE:
        return False
    if _model is not None and _processor is not None:
        return True
    try:
        _processor = AutoImageProcessor.from_pretrained(DETECTOR_MODEL_ID)
        _model = AutoModelForImageClassification.from_pretrained(DETECTOR_MODEL_ID).to(_device)
        _model.eval()
        return True
    except Exception:
        return False


def _real_ai_score(image_bytes: bytes) -> dict[str, Any]:
    if not _load_detector():
        fallback = _heuristic_ai_score(image_bytes)
        fallback["method"] = "fallback_frequency_heuristic_v1"
        return fallback

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        img = raw_img.convert("RGB")

        inputs = _processor(images=img, return_tensors="pt").to(_device)
        with torch.no_grad():
            outputs = _model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]

            id2label = getattr(_model.config, "id2label", None) or {}
            ai_prob = 0.0
            for idx, p in enumerate(probs.tolist()):
                label_name = str(id2label.get(idx, "")).lower()
                if any(tag in label_name for tag in ("ai", "fake", "synthetic", "generated")):
                    ai_prob = max(ai_prob, float(p))

                    if ai_prob == 0.0 and len(probs) >= 2:
                        ai_prob = float(probs[-1].item())

                        ai_score = round(max(0.0, min(1.0, ai_prob)), 4)
                        return {
                            "ai_likelihood": ai_score,
                            "label": "likely_synthetic" if ai_score >= 0.5 else "likely_authentic",
                            "method": DETECTOR_MODEL_ID,
                            "device": _device,
                        }


def _sample_video_frames(video_bytes: bytes, max_frames: int = 8) -> tuple[list[bytes], dict[str, Any]]:
    suffix = ".mp4"
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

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
                for idx in indices:
                    if total_frames > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            continue
                        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        if ok_enc:
                            frames_jpg.append(buf.tobytes())

                            cap.release()
                            return frames_jpg, {
                                "total_frames": total_frames,
                                "fps": round(fps, 2) if fps > 0 else None,
                                "duration_sec": duration_sec,
                                "frames_sampled": len(frames_jpg),
                            }
    finally:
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

        if _SKIMAGE_AVAILABLE:
            psnr_val = float(sk_psnr(a, b, data_range=255.0))
            min_side = min(a.shape[0], a.shape[1])
            win_size = 7 if min_side >= 7 else max(3, min_side | 1)
            ssim_val = float(sk_ssim(a, b, channel_axis=-1, data_range=255.0, win_size=win_size))
        else:
            mse = float(np.mean((a - b) ** 2))
            psnr_val = 99.99 if mse == 0.0 else float(10.0 * np.log10((255.0 * 255.0) / mse))
            ssim_val = 1.0 if mse == 0.0 else max(0.0, min(1.0, 1.0 - (mse / (255.0 * 255.0)) * 25.0))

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
        orig_rgb = raw_img.convert("RGB")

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
                            clean_rgb = saved_img.convert("RGB")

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
        "hf_available": _HF_AVAILABLE,
        "device": _device,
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
    for idx, frame_bytes in enumerate(frames_jpg):
        scored = _real_ai_score(frame_bytes)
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
        method = _real_ai_score(frames_jpg[0]).get("method", DETECTOR_MODEL_ID)

        return JSONResponse(
            content={
                "filename": file.filename,
                "ai_likelihood": mean_score,
                "max_frame_ai_likelihood": max_score,
                "label": "likely_synthetic" if mean_score >= 0.5 else "likely_authentic",
                "method": method,
                "device": _device,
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
        return JSONResponse(status_code=400, content={"error": f"Image processing failed: {exc}"})