"use client";

import React, { useEffect, useRef, useState } from "react";
import JSZip from "jszip";

type EngineMode = "browser" | "python";
type PresetId = "metadata_only" | "light_web" | "high_freq_scrub" | "custom";
type ApiStatus = "unknown" | "online" | "offline";
type CompareViewMode = "side_by_side" | "split_slider";

interface PresetConfig {
  label: string;
  description: string;
  strength: number;
  quality: number;
  mimeType: "image/jpeg" | "image/webp" | "image/png";
}

const PRESETS: Record<Exclude<PresetId, "custom">, PresetConfig> = {
  metadata_only: {
    label: "Metadata Only",
    description: "Strips provenance/EXIF/XMP headers with zero pixel perturbation.",
    strength: 0,
    quality: 96,
    mimeType: "image/jpeg",
  },
  light_web: {
    label: "Light Web Publish",
    description: "Metadata purge + subtle resampling & noise for clean web output.",
    strength: 0.25,
    quality: 92,
    mimeType: "image/jpeg",
  },
  high_freq_scrub: {
    label: "High Frequency Scrub",
    description: "Stronger micro-resampling & noise to disrupt high-frequency patterns.",
    strength: 0.65,
    quality: 86,
    mimeType: "image/jpeg",
  },
};

interface CleanedItem {
  cleanName: string;
  blob: Blob;
  url: string;
  origUrl: string;
  engine: EngineMode;
  preset: PresetId;
  strength: number;
  quality: number;
  beforeFlags: string[];
  afterFlags: string[];
  metricPrimary: string;
  metricSecondary: string;
  beforeScore: number | null;
  afterScore: number | null;
  sizeKb: string;
}

interface VideoAuditItem {
  fileName: string;
  sizeKb: string;
  aiLikelihood: number;
  maxFrameAiLikelihood: number;
  label: string;
  method: string;
  framesSampled: number;
  totalFrames: number;
  durationSec: number | null;
}

const API_BASE = "http://127.0.0.1:8000";

async function auditBytes(arrayBuffer: ArrayBuffer): Promise<string[]> {
  const bytes = new Uint8Array(arrayBuffer);
  const decoder = new TextDecoder("latin1");
  const head = decoder.decode(bytes.slice(0, 262144));
  const tail = bytes.length > 262144 ? decoder.decode(bytes.slice(-65536)) : "";
  const corpus = head + tail;

  const signatures = [
    { key: "c2pa", label: "C2PA Manifest" },
    { key: "jumb", label: "JUMBF Box" },
    { key: "http://ns.adobe.com/xap/1.0/", label: "Adobe XMP" },
    { key: "Exif\0\0", label: "EXIF Header" },
    { key: "Made with Google AI", label: "Google AI Tag" },
    { key: "parameters\0", label: "SD/ComfyUI Params" },
    { key: "ICC_PROFILE", label: "ICC Profile" },
  ];

  return signatures.filter((s) => corpus.includes(s.key)).map((s) => s.label);
}

function highFreqEnergy(imageData: ImageData): number {
  const { data, width, height } = imageData;
  let energy = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y += 2) {
    for (let x = 1; x < width - 1; x += 2) {
      const idx = (y * width + x) * 4;
      const c = data[idx];
      const l = data[idx - 4];
      const r = data[idx + 4];
      const u = data[idx - width * 4];
      const d = data[idx + width * 4];
      energy += Math.abs(4 * c - l - r - u - d);
      count++;
    }
  }
  return count ? energy / count : 0;
}

function computePSNR(origData: Uint8ClampedArray, cleanData: Uint8ClampedArray): number {
  let mse = 0;
  const len = origData.length;
  for (let i = 0; i < len; i += 4) {
    for (let c = 0; c < 3; c++) {
      const diff = origData[i + c] - cleanData[i + c];
      mse += diff * diff;
    }
  }
  mse /= (len / 4) * 3;
  if (mse === 0) return Infinity;
  return 10 * Math.log10((255 * 255) / mse);
}

function gaussianRandom(sigma: number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return sigma * Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

async function scoreViaPythonApi(fileOrBlob: Blob, filename: string): Promise<number | null> {
  try {
    const formData = new FormData();
    formData.append("file", fileOrBlob, filename);
    const res = await fetch(`${API_BASE}/detect`, { method: "POST", body: formData });
    if (!res.ok) return null;
    const data = await res.json();
    return typeof data.ai_likelihood === "number" ? data.ai_likelihood : null;
  } catch {
    return null;
  }
}

async function detectVideoViaPythonApi(file: File, maxFrames = 8): Promise<VideoAuditItem> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("max_frames", String(maxFrames));

  const res = await fetch(`${API_BASE}/detect-video`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    throw new Error(`Video detection failed (${res.status})`);
  }
  const data = await res.json();
  if (data.error) {
    throw new Error(data.error);
  }

  return {
    fileName: file.name,
    sizeKb: (file.size / 1024).toFixed(1),
    aiLikelihood: Number(data.ai_likelihood ?? 0),
    maxFrameAiLikelihood: Number(data.max_frame_ai_likelihood ?? 0),
    label: String(data.label ?? "unknown"),
    method: String(data.method ?? "detector"),
    framesSampled: Number(data.frames_sampled ?? 0),
    totalFrames: Number(data.total_frames ?? 0),
    durationSec: typeof data.duration_sec === "number" ? data.duration_sec : null,
  };
}

async function cleanInBrowser(
  file: File,
  preset: PresetId,
  strength: number,
  mimeType: string,
  qualityPct: number
): Promise<CleanedItem> {
  const origUrl = URL.createObjectURL(file);
  const origBuffer = await file.arrayBuffer();
  const beforeFlags = await auditBytes(origBuffer);

  const imgBitmap = await createImageBitmap(file);
  const w = imgBitmap.width;
  const h = imgBitmap.height;

  const baseCanvas = document.createElement("canvas");
  baseCanvas.width = w;
  baseCanvas.height = h;
  const baseCtx = baseCanvas.getContext("2d")!;
  baseCtx.drawImage(imgBitmap, 0, 0);
  const origImgData = baseCtx.getImageData(0, 0, w, h);
  const beforeHF = highFreqEnergy(origImgData);

  const workCanvas = document.createElement("canvas");
  workCanvas.width = w;
  workCanvas.height = h;
  const workCtx = workCanvas.getContext("2d")!;

  if (strength > 0) {
    const scale = 1.0 - 0.015 * strength;
    const sw = Math.max(16, Math.round(w * scale));
    const sh = Math.max(16, Math.round(h * scale));

    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = sw;
    tempCanvas.height = sh;
    const tempCtx = tempCanvas.getContext("2d")!;
    tempCtx.imageSmoothingEnabled = true;
    tempCtx.imageSmoothingQuality = "high";
    tempCtx.drawImage(imgBitmap, 0, 0, sw, sh);

    workCtx.imageSmoothingEnabled = true;
    workCtx.imageSmoothingQuality = "high";
    workCtx.drawImage(tempCanvas, 0, 0, w, h);

    const imgData = workCtx.getImageData(0, 0, w, h);
    const px = imgData.data;
    const sigma = 1.8 * strength;
    const gamma = 1.0 + 0.015 * strength;

    for (let i = 0; i < px.length; i += 4) {
      for (let c = 0; c < 3; c++) {
        let val = px[i + c] + gaussianRandom(sigma);
        val = 255 * Math.pow(Math.min(1, Math.max(0, val / 255)), gamma);
        px[i + c] = Math.min(255, Math.max(0, Math.round(val)));
      }
    }
    workCtx.putImageData(imgData, 0, 0);
  } else {
    workCtx.drawImage(imgBitmap, 0, 0);
  }

  const cleanBlob = await new Promise<Blob>((resolve) =>
    workCanvas.toBlob((b) => resolve(b!), mimeType, qualityPct / 100)
  );
  const cleanBuffer = await cleanBlob.arrayBuffer();
  const afterFlags = await auditBytes(cleanBuffer);

  const cleanBitmap = await createImageBitmap(cleanBlob);
  const verifyCanvas = document.createElement("canvas");
  verifyCanvas.width = w;
  verifyCanvas.height = h;
  const verifyCtx = verifyCanvas.getContext("2d")!;
  verifyCtx.drawImage(cleanBitmap, 0, 0);
  const cleanImgData = verifyCtx.getImageData(0, 0, w, h);

  const psnrDb = computePSNR(origImgData.data, cleanImgData.data);
  const afterHF = highFreqEnergy(cleanImgData);
  const hfShiftPct =
    beforeHF > 0 ? (((afterHF - beforeHF) / beforeHF) * 100).toFixed(1) : "0.0";

  const ext = mimeType.split("/")[1] === "jpeg" ? "jpg" : mimeType.split("/")[1];
  const cleanName = `${file.name.replace(/\.[^/.]+$/, "")}_cleaned.${ext}`;

  return {
    cleanName,
    blob: cleanBlob,
    url: URL.createObjectURL(cleanBlob),
    origUrl,
    engine: "browser",
    preset,
    strength,
    quality: qualityPct,
    beforeFlags,
    afterFlags,
    metricPrimary: `PSNR: ${Number.isFinite(psnrDb) ? `${psnrDb.toFixed(2)} dB` : "Lossless"}`,
    metricSecondary: `HF Shift: ${hfShiftPct}%`,
    beforeScore: null,
    afterScore: null,
    sizeKb: (cleanBlob.size / 1024).toFixed(1),
  };
}

async function cleanViaPythonApi(
  file: File,
  preset: PresetId,
  strength: number,
  mimeType: string,
  qualityPct: number
): Promise<CleanedItem> {
  const origUrl = URL.createObjectURL(file);
  const fmt = mimeType.split("/")[1].toUpperCase();
  const formData = new FormData();
  formData.append("file", file);
  formData.append("strength", String(strength));
  formData.append("output_format", fmt);
  formData.append("quality", String(qualityPct));

  const res = await fetch(`${API_BASE}/process`, { method: "POST", body: formData });
  if (!res.ok) {
    throw new Error(`Python API error (${res.status})`);
  }
  const data = await res.json();

  const byteChars = atob(data.image_base64);
  const byteNums = new Uint8Array(byteChars.length);
  for (let i = 0; i < byteChars.length; i++) {
    byteNums[i] = byteChars.charCodeAt(i);
  }
  const cleanBlob = new Blob([byteNums], { type: mimeType });

  const beforeFlags: string[] = [
    ...(data.before_audit?.provenance_flags ?? []),
    ...Object.keys(data.before_audit?.exif_tags ?? {}).map((k) => `EXIF:${k}`),
    ...Object.keys(data.before_audit?.text_chunks ?? {}).map((k) => `Chunk:${k}`),
  ];
  const afterFlags: string[] = [
    ...(data.after_audit?.provenance_flags ?? []),
    ...Object.keys(data.after_audit?.exif_tags ?? {}).map((k) => `EXIF:${k}`),
  ];

  const ext = fmt === "JPEG" ? "jpg" : fmt.toLowerCase();
  const cleanName = `${file.name.replace(/\.[^/.]+$/, "")}_cleaned.${ext}`;

  const [beforeScore, afterScore] = await Promise.all([
    scoreViaPythonApi(file, file.name),
    scoreViaPythonApi(cleanBlob, cleanName),
  ]);

  return {
    cleanName,
    blob: cleanBlob,
    url: URL.createObjectURL(cleanBlob),
    origUrl,
    engine: "python",
    preset,
    strength,
    quality: qualityPct,
    beforeFlags,
    afterFlags,
    metricPrimary: `PSNR: ${data.metrics.psnr_db} dB`,
    metricSecondary: `SSIM: ${data.metrics.ssim}`,
    beforeScore,
    afterScore,
    sizeKb: String(data.metrics.output_size_kb),
  };
}

export default function ForensicCleaner() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const splitBoxRef = useRef<HTMLDivElement | null>(null);

  const [engine, setEngine] = useState<EngineMode>("browser");
  const [localApiEnabled, setLocalApiEnabled] = useState(false);
  const [apiStatus, setApiStatus] = useState<ApiStatus>("unknown");
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [outputs, setOutputs] = useState<CleanedItem[]>([]);
  const [videoOutputs, setVideoOutputs] = useState<VideoAuditItem[]>([]);
  const [activePreview, setActivePreview] = useState<CleanedItem | null>(null);
  const [zoomLevel, setZoomLevel] = useState<1 | 2>(1);
  const [compareMode, setCompareMode] = useState<CompareViewMode>("side_by_side");
  const [splitPercent, setSplitPercent] = useState<number>(50);
  const [isDraggingSplit, setIsDraggingSplit] = useState<boolean>(false);

  const [preset, setPreset] = useState<PresetId>("light_web");
  const [strength, setStrength] = useState<number>(0.25);
  const [quality, setQuality] = useState<number>(92);
  const [mimeType, setMimeType] = useState<string>("image/jpeg");
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const checkBackendHealth = async () => {
    try {
      const res = await fetch(`${API_BASE}/health`);
      setApiStatus(res.ok ? "online" : "offline");
    } catch {
      setApiStatus("offline");
    }
  };

  useEffect(() => {
    setLocalApiEnabled(["localhost", "127.0.0.1"].includes(window.location.hostname));
  }, []);

  useEffect(() => {
    if (engine === "python") {
      checkBackendHealth();
    }
  }, [engine]);

  const updateSplitFromClientX = (clientX: number) => {
    const box = splitBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPercent(Math.max(2, Math.min(98, Math.round(pct))));
  };

  const applyPreset = (id: Exclude<PresetId, "custom">) => {
    const cfg = PRESETS[id];
    setPreset(id);
    setStrength(cfg.strength);
    setQuality(cfg.quality);
    setMimeType(cfg.mimeType);
  };

  const handleFiles = (files: FileList | null) => {
    if (!files) return;
    const media = Array.from(files).filter(
      (file) => file.type.startsWith("image/") || (localApiEnabled && file.type.startsWith("video/"))
    );
    setSelectedFiles(media);
    setErrorMsg(null);
  };

  const handleProcess = async () => {
    if (!selectedFiles.length) return;
    setIsProcessing(true);
    setErrorMsg(null);
    setActivePreview(null);
    setZoomLevel(1);
    setSplitPercent(50);

    const imageFiles = selectedFiles.filter((f) => f.type.startsWith("image/"));
    const videoFiles = selectedFiles.filter((f) => f.type.startsWith("video/"));

    if (videoFiles.length > 0 && engine !== "python") {
      setErrorMsg(
        "Switch to the local Python API to score video files."
      );
      setIsProcessing(false);
      return;
    }

    const results: CleanedItem[] = [];
    const videoResults: VideoAuditItem[] = [];

    try {
      for (const file of imageFiles) {
        if (engine === "python") {
          results.push(await cleanViaPythonApi(file, preset, strength, mimeType, quality));
        } else {
          results.push(await cleanInBrowser(file, preset, strength, mimeType, quality));
        }
      }

      for (const vFile of videoFiles) {
        videoResults.push(await detectVideoViaPythonApi(vFile, 8));
      }

      outputs.forEach((o) => {
        URL.revokeObjectURL(o.url);
        URL.revokeObjectURL(o.origUrl);
      });
      setOutputs(results);
      setVideoOutputs(videoResults);
      if (results.length > 0) {
        setActivePreview(results[0]);
      }
    } catch (err) {
      results.forEach((o) => {
        URL.revokeObjectURL(o.url);
        URL.revokeObjectURL(o.origUrl);
      });
      if (engine === "python") {
        setApiStatus("offline");
      }
      setErrorMsg(
        err instanceof Error
          ? `${err.message} — verify uvicorn is running on ${API_BASE} and CORS is enabled.`
          : "Processing failed."
      );
    } finally {
      setIsProcessing(false);
    }
  };

  const downloadFile = (content: BlobPart, filename: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };

  const handleExportJson = () => {
    if (!outputs.length && !videoOutputs.length) return;
    const imageRecords = outputs.map((o) => ({
      record_type: "image",
      file: o.cleanName,
      engine: o.engine,
      preset: o.preset,
      strength: o.strength,
      quality: o.quality,
      size_kb: Number(o.sizeKb),
      before_flags: o.beforeFlags,
      after_flags: o.afterFlags,
      metrics: [o.metricPrimary, o.metricSecondary],
      ai_score_before: o.beforeScore,
      ai_score_after: o.afterScore,
    }));
    const videoRecords = videoOutputs.map((v) => ({
      record_type: "video",
      file: v.fileName,
      engine: "python",
      size_kb: Number(v.sizeKb),
      ai_likelihood: v.aiLikelihood,
      max_frame_ai_likelihood: v.maxFrameAiLikelihood,
      label: v.label,
      method: v.method,
      frames_sampled: v.framesSampled,
      total_frames: v.totalFrames,
      duration_sec: v.durationSec,
    }));
    downloadFile(
      JSON.stringify([...imageRecords, ...videoRecords], null, 2),
      `audit_report_${Date.now()}.json`,
      "application/json"
    );
  };

  const handleExportCsv = () => {
    if (!outputs.length && !videoOutputs.length) return;
    const escapeCsv = (val: string | number | null) =>
      `"${String(val ?? "").replace(/"/g, '""')}"`;
    const headers = [
      "record_type",
      "file",
      "engine",
      "preset",
      "strength",
      "quality",
      "size_kb",
      "before_flags",
      "after_flags",
      "metric_primary",
      "metric_secondary",
      "ai_score_before",
      "ai_score_after",
      "video_max_frame_score",
      "video_frames_sampled",
    ];
    const imgRows = outputs.map((o) =>
      [
        "image",
        o.cleanName,
        o.engine,
        o.preset,
        o.strength,
        o.quality,
        o.sizeKb,
        o.beforeFlags.join("; "),
        o.afterFlags.join("; "),
        o.metricPrimary,
        o.metricSecondary,
        o.beforeScore,
        o.afterScore,
        "",
        "",
      ]
        .map(escapeCsv)
        .join(",")
    );
    const vidRows = videoOutputs.map((v) =>
      [
        "video",
        v.fileName,
        "python",
        "",
        "",
        "",
        v.sizeKb,
        "",
        "",
        `AI Mean: ${v.aiLikelihood}`,
        `Label: ${v.label}`,
        v.aiLikelihood,
        "",
        v.maxFrameAiLikelihood,
        v.framesSampled,
      ]
        .map(escapeCsv)
        .join(",")
    );
    downloadFile(
      [headers.join(","), ...imgRows, ...vidRows].join("\n"),
      `audit_report_${Date.now()}.csv`,
      "text/csv;charset=utf-8;"
    );
  };

  const handleDownloadZip = async () => {
    if (!outputs.length) return;
    const zip = new JSZip();
    for (const item of outputs) {
      zip.file(item.cleanName, item.blob);
    }
    const zipBlob = await zip.generateAsync({ type: "blob" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(zipBlob);
    link.download = `cleaned_batch_${Date.now()}.zip`;
    link.click();
  };

  const handleClear = () => {
    outputs.forEach((o) => {
      URL.revokeObjectURL(o.url);
      URL.revokeObjectURL(o.origUrl);
    });
    setSelectedFiles([]);
    setOutputs([]);
    setVideoOutputs([]);
    setActivePreview(null);
    setZoomLevel(1);
    setSplitPercent(50);
    setErrorMsg(null);
    if (inputRef.current) inputRef.current.value = "";
  };

  const hasAnyResults = outputs.length > 0 || videoOutputs.length > 0;
  const imageCount = selectedFiles.filter((f) => f.type.startsWith("image/")).length;
  const videoCount = selectedFiles.filter((f) => f.type.startsWith("video/")).length;

  return (
    <div className="mx-auto w-full max-w-6xl space-y-5 overflow-x-clip px-3 py-4 text-slate-100 sm:space-y-6 sm:px-6 sm:py-6">
      {/* Header & Engine Switcher */}
      <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between md:gap-4">
        <div className="min-w-0">
          <h1 className="text-xl font-bold tracking-tight sm:text-2xl">
            ai dectetct — Forensic Image &amp; Video Suite
          </h1>
          <p className="mt-0.5 text-xs text-slate-400 sm:text-sm">
            Metadata stripping, pixel perturbation, fidelity audit, video frame AI detection, and batch export.
          </p>
        </div>

        {localApiEnabled ? <div className="flex flex-wrap items-center gap-2 sm:gap-2.5">
          <button
            type="button"
            onClick={checkBackendHealth}
            title="Click to re-check Python API health"
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
              apiStatus === "online"
                ? "border-emerald-800 bg-emerald-950 text-emerald-300"
                : apiStatus === "offline"
                ? "border-rose-800 bg-rose-950 text-rose-300"
                : "border-slate-700 bg-slate-800 text-slate-400"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                apiStatus === "online"
                  ? "bg-emerald-400"
                  : apiStatus === "offline"
                  ? "bg-rose-400"
                  : "bg-slate-500"
              }`}
            />
            API: {apiStatus}
          </button>

          <div className="flex flex-1 rounded-lg border border-slate-800 bg-slate-900 p-1 text-xs sm:flex-initial">
            <button
              type="button"
              onClick={() => setEngine("browser")}
              className={`flex-1 rounded-md px-3 py-1.5 font-semibold transition sm:flex-initial ${
                engine === "browser" ? "bg-blue-600 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Browser
            </button>
            <button
              type="button"
              onClick={() => setEngine("python")}
              className={`flex-1 rounded-md px-3 py-1.5 font-semibold transition sm:flex-initial ${
                engine === "python" ? "bg-blue-600 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Python API (:8000)
            </button>
          </div>
        </div> : (
          <p className="text-xs text-slate-400">Browser mode · Images only. Video requires the local Python API.</p>
        )}
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-red-800 bg-red-950/60 px-4 py-3 text-xs text-red-200 sm:text-sm">
          {errorMsg}
        </div>
      )}

      {/* Controls Card */}
      <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900 p-4 sm:space-y-5 sm:p-5">
        <div
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            handleFiles(e.dataTransfer.files);
          }}
          className="cursor-pointer rounded-lg border-2 border-dashed border-slate-700 px-4 py-6 text-center transition hover:border-blue-500 sm:p-7"
        >
          <p className="text-sm font-medium sm:text-base">
            {localApiEnabled ? "Tap to select images or videos, or drag and drop files" : "Tap to select images, or drag and drop files"}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            {selectedFiles.length
              ? `${imageCount} image(s), ${videoCount} video(s) selected`
              : localApiEnabled
                ? "Supports PNG, JPG, WebP images and MP4/MOV/WebM videos (video via Python API)"
                : "Supports PNG, JPG and WebP images"}
          </p>
          <input
            ref={inputRef}
            type="file"
            accept={localApiEnabled ? "image/*,video/*" : "image/*"}
            multiple
            className="hidden"
            onChange={(e) => handleFiles(e.target.files)}
          />
        </div>

        <div>
          <span className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-400">
            Image Cleaning Presets
          </span>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3 sm:gap-3">
            {(Object.keys(PRESETS) as Array<Exclude<PresetId, "custom">>).map((key) => {
              const p = PRESETS[key];
              const active = preset === key;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => applyPreset(key)}
                  className={`rounded-lg border p-3 text-left transition ${
                    active
                      ? "border-blue-500 bg-blue-950/40"
                      : "border-slate-800 bg-slate-950 hover:border-slate-700"
                  }`}
                >
                  <div className="text-sm font-semibold">{p.label}</div>
                  <div className="mt-1 text-xs text-slate-400">{p.description}</div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">
              Perturbation Strength: <span className="text-slate-100">{strength}</span>
            </label>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={strength}
              onChange={(e) => {
                setPreset("custom");
                setStrength(parseFloat(e.target.value));
              }}
              className="h-2 w-full cursor-pointer"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-400">Output Format</label>
            <select
              value={mimeType}
              onChange={(e) => {
                setPreset("custom");
                setMimeType(e.target.value);
              }}
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm"
            >
              <option value="image/jpeg">JPEG (.jpg)</option>
              <option value="image/webp">WebP (.webp)</option>
              <option value="image/png">PNG (.png)</option>
            </select>
          </div>

          <div className="sm:col-span-2 lg:col-span-1">
            <label className="mb-1.5 block text-xs font-medium text-slate-400">
              Compression Quality: <span className="text-slate-100">{quality}%</span>
            </label>
            <input
              type="range"
              min={70}
              max={100}
              step={1}
              value={quality}
              onChange={(e) => {
                setPreset("custom");
                setQuality(parseInt(e.target.value, 10));
              }}
              className="h-2 w-full cursor-pointer"
            />
          </div>
        </div>

        <div className="flex flex-col gap-2.5 pt-1 sm:flex-row sm:flex-wrap sm:gap-3">
          <button
            type="button"
            disabled={!selectedFiles.length || isProcessing}
            onClick={handleProcess}
            className="w-full rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold hover:bg-blue-500 disabled:opacity-40 sm:w-auto sm:py-2"
          >
            {isProcessing
              ? "Processing..."
              : `Inspect & Clean (${engine === "python" ? "Python API" : "Browser"})`}
          </button>
          <button
            type="button"
            disabled={!outputs.length}
            onClick={handleDownloadZip}
            className="w-full rounded-lg bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-emerald-500 disabled:opacity-40 sm:w-auto sm:py-2"
          >
            Download All as ZIP
          </button>
          <div className="grid grid-cols-3 gap-2 sm:flex sm:gap-3">
            <button
              type="button"
              disabled={!hasAnyResults}
              onClick={handleExportJson}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold hover:bg-slate-700 disabled:opacity-40 sm:px-3.5 sm:text-sm"
            >
              JSON
            </button>
            <button
              type="button"
              disabled={!hasAnyResults}
              onClick={handleExportCsv}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold hover:bg-slate-700 disabled:opacity-40 sm:px-3.5 sm:text-sm"
            >
              CSV
            </button>
            <button
              type="button"
              disabled={!selectedFiles.length && !hasAnyResults}
              onClick={handleClear}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold hover:bg-slate-700 disabled:opacity-40 sm:px-4 sm:text-sm"
            >
              Clear
            </button>
          </div>
        </div>
      </div>

      {/* Image Audit Table */}
      {outputs.length > 0 && (
        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900 p-4 sm:p-5">
          <h2 className="mb-3 text-base font-semibold sm:text-lg">
            Image Audit &amp; Fidelity Results
          </h2>
          <table className="w-full min-w-[640px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-800 text-xs text-slate-400">
                <th className="py-2 pr-3">Preview</th>
                <th className="py-2 pr-3">File</th>
                <th className="py-2 pr-3">Before</th>
                <th className="py-2 pr-3">After</th>
                <th className="py-2 pr-3">Fidelity &amp; AI Score</th>
                <th className="py-2">Actions</th>
              </tr>
            </thead>
            <tbody>
              {outputs.map((item) => (
                <tr key={item.cleanName} className="border-b border-slate-800/70">
                  <td className="py-3 pr-3">
                    <img
                      src={item.url}
                      alt={item.cleanName}
                      onClick={() => {
                        setZoomLevel(1);
                        setActivePreview(item);
                      }}
                      className="h-12 w-12 cursor-pointer rounded border border-slate-700 object-cover hover:border-blue-500"
                    />
                  </td>
                  <td className="max-w-[180px] py-3 pr-3">
                    <div className="truncate font-medium" title={item.cleanName}>
                      {item.cleanName}
                    </div>
                    <div className="text-xs text-slate-400">{item.sizeKb} KB</div>
                  </td>
                  <td className="py-3 pr-3 text-xs">
                    {item.beforeFlags.length ? item.beforeFlags.join(", ") : "None detected"}
                  </td>
                  <td className="py-3 pr-3 text-xs text-emerald-400">
                    {item.afterFlags.length ? item.afterFlags.join(", ") : "0 Provenance Tags"}
                  </td>
                  <td className="py-3 pr-3 text-xs">
                    <div>{item.metricPrimary}</div>
                    <div className="text-slate-400">{item.metricSecondary}</div>
                    {item.beforeScore !== null && item.afterScore !== null && (
                      <div className="mt-0.5 text-amber-300">
                        AI Score: {item.beforeScore} -&gt; {item.afterScore}
                      </div>
                    )}
                  </td>
                  <td className="py-3">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setZoomLevel(1);
                          setActivePreview(item);
                        }}
                        className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-700"
                      >
                        Compare
                      </button>
                      <a
                        href={item.url}
                        download={item.cleanName}
                        className="inline-block rounded bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-500"
                      >
                        Save
                      </a>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Video Audit Table */}
      {videoOutputs.length > 0 && (
        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900 p-4 sm:p-5">
          <h2 className="mb-3 text-base font-semibold sm:text-lg">Video AI Detection Audit</h2>
          <table className="w-full min-w-[540px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-800 text-xs text-slate-400">
                <th className="py-2 pr-3">Video File</th>
                <th className="py-2 pr-3">Mean AI Score</th>
                <th className="py-2 pr-3">Peak Frame</th>
                <th className="py-2 pr-3">Frames Sampled</th>
                <th className="py-2">Classification</th>
              </tr>
            </thead>
            <tbody>
              {videoOutputs.map((vid) => (
                <tr key={vid.fileName} className="border-b border-slate-800/70">
                  <td className="max-w-[200px] py-3 pr-3">
                    <div className="truncate font-medium" title={vid.fileName}>
                      {vid.fileName}
                    </div>
                    <div className="text-xs text-slate-400">
                      {vid.sizeKb} KB{vid.durationSec ? ` · ${vid.durationSec}s` : ""}
                    </div>
                  </td>
                  <td className="py-3 pr-3 text-xs font-semibold text-amber-300">
                    {vid.aiLikelihood}
                  </td>
                  <td className="py-3 pr-3 text-xs">{vid.maxFrameAiLikelihood}</td>
                  <td className="py-3 pr-3 text-xs text-slate-300">
                    {vid.framesSampled}
                    {vid.totalFrames > 0 ? ` / ${vid.totalFrames}` : ""}
                  </td>
                  <td className="py-3 text-xs">
                    <span className="rounded bg-slate-800 px-2 py-1 text-slate-200">
                      {vid.label}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Before vs. After Comparison Viewer (Side-by-Side + Split Slider + 1x/2x Zoom) */}
      {activePreview && (
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900 p-4 sm:p-5">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <h3 className="truncate text-sm font-semibold sm:text-base" title={activePreview.cleanName}>
              Before vs. After — {activePreview.cleanName}
            </h3>

            <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
              <button
                type="button"
                onClick={() => setCompareMode("side_by_side")}
                className={`rounded border px-2.5 py-1 text-xs font-medium ${
                  compareMode === "side_by_side"
                    ? "border-blue-500 bg-blue-950 text-blue-200"
                    : "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                Side-by-Side
              </button>
              <button
                type="button"
                onClick={() => {
                  setCompareMode("split_slider");
                  setZoomLevel(1);
                }}
                className={`rounded border px-2.5 py-1 text-xs font-medium ${
                  compareMode === "split_slider"
                    ? "border-blue-500 bg-blue-950 text-blue-200"
                    : "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                Split Slider
              </button>

              {compareMode === "side_by_side" && (
                <>
                  <button
                    type="button"
                    onClick={() => setZoomLevel(1)}
                    className={`rounded border px-2.5 py-1 text-xs font-medium ${
                      zoomLevel === 1
                        ? "border-blue-500 bg-blue-950 text-blue-200"
                        : "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700"
                    }`}
                  >
                    1x
                  </button>
                  <button
                    type="button"
                    onClick={() => setZoomLevel(2)}
                    className={`rounded border px-2.5 py-1 text-xs font-medium ${
                      zoomLevel === 2
                        ? "border-blue-500 bg-blue-950 text-blue-200"
                        : "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700"
                    }`}
                  >
                    2x
                  </button>
                </>
              )}

              <button
                type="button"
                onClick={() => {
                  setZoomLevel(1);
                  setCompareMode("side_by_side");
                  setActivePreview(null);
                }}
                className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs hover:bg-slate-700"
              >
                Close
              </button>
            </div>
          </div>

          {compareMode === "side_by_side" ? (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="space-y-2">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Original ({zoomLevel}x)
                </div>
                <div className="max-h-80 overflow-auto rounded-lg border border-slate-800 bg-slate-950 sm:max-h-96">
                  <img
                    src={activePreview.origUrl}
                    alt="Original"
                    style={
                      zoomLevel === 2
                        ? { width: "200%", maxWidth: "none" }
                        : undefined
                    }
                    className={
                      zoomLevel === 2
                        ? "max-h-none object-contain"
                        : "max-h-80 w-full object-contain sm:max-h-96"
                    }
                  />
                </div>
              </div>
              <div className="space-y-2">
                <div className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                  Cleaned ({activePreview.metricPrimary} · {activePreview.metricSecondary} · {zoomLevel}x)
                </div>
                <div className="max-h-80 overflow-auto rounded-lg border border-slate-800 bg-slate-950 sm:max-h-96">
                  <img
                    src={activePreview.url}
                    alt={activePreview.cleanName}
                    style={
                      zoomLevel === 2
                        ? { width: "200%", maxWidth: "none" }
                        : undefined
                    }
                    className={
                      zoomLevel === 2
                        ? "max-h-none object-contain"
                        : "max-h-80 w-full object-contain sm:max-h-96"
                    }
                  />
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold uppercase tracking-wider text-slate-400">
                  Left: Original ({splitPercent}%)
                </span>
                <span className="font-semibold uppercase tracking-wider text-emerald-400">
                  Right: Cleaned ({100 - splitPercent}%) · {activePreview.metricPrimary}
                </span>
              </div>

              <div
                ref={splitBoxRef}
                onPointerDown={(e) => {
                  setIsDraggingSplit(true);
                  e.currentTarget.setPointerCapture(e.pointerId);
                  updateSplitFromClientX(e.clientX);
                }}
                onPointerMove={(e) => {
                  if (isDraggingSplit) {
                    updateSplitFromClientX(e.clientX);
                  }
                }}
                onPointerUp={(e) => {
                  setIsDraggingSplit(false);
                  if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                    e.currentTarget.releasePointerCapture(e.pointerId);
                  }
                }}
                className="relative flex h-72 w-full cursor-ew-resize touch-none select-none items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-slate-950 sm:h-96"
              >
                {/* Cleaned base layer */}
                <img
                  src={activePreview.url}
                  alt={activePreview.cleanName}
                  draggable={false}
                  className="h-full w-full object-contain"
                />

                {/* Original clipped overlay */}
                <div
                  style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
                  className="pointer-events-none absolute inset-0 flex items-center justify-center"
                >
                  <img
                    src={activePreview.origUrl}
                    alt="Original"
                    draggable={false}
                    className="h-full w-full object-contain"
                  />
                </div>

                {/* Divider line & handle */}
                <div
                  style={{ left: `${splitPercent}%` }}
                  className="pointer-events-none absolute inset-y-0 z-10 w-0.5 -translate-x-1/2 bg-blue-400 shadow"
                >
                  <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full border border-blue-300 bg-slate-900 px-2 py-1 text-[10px] font-bold text-blue-200 shadow">
                    &lt;|&gt;
                  </div>
                </div>
              </div>

              <input
                type="range"
                min={2}
                max={98}
                step={1}
                value={splitPercent}
                onChange={(e) => setSplitPercent(parseInt(e.target.value, 10))}
                aria-label="Split comparison position"
                className="h-2 w-full cursor-pointer"
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
