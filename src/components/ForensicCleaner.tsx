"use client";

import React, { useEffect, useMemo, useState } from "react";

const nextEnvUrl =
  typeof process !== "undefined" ? process.env?.NEXT_PUBLIC_API_BASE_URL : undefined;
const viteEnvUrl = (
  import.meta as unknown as { env?: Record<string, string | undefined> }
).env?.VITE_API_BASE_URL;

const API_BASE = nextEnvUrl || viteEnvUrl || "https://ai-deciever-tool.onrender.com";

type ActiveTab = "image" | "video";
type CleanupMode = "quality" | "strong";
type OutputFormat = "JPEG" | "PNG" | "WEBP";

interface ScorePayload {
  ai_likelihood?: number;
  label?: string;
  method?: string;
  inference_mode?: string;
  hf_residual_mean?: number;
}

interface CleanResponse {
  filename?: string;
  mode?: CleanupMode;
  strength?: number;
  quality?: number;
  metadata_stripped?: boolean;
  output_format?: string;
  image_base64?: string;
  before_score?: ScorePayload;
  after_score?: ScorePayload;
  score_delta?: number;
  metrics?: Record<string, unknown>;
  error?: string;
}

interface VideoDetectResponse {
  filename?: string;
  sampled_frames?: number;
  mean_ai_likelihood?: number;
  max_frame_ai_likelihood?: number;
  label?: string;
  method?: string;
  inference_mode?: string;
  error?: string;
}

function formatPct(val?: number): string {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

export default function ForensicCleaner() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("image");

  const [imageFile, setImageFile] = useState<File | null>(null);
  const [mode, setMode] = useState<CleanupMode>("quality");
  const [outputFormat, setOutputFormat] = useState<OutputFormat>("JPEG");
  const [imageLoading, setImageLoading] = useState(false);
  const [imageError, setImageError] = useState<string | null>(null);
  const [cleanResult, setCleanResult] = useState<CleanResponse | null>(null);

  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoLoading, setVideoLoading] = useState(false);
  const [videoError, setVideoError] = useState<string | null>(null);
  const [videoResult, setVideoResult] = useState<VideoDetectResponse | null>(null);

  const originalPreviewUrl = useMemo(() => {
    if (!imageFile) return null;
    return URL.createObjectURL(imageFile);
  }, [imageFile]);

  useEffect(() => {
    return () => {
      if (originalPreviewUrl) URL.revokeObjectURL(originalPreviewUrl);
    };
  }, [originalPreviewUrl]);

  const cleanedDataUrl = useMemo(() => {
    if (!cleanResult?.image_base64) return null;
    const fmt = (cleanResult.output_format || outputFormat).toLowerCase();
    const mime = fmt === "png" ? "image/png" : fmt === "webp" ? "image/webp" : "image/jpeg";
    return `data:${mime};base64,${cleanResult.image_base64}`;
  }, [cleanResult, outputFormat]);

  async function handleRunClean(e: React.FormEvent) {
    e.preventDefault();
    if (!imageFile) {
      setImageError("Select an image file first.");
      return;
    }

    setImageLoading(true);
    setImageError(null);

    try {
      const formData = new FormData();
      formData.append("file", imageFile);
      formData.append("mode", mode);
      formData.append("output_format", outputFormat);

      const res = await fetch(`${API_BASE}/clean`, {
        method: "POST",
        body: formData,
      });

      const data: CleanResponse = await res.json();
      if (!res.ok || data.error) {
        throw new Error(data.error || `Request failed with status ${res.status}`);
      }
      setCleanResult(data);
    } catch (err) {
      setImageError(err instanceof Error ? err.message : "Failed to clean image.");
    } finally {
      setImageLoading(false);
    }
  }

  async function handleRunVideoCheck(e: React.FormEvent) {
    e.preventDefault();
    if (!videoFile) {
      setVideoError("Select a video file first.");
      return;
    }

    setVideoLoading(true);
    setVideoError(null);

    try {
      const formData = new FormData();
      formData.append("file", videoFile);

      const res = await fetch(`${API_BASE}/detect-video`, {
        method: "POST",
        body: formData,
      });

      const data: VideoDetectResponse = await res.json();
      if (!res.ok || data.error) {
        throw new Error(data.error || `Request failed with status ${res.status}`);
      }
      setVideoResult(data);
    } catch (err) {
      setVideoError(err instanceof Error ? err.message : "Failed to analyze video.");
    } finally {
      setVideoLoading(false);
    }
  }

  function handleDownload() {
    if (!cleanedDataUrl || !imageFile) return;
    const rawFmt = (cleanResult?.output_format || outputFormat).toLowerCase();
    const ext = rawFmt === "jpeg" ? "jpg" : rawFmt;
    const baseName = imageFile.name.replace(/\.[^.]+$/, "");
    const link = document.createElement("a");
    link.href = cleanedDataUrl;
    link.download = `${baseName}_cleaned_${mode}.${ext}`;
    link.click();
  }

  const inferenceMode =
    cleanResult?.after_score?.inference_mode ||
    cleanResult?.before_score?.inference_mode ||
    videoResult?.inference_mode ||
    "free_local_heuristic";

  return (
    <div style={{ maxWidth: 980, margin: "0 auto", padding: 24, fontFamily: "system-ui, sans-serif" }}>
      <h2>Forensic Cleaner &amp; Media Analyzer</h2>
      <p style={{ color: "#64748b", fontSize: 14 }}>
        Backend: <code>{API_BASE}</code> · Mode: <strong>{inferenceMode}</strong>
      </p>

      <div style={{ display: "flex", gap: 8, marginBottom: 20 }}>
        <button
          type="button"
          onClick={() => setActiveTab("image")}
          style={{ fontWeight: activeTab === "image" ? 700 : 400 }}
        >
          Image Cleaner (/clean)
        </button>
        <button
          type="button"
          onClick={() => setActiveTab("video")}
          style={{ fontWeight: activeTab === "video" ? 700 : 400 }}
        >
          Video Check (/detect-video)
        </button>
      </div>

      {activeTab === "image" && (
        <>
          <form
            onSubmit={handleRunClean}
            style={{ display: "flex", flexWrap: "wrap", gap: 12, alignItems: "center", marginBottom: 20 }}
          >
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp"
              onChange={(e) => {
                setCleanResult(null);
                setImageError(null);
                setImageFile(e.target.files?.[0] || null);
              }}
            />

            <label>
              Cleanup Mode:{" "}
              <select value={mode} onChange={(e) => setMode(e.target.value as CleanupMode)}>
                <option value="quality">Quality (Subtle)</option>
                <option value="strong">Strong (Heavy Disruption)</option>
              </select>
            </label>

            <label>
              Format:{" "}
              <select value={outputFormat} onChange={(e) => setOutputFormat(e.target.value as OutputFormat)}>
                <option value="JPEG">JPEG</option>
                <option value="PNG">PNG</option>
                <option value="WEBP">WEBP</option>
              </select>
            </label>

            <button type="submit" disabled={imageLoading || !imageFile}>
              {imageLoading ? "Processing..." : "Clean & Compare"}
            </button>

            {cleanedDataUrl && (
              <button type="button" onClick={handleDownload}>
                Download Cleaned
              </button>
            )}
          </form>

          {imageError && (
            <div style={{ padding: 12, background: "#fef2f2", color: "#991b1b", borderRadius: 8, marginBottom: 16 }}>
              {imageError}
            </div>
          )}

          {cleanResult && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 24 }}>
              <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: 16 }}>
                <h3>Before Cleanup</h3>
                <p>
                  <strong>AI Likelihood:</strong> {formatPct(cleanResult.before_score?.ai_likelihood)}
                </p>
                <p>
                  <strong>Label:</strong> {cleanResult.before_score?.label || "—"}
                </p>
                <p>
                  <strong>Method:</strong> <code>{cleanResult.before_score?.method || "—"}</code>
                </p>
                {originalPreviewUrl && (
                  <img
                    src={originalPreviewUrl}
                    alt="Original preview"
                    style={{ width: "100%", maxHeight: 280, objectFit: "contain", borderRadius: 6 }}
                  />
                )}
              </div>

              <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: 16 }}>
                <h3>After Cleanup ({cleanResult.mode || mode})</h3>
                <p>
                  <strong>AI Likelihood:</strong> {formatPct(cleanResult.after_score?.ai_likelihood)}{" "}
                  {typeof cleanResult.score_delta === "number" && (
                    <span>
                      ({cleanResult.score_delta >= 0 ? "+" : ""}
                      {(cleanResult.score_delta * 100).toFixed(1)}%)
                    </span>
                  )}
                </p>
                <p>
                  <strong>Label:</strong> {cleanResult.after_score?.label || "—"}
                </p>
                <p>
                  <strong>Metadata Stripped:</strong> {cleanResult.metadata_stripped ? "Yes" : "No"}
                </p>
                {cleanedDataUrl && (
                  <img
                    src={cleanedDataUrl}
                    alt="Cleaned preview"
                    style={{ width: "100%", maxHeight: 280, objectFit: "contain", borderRadius: 6 }}
                  />
                )}
              </div>
            </div>
          )}
        </>
      )}

      {activeTab === "video" && (
        <>
          <form
            onSubmit={handleRunVideoCheck}
            style={{ display: "flex", flexWrap: "wrap", gap: 12, alignItems: "center", marginBottom: 20 }}
          >
            <input
              type="file"
              accept="video/mp4,video/webm,video/quicktime"
              onChange={(e) => {
                setVideoResult(null);
                setVideoError(null);
                setVideoFile(e.target.files?.[0] || null);
              }}
            />

            <button type="submit" disabled={videoLoading || !videoFile}>
              {videoLoading ? "Analyzing Frames..." : "Analyze Video"}
            </button>
          </form>

          {videoError && (
            <div style={{ padding: 12, background: "#fef2f2", color: "#991b1b", borderRadius: 8, marginBottom: 16 }}>
              {videoError}
            </div>
          )}

          {videoResult && (
            <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: 16 }}>
              <h3>Video Forensic Summary</h3>
              <p>
                <strong>Verdict:</strong> {videoResult.label || "—"}
              </p>
              <p>
                <strong>Mean AI Likelihood:</strong> {formatPct(videoResult.mean_ai_likelihood)}
              </p>
              <p>
                <strong>Peak Frame AI Likelihood:</strong> {formatPct(videoResult.max_frame_ai_likelihood)}
              </p>
              <p>
                <strong>Sampled Frames:</strong> {videoResult.sampled_frames ?? "—"}
              </p>
              <p>
                <strong>Method:</strong> <code>{videoResult.method || "—"}</code>
              </p>
            </div>
          )}
        </>
      )}
    </div>
  );
}
