"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";

type Mode = "quality" | "strong";
type ResolutionOption = "native" | "1024px";
type SynthIdStrength = "low" | "medium" | "high" | "xhigh";
type OutputFormat = "jpeg" | "png" | "webp";
type ActiveTab = "image" | "video";

interface CleanSide {
  ai_likelihood?: number;
  score?: number;
  label?: string;
  method?: string;
  image_base64?: string;
  cleaned_image_base64?: string;
  preview_url?: string;
}

interface CleanResponse {
  mode?: string;
  before?: CleanSide;
  after?: CleanSide;
  before_score?: number;
  after_score?: number;
  score_delta?: number;
  delta?: number;
  metadata_stripped?: boolean;
  cleaned_filename?: string;
  mime_type?: string;
  cleaned_base64?: string;
  image_base64?: string;
  download_url?: string;
}

interface VideoDetectResponse {
  verdict?: string;
  label?: string;
  mean_ai_likelihood?: number;
  mean_score?: number;
  peak_frame_ai_likelihood?: number;
  peak_score?: number;
  sampled_frames?: number;
  frames_sampled?: number;
  method?: string;
}

interface ResultItem {
  id: string;
  title: string;
  subtitle: string;
  beforeSrc?: string;
  afterSrc?: string;
  beforeScore?: number;
  afterScore?: number;
  delta?: number;
  metadataStripped?: boolean;
  downloadHref?: string;
  downloadName?: string;
}

const nextEnvUrl =
  typeof process !== "undefined" ? process.env?.NEXT_PUBLIC_API_BASE_URL : undefined;
const viteEnvUrl = (
  import.meta as unknown as { env?: Record<string, string | undefined> }
).env?.VITE_API_BASE_URL;

const API_BASE = (
  nextEnvUrl ||
  viteEnvUrl ||
  "https://ai-deciever-tool.onrender.com"
).replace(/\/+$/, "");

function toPercent(value?: number): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  const normalized = value <= 1 ? value * 100 : value;
  return `${normalized.toFixed(1)}%`;
}

function toImageSrc(raw?: string, mime = "image/jpeg"): string | undefined {
  if (!raw) return undefined;
  if (raw.startsWith("data:") || raw.startsWith("http://") || raw.startsWith("https://")) {
    return raw;
  }
  return `data:${mime};base64,${raw}`;
}

export default function ForensicCleaner() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [activeTab, setActiveTab] = useState<ActiveTab>("image");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [sourcePreviewUrl, setSourcePreviewUrl] = useState<string | undefined>(undefined);

  const [resolution, setResolution] = useState<ResolutionOption>("native");
  const [detectorBypass, setDetectorBypass] = useState<boolean>(true);
  const [mode, setMode] = useState<Mode>("quality");
  const [synthIdRemoval, setSynthIdRemoval] = useState<boolean>(false);
  const [synthIdStrength, setSynthIdStrength] = useState<SynthIdStrength>("medium");
  const [removeGeminiWatermark, setRemoveGeminiWatermark] = useState<boolean>(false);
  const [format, setFormat] = useState<OutputFormat>("jpeg");

  const [viewLayout, setViewLayout] = useState<"grid" | "list">("grid");
  const [cardDensity, setCardDensity] = useState<"dense" | "comfortable">("dense");

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<ResultItem[]>([]);
  const [videoSummary, setVideoSummary] = useState<VideoDetectResponse | null>(null);

  useEffect(() => {
    if (!selectedFile) {
      setSourcePreviewUrl(undefined);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setSourcePreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  const acceptAttr = useMemo(
    () => (activeTab === "image" ? "image/png,image/jpeg,image/webp" : "video/*"),
    [activeTab]
  );

  function handleFileChange(file: File | null) {
    setError(null);
    setSelectedFile(file);
  }

  async function handleGenerate() {
    if (!selectedFile) {
      setError(
        activeTab === "image"
          ? "Select a PNG, JPG, or WEBP image first."
          : "Select a video file first."
      );
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      if (activeTab === "image") {
        formData.append("mode", mode);
        formData.append("format", format);
        formData.append("resolution", resolution);
        formData.append("detector_bypass", String(detectorBypass));
        formData.append("synthid_removal", String(synthIdRemoval));
        formData.append("synthid_strength", synthIdStrength);
        formData.append("remove_gemini_watermark", String(removeGeminiWatermark));

        const res = await fetch(`${API_BASE}/clean`, {
          method: "POST",
          body: formData,
        });

        if (!res.ok) {
          const text = await res.text();
          throw new Error(text || `Request failed with status ${res.status}`);
        }

        const data = (await res.json()) as CleanResponse;
        const mime = data.mime_type || `image/${format}`;
        const rawAfter =
          data.after?.cleaned_image_base64 ||
          data.after?.image_base64 ||
          data.cleaned_base64 ||
          data.image_base64;

        const beforeScore = data.before?.ai_likelihood ?? data.before?.score ?? data.before_score;
        const afterScore = data.after?.ai_likelihood ?? data.after?.score ?? data.after_score;
        const delta =
          data.score_delta ??
          data.delta ??
          (typeof beforeScore === "number" && typeof afterScore === "number"
            ? afterScore - beforeScore
            : undefined);

        const afterSrc = data.after?.preview_url || data.download_url || toImageSrc(rawAfter, mime);

        const newItem: ResultItem = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          title: selectedFile.name,
          subtitle: `Mode: ${data.mode || mode} · Resolution: ${resolution}`,
          beforeSrc: toImageSrc(data.before?.image_base64, mime) || sourcePreviewUrl,
          afterSrc,
          beforeScore,
          afterScore,
          delta,
          metadataStripped: data.metadata_stripped,
          downloadHref: afterSrc,
          downloadName:
            data.cleaned_filename ||
            `cleaned_${selectedFile.name.replace(/\.[^.]+$/, "")}.${format}`,
        };

        setResults((prev) => [newItem, ...prev]);
      } else {
        const res = await fetch(`${API_BASE}/detect-video`, {
          method: "POST",
          body: formData,
        });

        if (!res.ok) {
          const text = await res.text();
          throw new Error(text || `Request failed with status ${res.status}`);
        }

        const data = (await res.json()) as VideoDetectResponse;
        setVideoSummary(data);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-[#0b101d] px-5 py-3">
        <div className="flex items-center gap-4">
          <span className="font-semibold tracking-tight text-slate-100">
            Forensic Media Studio
          </span>
          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 p-1 text-xs">
            <button
              type="button"
              onClick={() => setActiveTab("image")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                activeTab === "image"
                  ? "bg-sky-500 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Image Cleaner (/clean)
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("video")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                activeTab === "video"
                  ? "bg-sky-500 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Video Check (/detect-video)
            </button>
          </div>
        </div>
        <div className="text-xs text-slate-400">
          Backend: <span className="text-slate-200">{API_BASE}</span>
        </div>
      </header>

      <div className="mx-auto grid max-w-7xl grid-cols-1 gap-6 p-5 lg:grid-cols-[340px_1fr]">
        <aside className="space-y-4 rounded-xl border border-slate-800 bg-[#0d1322] p-4">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              const dropped = e.dataTransfer.files?.[0] ?? null;
              handleFileChange(dropped);
            }}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-900/70 px-4 py-7 text-center transition hover:border-sky-400"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept={acceptAttr}
              className="hidden"
              onChange={(e) => handleFileChange(e.target.files?.[0] ?? null)}
            />
            <div className="mb-2 flex h-10 w-10 items-center justify-center rounded-full bg-slate-800 text-sky-400">
              ↑
            </div>
            <p className="text-sm font-medium text-slate-100">
              {selectedFile
                ? selectedFile.name
                : activeTab === "image"
                  ? "Drop image anywhere or click to upload"
                  : "Drop video anywhere or click to upload"}
            </p>
            <p className="mt-1 text-xs text-slate-400">
              {activeTab === "image" ? "PNG, JPG, WEBP" : "MP4, MOV, WEBM"}
            </p>
          </div>

          {activeTab === "image" && (
            <div className="space-y-3 rounded-xl border border-slate-800 bg-[#0a0f1c] p-3.5 text-sm">
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-200">Resolution</span>
                <div className="flex rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-xs">
                  {(["native", "1024px"] as ResolutionOption[]).map((opt) => (
                    <button
                      key={opt}
                      type="button"
                      onClick={() => setResolution(opt)}
                      className={`rounded-md px-2.5 py-1 capitalize ${
                        resolution === opt
                          ? "bg-slate-700 font-medium text-white"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {opt === "native" ? "Native" : "1024px"}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
                <div>
                  <div className="text-slate-200">Detector Bypass</div>
                  <div className="text-xs text-slate-400">Base clean</div>
                </div>
                <input
                  type="checkbox"
                  checked={detectorBypass}
                  onChange={(e) => setDetectorBypass(e.target.checked)}
                  className="h-4 w-4 accent-sky-500"
                />
              </div>

              <div className="flex items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
                <span className="text-slate-200">Strength</span>
                <div className="flex rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-xs">
                  {(["quality", "strong"] as Mode[]).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setMode(m)}
                      className={`rounded-md px-2.5 py-1 capitalize ${
                        mode === m
                          ? "bg-sky-500 font-medium text-slate-950"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>

              <div className="border-t border-slate-800/80 pt-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-slate-200">SynthID Removal</div>
                    <div className="text-xs text-slate-400">Frequency &amp; watermark pass</div>
                  </div>
                  <input
                    type="checkbox"
                    checked={synthIdRemoval}
                    onChange={(e) => setSynthIdRemoval(e.target.checked)}
                    className="h-4 w-4 accent-sky-500"
                  />
                </div>
                {synthIdRemoval && (
                  <div className="mt-2.5 flex items-center justify-between gap-2">
                    <span className="text-xs text-slate-400">SynthID Strength</span>
                    <div className="flex rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-xs">
                      {(["low", "medium", "high", "xhigh"] as SynthIdStrength[]).map((lvl) => (
                        <button
                          key={lvl}
                          type="button"
                          onClick={() => setSynthIdStrength(lvl)}
                          className={`rounded-md px-2 py-1 ${
                            synthIdStrength === lvl
                              ? "bg-slate-700 font-medium text-white"
                              : "text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          {lvl === "xhigh" ? "xHigh" : lvl[0].toUpperCase() + lvl.slice(1)}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
                <div>
                  <div className="text-slate-200">Remove Gemini Watermark</div>
                  <div className="text-xs text-slate-400">Corner mark &amp; metadata pass</div>
                </div>
                <input
                  type="checkbox"
                  checked={removeGeminiWatermark}
                  onChange={(e) => setRemoveGeminiWatermark(e.target.checked)}
                  className="h-4 w-4 accent-sky-500"
                />
              </div>

              <div className="flex items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
                <label htmlFor="output-format" className="text-slate-200">
                  Format
                </label>
                <select
                  id="output-format"
                  value={format}
                  onChange={(e) => setFormat(e.target.value as OutputFormat)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100"
                >
                  <option value="jpeg">JPEG</option>
                  <option value="png">PNG</option>
                  <option value="webp">WEBP</option>
                </select>
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={handleGenerate}
            disabled={loading}
            className="w-full rounded-xl bg-sky-500 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading
              ? activeTab === "image"
                ? "Cleaning..."
                : "Analyzing Video..."
              : activeTab === "image"
                ? "Generate"
                : "Analyze Video"}
          </button>

          {error && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-950/50 p-3 text-xs text-rose-200">
              {error}
            </div>
          )}
        </aside>

        <main className="min-h-[420px] rounded-xl border border-slate-800 bg-[#0a0f1c] p-4">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setViewLayout("list")}
                className={`rounded-md border px-2.5 py-1 text-xs ${
                  viewLayout === "list"
                    ? "border-sky-500 bg-slate-800 text-white"
                    : "border-slate-700 bg-slate-900 text-slate-400"
                }`}
              >
                List
              </button>
              <button
                type="button"
                onClick={() => setViewLayout("grid")}
                className={`rounded-md border px-2.5 py-1 text-xs ${
                  viewLayout === "grid"
                    ? "border-sky-500 bg-slate-800 text-white"
                    : "border-slate-700 bg-slate-900 text-slate-400"
                }`}
              >
                Grid
              </button>
            </div>

            <div className="flex items-center gap-2 text-xs text-slate-300">
              <button
                type="button"
                onClick={() =>
                  setCardDensity((d) => (d === "dense" ? "comfortable" : "dense"))
                }
                className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-200 hover:border-slate-500"
              >
                {cardDensity === "dense" ? "Dense" : "Comfortable"}
              </button>
            </div>
          </div>

          {activeTab === "image" ? (
            results.length === 0 ? (
              <div className="flex h-72 flex-col items-center justify-center rounded-xl border border-slate-800/70 bg-[#0d1322]/60 p-6 text-center">
                {sourcePreviewUrl ? (
                  <img
                    src={sourcePreviewUrl}
                    alt="Selected preview"
                    className="max-h-52 rounded-lg border border-slate-700 object-contain"
                  />
                ) : (
                  <>
                    <p className="text-sm font-medium text-slate-300">No cleaned outputs yet</p>
                    <p className="mt-1 text-xs text-slate-500">
                      Upload an image on the left and click Generate to compare before and after.
                    </p>
                  </>
                )}
              </div>
            ) : (
              <div
                className={
                  viewLayout === "grid"
                    ? cardDensity === "dense"
                      ? "grid grid-cols-1 gap-4 md:grid-cols-2"
                      : "grid grid-cols-1 gap-6"
                    : "space-y-4"
                }
              >
                {results.map((item) => (
                  <article
                    key={item.id}
                    className="rounded-xl border border-slate-800 bg-[#0d1322] p-4"
                  >
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h2 className="text-sm font-semibold text-slate-100">{item.title}</h2>
                        <p className="text-xs text-slate-400">{item.subtitle}</p>
                      </div>
                      {item.downloadHref && (
                        <a
                          href={item.downloadHref}
                          download={item.downloadName}
                          className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-100 hover:bg-slate-700"
                        >
                          Download Cleaned
                        </a>
                      )}
                    </div>

                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div className="rounded-lg border border-slate-800 bg-[#090e1a] p-3">
                        <div className="mb-2 text-xs font-medium text-slate-300">
                          Before Cleanup · {toPercent(item.beforeScore)}
                        </div>
                        {item.beforeSrc && (
                          <img
                            src={item.beforeSrc}
                            alt="Before cleanup"
                            className="h-44 w-full rounded-md object-cover"
                          />
                        )}
                      </div>

                      <div className="rounded-lg border border-slate-800 bg-[#090e1a] p-3">
                        <div className="mb-2 text-xs font-medium text-slate-300">
                          After Cleanup · {toPercent(item.afterScore)}
                          {typeof item.delta === "number" && (
                            <span className="ml-1.5 text-sky-400">
                              ({item.delta >= 0 ? "+" : ""}
                              {(item.delta <= 1 ? item.delta * 100 : item.delta).toFixed(1)}%)
                            </span>
                          )}
                        </div>
                        {item.afterSrc && (
                          <img
                            src={item.afterSrc}
                            alt="After cleanup"
                            className="h-44 w-full rounded-md object-cover"
                          />
                        )}
                        <div className="mt-2 text-xs text-slate-400">
                          Metadata Stripped:{" "}
                          <span className="text-slate-200">
                            {item.metadataStripped === undefined
                              ? "—"
                              : item.metadataStripped
                                ? "Yes"
                                : "No"}
                          </span>
                        </div>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            )
          ) : videoSummary ? (
            <div className="rounded-xl border border-slate-800 bg-[#0d1322] p-5 text-sm">
              <h2 className="mb-3 font-semibold text-slate-100">Video Forensic Summary</h2>
              <dl className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div>
                  <dt className="text-xs text-slate-400">Verdict</dt>
                  <dd className="text-slate-100">
                    {videoSummary.verdict || videoSummary.label || "—"}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-400">Mean AI Likelihood</dt>
                  <dd className="text-slate-100">
                    {toPercent(videoSummary.mean_ai_likelihood ?? videoSummary.mean_score)}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-400">Peak Frame AI Likelihood</dt>
                  <dd className="text-slate-100">
                    {toPercent(
                      videoSummary.peak_frame_ai_likelihood ?? videoSummary.peak_score
                    )}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-400">Sampled Frames</dt>
                  <dd className="text-slate-100">
                    {videoSummary.sampled_frames ?? videoSummary.frames_sampled ?? "—"}
                  </dd>
                </div>
              </dl>
              {videoSummary.method && (
                <p className="mt-3 text-xs text-slate-400">Method: {videoSummary.method}</p>
              )}
            </div>
          ) : (
            <div className="flex h-72 flex-col items-center justify-center rounded-xl border border-slate-800/70 bg-[#0d1322]/60 p-6 text-center">
              <p className="text-sm font-medium text-slate-300">No video analysis yet</p>
              <p className="mt-1 text-xs text-slate-500">
                Select a video file on the left and click Analyze Video.
              </p>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}