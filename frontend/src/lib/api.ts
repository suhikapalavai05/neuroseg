// Typed client for the NeuroSeg API. All calls are same-origin (/api/*), proxied by Next to the
// FastAPI service, so the browser never needs CORS or the API's address.

// Upload ceiling shown and enforced in the browser. The API allows 10 MB; hosts with a smaller
// request-body limit (Vercel functions: 4.5 MB) set NEXT_PUBLIC_MAX_UPLOAD_MB at build time.
export const MAX_UPLOAD_MB = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_MB) || 10;

export type JobStatus = "queued" | "running" | "done" | "failed";

export interface SegmentOptions {
  model?: string;
  tta: boolean;
  uncertainty: boolean;
  explain: boolean;
  threshold?: number | null;
}

export interface JobCreated {
  job_id: string;
  status: JobStatus;
  status_url: string;
  result_url: string;
  expires_in_s: number;
}

export interface JobInfo {
  job_id: string;
  status: JobStatus;
  model: string;
  source: string;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  queue_position: number | null;
  error: string | null;
}

export interface ResultStats {
  tumor_detected: boolean;
  tumor_px: number;
  head_px: number;
  tumor_fraction_of_head: number | null;
  max_probability: number;
  mean_probability_in_mask: number | null;
  bbox: [number, number, number, number] | null;
  centroid: [number, number] | null;
  components: number;
  largest_component_px?: number;
  mean_entropy_in_region: number | null;
  mean_epistemic_bits?: number;
  threshold: number;
}

export interface SegmentResult {
  job_id: string;
  model: string;
  source: string;
  options: SegmentOptions;
  image: { width: number; height: number };
  layers: {
    image: string;
    probability: string;
    mask: string;
    uncertainty: string | null;
    gradcam: string | null;
  };
  stats: ResultStats;
  timing_ms: Record<string, number>;
  warnings: string[];
  reference_mask: string | null;
  reference_dice: number | null;
  disclaimer: string;
}

export interface ModelInfo {
  name: string;
  architecture: string;
  recipe: string;
  params: number;
  img_size: number;
  threshold: number;
  size_mb: number | null;
  capabilities: { tta: boolean; uncertainty: boolean; gradcam: boolean };
  test_metrics: Record<string, { mean: number; std: number } | number>;
}

export interface ModelsResponse {
  default: string;
  models: ModelInfo[];
  disclaimer: string;
}

export interface DemoCase {
  id: string;
  title: string;
  description: string;
  tumor_px: number;
  reference_dice_resnet34: number;
  image_url: string;
  mask_url: string;
}

export interface DemoResponse {
  source: string;
  note: string;
  cases: DemoCase[];
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public retryAfter?: number,
  ) {
    super(message);
  }
}

const BASE = "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(BASE + path, { ...init, cache: "no-store" });
  } catch {
    throw new ApiError("The segmentation service is not reachable. Check that the API is running.", 0);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body */
    }
    const retry = Number(res.headers.get("Retry-After") ?? "") || undefined;
    throw new ApiError(friendly(res.status, detail), res.status, retry);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export function friendly(status: number, detail: string): string {
  if (status === 413) return `That file is larger than ${MAX_UPLOAD_MB} MB. Export a single slice as PNG or JPEG.`;
  if (status === 415) return "That file type is not supported. Use a PNG, JPEG, TIFF, BMP or WebP slice.";
  if (status === 429) return "Too many requests in a minute. Wait a moment and try again.";
  if (status === 502 || status === 503) return "The segmentation service is starting or unavailable. Try again shortly.";
  return detail.charAt(0).toUpperCase() + detail.slice(1);
}

export const api = {
  models: () => request<ModelsResponse>("/models"),
  demo: () => request<DemoResponse>("/demo"),
  job: (id: string) => request<JobInfo>(`/jobs/${id}`),
  result: (id: string) => request<SegmentResult>(`/results/${id}`),
  remove: (id: string) => request<void>(`/jobs/${id}`, { method: "DELETE" }),
  segment(input: { file?: File; demoId?: string }, opts: SegmentOptions) {
    const form = new FormData();
    if (input.file) form.append("file", input.file);
    if (input.demoId) form.append("demo_id", input.demoId);
    if (opts.model) form.append("model", opts.model);
    form.append("tta", String(opts.tta));
    form.append("uncertainty", String(opts.uncertainty));
    form.append("explain", String(opts.explain));
    return request<JobCreated>("/segment", { method: "POST", body: form });
  },
};

/** Submit, poll until done, fetch the result. Reports status through `onStatus`. */
export async function runSegmentation(
  input: { file?: File; demoId?: string },
  opts: SegmentOptions,
  onStatus: (s: JobStatus, info?: JobInfo) => void,
  signal?: AbortSignal,
): Promise<SegmentResult> {
  const job = await api.segment(input, opts);
  onStatus(job.status);
  const started = Date.now();
  let delay = 250;
  while (!signal?.aborted) {
    await new Promise((r) => setTimeout(r, delay));
    delay = Math.min(delay * 1.4, 1500);
    const info = await api.job(job.job_id);
    onStatus(info.status, info);
    if (info.status === "done") return api.result(job.job_id);
    if (info.status === "failed") throw new ApiError(friendly(500, info.error ?? "Inference failed"), 500);
    if (Date.now() - started > 120_000) throw new ApiError("The job took longer than two minutes.", 504);
  }
  throw new ApiError("Cancelled", 499);
}
