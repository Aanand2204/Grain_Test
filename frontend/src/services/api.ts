// Central API client. All backend calls go through here — no component talks to
// fetch() directly. The HF token / TensorFlow all live server-side; the frontend
// only ever sees JSON + base64 images.

import type {
  ComparisonResponse,
  DatasetResponse,
  EvaluationResponse,
  ModelListResponse,
  PredictionResponse,
} from "../types";

const API_BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api";

// Origin (no /api suffix) — used to resolve relative static asset URLs.
const API_ORIGIN: string = API_BASE_URL.replace(/\/api\/?$/, "");

/** Resolve a backend-relative path (e.g. "/api/static/x.png") to an absolute URL. */
export function resolveAssetUrl(path: string): string {
  if (/^https?:\/\//.test(path)) return path;
  return `${API_ORIGIN}${path}`;
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      message = body.detail || body.error || message;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export async function getHealth(): Promise<{ status: string; version: string }> {
  return handle(await fetch(`${API_BASE_URL}/health`));
}

export async function getModels(): Promise<ModelListResponse> {
  return handle(await fetch(`${API_BASE_URL}/models`));
}

export async function getDataset(): Promise<DatasetResponse> {
  return handle(await fetch(`${API_BASE_URL}/dataset`));
}

export async function getEvaluation(): Promise<EvaluationResponse> {
  return handle(await fetch(`${API_BASE_URL}/evaluation`));
}

export async function getComparison(): Promise<ComparisonResponse> {
  return handle(await fetch(`${API_BASE_URL}/model-comparison`));
}

export async function predict(
  file: File,
  modelKey: string,
  includeGradcam = true
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("model_key", modelKey);
  form.append("include_gradcam", String(includeGradcam));
  return handle(await fetch(`${API_BASE_URL}/predict`, { method: "POST", body: form }));
}
