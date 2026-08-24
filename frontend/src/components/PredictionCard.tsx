import type { PredictionResponse } from "../types";

interface Props {
  result: PredictionResponse;
}

function pretty(label: string): string {
  return label.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export default function PredictionCard({ result }: Props) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Predicted class
          </p>
          <p className="text-3xl font-bold text-emerald-700">{pretty(result.predicted_class)}</p>
        </div>
        <div className="text-right">
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Confidence</p>
          <p className="text-3xl font-bold text-slate-900">
            {(result.confidence * 100).toFixed(2)}%
          </p>
        </div>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-100 pt-4 text-sm sm:grid-cols-3">
        <div>
          <p className="text-slate-500">Model</p>
          <p className="font-medium text-slate-800">{result.model_display_name}</p>
        </div>
        <div>
          <p className="text-slate-500">Inference time</p>
          <p className="font-medium text-slate-800">{result.inference_time_ms.toFixed(0)} ms</p>
        </div>
        <div>
          <p className="text-slate-500">Grad-CAM</p>
          <p className="font-medium text-slate-800">
            {result.gradcam.available ? "Available" : "Unavailable"}
          </p>
        </div>
      </div>

      <div className="mt-4 border-t border-slate-100 pt-4">
        <p className="mb-2 text-xs font-medium uppercase tracking-wide text-slate-500">
          Top predictions
        </p>
        <div className="flex flex-wrap gap-2">
          {result.top_k.map((t, i) => (
            <span
              key={t.class_name}
              className={`rounded-full px-3 py-1 text-sm font-medium ${
                i === 0 ? "bg-emerald-100 text-emerald-800" : "bg-slate-100 text-slate-600"
              }`}
            >
              {pretty(t.class_name)} · {(t.probability * 100).toFixed(1)}%
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
