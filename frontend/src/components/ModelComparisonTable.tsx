import type { ComparisonModel } from "../types";

interface Props {
  models: ComparisonModel[];
  bestKey: string;
}

const COLS: { key: keyof ComparisonModel; label: string; fmt?: (v: number) => string }[] = [
  { key: "accuracy", label: "Acc %", fmt: (v) => v.toFixed(2) },
  { key: "precision", label: "Prec %", fmt: (v) => v.toFixed(0) },
  { key: "recall", label: "Rec %", fmt: (v) => v.toFixed(0) },
  { key: "f1", label: "F1 %", fmt: (v) => v.toFixed(0) },
  { key: "kappa", label: "Kappa", fmt: (v) => v.toFixed(4) },
  { key: "mcc", label: "MCC", fmt: (v) => v.toFixed(4) },
  { key: "size_mb", label: "Size MB", fmt: (v) => v.toFixed(1) },
  { key: "params_m", label: "Params M", fmt: (v) => v.toFixed(2) },
  { key: "composite_score", label: "Score", fmt: (v) => v.toFixed(4) },
];

export default function ModelComparisonTable({ models, bestKey }: Props) {
  return (
    <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm">
      <table className="min-w-full text-sm">
        <thead>
          <tr className="border-b border-slate-200 bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
            <th className="px-4 py-3">#</th>
            <th className="px-4 py-3">Model</th>
            {COLS.map((c) => (
              <th key={c.key} className="px-4 py-3 text-right">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {models.map((m) => (
            <tr
              key={m.key}
              className={`border-b border-slate-100 last:border-0 ${
                m.key === bestKey ? "bg-emerald-50" : ""
              }`}
            >
              <td className="px-4 py-3 font-semibold text-slate-400">{m.rank}</td>
              <td className="px-4 py-3 font-medium text-slate-800">{m.display_name}</td>
              {COLS.map((c) => (
                <td key={c.key} className="px-4 py-3 text-right tabular-nums text-slate-700">
                  {c.fmt ? c.fmt(m[c.key] as number) : (m[c.key] as number)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
