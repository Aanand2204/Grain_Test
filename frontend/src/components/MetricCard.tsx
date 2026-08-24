interface Props {
  label: string;
  value: string | number;
  sublabel?: string;
  accent?: boolean;
}

export default function MetricCard({ label, value, sublabel, accent = false }: Props) {
  return (
    <div
      className={`rounded-xl border p-5 shadow-sm ${
        accent ? "border-emerald-200 bg-emerald-50" : "border-slate-200 bg-white"
      }`}
    >
      <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
      <p className={`mt-1 text-2xl font-bold ${accent ? "text-emerald-700" : "text-slate-900"}`}>
        {value}
      </p>
      {sublabel && <p className="mt-1 text-xs text-slate-400">{sublabel}</p>}
    </div>
  );
}
