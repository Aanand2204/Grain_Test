import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ComparisonModel } from "../types";

interface Props {
  models: ComparisonModel[];
  metric: keyof ComparisonModel;
  label: string;
  domain?: [number, number];
  bestKey: string;
}

export default function ComparisonChart({ models, metric, label, domain, bestKey }: Props) {
  const data = models
    .map((m) => ({ key: m.key, name: m.display_name, value: m[metric] as number }))
    .sort((a, b) => b.value - a.value);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <p className="mb-2 text-sm font-semibold text-slate-700">{label}</p>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} margin={{ left: 0, right: 10, top: 8, bottom: 40 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-20} textAnchor="end" height={50} interval={0} />
          <YAxis domain={domain ?? [0, "auto"]} tick={{ fontSize: 11 }} />
          <Tooltip />
          <Bar dataKey="value" radius={[4, 4, 0, 0]}>
            {data.map((d) => (
              <Cell key={d.key} fill={d.key === bestKey ? "#059669" : "#94a3b8"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
