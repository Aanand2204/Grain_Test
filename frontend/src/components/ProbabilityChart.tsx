import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

interface Props {
  probabilities: Record<string, number>;
  highlight: string;
}

export default function ProbabilityChart({ probabilities, highlight }: Props) {
  const data = Object.entries(probabilities)
    .map(([name, p]) => ({ name, value: +(p * 100).toFixed(2) }))
    .sort((a, b) => b.value - a.value);

  return (
    <ResponsiveContainer width="100%" height={340}>
      <BarChart data={data} layout="vertical" margin={{ left: 20, right: 30, top: 4, bottom: 4 }}>
        <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 12 }} />
        <YAxis type="category" dataKey="name" width={90} tick={{ fontSize: 12 }} />
        <Tooltip formatter={(v: number) => `${v}%`} />
        <Bar dataKey="value" radius={[0, 4, 4, 0]}>
          {data.map((d) => (
            <Cell key={d.name} fill={d.name === highlight ? "#059669" : "#cbd5e1"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
