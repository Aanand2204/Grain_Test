import type { ModelInfo } from "../types";

interface Props {
  models: ModelInfo[];
  selected: string;
  onSelect: (key: string) => void;
  disabled?: boolean;
}

export default function ModelSelector({ models, selected, onSelect, disabled }: Props) {
  return (
    <div className="space-y-2">
      <p className="text-sm font-semibold text-slate-700">Choose model</p>
      <div className="space-y-2">
        {models.map((m) => (
          <label
            key={m.key}
            className={`flex cursor-pointer items-start gap-3 rounded-lg border p-3 transition-colors ${
              selected === m.key
                ? "border-emerald-400 bg-emerald-50"
                : "border-slate-200 bg-white hover:border-slate-300"
            } ${disabled ? "cursor-not-allowed opacity-60" : ""}`}
          >
            <input
              type="radio"
              name="model"
              value={m.key}
              checked={selected === m.key}
              onChange={() => onSelect(m.key)}
              disabled={disabled}
              className="mt-1 accent-emerald-600"
            />
            <div>
              <p className="text-sm font-medium text-slate-900">{m.display_name}</p>
              <p className="text-xs text-slate-500">
                {m.backbone} · {m.attention === "none" ? "no attention" : m.attention}
              </p>
            </div>
          </label>
        ))}
      </div>
    </div>
  );
}
