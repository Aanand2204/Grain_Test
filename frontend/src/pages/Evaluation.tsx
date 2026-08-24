import { useState } from "react";
import ComparisonChart from "../components/ComparisonChart";
import ErrorMessage from "../components/ErrorMessage";
import LoadingState from "../components/LoadingState";
import MetricCard from "../components/MetricCard";
import ModelComparisonTable from "../components/ModelComparisonTable";
import { useComparison, useEvaluation } from "../hooks/useApi";
import { resolveAssetUrl } from "../services/api";

export default function Evaluation() {
  const comparison = useComparison();
  const evaluation = useEvaluation();
  const [activeCm, setActiveCm] = useState<string | null>(null);

  if (comparison.loading || evaluation.loading) return <LoadingState label="Loading evaluation..." />;
  if (comparison.error) return <ErrorMessage message={comparison.error} />;
  if (evaluation.error) return <ErrorMessage message={evaluation.error} />;
  if (!comparison.data || !evaluation.data) return null;

  const { models, leaders, ranking_method, loss_note } = comparison.data;
  const bestKey = leaders.best_overall;
  const cmUrl = activeCm ?? evaluation.data.models[0].confusion_matrix_url;

  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-2xl font-bold text-slate-900">Evaluation &amp; Model Comparison</h1>
        <p className="mt-1 text-sm text-slate-600">
          Metrics transcribed from the training notebook — not recomputed. {loss_note}
        </p>
      </header>

      <section className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricCard label="Best overall" value={models.find((m) => m.key === bestKey)?.display_name ?? "—"} accent />
        <MetricCard label="Best accuracy" value={`${Math.max(...models.map((m) => m.accuracy)).toFixed(2)}%`} />
        <MetricCard label="Best F1" value={`${Math.max(...models.map((m) => m.f1)).toFixed(0)}%`} />
        <MetricCard label="Best MCC" value={Math.max(...models.map((m) => m.mcc)).toFixed(4)} />
      </section>

      <section className="space-y-2">
        <h2 className="font-semibold text-slate-800">Comparison table</h2>
        <ModelComparisonTable models={models} bestKey={bestKey} />
        <p className="text-xs text-slate-500">Ranking: {ranking_method}</p>
      </section>

      <section className="grid gap-4 lg:grid-cols-2">
        <ComparisonChart models={models} metric="accuracy" label="Accuracy (%)" domain={[80, 100]} bestKey={bestKey} />
        <ComparisonChart models={models} metric="f1" label="F1 (%)" domain={[80, 100]} bestKey={bestKey} />
        <ComparisonChart models={models} metric="mcc" label="MCC" domain={[0.8, 1]} bestKey={bestKey} />
        <ComparisonChart models={models} metric="precision" label="Precision (%)" domain={[80, 100]} bestKey={bestKey} />
      </section>

      <section className="space-y-3">
        <h2 className="font-semibold text-slate-800">Confusion matrices</h2>
        <div className="flex flex-wrap gap-2">
          {evaluation.data.models.map((m) => (
            <button
              key={m.key}
              onClick={() => setActiveCm(m.confusion_matrix_url)}
              className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
                cmUrl === m.confusion_matrix_url
                  ? "bg-emerald-100 text-emerald-800"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              {m.display_name}
            </button>
          ))}
        </div>
        <img
          src={resolveAssetUrl(cmUrl)}
          alt="Confusion matrix"
          className="max-w-xl rounded-lg border border-slate-200 bg-white p-2"
        />
      </section>
    </div>
  );
}
