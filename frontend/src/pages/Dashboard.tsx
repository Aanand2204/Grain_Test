import { Link } from "react-router-dom";
import ErrorMessage from "../components/ErrorMessage";
import LoadingState from "../components/LoadingState";
import MetricCard from "../components/MetricCard";
import { useComparison, useDataset, useModels } from "../hooks/useApi";

export default function Dashboard() {
  const models = useModels();
  const dataset = useDataset();
  const comparison = useComparison();

  const loading = models.loading || dataset.loading || comparison.loading;
  const error = models.error || dataset.error || comparison.error;

  if (loading) return <LoadingState label="Loading dashboard..." />;
  if (error) return <ErrorMessage message={error} />;
  if (!models.data || !dataset.data || !comparison.data) return null;

  const bestKey = comparison.data.leaders.best_overall;
  const best = comparison.data.models.find((m) => m.key === bestKey);

  return (
    <div className="space-y-8">
      <section>
        <h1 className="text-3xl font-bold text-slate-900">🌾 GrainSense</h1>
        <p className="mt-2 max-w-2xl text-slate-600">
          An end-to-end grain &amp; pulse image classifier. Five attention-augmented CNN models
          (MobileNetV2 / Xception with CBAM, LE-CBAM and MSCA-CBAM) are served from a FastAPI
          backend with Grad-CAM explainability and MLflow experiment tracking.
        </p>
      </section>

      <section className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <MetricCard label="Classes" value={dataset.data.num_classes} />
        <MetricCard label="Training images" value={dataset.data.splits.train.toLocaleString()} />
        <MetricCard label="Models available" value={models.data.models.length} />
        <MetricCard label="Best model" value={best ? best.display_name : "—"} accent />
        <MetricCard
          label="Best accuracy"
          value={best ? `${best.accuracy.toFixed(2)}%` : "—"}
          accent
        />
      </section>

      <section className="grid gap-4 sm:grid-cols-3">
        <Link
          to="/dataset"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-emerald-300 hover:shadow"
        >
          <p className="text-lg font-semibold text-slate-900">Dataset →</p>
          <p className="mt-1 text-sm text-slate-500">
            Classes, splits, preprocessing and augmentation details.
          </p>
        </Link>
        <Link
          to="/evaluation"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-emerald-300 hover:shadow"
        >
          <p className="text-lg font-semibold text-slate-900">Evaluation →</p>
          <p className="mt-1 text-sm text-slate-500">
            Compare all five models: accuracy, F1, MCC, confusion matrices.
          </p>
        </Link>
        <Link
          to="/predict"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition hover:border-emerald-300 hover:shadow"
        >
          <p className="text-lg font-semibold text-slate-900">Prediction →</p>
          <p className="mt-1 text-sm text-slate-500">
            Upload a grain image and classify it with Grad-CAM explainability.
          </p>
        </Link>
      </section>
    </div>
  );
}
