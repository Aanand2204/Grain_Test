import DatasetOverview from "../components/DatasetOverview";
import ErrorMessage from "../components/ErrorMessage";
import LoadingState from "../components/LoadingState";
import { useDataset } from "../hooks/useApi";

export default function DatasetInfo() {
  const { data, loading, error } = useDataset();
  if (loading) return <LoadingState label="Loading dataset info..." />;
  if (error) return <ErrorMessage message={error} />;
  if (!data) return null;

  return (
    <div className="space-y-8">
      <header>
        <h1 className="text-2xl font-bold text-slate-900">Dataset Information</h1>
        <p className="mt-1 text-slate-600">{data.name}</p>
      </header>

      <DatasetOverview dataset={data} />

      <section className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 font-semibold text-slate-800">Classes ({data.num_classes})</h2>
          <div className="flex flex-wrap gap-2">
            {data.class_names.map((c) => (
              <span key={c} className="rounded-full bg-slate-100 px-3 py-1 text-sm text-slate-700">
                {c.replace(/_/g, " ")}
              </span>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 font-semibold text-slate-800">Splits</h2>
          <ul className="space-y-1 text-sm text-slate-700">
            {Object.entries(data.splits).map(([k, v]) => (
              <li key={k} className="flex justify-between">
                <span className="capitalize">{k}</span>
                <span className="font-medium tabular-nums">{v.toLocaleString()} images</span>
              </li>
            ))}
            <li className="flex justify-between border-t border-slate-100 pt-1 text-slate-500">
              <span>Per class (train)</span>
              <span className="tabular-nums">{data.images_per_class_train}</span>
            </li>
          </ul>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 font-semibold text-slate-800">Preprocessing</h2>
          <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">
            {data.preprocessing.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 font-semibold text-slate-800">Augmentation</h2>
          <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">
            {data.augmentation.map((a) => (
              <li key={a}>{a}</li>
            ))}
          </ul>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="mb-2 font-semibold text-slate-800">Source</h2>
        <p className="text-sm text-slate-600">{data.source_note}</p>
      </section>
    </div>
  );
}
