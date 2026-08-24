import { useEffect, useMemo, useState } from "react";
import ErrorMessage from "../components/ErrorMessage";
import GradCAMViewer from "../components/GradCAMViewer";
import ImagePreview from "../components/ImagePreview";
import ImageUploader from "../components/ImageUploader";
import LoadingState from "../components/LoadingState";
import ModelSelector from "../components/ModelSelector";
import PredictionCard from "../components/PredictionCard";
import ProbabilityChart from "../components/ProbabilityChart";
import { useModels } from "../hooks/useApi";
import { predict } from "../services/api";
import type { PredictionResponse } from "../types";

export default function Prediction() {
  const { data: modelData, loading: modelsLoading, error: modelsError } = useModels();
  const [selected, setSelected] = useState<string>("");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Default the selected model to the first available one.
  useEffect(() => {
    if (modelData && !selected && modelData.models.length) {
      setSelected(modelData.models[0].key);
    }
  }, [modelData, selected]);

  // Object URL for the chosen file preview (revoked on change).
  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const canPredict = useMemo(() => !!file && !!selected && !predicting, [file, selected, predicting]);

  const handlePredict = async () => {
    if (!file || !selected) return;
    setPredicting(true);
    setError(null);
    setResult(null);
    try {
      const res = await predict(file, selected, true);
      setResult(res);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPredicting(false);
    }
  };

  if (modelsLoading) return <LoadingState label="Loading models..." />;
  if (modelsError) return <ErrorMessage message={modelsError} />;
  if (!modelData) return null;

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-slate-900">Prediction</h1>
        <p className="mt-1 text-sm text-slate-600">
          Select a model, upload a grain image, and classify it with Grad-CAM explainability.
        </p>
      </header>

      <div className="grid gap-6 lg:grid-cols-[320px_1fr]">
        {/* Sidebar */}
        <aside className="space-y-4">
          <ModelSelector
            models={modelData.models}
            selected={selected}
            onSelect={setSelected}
            disabled={predicting}
          />
        </aside>

        {/* Main */}
        <main className="space-y-6">
          <ImageUploader onSelect={setFile} disabled={predicting} />

          {previewUrl && (
            <div className="grid grid-cols-2 items-end gap-4 sm:grid-cols-[200px_1fr]">
              <ImagePreview src={previewUrl} label="Selected image" />
              <button
                onClick={handlePredict}
                disabled={!canPredict}
                className="h-11 rounded-lg bg-emerald-600 px-6 font-semibold text-white transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {predicting ? "Classifying..." : "Run prediction"}
              </button>
            </div>
          )}

          {predicting && <LoadingState label="Running inference + Grad-CAM..." />}
          {error && <ErrorMessage message={error} />}

          {result && !predicting && (
            <div className="space-y-6">
              <PredictionCard result={result} />

              <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                <h2 className="mb-3 font-semibold text-slate-800">Grad-CAM explainability</h2>
                <GradCAMViewer original={result.preprocessed_image} gradcam={result.gradcam} />
              </section>

              <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                <h2 className="mb-3 font-semibold text-slate-800">Class probabilities</h2>
                <ProbabilityChart
                  probabilities={result.probabilities}
                  highlight={result.predicted_class}
                />
              </section>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
