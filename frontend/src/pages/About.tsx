export default function About() {
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-slate-900">About GrainSense</h1>
      </header>

      <section className="prose max-w-none rounded-xl border border-slate-200 bg-white p-6 text-sm leading-relaxed text-slate-700 shadow-sm">
        <p>
          GrainSense classifies grain &amp; pulse images into 10 classes using CNN backbones
          (MobileNetV2 and Xception) augmented with attention mechanisms — CBAM, LE-CBAM and
          MSCA-CBAM. It began as a training notebook, then a Streamlit app, and is now a full-stack
          application with a clear separation of concerns.
        </p>

        <h2 className="mt-4 font-semibold text-slate-900">Architecture</h2>
        <ul className="list-disc pl-5">
          <li><strong>Frontend</strong> — React + Vite + TypeScript + Tailwind (this app). It never loads TensorFlow; it only calls the backend REST API.</li>
          <li><strong>Backend</strong> — FastAPI owns model loading, preprocessing, prediction, Grad-CAM, evaluation and MLflow tracking.</li>
          <li><strong>Models</strong> — five Keras checkpoints hosted on Hugging Face, downloaded lazily and cached server-side. The HF token never reaches the browser.</li>
          <li><strong>Explainability</strong> — Grad-CAM highlights the image regions that most influenced each prediction.</li>
          <li><strong>MLflow</strong> — tracks the model comparison and (optionally) inference events; it is best-effort and never blocks a prediction.</li>
        </ul>

        <h2 className="mt-4 font-semibold text-slate-900">Data provenance</h2>
        <p>
          Preprocessing (224×224, rescale to [0,1], no inference-time augmentation), class ordering,
          and all evaluation metrics are taken directly from the source training notebook. Test-set
          loss and training/validation curves were not saved during training and are reported as
          "Not available in the source notebook" rather than estimated.
        </p>
      </section>
    </div>
  );
}
