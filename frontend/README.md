# GrainSense Frontend (React + Vite + TypeScript + Tailwind)

Single-page app that talks to the FastAPI backend over REST. It never loads
TensorFlow and never sees the Hugging Face token — it only renders JSON and
base64 images the backend returns.

## Stack

- React 18 + TypeScript, Vite 5
- Tailwind CSS v4 (`@tailwindcss/vite`)
- Recharts (probability + comparison charts)
- react-router-dom (5 pages)

## Layout

```
src/
├── main.tsx / App.tsx        # entry + routing/layout
├── pages/                    # Dashboard, DatasetInfo, Evaluation, Prediction, About
├── components/               # Navbar, ModelSelector, ImageUploader, PredictionCard,
│                             #   ProbabilityChart, GradCAMViewer, ComparisonChart,
│                             #   ModelComparisonTable, MetricCard, ImagePreview, ...
├── services/api.ts           # the only place that calls fetch()
├── hooks/                    # useAsync + typed data hooks
└── types/index.ts            # types mirroring the backend schemas
```

## Setup & run

```bash
cd frontend
npm install
# API base URL (defaults to http://localhost:8000/api). Set in .env:
#   VITE_API_BASE_URL=http://localhost:8000/api
npm run dev        # http://localhost:5173
```

## Build / typecheck

```bash
npm run build      # tsc -b && vite build  (fails on any TS error)
npm run preview    # serve the production build locally
```

## Pages

| Route | Page | Backend endpoints used |
|---|---|---|
| `/` | Dashboard | `/models`, `/dataset`, `/model-comparison` |
| `/dataset` | Dataset Information | `/dataset` |
| `/evaluation` | Evaluation & comparison | `/evaluation`, `/model-comparison`, `/static/*` |
| `/predict` | Prediction | `/models`, `/predict` |
| `/about` | About | — |
