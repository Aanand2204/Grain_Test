import { Route, Routes } from "react-router-dom";
import Navbar from "./components/Navbar";
import About from "./pages/About";
import Dashboard from "./pages/Dashboard";
import DatasetInfo from "./pages/DatasetInfo";
import Evaluation from "./pages/Evaluation";
import Prediction from "./pages/Prediction";

export default function App() {
  return (
    <div className="min-h-full">
      <Navbar />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/dataset" element={<DatasetInfo />} />
          <Route path="/evaluation" element={<Evaluation />} />
          <Route path="/predict" element={<Prediction />} />
          <Route path="/about" element={<About />} />
          <Route path="*" element={<Dashboard />} />
        </Routes>
      </main>
      <footer className="border-t border-slate-200 py-6 text-center text-xs text-slate-400">
        GrainSense · FastAPI + React · models served from Hugging Face
      </footer>
    </div>
  );
}
