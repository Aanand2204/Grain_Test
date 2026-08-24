import { Route, Routes } from "react-router-dom";
import Navbar from "./components/Navbar";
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
          <Route path="*" element={<Dashboard />} />
        </Routes>
      </main>
    </div>
  );
}
