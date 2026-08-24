import type { GradCAMResult } from "../types";
import ImagePreview from "./ImagePreview";

interface Props {
  original: string; // base64 preprocessed image (data URI)
  gradcam: GradCAMResult;
}

export default function GradCAMViewer({ original, gradcam }: Props) {
  if (!gradcam.available) {
    return (
      <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-700">
        Grad-CAM unavailable: {gradcam.reason ?? "unknown reason"}
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <ImagePreview src={original} label="Original (preprocessed)" />
        {gradcam.heatmap && <ImagePreview src={gradcam.heatmap} label="Grad-CAM heatmap" />}
        {gradcam.overlay && <ImagePreview src={gradcam.overlay} label="Attention overlay" />}
      </div>
      <p className="text-xs text-slate-500">
        Highlighted regions indicate areas that contributed most strongly to the model's
        prediction (layer <code className="rounded bg-slate-100 px-1">{gradcam.layer}</code>). This
        is an explanation of where the model looked — it does not by itself prove the prediction is
        correct.
      </p>
    </div>
  );
}
