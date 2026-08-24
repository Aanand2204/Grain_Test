import type { DatasetResponse } from "../types";
import MetricCard from "./MetricCard";

interface Props {
  dataset: DatasetResponse;
}

export default function DatasetOverview({ dataset }: Props) {
  return (
    <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
      <MetricCard label="Classes" value={dataset.num_classes} />
      <MetricCard label="Total images" value={dataset.total_images.toLocaleString()} />
      <MetricCard label="Resolution" value={dataset.image_resolution} />
      <MetricCard label="Train / Val / Test" value={`${dataset.splits.train} / ${dataset.splits.validation} / ${dataset.splits.test}`} />
    </div>
  );
}
