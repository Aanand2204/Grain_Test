// Types mirroring the backend Pydantic schemas (app/schemas/*).

export interface ModelInfo {
  key: string;
  display_name: string;
  backbone: string;
  attention: string;
  input_size: number[];
  num_classes: number;
  gradcam_layer: string;
  loaded: boolean;
}

export interface ModelListResponse {
  models: ModelInfo[];
  class_names: string[];
}

export interface DatasetResponse {
  name: string;
  num_classes: number;
  class_names: string[];
  image_resolution: string;
  total_images: number;
  splits: Record<string, number>;
  images_per_class_train: number;
  preprocessing: string[];
  augmentation: string[];
  source_note: string;
}

export interface PerClassRow {
  class_name: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ModelEvaluation {
  key: string;
  display_name: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  kappa: number;
  mcc: number;
  loss: number | null;
  size_mb: number;
  params_m: number;
  latency_ms: number;
  per_class: PerClassRow[];
  macro_avg: Record<string, number>;
  weighted_avg: Record<string, number>;
  confusion_matrix_url: string;
}

export interface EvaluationResponse {
  models: ModelEvaluation[];
  loss_note: string;
}

export interface ComparisonModel {
  key: string;
  display_name: string;
  backbone: string;
  attention: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  kappa: number;
  mcc: number;
  loss: number | null;
  size_mb: number;
  params_m: number;
  latency_ms: number;
  composite_score: number;
  rank: number;
  confusion_matrix_url: string;
}

export interface ComparisonResponse {
  models: ComparisonModel[];
  leaders: Record<string, string>;
  ranking_method: string;
  ranking_metrics: string[];
  loss_note: string;
}

export interface GradCAMResult {
  available: boolean;
  layer: string | null;
  heatmap: string | null;
  overlay: string | null;
  reason: string | null;
}

export interface TopKItem {
  class_name: string;
  probability: number;
}

export interface PredictionResponse {
  model_key: string;
  model_display_name: string;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  top_k: TopKItem[];
  inference_time_ms: number;
  preprocessed_image: string;
  gradcam: GradCAMResult;
}

export interface ApiError {
  error: string;
  detail: string;
}
