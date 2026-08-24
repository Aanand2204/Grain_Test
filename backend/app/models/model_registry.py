"""Centralized model registry — the single source of truth for model identity.

Every value here is derived from the training notebook (Grain_Classifier_2_1.ipynb)
and the existing project, NOT invented:

- filenames / hf_repo: the five checkpoints hosted in the public HF repo
  `vaidehibh/grain_classifier` (verified via the HF API).
- input_size / class ordering: from the notebook's data pipeline
  (image_dataset_from_directory, 224x224, alphabetical class folders).
- backbone / attention: from the notebook's execute_pipeline() calls.
- gradcam_layer: the final multi-channel conv feature map of each backbone
  (MobileNetV2 -> "Conv_1"; Xception -> "block14_sepconv2_act"). The attention
  blocks append 1-channel spatial-conv layers, which are poor Grad-CAM targets,
  so we pin the backbone's last conv instead of blindly taking the last Conv2D.
  Automatic discovery (ml/gradcam.find_last_conv_layer) is used as a fallback.
"""

from dataclasses import dataclass, field

# Alphabetical class order produced by tf.keras.utils.image_dataset_from_directory
# in the notebook (verified against the recorded run output).
CLASS_NAMES: list[str] = [
    "chaana_dal",
    "chole",
    "harbara",
    "masur_dal",
    "matki",
    "moong",
    "peanut",
    "rice",
    "tur_dal",
    "wheat",
]
NUM_CLASSES: int = len(CLASS_NAMES)
INPUT_SIZE: tuple[int, int] = (224, 224)


@dataclass(frozen=True)
class ModelSpec:
    key: str                     # URL-safe id used by the API
    display_name: str            # human-readable label for the UI
    filename: str                # exact file name inside the HF repo
    backbone: str                # "MobileNetV2" | "Xception"
    attention: str               # "none" | "CBAM" | "LE-CBAM" | "MSCA-CBAM"
    gradcam_layer: str           # preferred Grad-CAM target layer name
    class_names: list[str] = field(default_factory=lambda: CLASS_NAMES)
    input_size: tuple[int, int] = INPUT_SIZE

    @property
    def cm_image(self) -> str:
        """Confusion-matrix static image filename (from the notebook outputs)."""
        stem = self.filename.replace(" (1)", "").replace(".keras", "").replace("best_", "")
        return f"cm_{stem}.png"


_MOBILENET_GRADCAM_LAYER = "Conv_1"              # MobileNetV2 final conv, 7x7x1280
_XCEPTION_GRADCAM_LAYER = "block14_sepconv2_act"  # Xception final sepconv act, 10x10x2048


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec(
        key="mobilenetv2",
        display_name="MobileNetV2 (Baseline)",
        filename="best_MobileNetV2 (1).keras",
        backbone="MobileNetV2",
        attention="none",
        gradcam_layer=_MOBILENET_GRADCAM_LAYER,
    ),
    ModelSpec(
        key="cbam_mobilenetv2",
        display_name="CBAM + MobileNetV2",
        filename="best_CBAM_MobileNetV2 (1).keras",
        backbone="MobileNetV2",
        attention="CBAM",
        gradcam_layer=_MOBILENET_GRADCAM_LAYER,
    ),
    ModelSpec(
        key="lecbam_mobilenetv2",
        display_name="LE-CBAM + MobileNetV2",
        filename="best_LE-CBAM_MobileNetV2 (1).keras",
        backbone="MobileNetV2",
        attention="LE-CBAM",
        gradcam_layer=_MOBILENET_GRADCAM_LAYER,
    ),
    ModelSpec(
        key="mscacbam_mobilenetv2",
        display_name="MSCA-CBAM + MobileNetV2",
        filename="best_MSCA-CBAM_MobileNetV2 (1).keras",
        backbone="MobileNetV2",
        attention="MSCA-CBAM",
        gradcam_layer=_MOBILENET_GRADCAM_LAYER,
    ),
    ModelSpec(
        key="mscacbam_xception",
        display_name="MSCA-CBAM + Xception",
        filename="best_MSCA-CBAM_Xception (1).keras",
        backbone="Xception",
        attention="MSCA-CBAM",
        gradcam_layer=_XCEPTION_GRADCAM_LAYER,
    ),
]

MODEL_REGISTRY: dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_SPECS}


def get_model_spec(key: str) -> ModelSpec | None:
    return MODEL_REGISTRY.get(key)
