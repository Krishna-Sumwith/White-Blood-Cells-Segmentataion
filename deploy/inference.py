import logging
import os
from pathlib import Path

import onnxruntime as ort
from prometheus_client import Counter, Histogram

from deploy.utils import postprocess, preprocess_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "ONNX_model.onnx"

logger = logging.getLogger("uvicorn.error")
INFERENCE_DURATION = Histogram(
    "rfdetr_inference_duration_seconds",
    "Time spent in ONNX Runtime session.run.",
)
DETECTIONS = Counter(
    "rfdetr_detections_total",
    "Detections returned by RF-DETR by predicted class.",
    ["class_id"],
)


def execution_providers():
    cpu = "CPUExecutionProvider"
    cuda = "CUDAExecutionProvider"
    tensorrt = "TensorrtExecutionProvider"
    provider = os.getenv("ORT_PROVIDER", cpu)
    available = ort.get_available_providers()

    if provider not in available:
        logger.warning("ONNX provider %s is unavailable. Using an available fallback.", provider)

    preferences = [provider]
    if provider == tensorrt:
        preferences.append(cuda)
    if provider != cpu:
        preferences.append(cpu)
    return [candidate for candidate in preferences if candidate in available]


class ONNXInference:

    def __init__(self):

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.getenv("ORT_INTRA_OP_NUM_THREADS", "0"))
        self.session = ort.InferenceSession(
            MODEL_PATH,
            sess_options=options,
            providers=execution_providers()
        )

        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image):

        input_tensor, original_size = preprocess_image(image)

        inputs = {self.input_name: input_tensor}
        with INFERENCE_DURATION.time():
            outputs = self.session.run(None, inputs)

        predictions = postprocess(
            outputs[0],   # boxes
            outputs[1],   # logits
            outputs[2],   # masks
            original_size
        )

        for prediction in predictions:
            DETECTIONS.labels(class_id=prediction["class_id"]).inc()
        return predictions
