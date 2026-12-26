from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.main import app
from deploy import inference

SAMPLE_IMAGE = Path(__file__).resolve().parents[1] / "sample predictions" / "wbc_prediction-1.jpg"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_ready(client):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_metrics(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    families = {family.name: family.type for family in text_string_to_metric_families(response.text)}
    assert families["rfdetr_inference_duration_seconds"] == "histogram"
    assert families["rfdetr_detections"] == "counter"


def metric_samples(client, name):
    return {
        tuple(sorted(sample.labels.items())): sample.value
        for family in text_string_to_metric_families(client.get("/metrics").text)
        for sample in family.samples
        if sample.name == name
    }


def test_predict(client):
    inference_count = "rfdetr_inference_duration_seconds_count"
    detections = "rfdetr_detections_total"
    before = metric_samples(client, inference_count)[()]
    detections_before = metric_samples(client, detections)

    with SAMPLE_IMAGE.open("rb") as image:
        response = client.post("/predict", files={"file": (SAMPLE_IMAGE.name, image, "image/jpeg")})

    assert response.status_code == 200
    result = response.json()
    assert result["num_detections"] == len(result["predictions"]) > 0
    assert metric_samples(client, inference_count)[()] == before + 1
    detections_after = metric_samples(client, detections)
    expected_counts = {}
    for prediction in result["predictions"]:
        assert {"class_id", "score", "bbox", "mask"} == prediction.keys()
        labels = (("class_id", str(prediction["class_id"])),)
        expected_counts[labels] = expected_counts.get(labels, 0) + 1
    for labels, count in expected_counts.items():
        assert detections_after[labels] == detections_before.get(labels, 0) + count


@pytest.mark.parametrize("payload", [b"", b"not an image"])
def test_invalid_image(client, payload):
    response = client.post("/predict", files={"file": ("invalid.jpg", payload, "image/jpeg")})
    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid image."}


def test_model_load_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(inference, "MODEL_PATH", tmp_path / "missing.onnx")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", files={"file": ("image.jpg", b"data")}).status_code == 503
