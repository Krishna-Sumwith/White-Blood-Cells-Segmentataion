import logging
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from prometheus_fastapi_instrumentator import Instrumentator
from starlette.concurrency import run_in_threadpool

from deploy.inference import ONNXInference

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.ready = False
    try:
        app.state.model = ONNXInference()
    except Exception:
        logger.exception("Could not load the RF-DETR ONNX model")
    else:
        app.state.ready = True
        logger.info("RF-DETR ONNX providers: %s", app.state.model.session.get_providers())

    try:
        yield
    finally:
        app.state.ready = False
        app.state.model = None


app = FastAPI(
    title="RF-DETR ONNX Segmentation API",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.ready = False
Instrumentator(excluded_handlers=["/health", "/ready", "/metrics"]).instrument(app).expose(
    app, include_in_schema=False
)


@app.get("/")
def root():
    return {
        "message": "RF-DETR ONNX API is running."
    }


@app.post("/predict")
async def predict(request: Request, file: Annotated[UploadFile, File()]):
    if not request.app.state.ready:
        raise HTTPException(status_code=503, detail="Model is not ready.")

    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Invalid image.")

        image_np = np.frombuffer(
            image_bytes,
            np.uint8
        )

        image = cv2.imdecode(
            image_np,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid image."
            )

        predictions = await run_in_threadpool(request.app.state.model.predict, image)

        return {
            "num_detections": len(predictions),
            "predictions": predictions
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/ready")
async def ready(request: Request):
    if not request.app.state.ready:
        raise HTTPException(status_code=503, detail="Model is not ready.")
    return {"status": "ready"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False
    )
