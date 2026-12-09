from fastapi import FastAPI
from fastapi.responses import JSONResponse
import os
import sys

app = FastAPI(title="TensorTrade Status API", docs_url=None, redoc_url=None)


def is_enabled(name: str) -> bool:
    return os.getenv(name, "false").strip().lower() in {"1", "true", "yes", "on"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/status")
def status():
    live = is_enabled("LIVE_TRADING")
    demo = is_enabled("DEMO_MODE")

    tensorflow_version = None
    tensorflow_error = None
    try:
        import tensorflow as tf
        tensorflow_version = tf.__version__
    except Exception as exc:
        tensorflow_error = type(exc).__name__

    return JSONResponse({
        "application": "tensortrade",
        "python": sys.version.split()[0],
        "tensorflow": tensorflow_version,
        "tensorflow_error": tensorflow_error,
        "live_trading": live,
        "demo_mode": demo,
        "orders_allowed": live and not demo,
    })
