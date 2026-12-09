from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import hashlib
import hmac
import os
import sys
import time
from urllib.parse import urlencode

import httpx

app = FastAPI(title="TensorTrade Status API", docs_url=None, redoc_url=None)

TESTNET_BASE_URL = "https://demo-fapi.binance.com"


def is_enabled(name: str) -> bool:
    return os.getenv(name, "false").strip().lower() in {"1", "true", "yes", "on"}


def testnet_configured() -> bool:
    return (
        os.getenv("TRADING_MODE", "").strip().lower() == "testnet"
        and bool(os.getenv("BINANCE_TESTNET_API_KEY"))
        and bool(os.getenv("BINANCE_TESTNET_API_SECRET"))
    )


def signed_testnet_get(path: str, params: dict | None = None) -> dict:
    if os.getenv("TRADING_MODE", "").strip().lower() != "testnet":
        raise HTTPException(status_code=403, detail="Binance access requires testnet mode")

    api_key = os.getenv("BINANCE_TESTNET_API_KEY")
    api_secret = os.getenv("BINANCE_TESTNET_API_SECRET")
    if not api_key or not api_secret:
        raise HTTPException(status_code=503, detail="Binance testnet credentials are not configured")

    request_params = dict(params or {})
    request_params["timestamp"] = int(time.time() * 1000)
    request_params["recvWindow"] = 5000
    query = urlencode(request_params)
    signature = hmac.new(api_secret.encode(), query.encode(), hashlib.sha256).hexdigest()

    try:
        with httpx.Client(base_url=TESTNET_BASE_URL, timeout=10.0) as client:
            response = client.get(
                f"{path}?{query}&signature={signature}",
                headers={"X-MBX-APIKEY": api_key},
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Binance testnet request failed: {type(exc).__name__}") from exc

    try:
        payload = response.json()
    except ValueError:
        raise HTTPException(status_code=502, detail="Binance testnet returned invalid JSON")

    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail={"binance_status": response.status_code, "binance_error": payload})
    return payload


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
        "orders_allowed": False,
        "trading_mode": os.getenv("TRADING_MODE", "disabled").strip().lower(),
        "binance_testnet_configured": testnet_configured(),
    })


@app.get("/testnet/ping")
def testnet_ping():
    if os.getenv("TRADING_MODE", "").strip().lower() != "testnet":
        raise HTTPException(status_code=403, detail="Binance access requires testnet mode")
    try:
        with httpx.Client(base_url=TESTNET_BASE_URL, timeout=10.0) as client:
            response = client.get("/fapi/v1/ping")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Binance testnet request failed: {type(exc).__name__}") from exc
    if response.status_code != 200:
        raise HTTPException(status_code=502, detail={"binance_status": response.status_code})
    return {"ok": True, "environment": "binance-usdm-futures-demo"}


@app.get("/testnet/account")
def testnet_account():
    account = signed_testnet_get("/fapi/v2/account")
    return {
        "environment": "binance-usdm-futures-demo",
        "canTrade": account.get("canTrade"),
        "totalWalletBalance": account.get("totalWalletBalance"),
        "availableBalance": account.get("availableBalance"),
    }


@app.get("/testnet/positions")
def testnet_positions():
    positions = signed_testnet_get("/fapi/v2/positionRisk")
    return {
        "environment": "binance-usdm-futures-demo",
        "positions": [
            {
                "symbol": position.get("symbol"),
                "positionSide": position.get("positionSide"),
                "positionAmt": position.get("positionAmt"),
                "entryPrice": position.get("entryPrice"),
                "unRealizedProfit": position.get("unRealizedProfit"),
                "liquidationPrice": position.get("liquidationPrice"),
                "leverage": position.get("leverage"),
            }
            for position in positions
        ],
    }
