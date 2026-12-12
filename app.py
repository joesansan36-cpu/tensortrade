from decimal import Decimal, InvalidOperation
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import hashlib
import hmac
import os
import sys
import time
from urllib.parse import urlencode

import httpx

app = FastAPI(title="TensorTrade Status API", docs_url=None, redoc_url=None)

TESTNET_BASE_URL = "https://demo-fapi.binance.com"


class TestnetOrderRequest(BaseModel):
    quantity: Decimal = Field(gt=0, description="ETH quantity; must satisfy Binance testnet symbol filters")


def is_enabled(name: str) -> bool:
    return os.getenv(name, "false").strip().lower() in {"1", "true", "yes", "on"}


def ema(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    multiplier = 2 / (period + 1)
    result = [values[0]]
    for value in values[1:]:
        result.append((value * multiplier) + (result[-1] * (1 - multiplier)))
    return result


def rsi(values: list[float], period: int = 14) -> float | None:
    if len(values) <= period:
        return None
    gains = []
    losses = []
    for previous, current in zip(values[-(period + 1):-1], values[-period:]):
        change = current - previous
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))
    average_gain = sum(gains) / period
    average_loss = sum(losses) / period
    if average_loss == 0:
        return 100.0
    return 100 - (100 / (1 + (average_gain / average_loss)))


def paper_signal(values: list[float]) -> dict:
    if len(values) < 21:
        raise HTTPException(status_code=503, detail="Not enough ETHUSDT candles for paper analysis")

    ema_fast = ema(values, 9)
    ema_slow = ema(values, 21)
    current_rsi = rsi(values)
    fast = ema_fast[-1]
    slow = ema_slow[-1]

    if current_rsi is None:
        action = "HOLD"
    elif fast > slow and current_rsi > 50 and current_rsi < 70:
        action = "BUY"
    elif fast < slow and current_rsi < 50 and current_rsi > 30:
        action = "SELL"
    else:
        action = "HOLD"

    return {
        "action": action,
        "ema_fast": round(fast, 4),
        "ema_slow": round(slow, 4),
        "rsi_14": round(current_rsi, 2) if current_rsi is not None else None,
    }


def testnet_configured() -> bool:
    return (
        os.getenv("TRADING_MODE", "").strip().lower() == "testnet"
        and bool(os.getenv("BINANCE_TESTNET_API_KEY"))
        and bool(os.getenv("BINANCE_TESTNET_API_SECRET"))
    )


def signed_testnet_request(method: str, path: str, params: dict | None = None) -> dict:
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
            response = client.request(
                method,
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


def signed_testnet_get(path: str, params: dict | None = None) -> dict:
    return signed_testnet_request("GET", path, params)


def public_testnet_get(path: str, params: dict | None = None) -> dict:
    try:
        with httpx.Client(base_url=TESTNET_BASE_URL, timeout=10.0) as client:
            response = client.get(path, params=params)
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
    payload = public_testnet_get("/fapi/v1/ping")
    return {"ok": True, "environment": "binance-usdm-futures-demo"}


@app.get("/testnet/paper/signal")
def testnet_paper_signal():
    klines = public_testnet_get("/fapi/v1/klines", {
        "symbol": "ETHUSDT",
        "interval": "15m",
        "limit": 100,
    })
    try:
        closes = [float(candle[4]) for candle in klines]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Invalid ETHUSDT kline data") from exc
    if not closes:
        raise HTTPException(status_code=502, detail="Binance returned no ETHUSDT candles")

    signal = paper_signal(closes)
    return {
        "environment": "paper",
        "symbol": "ETHUSDT",
        "interval": "15m",
        "price": closes[-1],
        "order_submission": False,
        **signal,
    }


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


@app.post("/testnet/order")
def testnet_order(order: TestnetOrderRequest, x_order_token: str | None = Header(default=None)):
    # This route is deliberately disabled unless separately enabled in Render.
    if not is_enabled("ENABLE_TESTNET_ORDERS"):
        raise HTTPException(status_code=403, detail="Testnet order submission is disabled")
    if os.getenv("TRADING_MODE", "").strip().lower() != "testnet":
        raise HTTPException(status_code=403, detail="Orders are restricted to testnet mode")
    if not is_enabled("DEMO_MODE") or is_enabled("LIVE_TRADING") or is_enabled("EMERGENCY_STOP"):
        raise HTTPException(status_code=403, detail="Order safety guards prevent submission")

    expected_token = os.getenv("TESTNET_ORDER_TOKEN")
    if not expected_token or not x_order_token or not hmac.compare_digest(x_order_token, expected_token):
        raise HTTPException(status_code=401, detail="Valid X-Order-Token header required")

    try:
        max_quantity = Decimal(os.getenv("TESTNET_MAX_ETH_QTY", "0.01"))
        max_notional = Decimal(os.getenv("TESTNET_MAX_ORDER_NOTIONAL_USDT", "25"))
    except InvalidOperation as exc:
        raise HTTPException(status_code=503, detail="Testnet order limits are invalid") from exc
    if max_quantity <= 0 or max_notional <= 0 or order.quantity > max_quantity:
        raise HTTPException(status_code=400, detail="Quantity exceeds configured positive testnet limits")

    # Fixed ETHUSDT BUY MARKET only; symbol and side cannot be supplied by the caller.
    exchange_info = public_testnet_get("/fapi/v1/exchangeInfo")
    symbol_info = next((item for item in exchange_info.get("symbols", []) if item.get("symbol") == "ETHUSDT"), None)
    if not symbol_info or symbol_info.get("status") != "TRADING":
        raise HTTPException(status_code=503, detail="ETHUSDT is not currently tradable on testnet")

    filters = {item.get("filterType"): item for item in symbol_info.get("filters", [])}
    lot_filter = filters.get("MARKET_LOT_SIZE") or filters.get("LOT_SIZE")
    if not lot_filter:
        raise HTTPException(status_code=502, detail="Binance did not provide ETHUSDT quantity filters")
    try:
        min_qty = Decimal(lot_filter["minQty"])
        step_size = Decimal(lot_filter["stepSize"])
        price_payload = public_testnet_get("/fapi/v1/ticker/price", {"symbol": "ETHUSDT"})
        current_price = Decimal(price_payload["price"])
    except (KeyError, InvalidOperation, TypeError) as exc:
        raise HTTPException(status_code=502, detail="Invalid ETHUSDT market filter or price data") from exc

    if order.quantity < min_qty or step_size <= 0 or order.quantity % step_size != 0:
        raise HTTPException(status_code=400, detail={"error": "Quantity does not meet Binance market lot filters", "minimum_quantity": str(min_qty), "step_size": str(step_size)})
    estimated_notional = order.quantity * current_price
    if estimated_notional > max_notional:
        raise HTTPException(status_code=400, detail={"error": "Order exceeds configured notional cap", "estimated_notional_usdt": str(estimated_notional), "maximum_notional_usdt": str(max_notional)})

    result = signed_testnet_request("POST", "/fapi/v1/order", {
        "symbol": "ETHUSDT",
        "side": "BUY",
        "type": "MARKET",
        "quantity": format(order.quantity, "f"),
        "newOrderRespType": "RESULT",
    })
    return {
        "environment": "binance-usdm-futures-demo",
        "symbol": result.get("symbol"),
        "side": result.get("side"),
        "type": result.get("type"),
        "status": result.get("status"),
        "executedQty": result.get("executedQty"),
        "avgPrice": result.get("avgPrice"),
        "orderId": result.get("orderId"),
    }
