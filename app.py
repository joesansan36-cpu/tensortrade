from decimal import Decimal, InvalidOperation
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import hashlib
import hmac
import math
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


def sma(values: list[float], period: int) -> list[float]:
    if len(values) < period:
        return []
    return [
        sum(values[index - period:index]) / period
        for index in range(period, len(values) + 1)
    ]


def atr(highs: list[float], lows: list[float], closes: list[float], period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    true_ranges = []
    for index in range(1, len(closes)):
        true_ranges.append(max(
            highs[index] - lows[index],
            abs(highs[index] - closes[index - 1]),
            abs(lows[index] - closes[index - 1]),
        ))
    return sum(true_ranges[-period:]) / period


def adx(highs: list[float], lows: list[float], closes: list[float], period: int = 28) -> float | None:
    if len(closes) < period + 1:
        return None

    positive_moves = []
    negative_moves = []
    true_ranges = []
    for index in range(1, len(closes)):
        up_move = highs[index] - highs[index - 1]
        down_move = lows[index - 1] - lows[index]
        positive_moves.append(up_move if up_move > down_move and up_move > 0 else 0)
        negative_moves.append(down_move if down_move > up_move and down_move > 0 else 0)
        true_ranges.append(max(
            highs[index] - lows[index],
            abs(highs[index] - closes[index - 1]),
            abs(lows[index] - closes[index - 1]),
        ))

    if not true_ranges:
        return None

    positive_smooth = sum(positive_moves[-period:])
    negative_smooth = sum(negative_moves[-period:])
    range_smooth = sum(true_ranges[-period:])
    if range_smooth == 0:
        return 0.0

    positive_index = 100 * positive_smooth / range_smooth
    negative_index = 100 * negative_smooth / range_smooth
    directional_index = abs(positive_index - negative_index)
    directional_sum = positive_index + negative_index
    return directional_index * 100 / directional_sum if directional_sum else 0.0


def paper_signal(
    values: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    h1_values: list[float] | None = None,
) -> dict:
    if len(values) < 21:
        raise HTTPException(status_code=503, detail="Not enough ETHUSDT candles for paper analysis")

    ema_fast = ema(values, 9)
    ema_slow = ema(values, 21)
    current_rsi = rsi(values)
    fast = ema_fast[-1]
    slow = ema_slow[-1]

    current_adx = None
    current_atr = None
    if highs is not None and lows is not None:
        current_adx = adx(highs, lows, values)
        current_atr = atr(highs, lows, values)

    h1_confirmed = None
    h1_sma = None
    h1_slope_pct = None
    h1_filter_applied = False
    if h1_values is not None and len(h1_values) >= 210:
        h1_sma_values = sma(h1_values, 188)
        h1_sma = h1_sma_values[-1]
        h1_slope = h1_sma_values[-1] - h1_sma_values[-23]
        h1_slope_pct = 100 * h1_slope / h1_sma_values[-23]
        h1_confirmed = h1_values[-1] > h1_sma
        h1_filter_applied = True

    trend_confirmed = True
    if h1_confirmed is not None:
        trend_confirmed = (
            h1_confirmed and h1_slope_pct is not None and h1_slope_pct > 0.25
        ) or (
            not h1_confirmed and h1_slope_pct is not None and h1_slope_pct < -0.25
        )

    adx_confirmed = current_adx is None or 12 <= current_adx <= 32

    if current_rsi is None or not adx_confirmed or not trend_confirmed:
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
        "adx_28": round(current_adx, 2) if current_adx is not None else None,
        "atr_14": round(current_atr, 4) if current_atr is not None else None,
        "h1_sma_188": round(h1_sma, 4) if h1_sma is not None else None,
        "h1_slope_pct": round(h1_slope_pct, 4) if h1_slope_pct is not None else None,
        "filters": {
            "adx_12_to_32": adx_confirmed,
            "h1_filter_applied": h1_filter_applied,
            "h1_ma_slope_confirmed": trend_confirmed,
        },
        "risk_limits": {
            "max_risk_per_trade_pct": 1.0,
            "max_daily_loss_pct": 4.0,
            "max_total_drawdown_pct": 20.0,
            "grid_enabled": False,
            "martingale_enabled": False,
            "hedging_enabled": False,
        },
    }


def paper_backtest(
    opens_15m: list[float],
    closes_15m: list[float],
    highs_15m: list[float],
    lows_15m: list[float],
    timestamps_15m: list[int],
    closes_1h: list[float],
    timestamps_1h: list[int],
    initial_equity: float = 1000.0,
    commission_rate: float = 0.0004,
) -> dict:
    equity = initial_equity
    peak_equity = initial_equity
    max_drawdown_pct = 0.0
    position = 0
    entry_price = 0.0
    trades = []

    h1_by_time = dict(zip(timestamps_1h, closes_1h))
    h1_times = sorted(h1_by_time)

    for index in range(210, len(closes_15m) - 1):
        timestamp = timestamps_15m[index]
        h1_snapshot = [
            h1_by_time[h1_time]
            for h1_time in h1_times
            if h1_time + 3_600_000 <= timestamp
        ][-250:]
        if len(h1_snapshot) < 210:
            continue

        signal = paper_signal(
            closes_15m[max(0, index - 100):index],
            highs_15m[max(0, index - 100):index],
            lows_15m[max(0, index - 100):index],
            h1_snapshot,
        )["action"]
        price = opens_15m[index]

        if signal in {"BUY", "SELL"}:
            target_position = 1 if signal == "BUY" else -1
            if position != target_position:
                if position != 0:
                    gross_return = (price - entry_price) * position
                    equity *= 1 + gross_return / entry_price
                    equity *= 1 - commission_rate
                    trades[-1].update({
                        "close_time": timestamp,
                        "exit_price": round(price, 4),
                        "net_return_pct": round(
                            100 * ((1 + gross_return / entry_price) * (1 - commission_rate) ** 2 - 1),
                            3,
                        ),
                    })
                entry_price = price
                position = target_position
                trades.append({
                    "open_time": timestamp,
                    "position": "LONG" if position == 1 else "SHORT",
                    "price": round(price, 4),
                })
                equity *= 1 - commission_rate

        marked_equity = equity
        if position != 0:
            marked_return = (price - entry_price) * position / entry_price
            marked_equity = equity * (1 + marked_return)
        peak_equity = max(peak_equity, marked_equity)
        drawdown_pct = 100 * (peak_equity - marked_equity) / peak_equity
        max_drawdown_pct = max(max_drawdown_pct, drawdown_pct)

    final_price = closes_15m[-1]
    if position != 0:
        gross_return = (final_price - entry_price) * position
        marked_equity = equity * (1 + gross_return / entry_price)
        peak_equity = max(peak_equity, marked_equity)
        drawdown_pct = 100 * (peak_equity - marked_equity) / peak_equity
        max_drawdown_pct = max(max_drawdown_pct, drawdown_pct)
        equity *= 1 + gross_return / entry_price
        equity *= 1 - commission_rate
        trades[-1].update({
            "close_time": timestamps_15m[-1],
            "exit_price": round(final_price, 4),
            "net_return_pct": round(
                100 * ((1 + gross_return / entry_price) * (1 - commission_rate) ** 2 - 1),
                3,
            ),
        })

    buy_hold_equity = initial_equity * final_price / closes_15m[210]
    return {
        "initial_equity_usdt": round(initial_equity, 2),
        "final_equity_usdt": round(equity, 2),
        "net_return_pct": round(100 * (equity / initial_equity - 1), 2),
        "buy_hold_return_pct": round(100 * (buy_hold_equity / initial_equity - 1), 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "trade_count": len(trades),
        "position_at_end": "FLAT",
        "final_position_liquidated_for_backtest": position != 0,
        "commission_rate_per_side": commission_rate,
        "position_sizing": "100% of simulated equity, unleveraged",
        "stop_loss_and_daily_loss_limit_applied": False,
        "trades": trades[-20:],
        "order_submission": False,
    }


def sigmoid(value: float) -> float:
    if value >= 0:
        exponent = math.exp(-value)
        return 1 / (1 + exponent)
    exponent = math.exp(value)
    return exponent / (1 + exponent)


def ai_features(
    closes: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
) -> list[float] | None:
    if len(closes) < 22:
        return None

    ema_fast = ema(closes, 9)
    ema_slow = ema(closes, 21)
    current_rsi = rsi(closes)
    adx_value = None
    if highs is not None and lows is not None:
        adx_value = adx(highs, lows, closes)

    return [
        100 * (closes[-1] / closes[-2] - 1),
        100 * (closes[-1] / closes[-5] - 1),
        100 * (ema_fast[-1] / ema_slow[-1] - 1),
        (current_rsi - 50) if current_rsi is not None else 0,
        (adx_value - 22) if adx_value is not None else 0,
    ]


def train_direction_model(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    epochs: int = 200,
) -> dict:
    samples = []
    labels = []
    for index in range(21, len(closes) - 1):
        features = ai_features(
            closes[max(0, index - 100):index + 1],
            highs[max(0, index - 100):index + 1],
            lows[max(0, index - 100):index + 1],
        )
        if features is not None:
            samples.append(features)
            labels.append(1 if closes[index + 1] > closes[index] else 0)

    if len(samples) < 30:
        return {
            "weights": [0.0] * 5,
            "means": [0.0] * 5,
            "stds": [1.0] * 5,
            "training_samples": len(samples),
        }

    means = [sum(row[column] for row in samples) / len(samples) for column in range(5)]
    stds = [
        max(
            math.sqrt(sum((row[column] - means[column]) ** 2 for row in samples) / len(samples)),
            1e-6,
        )
        for column in range(5)
    ]
    normalized = [
        [(value - means[column]) / stds[column] for column, value in enumerate(row)]
        for row in samples
    ]

    weights = [0.0] * 5
    bias = 0.0
    learning_rate = 0.05
    for _ in range(epochs):
        weight_gradient = [0.0] * 5
        bias_gradient = 0.0
        for row, label in zip(normalized, labels):
            probability = sigmoid(bias + sum(weight * value for weight, value in zip(weights, row)))
            error = probability - label
            bias_gradient += error
            for column, value in enumerate(row):
                weight_gradient[column] += error * value
        sample_count = len(normalized)
        bias -= learning_rate * bias_gradient / sample_count
        weights = [
            weight - learning_rate * gradient / sample_count
            for weight, gradient in zip(weights, weight_gradient)
        ]

    return {
        "weights": weights,
        "bias": bias,
        "means": means,
        "stds": stds,
        "training_samples": len(samples),
    }


def model_probability(features: list[float], model: dict) -> float:
    normalized = [
        (value - model["means"][column]) / model["stds"][column]
        for column, value in enumerate(features)
    ]
    return sigmoid(
        model.get("bias", 0.0)
        + sum(weight * value for weight, value in zip(model["weights"], normalized))
    )


def btc15m_ai_signal(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    model: dict | None = None,
    h1_values: list[float] | None = None,
) -> dict:
    technical = paper_signal(closes, highs, lows, h1_values)
    features = ai_features(closes, highs, lows)
    if model is None:
        model = train_direction_model(closes, highs, lows)
    probability_up = model_probability(features, model) if features is not None else 0.5

    model_action = "BUY" if probability_up >= 0.55 else "SELL" if probability_up <= 0.45 else "HOLD"
    technical_action = technical["action"]
    if technical_action == model_action:
        action = technical_action
    elif technical_action == "HOLD" or model_action == "HOLD":
        action = "HOLD"
    else:
        action = "HOLD"

    return {
        "action": action,
        "model_probability_up": round(probability_up, 4),
        "model_action": model_action,
        "technical_action": technical_action,
        "technical": {
            "ema_fast": technical["ema_fast"],
            "ema_slow": technical["ema_slow"],
            "rsi_14": technical["rsi_14"],
            "adx_28": technical["adx_28"],
            "atr_14": technical["atr_14"],
            "filters": technical["filters"],
        },
        "model": {
            "type": "logistic_regression",
            "training_samples": model["training_samples"],
            "target": "next_15m_close",
        },
        "risk_limits": {
            "max_risk_per_trade_pct": 1.0,
            "max_daily_loss_pct": 4.0,
            "max_total_drawdown_pct": 20.0,
            "grid_enabled": False,
            "martingale_enabled": False,
            "hedging_enabled": False,
        },
        "order_submission": False,
    }


def btc15m_ai_backtest(
    opens: list[float],
    closes: list[float],
    highs: list[float],
    lows: list[float],
    timestamps: list[int],
    initial_equity: float = 1000.0,
    commission_rate: float = 0.0004,
    slippage_rate: float = 0.0002,
    funding_rate_per_8h: float = 0.0001,
    max_risk_per_trade_pct: float = 1.0,
    max_daily_loss_pct: float = 4.0,
    max_total_drawdown_pct: float = 20.0,
    h1_closes: list[float] | None = None,
    h1_timestamps: list[int] | None = None,
) -> dict:
    if not (
        len(opens) == len(closes) == len(highs) == len(lows) == len(timestamps)
    ):
        raise ValueError("BTCUSDT backtest candle arrays must have matching lengths")

    equity = initial_equity
    peak_equity = initial_equity
    max_drawdown_pct = 0.0
    position = 0
    entry_price = 0.0
    entry_equity = 0.0
    position_notional = 0.0
    last_funding_timestamp = None
    trades = []
    total_funding_cost = 0.0
    risk_halt_reason = None
    daily_start_equity = initial_equity
    stop_loss_close_count = 0
    daily_loss_close_count = 0
    total_drawdown_close_count = 0
    h1_filter_blocked_signals = 0
    blocked_direction_after_stop = 0
    same_direction_reentries_blocked = 0
    model = None
    model_refit_interval = 96
    training_window = 300
    daily_key = timestamps[training_window] // 86_400_000 if len(timestamps) > training_window else None
    h1_index = 0

    def apply_funding(timestamp: int) -> None:
        nonlocal equity, last_funding_timestamp, total_funding_cost
        if position == 0 or last_funding_timestamp is None:
            return
        funding_interval_ms = 8 * 60 * 60 * 1000
        funding_events = (
            timestamp // funding_interval_ms
            - last_funding_timestamp // funding_interval_ms
        )
        if funding_events > 0:
            cost = position_notional * funding_rate_per_8h * funding_events
            equity -= cost
            total_funding_cost += cost
            trades[-1]["funding_cost_usdt"] += cost
        last_funding_timestamp = timestamp

    def close_position(execution_time: int, exit_price: float, close_reason: str) -> None:
        nonlocal position, position_notional, equity
        if position == 0:
            return
        gross_return = (exit_price - entry_price) * position / entry_price
        equity *= 1 + gross_return
        equity *= 1 - commission_rate
        trades[-1].update({
            "close_time": execution_time,
            "exit_price": round(exit_price, 2),
            "net_return_pct": round(100 * (equity / entry_equity - 1), 3),
            "close_reason": close_reason,
            "funding_cost_usdt": round(trades[-1]["funding_cost_usdt"], 4),
        })
        position = 0
        position_notional = 0.0

    for index in range(training_window, len(closes) - 1):
        candle_close_time = timestamps[index] + 15 * 60 * 1000
        while (
            h1_timestamps is not None
            and h1_index < len(h1_timestamps)
            and h1_timestamps[h1_index] + 60 * 60 * 1000 <= candle_close_time
        ):
            h1_index += 1
        h1_snapshot = h1_closes[:h1_index] if h1_closes is not None else None

        if model is None or (index - training_window) % model_refit_interval == 0:
            model = train_direction_model(
                closes[max(0, index - training_window):index + 1],
                highs[max(0, index - training_window):index + 1],
                lows[max(0, index - training_window):index + 1],
                epochs=50,
            )

        signal_result = btc15m_ai_signal(
            closes[max(0, index - training_window):index + 1],
            highs[max(0, index - training_window):index + 1],
            lows[max(0, index - training_window):index + 1],
            model=model,
            h1_values=h1_snapshot,
        )
        signal = signal_result["action"]
        if (
            h1_snapshot is not None
            and len(h1_snapshot) >= 210
            and signal_result["technical"]["filters"]["h1_ma_slope_confirmed"] is False
        ):
            h1_filter_blocked_signals += 1
        raw_price = opens[index + 1]
        execution_time = timestamps[index + 1]
        apply_funding(execution_time)

        new_daily_key = execution_time // 86_400_000
        if new_daily_key != daily_key:
            daily_key = new_daily_key
            daily_start_equity = equity

        if position != 0:
            stop_price = (
                entry_price * (1 - max_risk_per_trade_pct / 100)
                if position == 1
                else entry_price * (1 + max_risk_per_trade_pct / 100)
            )
            stop_triggered = (
                lows[index + 1] <= stop_price
                if position == 1
                else highs[index + 1] >= stop_price
            )
            if stop_triggered:
                stopped_direction = position
                execution_stop = (
                    stop_price * (1 - slippage_rate)
                    if position == 1
                    else stop_price * (1 + slippage_rate)
                )
                close_position(execution_time, execution_stop, "risk_stop_1pct")
                stop_loss_close_count += 1
                blocked_direction_after_stop = stopped_direction

        mark_price = closes[index + 1] * (1 - slippage_rate * position)
        marked_equity = equity
        if position != 0:
            marked_equity *= 1 + (mark_price - entry_price) * position / entry_price
        peak_equity = max(peak_equity, marked_equity)
        if peak_equity > 0:
            current_drawdown_pct = 100 * (peak_equity - marked_equity) / peak_equity
            max_drawdown_pct = max(max_drawdown_pct, current_drawdown_pct)
        else:
            current_drawdown_pct = 0.0

        daily_loss_pct = (
            100 * (daily_start_equity - marked_equity) / daily_start_equity
            if daily_start_equity > 0
            else 0.0
        )
        if daily_loss_pct >= max_daily_loss_pct:
            if position != 0:
                close_position(
                    execution_time,
                    mark_price,
                    "daily_loss_limit",
                )
                daily_loss_close_count += 1
            risk_halt_reason = "daily_loss_limit"
        elif current_drawdown_pct >= max_total_drawdown_pct:
            if position != 0:
                close_position(
                    execution_time,
                    mark_price,
                    "total_drawdown_limit",
                )
                total_drawdown_close_count += 1
            risk_halt_reason = "total_drawdown_limit"

        if risk_halt_reason is not None:
            break

        target_position = 1 if signal == "BUY" else -1 if signal == "SELL" else position
        if target_position != blocked_direction_after_stop:
            blocked_direction_after_stop = 0
        elif target_position == blocked_direction_after_stop:
            target_position = 0
            same_direction_reentries_blocked += 1

        if target_position != position and target_position != 0:
            if position != 0:
                exit_price = raw_price * (1 - slippage_rate * position)
                close_position(execution_time, exit_price, "signal_change")
            position = target_position
            entry_equity = equity
            position_notional = equity
            entry_price = raw_price * (1 + slippage_rate * position)
            equity *= 1 - commission_rate
            last_funding_timestamp = execution_time
            trades.append({
                "open_time": execution_time,
                "position": "LONG" if position == 1 else "SHORT",
                "price": round(entry_price, 2),
                "funding_cost_usdt": 0.0,
            })
        elif position != 0:
            apply_funding(execution_time)

    final_price = closes[-1]
    if position != 0:
        apply_funding(timestamps[-1])
        exit_price = final_price * (1 - slippage_rate * position)
        close_position(timestamps[-1], exit_price, "end_of_backtest")

    winning_trades = sum(
        1 for trade in trades
        if trade.get("net_return_pct", 0) > 0
    )
    buy_hold_return_pct = 100 * (final_price / closes[training_window] - 1)
    return {
        "initial_equity_usdt": round(initial_equity, 2),
        "final_equity_usdt": round(equity, 2),
        "net_return_pct": round(100 * (equity / initial_equity - 1), 2),
        "buy_hold_return_pct": round(buy_hold_return_pct, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "trade_count": len(trades),
        "win_rate_pct": round(100 * winning_trades / len(trades), 2) if trades else 0.0,
        "position_at_end": "FLAT",
        "commission_rate_per_side": commission_rate,
        "slippage_rate_per_side": slippage_rate,
        "assumed_funding_rate_per_8h": funding_rate_per_8h,
        "funding_model": "conservative cost charged to either side; not historical funding",
        "estimated_funding_cost_usdt": round(total_funding_cost, 4),
        "position_sizing": "100% of simulated equity, unleveraged",
        "risk_limits_applied": True,
        "max_risk_per_trade_pct": max_risk_per_trade_pct,
        "max_daily_loss_pct": max_daily_loss_pct,
        "max_total_drawdown_pct": max_total_drawdown_pct,
        "risk_halt_reason": risk_halt_reason,
        "stop_loss_close_count": stop_loss_close_count,
        "daily_loss_close_count": daily_loss_close_count,
        "total_drawdown_close_count": total_drawdown_close_count,
        "h1_filter_blocked_signals": h1_filter_blocked_signals,
        "same_direction_reentries_blocked": same_direction_reentries_blocked,
        "training_window_candles": training_window,
        "model_refit_interval_candles": model_refit_interval,
        "entry_timing": "next_15m_candle_open",
        "order_submission": False,
        "trades": trades[-20:],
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


def fetch_testnet_klines(
    symbol: str,
    interval: str,
    candle_count: int,
    page_size: int = 1500,
) -> list:
    if candle_count <= 0 or page_size <= 0 or page_size > 1500:
        raise ValueError("Invalid Binance kline pagination limits")

    candles_by_open_time = {}
    end_time = None
    oldest_seen = None
    while len(candles_by_open_time) < candle_count:
        limit = min(page_size, candle_count - len(candles_by_open_time))
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        if end_time is not None:
            params["endTime"] = end_time
        page = public_testnet_get("/fapi/v1/klines", params)
        if not isinstance(page, list):
            raise HTTPException(status_code=502, detail="Binance returned invalid kline data")
        if not page:
            break

        try:
            page = sorted(page, key=lambda candle: int(candle[0]))
            oldest = int(page[0][0])
        except (IndexError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=502, detail="Binance returned invalid kline data") from exc
        if oldest_seen is not None and oldest >= oldest_seen:
            break
        for candle in page:
            candles_by_open_time[int(candle[0])] = candle
        oldest_seen = oldest
        if len(page) < limit:
            break
        end_time = oldest - 1

    return [
        candles_by_open_time[timestamp]
        for timestamp in sorted(candles_by_open_time)[-candle_count:]
    ]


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
    klines_15m = public_testnet_get("/fapi/v1/klines", {
        "symbol": "ETHUSDT",
        "interval": "15m",
        "limit": 300,
    })
    klines_1h = public_testnet_get("/fapi/v1/klines", {
        "symbol": "ETHUSDT",
        "interval": "1h",
        "limit": 250,
    })
    try:
        closes = [float(candle[4]) for candle in klines_15m]
        highs = [float(candle[2]) for candle in klines_15m]
        lows = [float(candle[3]) for candle in klines_15m]
        h1_closes = [float(candle[4]) for candle in klines_1h]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Invalid ETHUSDT kline data") from exc
    if not closes or not h1_closes:
        raise HTTPException(status_code=502, detail="Binance returned no ETHUSDT candles")

    signal = paper_signal(closes, highs, lows, h1_closes)
    return {
        "environment": "paper",
        "symbol": "ETHUSDT",
        "interval": "15m",
        "price": closes[-1],
        "order_submission": False,
        **signal,
    }


@app.get("/testnet/paper/backtest")
def testnet_paper_backtest():
    klines_15m = public_testnet_get("/fapi/v1/klines", {
        "symbol": "ETHUSDT",
        "interval": "15m",
        "limit": 1500,
    })
    klines_1h = public_testnet_get("/fapi/v1/klines", {
        "symbol": "ETHUSDT",
        "interval": "1h",
        "limit": 600,
    })
    try:
        klines_15m = klines_15m[:-1]
        klines_1h = klines_1h[:-1]
        opens_15m = [float(candle[1]) for candle in klines_15m]
        timestamps_15m = [int(candle[0]) for candle in klines_15m]
        closes_15m = [float(candle[4]) for candle in klines_15m]
        highs_15m = [float(candle[2]) for candle in klines_15m]
        lows_15m = [float(candle[3]) for candle in klines_15m]
        timestamps_1h = [int(candle[0]) for candle in klines_1h]
        closes_1h = [float(candle[4]) for candle in klines_1h]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Invalid ETHUSDT backtest data") from exc

    if len(closes_15m) < 210 or len(closes_1h) < 210:
        raise HTTPException(status_code=503, detail="Not enough historical ETHUSDT candles")

    return {
        "environment": "paper_backtest",
        "symbol": "ETHUSDT",
        "interval": "15m",
        "h1_confirmation": True,
        "entry_timing": "next_15m_candle_open",
        **paper_backtest(
            opens_15m,
            closes_15m,
            highs_15m,
            lows_15m,
            timestamps_15m,
            closes_1h,
            timestamps_1h,
        ),
    }


@app.get("/testnet/paper/ai/signal")
def testnet_paper_ai_signal():
    klines_15m = public_testnet_get("/fapi/v1/klines", {
        "symbol": "BTCUSDT",
        "interval": "15m",
        "limit": 300,
    })
    klines_1h = public_testnet_get("/fapi/v1/klines", {
        "symbol": "BTCUSDT",
        "interval": "1h",
        "limit": 250,
    })
    try:
        klines_15m = klines_15m[:-1]
        klines_1h = klines_1h[:-1]
        closes = [float(candle[4]) for candle in klines_15m]
        highs = [float(candle[2]) for candle in klines_15m]
        lows = [float(candle[3]) for candle in klines_15m]
        h1_closes = [float(candle[4]) for candle in klines_1h]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Invalid BTCUSDT kline data") from exc
    if len(closes) < 210 or len(h1_closes) < 210:
        raise HTTPException(status_code=503, detail="Not enough historical BTCUSDT candles")

    signal = btc15m_ai_signal(closes, highs, lows, h1_values=h1_closes)
    return {
        "environment": "paper",
        "symbol": "BTCUSDT",
        "interval": "15m",
        "price": closes[-1],
        "h1_filter_applied": signal["technical"]["filters"]["h1_filter_applied"],
        "h1_confirmation": signal["technical"]["filters"]["h1_ma_slope_confirmed"],
        **signal,
    }


@app.get("/testnet/paper/ai/backtest")
def testnet_paper_ai_backtest():
    requested_history_days = 90
    candles_requested = requested_history_days * 24 * 4
    klines_15m = fetch_testnet_klines("BTCUSDT", "15m", candles_requested)
    klines_1h = fetch_testnet_klines("BTCUSDT", "1h", requested_history_days * 24)
    try:
        klines_15m = klines_15m[:-1]
        klines_1h = klines_1h[:-1]
        opens = [float(candle[1]) for candle in klines_15m]
        highs = [float(candle[2]) for candle in klines_15m]
        lows = [float(candle[3]) for candle in klines_15m]
        closes = [float(candle[4]) for candle in klines_15m]
        timestamps = [int(candle[0]) for candle in klines_15m]
        h1_closes = [float(candle[4]) for candle in klines_1h]
        h1_timestamps = [int(candle[0]) for candle in klines_1h]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Invalid BTCUSDT backtest data") from exc

    if len(closes) < 302 or len(h1_closes) < 210:
        raise HTTPException(status_code=503, detail="Not enough historical BTCUSDT candles")

    return {
        "environment": "paper_backtest",
        "symbol": "BTCUSDT",
        "interval": "15m",
        "requested_history_days": requested_history_days,
        "history_days": round((timestamps[-1] - timestamps[0]) / 86_400_000, 2),
        "h1_filter": "SMA 188 plus 22-bar slope; only completed 1h candles",
        **btc15m_ai_backtest(
            opens,
            closes,
            highs,
            lows,
            timestamps,
            h1_closes=h1_closes,
            h1_timestamps=h1_timestamps,
        ),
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
