import os


def test_disabled_defaults(monkeypatch):
    monkeypatch.delenv("LIVE_TRADING", raising=False)
    monkeypatch.delenv("DEMO_MODE", raising=False)

    from app import is_enabled

    assert is_enabled("LIVE_TRADING") is False
    assert is_enabled("DEMO_MODE") is False


def test_status_does_not_enable_orders(monkeypatch):
    monkeypatch.setenv("LIVE_TRADING", "false")
    monkeypatch.setenv("DEMO_MODE", "false")

    from fastapi.testclient import TestClient
    from app import app

    response = TestClient(app).get("/status")

    assert response.status_code == 200
    assert response.json()["live_trading"] is False
    assert response.json()["demo_mode"] is False
    assert response.json()["orders_allowed"] is False


def test_paper_signal_never_submits_orders(monkeypatch):
    monkeypatch.setattr("app.public_testnet_get", lambda path, params=None: [
        [0, 0, 0, 0, str(1000 + i)]
        for i in range(100)
    ])

    from fastapi.testclient import TestClient
    from app import app

    response = TestClient(app).get("/testnet/paper/signal")

    assert response.status_code == 200
    assert response.json()["environment"] == "paper"
    assert response.json()["symbol"] == "ETHUSDT"
    assert response.json()["interval"] == "15m"
    assert response.json()["order_submission"] is False
    assert "adx_28" in response.json()
    assert response.json()["risk_limits"]["grid_enabled"] is False


def test_paper_backtest_never_submits_orders(monkeypatch):
    def fake_klines(path, params=None):
        if params["interval"] == "15m":
            return [
                [i * 900000, str(1000 + i), str(1002 + i), str(998 + i), str(1000 + i), "0", i * 900000 + 899999]
                for i in range(400)
            ]
        return [
            [(i - 600) * 3600000, str(1000 + i), str(1002 + i), str(998 + i), str(1000 + i), "0", (i - 599) * 3600000 - 1]
            for i in range(600)
        ]

    monkeypatch.setattr("app.public_testnet_get", fake_klines)

    from fastapi.testclient import TestClient
    from app import app

    response = TestClient(app).get("/testnet/paper/backtest")

    assert response.status_code == 200
    assert response.json()["environment"] == "paper_backtest"
    assert response.json()["symbol"] == "ETHUSDT"
    assert response.json()["order_submission"] is False
    assert response.json()["entry_timing"] == "next_15m_candle_open"
    assert response.json()["position_sizing"] == "100% of simulated equity, unleveraged"
    assert response.json()["stop_loss_and_daily_loss_limit_applied"] is False


def test_btc_ai_signal_never_submits_orders(monkeypatch):
    monkeypatch.setattr("app.public_testnet_get", lambda path, params=None: [
        [i * 900000, str(10000 + i), str(10002 + i), str(9998 + i), str(10000 + i)]
        for i in range(300)
    ])

    from fastapi.testclient import TestClient
    from app import app

    response = TestClient(app).get("/testnet/paper/ai/signal")

    assert response.status_code == 200
    assert response.json()["environment"] == "paper"
    assert response.json()["symbol"] == "BTCUSDT"
    assert response.json()["interval"] == "15m"
    assert response.json()["order_submission"] is False
    assert response.json()["model"]["type"] == "logistic_regression"


def test_btc_ai_backtest_never_submits_orders(monkeypatch):
    def fake_klines(path, params=None):
        return [
            [
                i * 900000,
                str(10000 + i),
                str(10002 + i),
                str(9998 + i),
                str(10000 + i),
            ]
            for i in range(400)
        ]

    monkeypatch.setattr("app.public_testnet_get", fake_klines)
    monkeypatch.setattr("app.train_direction_model", lambda *args, **kwargs: {
        "weights": [0.0] * 5,
        "means": [0.0] * 5,
        "stds": [1.0] * 5,
        "training_samples": 278,
    })

    from fastapi.testclient import TestClient
    from app import app

    response = TestClient(app).get("/testnet/paper/ai/backtest")

    assert response.status_code == 200
    assert response.json()["environment"] == "paper_backtest"
    assert response.json()["symbol"] == "BTCUSDT"
    assert response.json()["interval"] == "15m"
    assert response.json()["order_submission"] is False
    assert response.json()["entry_timing"] == "next_15m_candle_open"
    assert response.json()["position_at_end"] == "FLAT"
    assert response.json()["commission_rate_per_side"] == 0.0004
    assert response.json()["slippage_rate_per_side"] == 0.0002
    assert response.json()["funding_model"].startswith("conservative cost")


def test_fetch_testnet_klines_paginates_backwards(monkeypatch):
    newer = [
        [3, "3", "3", "3", "3"],
        [4, "4", "4", "4", "4"],
    ]
    older = [
        [1, "1", "1", "1", "1"],
        [2, "2", "2", "2", "2"],
    ]
    calls = []

    def fake_get(path, params=None):
        calls.append(params)
        return newer if "endTime" not in params else older

    monkeypatch.setattr("app.public_testnet_get", fake_get)

    from app import fetch_testnet_klines

    result = fetch_testnet_klines("BTCUSDT", "15m", 4, page_size=2)

    assert [candle[0] for candle in result] == [1, 2, 3, 4]
    assert len(calls) == 2
    assert calls[1]["endTime"] == 2


def test_btc_backtest_applies_estimated_trading_costs(monkeypatch):
    monkeypatch.setattr("app.train_direction_model", lambda *args, **kwargs: {})
    monkeypatch.setattr("app.btc15m_ai_signal", lambda *args, **kwargs: {"action": "BUY"})

    from app import btc15m_ai_backtest

    candles = 340
    prices = [10000.0] * candles
    timestamps = [index * 900000 for index in range(candles)]
    result = btc15m_ai_backtest(
        prices,
        prices,
        prices,
        prices,
        timestamps,
    )

    assert result["final_equity_usdt"] < result["initial_equity_usdt"]
    assert result["estimated_funding_cost_usdt"] > 0
    assert result["trades"][0]["net_return_pct"] < 0


def test_btc_backtest_closes_long_on_one_percent_stop(monkeypatch):
    monkeypatch.setattr("app.train_direction_model", lambda *args, **kwargs: {})
    monkeypatch.setattr("app.btc15m_ai_signal", lambda *args, **kwargs: {"action": "BUY"})

    from app import btc15m_ai_backtest

    candles = 340
    prices = [10000.0] * candles
    highs = [10000.0] * candles
    lows = [10000.0] * candles
    for index in range(302, candles):
        prices[index] = 9900.0
        highs[index] = 9910.0
        lows[index] = 9899.0
    timestamps = [index * 900000 for index in range(candles)]

    result = btc15m_ai_backtest(
        prices,
        prices,
        highs,
        lows,
        timestamps,
        max_risk_per_trade_pct=1.0,
        max_daily_loss_pct=100.0,
        max_total_drawdown_pct=100.0,
    )

    assert result["stop_loss_close_count"] == 1
    assert result["trades"][0]["close_reason"] == "risk_stop_1pct"
    assert result["trade_count"] == 1
    assert result["same_direction_reentries_blocked"] > 0


def test_btc_ai_signal_uses_h1_values_in_technical_filter(monkeypatch):
    observed = {}

    def fake_paper_signal(closes, highs, lows, h1_values):
        observed["h1_values"] = h1_values
        return {
            "action": "HOLD",
            "ema_fast": 100.0,
            "ema_slow": 99.0,
            "rsi_14": 60.0,
            "adx_28": 20.0,
            "atr_14": 1.0,
            "filters": {
                "adx_12_to_32": True,
                "h1_filter_applied": True,
                "h1_ma_slope_confirmed": False,
            },
        }

    monkeypatch.setattr("app.paper_signal", fake_paper_signal)

    from app import btc15m_ai_signal

    h1_values = [100.0 + index for index in range(220)]
    result = btc15m_ai_signal(
        [100.0 + index for index in range(30)],
        [101.0 + index for index in range(30)],
        [99.0 + index for index in range(30)],
        model={
            "weights": [0.0] * 5,
            "means": [0.0] * 5,
            "stds": [1.0] * 5,
            "bias": 10.0,
            "training_samples": 100,
        },
        h1_values=h1_values,
    )

    assert observed["h1_values"] == h1_values
    assert result["model_action"] == "BUY"
    assert result["technical_action"] == "HOLD"
    assert result["action"] == "HOLD"


def test_btc_backtest_halts_at_daily_loss_limit(monkeypatch):
    monkeypatch.setattr("app.train_direction_model", lambda *args, **kwargs: {})
    monkeypatch.setattr("app.btc15m_ai_signal", lambda *args, **kwargs: {"action": "BUY"})

    from app import btc15m_ai_backtest

    candles = 340
    prices = [10000.0] * candles
    highs = [10000.0] * candles
    lows = [10000.0] * candles
    for index in range(302, candles):
        prices[index] = 9500.0
        highs[index] = 9510.0
        lows[index] = 9490.0
    timestamps = [index * 900000 for index in range(candles)]

    result = btc15m_ai_backtest(
        prices,
        prices,
        highs,
        lows,
        timestamps,
        max_risk_per_trade_pct=100.0,
        max_daily_loss_pct=4.0,
        max_total_drawdown_pct=100.0,
    )

    assert result["risk_halt_reason"] == "daily_loss_limit"
    assert result["daily_loss_close_count"] == 1


def test_btc_backtest_halts_at_total_drawdown_limit(monkeypatch):
    monkeypatch.setattr("app.train_direction_model", lambda *args, **kwargs: {})
    monkeypatch.setattr("app.btc15m_ai_signal", lambda *args, **kwargs: {"action": "BUY"})

    from app import btc15m_ai_backtest

    candles = 340
    prices = [10000.0] * candles
    highs = [10000.0] * candles
    lows = [10000.0] * candles
    for index in range(302, candles):
        prices[index] = 7900.0
        highs[index] = 7910.0
        lows[index] = 7890.0
    timestamps = [index * 900000 for index in range(candles)]

    result = btc15m_ai_backtest(
        prices,
        prices,
        highs,
        lows,
        timestamps,
        max_risk_per_trade_pct=100.0,
        max_daily_loss_pct=100.0,
        max_total_drawdown_pct=20.0,
    )

    assert result["risk_halt_reason"] == "total_drawdown_limit"
    assert result["total_drawdown_close_count"] == 1
