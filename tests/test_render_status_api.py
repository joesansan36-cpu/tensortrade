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
