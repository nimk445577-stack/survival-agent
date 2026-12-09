"""
broker.py — send sized orders to a brokerage account.

The decision maker still only proposes a side. This module is the only place
that opens a connection or submits an order, and it does that after the same
risk checks used by the simulator.

Default host: Alpaca paper (https://paper-api.alpaca.markets).
Real-money orders also require --live and SURVIVAL_ALLOW_LIVE=1.
Keys are read from the environment and are never stored in the repo.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Mapping, Sequence

from agent import (
    DAILY_LOSS_LIMIT,
    FEE_PER_SHARE,
    MAX_RISK_PER_TRADE,
    DecisionMaker,
    MarketView,
    OrderProposal,
    PositionView,
    RiskGate,
    RuleBasedAgent,
    STOP_PCT,
    execution_price,
    planned_risk_per_share,
    stop_price_for,
)

PAPER_BASE = "https://paper-api.alpaca.markets"
LIVE_BASE = "https://api.alpaca.markets"
DATA_BASE = "https://data.alpaca.markets"

Transport = Callable[[str, str, Mapping[str, str], dict | None], tuple[int, object]]


class BrokerError(RuntimeError):
    """A connection or order was refused before it could change the account."""


@dataclass(frozen=True)
class PlannedOrder:
    """An order that already passed the risk gate and may be submitted."""

    symbol: str
    side: str
    qty: float
    reason: str
    stop_price: float | None
    estimated_price: float


@dataclass(frozen=True)
class SubmittedOrder:
    planned: PlannedOrder
    broker_order_id: str
    status: str


def parse_symbols(raw: str) -> tuple[str, ...]:
    """Turn 'aapl, msft' into a safe symbol list for the broker URL."""
    symbols = tuple(part.strip().upper() for part in raw.split(",") if part.strip())
    if not symbols:
        raise BrokerError("Pass at least one symbol, for example AAPL,MSFT,SPY.")
    for symbol in symbols:
        if not symbol.isalpha() or not 1 <= len(symbol) <= 5:
            raise BrokerError(f"Invalid symbol: {symbol}")
    return symbols


def broker_base_url(live: bool) -> str:
    """Paper unless live trading is requested and explicitly allowed."""
    if not live:
        return PAPER_BASE
    if os.environ.get("SURVIVAL_ALLOW_LIVE") != "1":
        raise BrokerError(
            "Live orders are blocked. Export SURVIVAL_ALLOW_LIVE=1 and pass --live "
            "to send real-money orders. Otherwise the paper host is used."
        )
    return LIVE_BASE


def _credentials() -> tuple[str, str]:
    key = os.environ.get("APCA_API_KEY_ID", "").strip()
    secret = os.environ.get("APCA_API_SECRET_KEY", "").strip()
    if not key or not secret:
        raise BrokerError(
            "Set APCA_API_KEY_ID and APCA_API_SECRET_KEY in the environment. "
            "Use Alpaca paper keys with the default paper host."
        )
    return key, secret


def urllib_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: dict | None,
) -> tuple[int, object]:
    """HTTP call used when no test transport is injected."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read().decode()
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()
        try:
            payload: object = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            payload = {"message": raw[:300]}
        return exc.code, payload
    except urllib.error.URLError as exc:
        raise BrokerError(f"Could not reach the broker: {exc.reason}") from exc


class AlpacaBroker:
    """Alpaca trading connection. Paper host unless live=True is unlocked."""

    def __init__(self, live: bool = False, transport: Transport | None = None) -> None:
        self.live = live
        self.base_url = broker_base_url(live)
        self._transport = transport or urllib_transport
        key, secret = _credentials()
        self._headers = {
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Content-Type": "application/json",
        }

    def _request(self, method: str, url: str, body: dict | None = None) -> object:
        status, payload = self._transport(method, url, self._headers, body)
        if status >= 400:
            message = "Broker rejected the request."
            if isinstance(payload, dict) and payload.get("message"):
                message = str(payload["message"])
            raise BrokerError(f"{message} (HTTP {status})")
        return payload

    def account(self) -> dict:
        """Open the connection by reading the trading account."""
        payload = self._request("GET", f"{self.base_url}/v2/account")
        if not isinstance(payload, dict):
            raise BrokerError("Broker account response was not an object.")
        return payload

    def positions(self) -> dict[str, tuple[float, float]]:
        """Return symbol -> (qty, average entry price) for open longs."""
        payload = self._request("GET", f"{self.base_url}/v2/positions")
        if not isinstance(payload, list):
            raise BrokerError("Broker positions response was not a list.")
        held: dict[str, tuple[float, float]] = {}
        for row in payload:
            if not isinstance(row, dict):
                continue
            qty = float(row.get("qty", 0) or 0)
            if qty <= 0:
                continue
            symbol = str(row.get("symbol", "")).upper()
            avg = float(row.get("avg_entry_price", 0) or 0)
            held[symbol] = (qty, avg)
        return held

    def daily_bars(self, symbols: Sequence[str]) -> dict[str, list[float]]:
        """Recent daily closes, oldest first. Uses the free IEX feed."""
        query = urllib.parse.urlencode(
            {
                "symbols": ",".join(symbols),
                "timeframe": "1Day",
                "limit": 15,
                "feed": "iex",
                "adjustment": "raw",
            }
        )
        payload = self._request("GET", f"{DATA_BASE}/v2/stocks/bars?{query}")
        if not isinstance(payload, dict):
            raise BrokerError("Price response was not an object.")
        bars = payload.get("bars") or {}
        closes: dict[str, list[float]] = {}
        if isinstance(bars, dict):
            for symbol, rows in bars.items():
                if not isinstance(rows, list):
                    continue
                closes[str(symbol).upper()] = [
                    float(row["c"]) for row in rows if isinstance(row, dict) and "c" in row
                ]
        return closes

    def submit(self, order: PlannedOrder) -> SubmittedOrder:
        """Submit one risk-checked order. A buy carries the 5% stop at the broker."""
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        body: dict = {
            "symbol": order.symbol,
            "qty": f"{order.qty:.4f}",
            "side": order.side,
            "type": "market",
            "time_in_force": "day",
            "client_order_id": f"survival-{day}-{order.symbol}-{order.side}",
        }
        if order.side == "buy":
            if order.stop_price is None:
                raise BrokerError(f"Refusing to buy {order.symbol} without a stop.")
            body["order_class"] = "oto"
            body["stop_loss"] = {"stop_price": f"{order.stop_price:.2f}"}
        payload = self._request("POST", f"{self.base_url}/v2/orders", body)
        if not isinstance(payload, dict):
            raise BrokerError("Order response was not an object.")
        return SubmittedOrder(
            planned=order,
            broker_order_id=str(payload.get("id", "")),
            status=str(payload.get("status", "submitted")),
        )


def _round_qty(qty: float) -> float:
    """Alpaca accepts four decimal places. Round down so we never size up."""
    return int(qty * 10000) / 10000


def plan_orders(
    equity: float,
    cash: float,
    last_equity: float,
    positions: Mapping[str, tuple[float, float]],
    prices: Mapping[str, float],
    history: Mapping[str, Sequence[float]],
    decision_maker: DecisionMaker | None = None,
    now: str | None = None,
) -> tuple[list[PlannedOrder], list[str]]:
    """Turn proposals into broker orders. Returns (orders, refusal reasons).

    A sell is clamped to the long already held. A buy is sized by RiskGate and
    capped by cash. Nothing is returned when equity is at or below zero.
    """
    if equity <= 0:
        return [], ["blocked: equity <= 0, no orders sent"]

    timestamp = now or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    gate = RiskGate()
    anchor = last_equity if last_equity > 0 else equity
    gate.roll_day(timestamp, anchor)
    maker = decision_maker or RuleBasedAgent()

    orders: list[PlannedOrder] = []
    blocks: list[str] = []
    closing: set[str] = set()

    for symbol, (qty, avg) in sorted(positions.items()):
        price = prices.get(symbol)
        if price is None or qty <= 0 or avg <= 0:
            continue
        if price <= avg * (1 - STOP_PCT):
            orders.append(
                PlannedOrder(
                    symbol=symbol,
                    side="sell",
                    qty=_round_qty(qty),
                    reason="hard stop: broker position is through the 5% risk cap",
                    stop_price=None,
                    estimated_price=execution_price(price, "sell"),
                )
            )
            closing.add(symbol)

    view = MarketView(
        timestamp=timestamp,
        prices=dict(prices),
        history={symbol: tuple(closes) for symbol, closes in history.items()},
        cash=cash,
        equity=equity,
        positions={
            symbol: PositionView(symbol, qty, avg, avg * 0.95)
            for symbol, (qty, avg) in positions.items()
            if qty > 0
        },
    )

    for proposal in maker.decide(view):
        planned, reason = _apply_proposal(
            proposal, equity, cash, prices, positions, gate, closing
        )
        if planned is not None:
            orders.append(planned)
            if planned.side == "sell":
                closing.add(planned.symbol)
        elif reason:
            blocks.append(reason)

    return orders, blocks


def _apply_proposal(
    proposal: OrderProposal,
    equity: float,
    cash: float,
    prices: Mapping[str, float],
    positions: Mapping[str, tuple[float, float]],
    gate: RiskGate,
    closing: set[str],
) -> tuple[PlannedOrder | None, str | None]:
    side = proposal.side.lower().strip()
    symbol = proposal.symbol.upper()
    if side not in {"buy", "sell"}:
        return None, f"blocked: {symbol} side must be buy or sell"
    price = prices.get(symbol)
    if price is None or price <= 0:
        return None, f"blocked: no price for {symbol}"

    held_qty = positions.get(symbol, (0.0, 0.0))[0]
    if side == "sell":
        if symbol in closing:
            return None, None
        if held_qty <= 0:
            return None, f"blocked: no long position to sell in {symbol}"
        return (
            PlannedOrder(
                symbol=symbol,
                side="sell",
                qty=_round_qty(held_qty),
                reason=proposal.reason,
                stop_price=None,
                estimated_price=execution_price(price, "sell"),
            ),
            None,
        )

    if symbol in closing or held_qty > 0:
        return None, f"blocked: {symbol} position already open"
    if gate.daily_loss_hit(equity):
        return None, f"blocked: daily loss limit, down {DAILY_LOSS_LIMIT:.0%} today"
    entry = execution_price(price, "buy")
    risk_qty = gate.size_buy(equity, entry)
    affordable = cash / (entry + FEE_PER_SHARE) if entry + FEE_PER_SHARE > 0 else 0.0
    qty = _round_qty(min(risk_qty, affordable))
    if qty <= 0 or qty * planned_risk_per_share(entry) > equity * MAX_RISK_PER_TRADE + 1e-6:
        return None, f"blocked: 1% risk cap or cash is too small for {symbol}"
    stop = round(stop_price_for(entry), 2)
    if stop <= 0 or stop >= round(entry, 2):
        return None, f"blocked: stop for {symbol} is not below the entry"
    return (
        PlannedOrder(
            symbol=symbol,
            side="buy",
            qty=qty,
            reason=proposal.reason,
            stop_price=stop,
            estimated_price=entry,
        ),
        None,
    )


def execute_broker_session(
    live: bool,
    symbols: Sequence[str],
    dry_run: bool,
) -> list[SubmittedOrder]:
    """Connect, plan with the risk gate, and submit. Dry-run stops before POST."""
    broker = AlpacaBroker(live=live)
    account = broker.account()
    if str(account.get("status", "")).upper() != "ACTIVE":
        raise BrokerError(f"Broker account status is {account.get('status')}. No orders sent.")

    equity = float(account.get("equity", 0) or 0)
    cash = float(account.get("cash", 0) or 0)
    last_equity = float(account.get("last_equity", equity) or equity)
    host = "Alpaca live" if live else "Alpaca paper"
    print(f"Connected to {host}. Equity ${equity:,.2f}. Cash ${cash:,.2f}.")
    if equity <= 0:
        print("Equity is $0 or below. No orders sent.")
        return []

    held = broker.positions()
    bars = broker.daily_bars(symbols)
    prices = {symbol: closes[-1] for symbol, closes in bars.items() if closes}
    history = {symbol: closes[:-1] for symbol, closes in bars.items() if len(closes) >= 2}
    missing = [symbol for symbol in symbols if symbol not in prices]
    if missing:
        print("No daily price for: " + ", ".join(missing))

    orders, blocks = plan_orders(equity, cash, last_equity, held, prices, history)
    for reason in blocks:
        print(reason)
    if not orders:
        print("No orders to send.")
        return []

    submitted: list[SubmittedOrder] = []
    for order in orders:
        stop = f" stop ${order.stop_price:.2f}" if order.stop_price is not None else ""
        line = (
            f"{order.side.upper():4} {order.qty:.4f} {order.symbol} "
            f"near ${order.estimated_price:,.2f}{stop}  {order.reason}"
        )
        if dry_run:
            print(f"DRY RUN  {line}")
            continue
        result = broker.submit(order)
        submitted.append(result)
        print(f"SENT    {line}  id {result.broker_order_id}  {result.status}")
    if dry_run:
        print("Dry run finished. No orders were sent.")
    return submitted


def run_broker_self_check() -> None:
    """Prove orders are sized and that live mode stays locked. No network."""

    class Scripted:
        def __init__(self, proposals: list[OrderProposal]) -> None:
            self._proposals = proposals

        def decide(self, view: MarketView) -> list[OrderProposal]:
            return list(self._proposals)

    up = {"AAPL": (10.0, 10.0, 10.0, 10.0, 10.0)}
    orders, blocks = plan_orders(
        equity=10_000,
        cash=10_000,
        last_equity=10_000,
        positions={},
        prices={"AAPL": 12.0},
        history=up,
    )
    assert blocks == []
    assert len(orders) == 1 and orders[0].side == "buy"
    assert orders[0].stop_price is not None and orders[0].stop_price < 12
    assert orders[0].qty * planned_risk_per_share(orders[0].estimated_price) <= 100 + 1e-6
    assert orders[0].qty * orders[0].estimated_price <= 10_000

    dead, dead_blocks = plan_orders(
        equity=0,
        cash=0,
        last_equity=10_000,
        positions={"AAPL": (1.0, 10.0)},
        prices={"AAPL": 12.0},
        history=up,
    )
    assert dead == []
    assert any("equity <= 0" in reason for reason in dead_blocks)

    limited, limited_blocks = plan_orders(
        equity=9_600,
        cash=9_600,
        last_equity=10_000,
        positions={},
        prices={"AAPL": 12.0},
        history=up,
    )
    assert limited == []
    assert any("daily loss" in reason for reason in limited_blocks)

    sells, _ = plan_orders(
        equity=10_000,
        cash=8_000,
        last_equity=10_000,
        positions={"AAPL": (4.0, 12.0)},
        prices={"AAPL": 10.0},
        history={"AAPL": (12.0, 12.0, 12.0, 12.0, 12.0)},
    )
    assert len(sells) == 1 and sells[0].side == "sell" and sells[0].qty == 4

    shorts, short_blocks = plan_orders(
        equity=10_000,
        cash=10_000,
        last_equity=10_000,
        positions={},
        prices={"AAPL": 10.0},
        history={},
        decision_maker=Scripted([OrderProposal("AAPL", "short", "no")]),
    )
    assert shorts == []
    assert any("buy or sell" in reason for reason in short_blocks)

    saved_live = os.environ.pop("SURVIVAL_ALLOW_LIVE", None)
    saved_key = os.environ.get("APCA_API_KEY_ID")
    saved_secret = os.environ.get("APCA_API_SECRET_KEY")
    try:
        try:
            broker_base_url(live=True)
            raise AssertionError("live host was allowed without SURVIVAL_ALLOW_LIVE")
        except BrokerError:
            pass
        assert broker_base_url(live=False) == PAPER_BASE

        posted: list[tuple[str, str, dict | None]] = []

        def fake_transport(method, url, headers, body):
            posted.append((method, url, body))
            if method == "POST":
                assert url.startswith(PAPER_BASE + "/v2/orders")
                assert body is not None
                assert body["order_class"] == "oto"
                assert "stop_loss" in body
                assert "APCA-API-SECRET-KEY" not in json.dumps(body)
                return 200, {"id": "order-1", "status": "accepted"}
            raise AssertionError(method)

        os.environ["APCA_API_KEY_ID"] = "test-key"
        os.environ["APCA_API_SECRET_KEY"] = "test-secret"
        broker = AlpacaBroker(live=False, transport=fake_transport)
        assert broker.base_url == PAPER_BASE
        submitted = broker.submit(orders[0])
    finally:
        if saved_live is None:
            os.environ.pop("SURVIVAL_ALLOW_LIVE", None)
        else:
            os.environ["SURVIVAL_ALLOW_LIVE"] = saved_live
        if saved_key is None:
            os.environ.pop("APCA_API_KEY_ID", None)
        else:
            os.environ["APCA_API_KEY_ID"] = saved_key
        if saved_secret is None:
            os.environ.pop("APCA_API_SECRET_KEY", None)
        else:
            os.environ["APCA_API_SECRET_KEY"] = saved_secret
    assert submitted.broker_order_id == "order-1"
    assert posted and posted[0][0] == "POST"
