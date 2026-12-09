"""
agent.py — decision logic and hard risk limits for a paper-trading account.

The decision maker only proposes orders. It cannot size them, borrow cash,
sell short, or keep trading through a blown account. Those rules live in
PaperAccount and RiskGate and apply to every proposal, including a future LLM.

Paper / simulated fills only. This module does not talk to a brokerage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence


# --- Hard limits. Change them here; do not reimplement them in a model. ---

STARTING_EQUITY = 10_000.0
MAX_RISK_PER_TRADE = 0.01  # 1% of current equity
DAILY_LOSS_LIMIT = 0.03  # no new risk once the day is down 3%
STOP_PCT = 0.05  # protective stop used to turn the 1% rule into a share count
FEE_PER_SHARE = 0.005
SLIPPAGE_PCT = 0.0005  # 5 bps adverse; about 0.1% round trip plus the per-share fee


@dataclass(frozen=True)
class PositionView:
    """Read-only position handed to the decision maker."""

    symbol: str
    qty: float
    avg_price: float
    stop_price: float


@dataclass(frozen=True)
class MarketView:
    """Everything a decision maker may look at. Nothing here is a live order."""

    timestamp: str
    prices: Mapping[str, float]
    history: Mapping[str, tuple[float, ...]]
    cash: float
    equity: float
    positions: Mapping[str, PositionView]


@dataclass(frozen=True)
class OrderProposal:
    """An intent. qty is intentionally absent: the risk gate sizes every buy."""

    symbol: str
    side: str  # "buy" or "sell"
    reason: str


@dataclass(frozen=True)
class Fill:
    """A simulated fill that already passed the risk gate."""

    timestamp: str
    symbol: str
    side: str
    qty: float
    price: float
    fees: float
    reason: str
    equity_after: float


@dataclass(frozen=True)
class Block:
    """A proposal the gate refused. Refusals are not trades."""

    timestamp: str
    symbol: str
    side: str
    reason: str


@dataclass
class Position:
    symbol: str
    qty: float
    avg_price: float
    stop_price: float


class DecisionMaker(Protocol):
    """Plug an LLM in here later. It may only return OrderProposal objects."""

    def decide(self, view: MarketView) -> Sequence[OrderProposal]:
        ...


def execution_price(price: float, side: str) -> float:
    """Apply adverse slippage. Buys pay more, sells receive less."""
    if side == "buy":
        return price * (1 + SLIPPAGE_PCT)
    if side == "sell":
        return price * (1 - SLIPPAGE_PCT)
    raise ValueError(f"unknown side: {side}")


def stop_price_for(entry: float) -> float:
    """Stop that defines the 1% risk budget. The gate owns this, not the model."""
    return entry * (1 - STOP_PCT)


def planned_risk_per_share(entry: float) -> float:
    """Dollars lost per share if the stop fills, including exit slippage and fees.

    Entry slippage is already inside `entry` (the fill price). A gap through
    the stop can lose more than this; the planned figure is the sizing cap.
    """
    planned_exit = stop_price_for(entry) * (1 - SLIPPAGE_PCT)
    return (entry - planned_exit) + 2 * FEE_PER_SHARE


class PaperAccount:
    """Cash and long positions. Cash cannot be borrowed. Shorts are impossible."""

    def __init__(self, cash: float) -> None:
        if cash < 0:
            raise ValueError("starting cash cannot be negative")
        self.cash = cash
        self.positions: dict[str, Position] = {}
        self.last_prices: dict[str, float] = {}

    def mark(self, symbol: str, price: float) -> None:
        self.last_prices[symbol] = price

    def mark_all(self, prices: Mapping[str, float]) -> None:
        for symbol, price in prices.items():
            self.mark(symbol, price)

    def _price_of(self, symbol: str, pos: Position) -> float:
        return self.last_prices.get(symbol, pos.avg_price)

    def positions_value(self) -> float:
        total = 0.0
        for symbol, pos in self.positions.items():
            total += pos.qty * self._price_of(symbol, pos)
        return total

    def equity(self) -> float:
        return self.cash + self.positions_value()

    def qty_of(self, symbol: str) -> float:
        pos = self.positions.get(symbol)
        return pos.qty if pos else 0.0

    def buy(self, symbol: str, qty: float, price: float) -> tuple[float, float]:
        """Buy with cash on hand. Returns (filled qty, fees). Never borrows."""
        if qty <= 0 or price <= 0:
            return 0.0, 0.0
        if symbol in self.positions:
            return 0.0, 0.0  # one open lot per symbol; no pyramiding

        unit = price + FEE_PER_SHARE
        affordable = (self.cash * (1 - 1e-9)) / unit if unit > 0 and self.cash > 0 else 0.0
        qty = min(qty, affordable)
        if qty <= 1e-12:
            return 0.0, 0.0

        fees = qty * FEE_PER_SHARE
        cost = qty * price + fees
        if cost > self.cash:
            return 0.0, 0.0

        self.cash -= cost
        if self.cash < -1e-8:
            # A negative cash balance would be a loan. That is a simulator bug.
            raise RuntimeError("buy drove cash negative; leverage is not allowed")

        self.positions[symbol] = Position(
            symbol=symbol,
            qty=qty,
            avg_price=price,
            stop_price=stop_price_for(price),
        )
        return qty, fees

    def sell(self, symbol: str, price: float) -> tuple[float, float]:
        """Sell the whole long. Cannot sell more than is held, so no shorts.

        The caller chooses the fill price. A voluntary sale passes the quote;
        a hard stop passes the worse of the quote and the stop. Fees can push
        cash negative on a worthless print; the session then ends the episode.
        """
        pos = self.positions.get(symbol)
        if pos is None or pos.qty <= 0 or price < 0:
            return 0.0, 0.0

        qty = pos.qty
        fees = qty * FEE_PER_SHARE
        proceeds = qty * price - fees
        self.cash += proceeds
        del self.positions[symbol]
        return qty, fees

    def triggered_stops(self) -> list[str]:
        """Symbols whose last mark is at or through the protective stop."""
        hit: list[str] = []
        for symbol, pos in self.positions.items():
            price = self.last_prices.get(symbol)
            if price is not None and price <= pos.stop_price:
                hit.append(symbol)
        return sorted(hit)

    def snapshot(self) -> tuple[PositionView, ...]:
        return tuple(
            PositionView(p.symbol, p.qty, p.avg_price, p.stop_price)
            for p in self.positions.values()
        )


class RiskGate:
    """The trust boundary. Proposals come in; legal fills or refusals go out."""

    def __init__(self) -> None:
        self.day: str | None = None
        self.day_start_equity: float | None = None

    def roll_day(self, timestamp: str, equity_at_prior_close: float) -> None:
        """Anchor today's loss limit to equity from before today's prices.

        The first session uses starting equity. Later sessions use the prior
        close, so an overnight gap counts toward the 3% limit.
        """
        day = timestamp[:10]
        if day != self.day:
            self.day = day
            self.day_start_equity = equity_at_prior_close

    def daily_loss_hit(self, equity: float) -> bool:
        start = self.day_start_equity
        if start is None or start <= 0:
            return False
        return (start - equity) / start >= DAILY_LOSS_LIMIT

    def size_buy(self, equity: float, entry: float) -> float:
        """Share count whose planned stop-out costs at most 1% of equity."""
        if equity <= 0 or entry <= 0:
            return 0.0
        per_share = planned_risk_per_share(entry)
        if per_share <= 0:
            return 0.0
        return (equity * MAX_RISK_PER_TRADE) / per_share


class RuleBasedAgent:
    """First decision maker: 5-session moving-average cross.

    Replace this class with an LLM adapter that returns OrderProposal objects.
    Do not give that adapter a reference to PaperAccount or RiskGate.
    """

    LOOKBACK = 5

    def decide(self, view: MarketView) -> list[OrderProposal]:
        orders: list[OrderProposal] = []
        held = {symbol for symbol, pos in view.positions.items() if pos.qty > 0}

        for symbol in sorted(view.prices):
            price = view.prices[symbol]
            series = tuple(view.history.get(symbol, ())) + (price,)
            if len(series) < self.LOOKBACK + 1:
                continue

            sma_now = sum(series[-self.LOOKBACK :]) / self.LOOKBACK
            sma_prev = sum(series[-self.LOOKBACK - 1 : -1]) / self.LOOKBACK
            prev = series[-2]
            crossed_up = prev <= sma_prev and price > sma_now
            crossed_down = prev >= sma_prev and price < sma_now

            if symbol in held and crossed_down:
                orders.append(
                    OrderProposal(
                        symbol,
                        "sell",
                        "rule: close, price crossed below the 5-session average",
                    )
                )
            elif symbol not in held and crossed_up:
                orders.append(
                    OrderProposal(
                        symbol,
                        "buy",
                        "rule: open, price crossed above the 5-session average",
                    )
                )
        return orders


class SurvivalSession:
    """One episode. Marks the book, fires hard stops, then asks for proposals."""

    def __init__(
        self,
        starting_equity: float = STARTING_EQUITY,
        decision_maker: DecisionMaker | None = None,
    ) -> None:
        if starting_equity <= 0:
            raise ValueError("starting equity must be positive")
        self.starting_equity = starting_equity
        self.account = PaperAccount(starting_equity)
        self.gate = RiskGate()
        self.decision_maker = decision_maker or RuleBasedAgent()
        self.dead = False
        self.num_trades = 0

    def step(
        self,
        timestamp: str,
        prices: Mapping[str, float],
        history: Mapping[str, Sequence[float]],
    ) -> tuple[list[Fill], list[Block]]:
        """Advance one session. If equity is already <= 0, do nothing and die."""
        if self.dead:
            return [], []

        prior_equity = self.account.equity()
        if prior_equity <= 0:
            self.account.mark_all(prices)
            self.dead = True
            return [], []

        self.account.mark_all(prices)
        if self.account.equity() <= 0:
            self.dead = True
            return [], []

        self.gate.roll_day(timestamp, prior_equity)
        fills: list[Fill] = []
        blocks: list[Block] = []

        for symbol in self.account.triggered_stops():
            market = prices.get(symbol, self.account.last_prices[symbol])
            # Gap through the stop: sell at the market, which is worse than the stop.
            raw = min(market, self.account.positions[symbol].stop_price)
            fill = self._close(
                symbol,
                raw,
                timestamp,
                "hard stop: price breached the 5% risk cap",
            )
            if fill is not None:
                fills.append(fill)
            if self.account.equity() <= 0:
                self.dead = True
                return fills, blocks

        view = MarketView(
            timestamp=timestamp,
            prices=dict(prices),
            history={k: tuple(v) for k, v in history.items()},
            cash=self.account.cash,
            equity=self.account.equity(),
            positions={p.symbol: p for p in self.account.snapshot()},
        )

        for proposal in self.decision_maker.decide(view):
            if self.dead:
                break
            fill, block = self._apply(proposal, prices, timestamp)
            if fill is not None:
                fills.append(fill)
            if block is not None:
                blocks.append(block)
            if self.account.equity() <= 0:
                self.dead = True
                break

        return fills, blocks

    def _apply(
        self,
        proposal: OrderProposal,
        prices: Mapping[str, float],
        timestamp: str,
    ) -> tuple[Fill | None, Block | None]:
        side = proposal.side.lower().strip()
        symbol = proposal.symbol

        if side not in {"buy", "sell"}:
            return None, Block(timestamp, symbol, proposal.side, "blocked: side must be buy or sell")
        if symbol not in prices:
            return None, Block(timestamp, symbol, side, "blocked: no price for symbol")

        if side == "sell":
            if self.account.qty_of(symbol) <= 0:
                return None, Block(timestamp, symbol, side, "blocked: no long position to sell")
            # Closing a long is allowed on a down day. It reduces risk.
            fill = self._close(symbol, prices[symbol], timestamp, proposal.reason)
            return fill, None

        # Buys are the only way to add risk, so every limit below applies to them.
        if self.gate.daily_loss_hit(self.account.equity()):
            return None, Block(
                timestamp,
                symbol,
                side,
                "blocked: daily loss limit, down 3% today",
            )
        if self.account.qty_of(symbol) > 0:
            return None, Block(timestamp, symbol, side, "blocked: position already open")

        entry = execution_price(prices[symbol], "buy")
        qty = self.gate.size_buy(self.account.equity(), entry)
        filled, fees = self.account.buy(symbol, qty, entry)
        if filled <= 0:
            return None, Block(
                timestamp,
                symbol,
                side,
                "blocked: 1% risk cap or available cash is too small",
            )

        self.num_trades += 1
        return (
            Fill(
                timestamp=timestamp,
                symbol=symbol,
                side="buy",
                qty=filled,
                price=entry,
                fees=fees,
                reason=proposal.reason,
                equity_after=self.account.equity(),
            ),
            None,
        )

    def _close(self, symbol: str, raw_price: float, timestamp: str, reason: str) -> Fill | None:
        """Simulate a full exit at `raw_price` after adverse slippage."""
        if symbol not in self.account.positions:
            return None
        fill_price = execution_price(max(raw_price, 0.0), "sell")
        filled, fees = self.account.sell(symbol, fill_price)
        if filled <= 0:
            return None
        self.num_trades += 1
        return Fill(
            timestamp=timestamp,
            symbol=symbol,
            side="sell",
            qty=filled,
            price=fill_price,
            fees=fees,
            reason=reason,
            equity_after=self.account.equity(),
        )


def run_self_check() -> None:
    """Prove the rules that must never depend on the decision maker."""

    class BuyEverything:
        def decide(self, view: MarketView) -> list[OrderProposal]:
            return [
                OrderProposal(symbol, "buy", "self-check buy")
                for symbol in sorted(view.prices)
            ]

    session = SurvivalSession(STARTING_EQUITY, BuyEverything())
    prices = {"AAPL": 180.0, "MSFT": 400.0}
    fills, blocks = session.step("2026-01-02T16:00:00", prices, {})
    assert len(fills) == 2, fills
    assert blocks == []
    assert session.account.cash >= -1e-8

    for fill in fills:
        assert fill.side == "buy"
        risk = fill.qty * planned_risk_per_share(fill.price)
        assert risk <= STARTING_EQUITY * MAX_RISK_PER_TRADE + 1e-6, risk
        # Notional must have been payable with cash. No borrowed shares.
        assert fill.qty * fill.price + fill.fees <= STARTING_EQUITY + 1e-6

    # Second buy of a name already held is refused, even if the model asks.
    _, blocks = session.step("2026-01-02T16:00:00", prices, {})
    assert blocks and all("already open" in b.reason for b in blocks)
    assert session.num_trades == 2

    # Daily loss blocks new buys and still allows a risk-reducing sell.
    session.gate.day_start_equity = session.account.equity() / (1 - DAILY_LOSS_LIMIT)

    class SellAaplBuyMsft:
        def decide(self, view: MarketView) -> list[OrderProposal]:
            return [
                OrderProposal("AAPL", "sell", "self-check sell"),
                OrderProposal("NEW", "buy", "self-check should be blocked"),
            ]

    session.decision_maker = SellAaplBuyMsft()
    fills, blocks = session.step(
        "2026-01-02T16:00:00",
        {**prices, "NEW": 50.0},
        {},
    )
    assert any(f.symbol == "AAPL" and f.side == "sell" for f in fills), fills
    assert any(b.symbol == "NEW" and "daily loss" in b.reason for b in blocks), blocks
    assert "AAPL" not in session.account.positions

    # Short sale and unknown side never create a position.
    class BadIdeas:
        def decide(self, view: MarketView) -> list[OrderProposal]:
            return [
                OrderProposal("MSFT", "short", "no"),
                OrderProposal("GHOST", "buy", "no price"),
            ]

    session.decision_maker = BadIdeas()
    session.gate.day_start_equity = session.account.equity()
    fills, blocks = session.step("2026-01-03T16:00:00", {"MSFT": 400.0}, {})
    assert fills == []
    assert {b.side for b in blocks} >= {"short", "buy"}
    assert session.account.qty_of("MSFT") > 0  # a short proposal must not flip the long

    # The protective stop is enforced even when the model wants to hold.
    class Hold:
        def decide(self, view: MarketView) -> list[OrderProposal]:
            return []

    stopped = SurvivalSession(STARTING_EQUITY, BuyEverything())
    stopped.step("2026-02-02T16:00:00", {"AAPL": 100.0}, {})
    assert "AAPL" in stopped.account.positions
    stop = stopped.account.positions["AAPL"].stop_price
    stopped.decision_maker = Hold()
    fills, _ = stopped.step("2026-02-03T16:00:00", {"AAPL": round(stop - 1.0, 4)}, {})
    assert any(f.side == "sell" and f.reason.startswith("hard stop") for f in fills), fills
    assert "AAPL" not in stopped.account.positions
    assert stopped.account.cash > 0

    # Equity at zero ends the episode before any new proposal can trade.
    class StillBuying:
        def decide(self, view: MarketView) -> list[OrderProposal]:
            return [OrderProposal("DEAD", "buy", "should never fill")]

    ruined = SurvivalSession(STARTING_EQUITY, StillBuying())
    ruined.account.cash = 0.0
    ruined.account.positions["DEAD"] = Position("DEAD", qty=1.0, avg_price=10.0, stop_price=9.0)
    fills, blocks = ruined.step("2026-01-04T16:00:00", {"DEAD": 0.0}, {})
    assert ruined.dead
    assert ruined.account.equity() <= 0
    assert fills == [] and blocks == []

    # A gap through the stops counts from the prior close. Re-entry the same
    # day is refused once the account is down 3%, even if the model asks.
    class BuyAll:
        def decide(self, view: MarketView) -> list[OrderProposal]:
            return [OrderProposal(symbol, "buy", "re-entry") for symbol in sorted(view.prices)]

    gapped = SurvivalSession(STARTING_EQUITY, BuyAll())
    quotes = {"AAPL": 100.0, "MSFT": 100.0, "SPY": 100.0}
    gapped.step("2026-04-01T16:00:00", quotes, {})
    assert len(gapped.account.positions) == 3
    crashed = {symbol: 94.0 for symbol in quotes}
    fills, blocks = gapped.step("2026-04-02T16:00:00", crashed, {})
    assert fills and all(f.side == "sell" and f.reason.startswith("hard stop") for f in fills)
    assert len(blocks) == 3
    assert all("daily loss" in b.reason for b in blocks)
    assert gapped.account.positions == {}
    assert gapped.account.cash > 0

    # A normal empty book is not dead.
    alive = SurvivalSession(STARTING_EQUITY)
    alive.account.mark_all({"AAPL": 180.0})
    assert alive.account.equity() == STARTING_EQUITY
    assert not alive.dead
