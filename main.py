"""
main.py — run one survival-agent episode.

The default path is a local paper simulation. `--broker` connects to Alpaca
and can submit orders after the risk gate. Live orders stay off unless
`--live` and SURVIVAL_ALLOW_LIVE=1 are both set.
"""

from __future__ import annotations

import argparse
import math
import tempfile
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from agent import (
    STARTING_EQUITY,
    Block,
    Fill,
    Position,
    SurvivalSession,
    run_self_check,
)
from broker import BrokerError, execute_broker_session, parse_symbols, run_broker_self_check
from database import Database

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "survival.db"

SYMBOLS = ("AAPL", "MSFT", "SPY")
BASE_PRICES = {"AAPL": 180.0, "MSFT": 400.0, "SPY": 520.0}
PHASE = {"AAPL": 0.0, "MSFT": 1.3, "SPY": 2.6}


def trading_days(count: int, start: date = date(2026, 1, 5)) -> list[date]:
    """`count` weekdays beginning at `start`."""
    days: list[date] = []
    cursor = start
    while len(days) < count:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def sample_sessions(days: int, scenario: str) -> list[tuple[str, dict[str, float]]]:
    """Deterministic sample prices.

    `sample` is a slow wave with a small upward drift.
    `crash` uses the same wave, then marks prices down 10% each session
    after session 12 so the daily-loss rule and the hard stops have work to do.
    """
    sessions: list[tuple[str, dict[str, float]]] = []
    for i, day in enumerate(trading_days(days)):
        prices: dict[str, float] = {}
        for symbol in SYMBOLS:
            wave = 1 + 0.08 * math.sin((i + PHASE[symbol]) / 2.5) + 0.0015 * i
            price = BASE_PRICES[symbol] * wave
            if scenario == "crash" and i >= 12:
                price *= 0.90 ** (i - 11)
            prices[symbol] = round(max(price, 0.01), 4)
        sessions.append((f"{day.isoformat()}T16:00:00", prices))
    return sessions


def _print_fill(fill: Fill) -> None:
    print(
        f"{fill.timestamp[:16]}  {fill.side.upper():4}  {fill.symbol:<5}  "
        f"qty {fill.qty:.4f}  @ ${fill.price:,.4f}  "
        f"fee ${fill.fees:.4f}  equity ${fill.equity_after:,.2f}"
    )
    print(f"                 {fill.reason}")


def _print_summary(
    survived: bool,
    starting_equity: float,
    final_equity: float,
    num_trades: int,
    cash: float,
    positions_value: float,
    blocks: list[Block],
    scenario: str,
) -> None:
    print()
    print("=" * 64)
    print("EPISODE SUMMARY")
    print("=" * 64)
    print(f"Result:            {'SURVIVED' if survived else 'DIED'}")
    if not survived:
        print("Trading stopped because equity reached $0 or below.")
    print(f"Scenario:          {scenario}")
    print(f"Starting equity:   ${starting_equity:,.2f}")
    print(f"Final equity:      ${final_equity:,.2f}")
    print(f"P&L:               ${final_equity - starting_equity:,.2f}")
    print(f"Trades:            {num_trades}")
    print(f"Cash:              ${cash:,.2f}")
    print(f"Positions value:   ${positions_value:,.2f}")
    print(f"Risk blocks:       {len(blocks)}")
    if blocks:
        counts = Counter(block.reason for block in blocks)
        for reason, count in counts.most_common():
            print(f"  {count:3d}  {reason}")
    print("=" * 64)
    print()


def run_episode(
    db: Database,
    sessions: list[tuple[str, dict[str, float]]],
    scenario: str = "sample",
    session: SurvivalSession | None = None,
) -> dict:
    """Walk sample sessions, log every fill, and stop if the account dies."""
    agent = session or SurvivalSession(STARTING_EQUITY)
    episode_id = db.start_episode(agent.starting_equity)
    history: dict[str, list[float]] = {}
    blocks: list[Block] = []
    survived = True

    print(
        f"survival-agent  |  paper only  |  starting equity ${agent.starting_equity:,.2f}"
    )
    print(f"scenario: {scenario}  |  sessions: {len(sessions)}")
    print()

    for timestamp, prices in sessions:
        fills, step_blocks = agent.step(timestamp, prices, history)
        blocks.extend(step_blocks)
        for fill in fills:
            db.log_trade(
                episode_id,
                fill.timestamp,
                fill.symbol,
                fill.side,
                fill.qty,
                fill.price,
                fill.fees,
                fill.reason,
                fill.equity_after,
            )
            _print_fill(fill)

        equity = agent.account.equity()
        db.log_snapshot(
            episode_id,
            timestamp,
            agent.account.cash,
            agent.account.positions_value(),
            equity,
        )
        for symbol, price in prices.items():
            history.setdefault(symbol, []).append(price)

        if agent.dead or equity <= 0:
            survived = False
            break

    final_equity = agent.account.equity()
    if final_equity <= 0:
        survived = False
    db.end_episode(episode_id, final_equity, survived, agent.num_trades)
    _print_summary(
        survived,
        agent.starting_equity,
        final_equity,
        agent.num_trades,
        agent.account.cash,
        agent.account.positions_value(),
        blocks,
        scenario,
    )
    return {
        "episode_id": episode_id,
        "survived": survived,
        "final_equity": final_equity,
        "num_trades": agent.num_trades,
        "blocks": blocks,
    }


def self_check() -> None:
    """Run the in-code rule tests, then record a synthetic death in a temp db."""
    run_self_check()
    with tempfile.TemporaryDirectory() as tmp:
        with Database(Path(tmp) / "survival.db") as db:
            print("Kill-switch drill: a worthless position, not a strategy test.")
            ruined = SurvivalSession(STARTING_EQUITY)
            ruined.account.cash = 0.0
            ruined.account.positions["DEAD"] = Position(
                "DEAD", qty=1.0, avg_price=10.0, stop_price=9.0
            )
            result = run_episode(
                db,
                [("2026-03-02T16:00:00", {"DEAD": 0.0})],
                scenario="kill-switch",
                session=ruined,
            )
            assert result["survived"] is False
            assert result["final_equity"] <= 0
            row = db.conn.execute(
                "SELECT survived, final_equity, num_trades FROM episodes WHERE id = ?",
                (result["episode_id"],),
            ).fetchone()
            assert row is not None
            assert row[0] == 0
            assert row[1] <= 0
            tables = {
                name
                for (name,) in db.conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            assert {"episodes", "trades", "equity_snapshots"} <= tables
    run_broker_self_check()
    print("Self-check passed.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a survival-agent episode. Default is local paper. --broker sends orders."
    )
    parser.add_argument(
        "--scenario",
        choices=("sample", "crash"),
        default="sample",
        help="sample is a calm wave; crash forces a selloff after session 12",
    )
    parser.add_argument("--days", type=int, default=40, help="weekday sessions to play")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="verify the hard risk rules, including the equity <= 0 kill switch",
    )
    parser.add_argument(
        "--broker",
        action="store_true",
        help="connect to Alpaca and submit risk-checked orders (paper host by default)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="with --broker, use the live Alpaca host; also requires SURVIVAL_ALLOW_LIVE=1",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="with --broker, connect and print orders without submitting them",
    )
    parser.add_argument(
        "--symbols",
        default="AAPL,MSFT,SPY",
        help="comma-separated symbols for --broker (default: AAPL,MSFT,SPY)",
    )
    args = parser.parse_args()

    if args.days < 1:
        raise SystemExit("--days must be at least 1")
    if args.live and not args.broker:
        raise SystemExit("--live is only valid with --broker")
    if args.dry_run and not args.broker:
        raise SystemExit("--dry-run is only valid with --broker")

    if args.self_check:
        self_check()
        return

    if args.broker:
        try:
            execute_broker_session(args.live, parse_symbols(args.symbols), args.dry_run)
        except BrokerError as exc:
            raise SystemExit(str(exc)) from exc
        return

    sessions = sample_sessions(args.days, args.scenario)
    with Database(DB_PATH) as db:
        run_episode(db, sessions, scenario=args.scenario)


if __name__ == "__main__":
    main()
