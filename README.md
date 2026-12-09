# survival-agent

Paper-trading simulator for a **$10,000** account. If equity reaches **$0 or below**, the episode stops immediately and the agent is marked dead.

`python main.py` stays on this machine and only simulates fills. `python main.py --broker` connects to Alpaca and can submit orders. The paper host is the default. Live orders also require `--live` and `SURVIVAL_ALLOW_LIVE=1`. API keys stay in the environment, not in this repo.

## Rules enforced in code

The decision maker only proposes a symbol and a side. `RiskGate` and `PaperAccount` apply the limits below to every proposal, including a future LLM.

| Rule | What the code does |
| --- | --- |
| Starting equity | $10,000 simulated cash |
| Hard death | Equity `<= 0` ends the episode before any new order |
| Max risk per trade | A buy is sized so a 5% stop, exit slippage, and fees cost at most 1% of current equity |
| Hard stop | That 5% stop is stored on the position and sold by the session even if the model wants to hold |
| Daily loss limit | No new buys once the account is down 3% from the prior close. Sells and hard stops still run |
| No leverage | Buys cannot spend more than cash. Sells cannot exceed the long. Shorts are rejected |
| Fees | $0.005 per share |
| Slippage | 5 basis points against the fill (about 0.1% round trip), on top of the per-share fee |

Share counts can be fractional so a position can match the 1% risk budget exactly.

A gap through the stop can lose more than the planned 1%. The daily loss limit and the death check are the backstops for that.

## Layout

```
survival-agent/
├── main.py           # runs one episode and prints the summary
├── agent.py          # proposals, risk gate, paper account, hard stops
├── broker.py         # Alpaca connection and order submission
├── database.py       # SQLite logging
├── data/survival.db  # created on first run
├── requirements.txt
└── README.md
```

## Run

Python 3.10 or newer. No packages to install.

```bash
cd survival-agent
python main.py
python main.py --scenario crash
python main.py --self-check
```

## Broker orders

`--broker` reads the Alpaca account, loads daily bars for the requested symbols, and submits only the orders that pass the risk gate. A buy is a market order with a 5% stop attached at the broker. A sell closes the long the account already holds and cannot open a short. The default symbol list is still AAPL, MSFT, and SPY; pass `--symbols` to use others.

```bash
export APCA_API_KEY_ID="your-paper-key"
export APCA_API_SECRET_KEY="your-paper-secret"
python main.py --broker --dry-run
python main.py --broker
python main.py --broker --symbols AAPL,MSFT,SPY,QQQ
```

Real-money orders use the live host only when both of these are set:

```bash
export SURVIVAL_ALLOW_LIVE=1
python main.py --broker --live
```

Without `SURVIVAL_ALLOW_LIVE=1`, `--live` stops before any connection. Equity at or below $0 sends nothing.

`sample` plays 40 weekday sessions of a deterministic price wave for AAPL, MSFT, and SPY. The wave is there so the rules are easy to see. It is not a forecast, and a profit on it is not evidence about real markets.

`crash` uses the same wave, then cuts prices 10% each session after session 12. Open positions are stopped out.

`--self-check` asserts the 1% sizer, the no-borrow rule, the no-short rule, the hard stop, the 3% daily block, and a synthetic equity-at-zero death. The death drill writes a temporary database, not `data/survival.db`.

A sample run:

```
Result:            SURVIVED
Scenario:          sample
Starting equity:   $10,000.00
Final equity:      $11,616.73
P&L:               $1,616.73
Trades:            12
Cash:              $11,616.73
Positions value:   $0.00
Risk blocks:       0
```

A crash run stops the one open position out and survives at $9,850.27. The loss is larger than 1% because the price gapped through the 5% stop.

## Database

`data/survival.db` has three tables:

- `episodes` — `id, start_time, end_time, starting_equity, final_equity, survived, num_trades`
- `trades` — `id, timestamp, symbol, side, qty, price, fees, reason, equity_after`
- `equity_snapshots` — `id, timestamp, cash, positions_value, total_equity`

`trades` and `equity_snapshots` also store `episode_id` so several episodes can share one file. `survived` is `1` or `0`.

## Swapping the decision maker for an LLM

`RuleBasedAgent.decide` looks at a 5-session average and returns `OrderProposal` objects. An LLM adapter has the same job: read a `MarketView`, return proposals, and stop there.

```python
from agent import MarketView, OrderProposal, SurvivalSession

class LlmDecisionMaker:
    def decide(self, view: MarketView) -> list[OrderProposal]:
        # Ask the model what it wants to do. Ignore any size it suggests.
        return [OrderProposal("AAPL", "buy", "llm: your reason here")]

session = SurvivalSession(decision_maker=LlmDecisionMaker())
```

Pass that `session` into `run_episode`. Do not give the model `PaperAccount`, `RiskGate`, or a way to place orders. The session will resize, reject, or stop the idea in code.
