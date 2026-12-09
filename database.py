"""
database.py — local SQLite log for paper-trading episodes.

The file at data/survival.db is created on first use. Nothing here opens a
network connection or a brokerage account.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class Database:
    """Episodes, fills, and equity snapshots in one local SQLite file."""

    def __init__(self, db_path: str | Path = "data/survival.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._create_tables()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _create_tables(self) -> None:
        # episode_id is the link from a fill or snapshot back to its episode.
        # The rest of each table matches the project schema.
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TEXT NOT NULL,
                end_time TEXT,
                starting_equity REAL NOT NULL,
                final_equity REAL,
                survived INTEGER NOT NULL DEFAULT 1,
                num_trades INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                price REAL NOT NULL,
                fees REAL NOT NULL DEFAULT 0.0,
                reason TEXT,
                equity_after REAL NOT NULL,
                episode_id INTEGER,
                FOREIGN KEY (episode_id) REFERENCES episodes(id)
            );

            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                cash REAL NOT NULL,
                positions_value REAL NOT NULL,
                total_equity REAL NOT NULL,
                episode_id INTEGER,
                FOREIGN KEY (episode_id) REFERENCES episodes(id)
            );
            """
        )
        self.conn.commit()

    def start_episode(self, starting_equity: float) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO episodes (start_time, starting_equity, survived, num_trades)
            VALUES (?, ?, 1, 0)
            """,
            (_now(), starting_equity),
        )
        self.conn.commit()
        episode_id = cur.lastrowid
        if episode_id is None:
            raise RuntimeError("SQLite did not return an episode id")
        return episode_id

    def end_episode(
        self,
        episode_id: int,
        final_equity: float,
        survived: bool,
        num_trades: int,
    ) -> None:
        self.conn.execute(
            """
            UPDATE episodes
            SET end_time = ?, final_equity = ?, survived = ?, num_trades = ?
            WHERE id = ?
            """,
            (_now(), final_equity, 1 if survived else 0, num_trades, episode_id),
        )
        self.conn.commit()

    def log_trade(
        self,
        episode_id: int,
        timestamp: str,
        symbol: str,
        side: str,
        qty: float,
        price: float,
        fees: float,
        reason: str,
        equity_after: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO trades (
                timestamp, symbol, side, qty, price, fees, reason,
                equity_after, episode_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (timestamp, symbol, side, qty, price, fees, reason, equity_after, episode_id),
        )
        self.conn.commit()

    def log_snapshot(
        self,
        episode_id: int,
        timestamp: str,
        cash: float,
        positions_value: float,
        total_equity: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO equity_snapshots (
                timestamp, cash, positions_value, total_equity, episode_id
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (timestamp, cash, positions_value, total_equity, episode_id),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
