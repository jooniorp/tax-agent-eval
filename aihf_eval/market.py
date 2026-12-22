"""Made-up daily prices for the fictional companies, so the target's own backtest can run on them (milestone 14).

`MarketClient` wraps a `SyntheticDataClient` and answers `get_prices`; everything else comes from the wrapped client.
A price is a seeded random walk: one market factor shared by all names, plus each name's own noise. Every weekday is a
session (no holidays). The index `INDEX` is the market factor alone and stands in for the mandate's benchmark, so no
real ticker appears anywhere.

The prices know NOTHING about the fundamentals. That is on purpose: a link between the two would be our own invention,
and the profit or loss a fault causes would then only measure that invention. So a backtest on these prices says how
far a fault moves the book away from the clean book, never whether it made or lost money because of the fault.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left, bisect_right
from datetime import date, timedelta

from hedge_fund.data.models import Price

from aihf_eval.synthetic import TICKERS

INDEX = "SYNMKT"
FIRST_DAY, LAST_DAY = date(2024, 1, 1), date(2026, 2, 27)
MARKET_VOL, OWN_VOL, MARKET_DRIFT = 0.12, 0.18, 0.06     # per year
_YEAR = 252


def sessions(start: str, end: str) -> list[str]:
    """Every weekday in [start, end]."""
    day, last, out = date.fromisoformat(start), date.fromisoformat(end), []
    while day <= last:
        if day.weekday() < 5:
            out.append(day.isoformat())
        day += timedelta(days=1)
    return out


class MarketClient:
    """`base` plus made-up daily bars for its tickers and for `INDEX`."""

    def __init__(self, base, seed: int = 0, tickers: tuple[str, ...] = TICKERS) -> None:
        self.base = base
        self._days = sessions(FIRST_DAY.isoformat(), LAST_DAY.isoformat())
        rng = random.Random(f"{seed}-market")
        scale = 1 / math.sqrt(_YEAR)
        market = [rng.gauss(MARKET_DRIFT / _YEAR, MARKET_VOL * scale) for _ in self._days]
        self._bars = {INDEX: self._walk(market, 500.0, rng)}
        for ticker in tickers:
            own = random.Random(f"{seed}-{ticker}-price")
            moves = [m + own.gauss(0.0, OWN_VOL * scale) for m in market]
            self._bars[ticker] = self._walk(moves, own.uniform(20.0, 200.0), own)

    def _walk(self, moves: list[float], first: float, rng: random.Random) -> list[Price]:
        bars, close = [], first
        for day, move in zip(self._days, moves):
            opened, close = close, close * math.exp(move)
            low, high = sorted((opened, close))
            bars.append(Price(open=round(opened, 4), close=round(close, 4), high=round(high, 4), low=round(low, 4),
                              volume=rng.randint(1_000_000, 5_000_000), time=day))
        return bars

    def __getattr__(self, name):
        return getattr(self.base, name)

    def get_prices(self, ticker: str, start_date: str, end_date: str, interval: str = "day", interval_multiplier: int = 1) -> list[Price]:
        if interval != "day" or interval_multiplier != 1:
            raise NotImplementedError("the synthetic market has daily bars only")
        bars = self._bars.get(ticker)
        if bars is None:
            return []
        return bars[bisect_left(self._days, start_date[:10]):bisect_right(self._days, end_date[:10])]
