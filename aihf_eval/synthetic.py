"""A fictional-company data provider for the ai-hedge-fund pipeline (the data layer's test bed).

`SyntheticDataClient` implements the target's `DataClient` protocol (hedge_fund/data/protocol.py) with seeded,
made-up companies. It needs no API key and makes no network call, and every ticker is obviously fake (SYN01...).
Nothing here is market data.

The protocol's contract is kept: a row is returned only if it was publicly filed by `end_date` (the filing date,
not the report period), newest first; an unknown ticker has no data (empty / None). Only fundamentals and
earnings history exist in this fictional world: prices, news and insider trades return empty (they genuinely do
not exist here), and the screener, which has no meaning for a handful of companies, raises NotImplementedError.

The earnings history contains the traps the PEAD rule has to handle: a duplicate 8-K for the same quarter filed
a few days later (possibly with another surprise), an 8-K filed so late that it is a retrospective restatement,
a quarter with only a 10-Q, and a record without a filing date. Every record also carries the actual and the
estimated EPS, consistent with its BEAT / MISS / MEET label, as a real feed does (the numbers are made up; they
only give a row check something to compare the label with).
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from hedge_fund.data.models import CompanyFacts, EarningsData, EarningsRecord, FinancialMetrics

QUARTERS = 24                       # 2020-03-31 ... 2025-12-31
FIRST_QUARTER_END = date(2020, 3, 31)
TICKERS = tuple(f"SYN{i:02d}" for i in range(1, 9))
SECTORS = ("Technology", "Healthcare", "Industrials", "Consumer", "Energy", "Financials", "Utilities", "Materials")


def _quarter_end(index: int) -> date:
    month = 3 * (index % 4 + 1)
    year = FIRST_QUARTER_END.year + index // 4
    day = 31 if month in (3, 12) else 30
    return date(year, month, day)


def _iso(d: date) -> str:
    return d.isoformat()


class SyntheticDataClient:
    """Seeded fictional companies behind the `DataClient` protocol."""

    def __init__(self, seed: int = 0, tickers: tuple[str, ...] = TICKERS) -> None:
        self.seed = seed
        self._facts: dict[str, CompanyFacts] = {}
        self._metrics: dict[str, list[FinancialMetrics]] = {}      # newest report period first
        self._earnings: dict[str, list[EarningsRecord]] = {}        # newest filing first
        for index, ticker in enumerate(tickers):
            rng = random.Random(f"{seed}-{ticker}")
            self._facts[ticker] = CompanyFacts(
                ticker=ticker, name=f"Synthetic Company {ticker[3:]}", sector=SECTORS[index % len(SECTORS)],
                industry=f"{SECTORS[index % len(SECTORS)]} industry",       # neutral: the industry is part of the prompt an LLM reads
            )
            self._metrics[ticker] = self._make_metrics(ticker, rng, sparse=(index == len(tickers) - 2),
                                                       loss_making=(index == len(tickers) - 1))
            self._earnings[ticker] = self._make_earnings(ticker, rng, seed)

    # ------------------------------------------------------------------ generation

    @staticmethod
    def _make_metrics(ticker: str, rng: random.Random, *, sparse: bool, loss_making: bool) -> list[FinancialMetrics]:
        eps = rng.uniform(1.0, 5.0) * (-0.4 if loss_making else 1.0)
        bvps = rng.uniform(10.0, 40.0)
        fcf = rng.uniform(0.5, 3.0)
        gross, net = rng.uniform(0.30, 0.60), rng.uniform(0.05, 0.20)
        roe, debt, current = rng.uniform(0.08, 0.25), rng.uniform(0.2, 1.5), rng.uniform(0.9, 2.5)
        cap = rng.uniform(1e9, 5e10)
        rows: list[FinancialMetrics] = []
        for q in range(QUARTERS):                                   # oldest first while generating
            eps = eps + (rng.uniform(-0.05, 0.25) if not loss_making else rng.uniform(0.05, 0.35))
            bvps *= 1 + rng.uniform(0.0, 0.03)
            fcf = max(0.1, fcf * (1 + rng.uniform(-0.05, 0.08)))
            gross = min(0.9, max(0.1, gross + rng.uniform(-0.01, 0.01)))
            net = min(0.5, max(-0.2, net + rng.uniform(-0.01, 0.01)))
            roe = max(0.01, roe + rng.uniform(-0.01, 0.01))
            debt = max(0.05, debt + rng.uniform(-0.05, 0.05))
            current = max(0.5, current + rng.uniform(-0.05, 0.05))
            cap *= 1 + rng.uniform(-0.10, 0.12)
            period_end = _quarter_end(q)
            filed = period_end + timedelta(days=rng.randint(35, 44))
            row = {
                "ticker": ticker, "report_period": _iso(period_end), "period": "ttm", "currency": "USD",
                "filing_date": _iso(filed), "market_cap": round(cap, 2),
                "price_to_earnings_ratio": round(rng.uniform(8, 30), 2), "return_on_equity": round(roe, 4),
                "gross_margin": round(gross, 4), "operating_margin": round(net + 0.05, 4), "net_margin": round(net, 4),
                "debt_to_equity": round(debt, 4), "current_ratio": round(current, 4),
                "revenue_growth": round(rng.uniform(-0.05, 0.20), 4), "earnings_per_share": round(eps, 4),
                "book_value_per_share": round(bvps, 4), "free_cash_flow_per_share": round(fcf, 4),
            }
            if sparse and q % 5 == 2:                               # missing prints the aggregates must skip
                row["gross_margin"] = None
                row["return_on_equity"] = None
                row["book_value_per_share"] = None
            rows.append(FinancialMetrics(**row))
        rows.reverse()                                               # newest first
        return rows

    @staticmethod
    def _make_earnings(ticker: str, rng: random.Random, seed: int = 0) -> list[EarningsRecord]:
        records: list[EarningsRecord] = []

        def add(period_end: date, source: str, filed: date | None, surprise: str) -> None:
            # The EPS numbers come from their own generator, keyed by the record, so they never disturb the draws above.
            numbers = random.Random(f"{seed}-{ticker}-eps-{period_end}-{source}-{filed}")
            estimate = round(numbers.uniform(0.4, 3.0), 2)
            step = max(0.01, round(estimate * numbers.uniform(0.02, 0.15), 2))
            actual = {"BEAT": estimate + step, "MISS": estimate - step}.get(surprise, estimate)
            records.append(EarningsRecord(
                ticker=ticker, report_period=_iso(period_end), source_type=source,
                filing_date=_iso(filed) if filed else None, fiscal_period=f"{period_end.year}-Q{(period_end.month - 1) // 3 + 1}",
                quarterly=EarningsData(eps_surprise=surprise, earnings_per_share=round(actual, 2),
                                       estimated_earnings_per_share=estimate),
            ))

        for q in range(QUARTERS):
            period_end = _quarter_end(q)
            surprise = rng.choices(("BEAT", "MISS", "MEET"), weights=(45, 30, 25))[0]
            trap = rng.random()
            if trap < 0.10:                                          # only a late 8-K: a retrospective restatement
                add(period_end, "8-K", period_end + timedelta(days=rng.randint(46, 70)), surprise)
            elif trap < 0.18:                                        # no 8-K at all: only the 10-Q
                pass
            else:
                filed = period_end + timedelta(days=rng.randint(18, 34))
                add(period_end, "8-K", filed, surprise)
                if rng.random() < 0.20:                              # a duplicate 8-K a few days later, maybe another surprise
                    add(period_end, "8-K", filed + timedelta(days=rng.randint(2, 6)),
                        rng.choices(("BEAT", "MISS", "MEET"), weights=(45, 30, 25))[0])
            form = "10-K" if period_end.month == 12 else "10-Q"
            add(period_end, form, period_end + timedelta(days=rng.randint(38, 60)), surprise)
            if rng.random() < 0.05:                                  # a record without a filing date
                add(period_end, "8-K", None, surprise)
        records.sort(key=lambda r: r.filing_date or "", reverse=True)
        return records

    # ------------------------------------------------------------------ DataClient protocol

    def get_financial_metrics(self, ticker: str, end_date: str, period: str = "ttm", limit: int = 10) -> list[FinancialMetrics]:
        if period != "ttm":
            return []
        cutoff = end_date[:10]
        rows = [r for r in self._metrics.get(ticker, []) if r.filing_date is not None and r.filing_date <= cutoff]
        return [r.model_copy() for r in rows[:limit]]              # a row holds plain values only, so a flat copy is a full one

    def get_earnings_history(self, ticker: str, limit: int = 12) -> list[EarningsRecord]:
        return [r.model_copy(deep=True) for r in self._earnings.get(ticker, [])[:limit]]

    def get_company_facts(self, ticker: str) -> CompanyFacts | None:
        facts = self._facts.get(ticker)
        return facts.model_copy(deep=True) if facts else None

    def get_market_cap(self, ticker: str, end_date: str) -> float | None:
        rows = self.get_financial_metrics(ticker, end_date, limit=1)
        return rows[0].market_cap if rows else None

    # There is nothing to return for these in the fictional world; "no data" is the honest answer, not a failure.
    def get_prices(self, ticker: str, start_date: str, end_date: str, **kwargs) -> list:
        return []

    def get_snapshot(self, ticker: str):
        return None

    def get_news(self, ticker: str, end_date: str, start_date: str | None = None, limit: int = 1000) -> list:
        return []

    def get_insider_trades(self, ticker: str, end_date: str, start_date: str | None = None, limit: int = 1000) -> list:
        return []

    def get_earnings(self, ticker: str):
        return None

    def screen(self, as_of: str, filters, *, order_by=None, limit: int = 0):
        raise NotImplementedError("the synthetic world has no screener")

    def screener_fields(self):
        raise NotImplementedError("the synthetic world has no screener")
