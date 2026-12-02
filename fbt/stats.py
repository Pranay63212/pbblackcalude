"""Summary of the paper trades the auto trader logged (results/paper_trades.csv).

  py -m fbt.stats                      # default log
  py -m fbt.stats --file other.csv

It reports what happened and how sure we can be. It never claims an edge unless the
95% confidence interval of the average R is entirely above zero, and even then only
for these trades (past paper results, small samples, no guarantee).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

DEFAULT_LOG = os.path.join("results", "paper_trades.csv")
NEEDED = ("symbol", "net_pnl_est", "r_multiple", "exit_time_ct")


class StatsError(RuntimeError):
    pass


def load_trades(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise StatsError(f"No trade log at {path}. It is created after the first paper trade closes. "
                         "Run this from the pbblackcalude folder.")
    df = pd.read_csv(path)
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        raise StatsError(f"{path} is missing columns {missing}")
    df = df.dropna(subset=["net_pnl_est", "r_multiple"])
    df["exit_time_ct"] = pd.to_datetime(df["exit_time_ct"], utc=True, errors="coerce")
    return df.sort_values("exit_time_ct").reset_index(drop=True)


def bootstrap_ci(r: np.ndarray, n_boot: int = 10_000, seed: int = 7):
    if len(r) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(r, size=(n_boot, len(r)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(df: pd.DataFrame) -> dict:
    pnl = df["net_pnl_est"].to_numpy(float)
    r = df["r_multiple"].to_numpy(float)
    n = len(df)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    equity = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    lo, hi = bootstrap_ci(r)
    return {
        "trades": n,
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl <= 0).sum()),
        "win_rate": (pnl > 0).mean() * 100 if n else float("nan"),
        "net_pnl": float(pnl.sum()),
        "total_r": float(r.sum()),
        "avg_r": float(r.mean()) if n else float("nan"),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf"),
        "max_drawdown": float((equity - peak).min()) if n else 0.0,
        "ci_low": lo,
        "ci_high": hi,
        "first": df["exit_time_ct"].min(),
        "last": df["exit_time_ct"].max(),
    }


def verdict(s: dict) -> str:
    n = s["trades"]
    if n < 30:
        return (f"TOO FEW TRADES ({n}) to judge. Results this small are mostly luck; "
                "keep paper trading (aim for 100+).")
    if s["ci_low"] > 0:
        return ("Average R is above zero with 95% confidence for THESE paper trades. Promising, not proof: "
                "check it holds on new trades before risking money.")
    if s["ci_high"] < 0:
        return "Average R is below zero with 95% confidence: on this evidence the strategy loses money."
    return "NOT DISTINGUISHABLE FROM ZERO: the results could be luck either way. Keep collecting trades."


def report(df: pd.DataFrame) -> str:
    s = summarize(df)
    f = lambda x: f"${x:,.2f}"
    pf = "n/a" if math.isinf(s["profit_factor"]) else f"{s['profit_factor']:.2f}"
    lines = [
        f"PAPER TRADING RESULTS  ({s['first']:%b %d} - {s['last']:%b %d}, Alpaca paper, not real money)",
        f"  Trades        {s['trades']}   ({s['wins']} wins / {s['losses']} losses, win rate {s['win_rate']:.0f}%)",
        f"  Net P&L       {f(s['net_pnl'])}   (estimated, after fees)",
        f"  Total R       {s['total_r']:+.2f}R    average {s['avg_r']:+.2f}R per trade",
        f"  Avg win/loss  {f(s['avg_win'])} / {f(s['avg_loss'])}    profit factor {pf}",
        f"  Max drawdown  {f(s['max_drawdown'])}",
        f"  95% range for average R: {s['ci_low']:+.2f}R to {s['ci_high']:+.2f}R",
        "",
        "  By symbol:",
    ]
    for sym, g in df.groupby("symbol"):
        lines.append(f"    {sym:<4} {len(g):>3} trades  {f(g['net_pnl_est'].sum()):>12}  {g['r_multiple'].sum():+.2f}R  "
                     f"win rate {(g['net_pnl_est'] > 0).mean() * 100:.0f}%")
    lines += ["", "VERDICT: " + verdict(s)]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Summarize logged paper trades")
    ap.add_argument("--file", default=DEFAULT_LOG)
    args = ap.parse_args(argv)
    try:
        df = load_trades(args.file)
    except StatsError as exc:
        print(f"STATS: {exc}", file=sys.stderr)
        return 2
    if df.empty:
        print("No closed paper trades logged yet.")
        return 0
    print(report(df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
