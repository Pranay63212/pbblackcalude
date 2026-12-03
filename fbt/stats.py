"""Summary of the scanner's paper trades.

  py -m fbt.stats                      # from your Alpaca paper account (needs the APCA_* keys)
  py -m fbt.stats --source file        # from results/paper_trades.csv on this computer
  py -m fbt.stats --file other.csv

From Alpaca, trades are rebuilt from the account's actual fills, so the history is the same
on every computer. Only trades the scanner opened (client order id "pbb-...") are counted;
trades placed by hand are listed separately and left out of the statistics.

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


# ---------------------------------------------------------------------------
# Rebuild round-trip trades from Alpaca fills
# ---------------------------------------------------------------------------
def _all_fills(broker) -> list:
    out, token = [], None
    for _ in range(1000):  # 100 per page; plenty for a paper account
        page = broker.fills(token)
        if not page:
            break
        out += [f for f in page if f.get("type", "fill") in ("fill", "partial_fill")]
        if len(page) < 100:
            break
        token = page[-1]["id"]
    return out


def _scanner_orders(broker) -> dict:
    """order id -> stop price, for the scanner's own bracket entries."""
    stops, after = {}, None
    for _ in range(200):
        page = broker.closed_orders(after)
        if not page:
            break
        for o in page:
            if str(o.get("client_order_id", "")).startswith("pbb-"):
                stop = next((float(leg["stop_price"]) for leg in o.get("legs") or []
                             if leg.get("stop_price") not in (None, "")), None)
                stops[o["id"]] = stop
        if len(page) < 500:
            break
        after = page[-1]["submitted_at"]
    return stops


def trades_from_fills(fills: list, stops: dict) -> tuple:
    """-> (scanner trades DataFrame in the log's columns, number of manual trades skipped)."""
    open_by_sym, rows, manual = {}, [], 0
    for f in sorted(fills, key=lambda x: x["transaction_time"]):
        sym, qty, px = f["symbol"], float(f["qty"]), float(f["price"])
        signed = qty if f["side"] == "buy" else -qty
        t = open_by_sym.get(sym)
        if t is None:
            t = open_by_sym[sym] = {"pos": 0.0, "cash": 0.0, "order": f.get("order_id"), "start": f["transaction_time"],
                                    "dir": "BULLISH" if signed > 0 else "BEARISH", "in_q": 0.0, "in_c": 0.0,
                                    "out_q": 0.0, "out_c": 0.0}
        opening = (t["pos"] >= 0) == (signed > 0) or t["pos"] == 0
        if opening:
            t["in_q"] += qty
            t["in_c"] += qty * px
        else:
            t["out_q"] += qty
            t["out_c"] += qty * px
        t["pos"] += signed
        t["cash"] -= signed * px
        if abs(t["pos"]) < 1e-9:
            del open_by_sym[sym]
            if t["order"] not in stops:
                manual += 1
                continue
            entry = t["in_c"] / t["in_q"]
            stop = stops[t["order"]]
            risk = abs(entry - stop) * t["in_q"] if stop else float("nan")
            rows.append({"signal_time_ct": t["start"], "exit_time_ct": f["transaction_time"], "symbol": sym,
                         "direction": t["dir"], "qty": t["in_q"], "entry": round(entry, 4), "stop": stop,
                         "exit": round(t["out_c"] / t["out_q"], 4), "net_pnl_est": round(t["cash"], 2),
                         "r_multiple": round(t["cash"] / risk, 3) if risk and risk == risk else float("nan")})
    cols = ["signal_time_ct", "exit_time_ct", "symbol", "direction", "qty", "entry", "stop", "exit",
            "net_pnl_est", "r_multiple"]
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df["exit_time_ct"] = pd.to_datetime(df["exit_time_ct"], utc=True, errors="coerce")
        df = df.dropna(subset=["net_pnl_est", "r_multiple"]).sort_values("exit_time_ct").reset_index(drop=True)
    return df, manual


def load_alpaca_trades(http=None, env=None) -> tuple:
    from .trader import AlpacaPaperBroker, TradingError
    try:
        broker = AlpacaPaperBroker(None, http=http, env=env)  # read-only use: no orders are sent
        return trades_from_fills(_all_fills(broker), _scanner_orders(broker))
    except TradingError as exc:
        raise StatsError(str(exc)) from None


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


# ---------------------------------------------------------------------------
# Prop-firm evaluation check (default: Lucid 25K Pro eval, as shown on their site)
# ---------------------------------------------------------------------------
PROP_RULES = {
    "lucid25k": {"name": "Lucid 25K Pro eval", "target": 1250.0, "max_loss": 1000.0, "daily_loss": 600.0},
}


def _daily_pnls(df: pd.DataFrame, daily_loss: float) -> list:
    """Each day's trades in order; trading stops for the day once the daily loss limit is hit."""
    days = []
    local = df["exit_time_ct"].dt.tz_convert("America/Chicago")
    for _, g in df.groupby(local.dt.date, sort=True):
        days.append(list(g["net_pnl_est"].astype(float)))
    return days


def run_eval(days: list, target: float, max_loss: float, daily_loss: float) -> dict:
    """Walk trades day by day. EOD trailing drawdown: the floor is (highest end-of-day balance - max_loss),
    checked after every trade. Passes when profit reaches the target."""
    bal, peak_eod = 0.0, 0.0
    for i, trades in enumerate(days, 1):
        day = 0.0
        for pnl in trades:
            if day <= -daily_loss:
                break                      # daily loss limit: no more trades today
            bal += pnl
            day += pnl
            if bal <= peak_eod - max_loss:
                return {"result": "FAIL", "day": i, "balance": bal}
            if bal >= target:
                return {"result": "PASS", "day": i, "balance": bal}
        peak_eod = max(peak_eod, bal)
    return {"result": "IN PROGRESS", "day": len(days), "balance": bal, "floor": peak_eod - max_loss}


def simulate_evals(days: list, target: float, max_loss: float, daily_loss: float,
                   n: int = 5000, max_days: int = 120, seed: int = 11) -> dict:
    """Re-run the eval many times on trading days drawn at random from your own history."""
    rng = np.random.default_rng(seed)
    passed = failed = 0
    pass_days = []
    for _ in range(n):
        order = [days[k] for k in rng.integers(0, len(days), size=max_days)]
        r = run_eval(order, target, max_loss, daily_loss)
        if r["result"] == "PASS":
            passed += 1
            pass_days.append(r["day"])
        elif r["result"] == "FAIL":
            failed += 1
    return {"pass": passed / n * 100, "fail": failed / n * 100,
            "median_days": float(np.median(pass_days)) if pass_days else float("nan")}


def prop_report(df: pd.DataFrame, rules: dict) -> str:
    days = _daily_pnls(df, rules["daily_loss"])
    real = run_eval(days, rules["target"], rules["max_loss"], rules["daily_loss"])
    lines = [f"{rules['name'].upper()} CHECK  (target +${rules['target']:,.0f}, max loss ${rules['max_loss']:,.0f} "
             f"EOD trailing, daily loss limit ${rules['daily_loss']:,.0f})"]
    if real["result"] == "IN PROGRESS":
        lines.append(f"  Your trades so far: IN PROGRESS, ${real['balance']:+,.2f}; you would fail below "
                     f"${real['floor']:+,.2f} and pass at ${rules['target']:+,.0f}")
    else:
        lines.append(f"  Your trades in order: {real['result']} on trading day {real['day']} "
                     f"(${real['balance']:+,.2f})")
    if len(days) >= 5:
        sim = simulate_evals(days, rules["target"], rules["max_loss"], rules["daily_loss"])
        md = "n/a" if sim["median_days"] != sim["median_days"] else f"{sim['median_days']:.0f}"
        lines.append(f"  Replaying your {len(days)} trading days in random order 5,000 times: pass {sim['pass']:.0f}%, "
                     f"fail {sim['fail']:.0f}% (median {md} trading days to pass)")
        lines.append("  This assumes the future looks like your past days. With few days it is a rough guide only.")
    else:
        lines.append("  Need at least 5 trading days of results for a pass-rate estimate.")
    return "\n".join(lines)


def main(argv=None, http=None, env=None) -> int:
    ap = argparse.ArgumentParser(description="Summarize the scanner's paper trades")
    ap.add_argument("--source", choices=("auto", "alpaca", "file"), default="auto",
                    help="auto = Alpaca if your keys are set, otherwise the local trade log")
    ap.add_argument("--file", default=None, help=f"trade log CSV (default {DEFAULT_LOG}); implies --source file")
    ap.add_argument("--prop", choices=sorted(PROP_RULES) + ["none"], default="lucid25k",
                    help="also check the trades against a prop-firm evaluation's rules")
    args = ap.parse_args(argv)
    env = os.environ if env is None else env
    source = "file" if args.file else args.source
    if source == "auto":
        source = "alpaca" if env.get("APCA_API_KEY_ID") and env.get("APCA_API_SECRET_KEY") else "file"
    manual = 0
    try:
        if source == "alpaca":
            print("Reading your trade history from the Alpaca PAPER account...")
            df, manual = load_alpaca_trades(http, env)
        else:
            df = load_trades(args.file or DEFAULT_LOG)
    except StatsError as exc:
        print(f"STATS: {exc}", file=sys.stderr)
        return 2
    if manual:
        print(f"({manual} trade(s) placed by hand were left out.)")
    if df.empty:
        print("No closed scanner trades yet.")
        return 0
    print(report(df))
    if args.prop != "none":
        print()
        print(prop_report(df, PROP_RULES[args.prop]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
