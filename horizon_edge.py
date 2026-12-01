#!/usr/bin/env python3
"""Проверка edge по горизонтам удержания и по уровню издержек.

Берёт models/strategy_signals.json (его пишет analyze_edge.py), досчитывает
forward-return на 10/20/30/60/120 минут и печатает:

  * средний направленный forward-return (gross) по корзинам conf1;
  * сколько нужно издержек на круг, чтобы стратегия была в плюсе;
  * то же для подтверждения 10m и 60m.

usage: python horizon_edge.py
"""
from __future__ import annotations

import bisect
import json
import os
from datetime import datetime

import numpy as np
import psycopg2

import backtest_strategy as B
import train_gpu as T

ROOT = os.path.dirname(os.path.abspath(__file__))
SIGNALS = os.path.join(ROOT, "models", "strategy_signals.json")
HORIZONS = (5, 10, 20, 30, 60, 120)


def load_forward_returns(tickers, rows_by_ticker):
    B.load_env(os.path.join(ROOT, ".env"))
    conn = psycopg2.connect(os.environ["DB"])
    out = {}
    try:
        for ticker in tickers:
            base = T.load_candles(conn, "1m", ticker, quiet=True)
            begins = [c["begin"] for c in base]
            rows = rows_by_ticker.get(ticker, [])
            enriched = []
            for r in rows:
                begin = datetime.fromisoformat(r["begin"])
                idx = bisect.bisect_left(begins, begin)
                if idx >= len(base) or begins[idx] != begin:
                    continue
                sign = 1.0 if r["dir"] == "UP" else -1.0
                entry = base[idx + 1]["open"] if idx + 1 < len(base) else None
                if not entry:
                    continue
                fwd = {}
                for h in HORIZONS:
                    if idx + h < len(base):
                        fwd[h] = sign * (base[idx + h]["close"] / entry - 1.0)
                r = dict(r)
                r["fwd"] = fwd
                enriched.append(r)
            out[ticker] = enriched
            print(f"{ticker}: {len(enriched)} signals", flush=True)
    finally:
        conn.close()
    return out


def bucket_table(rows, label, cost_side):
    print(f"\n=== {label} ===")
    print(f"{'bucket':>18} {'n':>6} " + " ".join(f"{'h'+str(h):>9}" for h in HORIZONS)
          + f" {'need_cost%':>10}")
    buckets = [
        ("all", lambda r: True),
        ("conf1<0.55", lambda r: r["conf1"] < 0.55),
        ("conf1 0.55-0.60", lambda r: 0.55 <= r["conf1"] < 0.60),
        ("conf1 0.60-0.65", lambda r: 0.60 <= r["conf1"] < 0.65),
        ("conf1>=0.65", lambda r: r["conf1"] >= 0.65),
        ("c1>=.60 & 10m same", lambda r: r["conf1"] >= 0.60 and r["dir10"] == r["dir"]),
        ("c1>=.60 & 10m>=.60", lambda r: r["conf1"] >= 0.60 and r["dir10"] == r["dir"] and r["conf10"] >= 0.60),
        ("c1>=.60 & 60m same", lambda r: r["conf1"] >= 0.60 and r["dir60"] == r["dir"]),
        ("c1>=.60 & both same", lambda r: r["conf1"] >= 0.60 and r["dir10"] == r["dir"] and r["dir60"] == r["dir"]),
    ]
    for name, pred in buckets:
        sel = [r for r in rows if pred(r)]
        if len(sel) < 20:
            continue
        cells = []
        best = None
        for h in HORIZONS:
            vals = np.array([r["fwd"][h] for r in sel if h in r["fwd"]], dtype=float)
            mean = vals.mean() * 100 if len(vals) else float("nan")
            cells.append(f"{mean:+9.4f}")
            if len(vals) and (best is None or mean > best):
                best = mean
        need = (best / 2.0) if best is not None else float("nan")
        print(f"{name:>18} {len(sel):6d} " + " ".join(cells) + f" {need:10.4f}")


def main():
    with open(SIGNALS, encoding="utf-8") as f:
        payload = json.load(f)
    tickers = payload["tickers"]
    rows_by_ticker = payload["signals"]
    enriched = load_forward_returns(tickers, rows_by_ticker)
    all_rows = [r for rows in enriched.values() for r in rows]

    bucket_table(all_rows, "ALL TICKERS (mean signed forward return, %)", 0.0005)
    for ticker, rows in enriched.items():
        bucket_table(rows, f"{ticker} (mean signed forward return, %)", 0.0005)

    print("\n=== net после издержек, conf1>=0.60 & 10m same, по горизонтам ===")
    sel = [r for r in all_rows if r["conf1"] >= 0.60 and r["dir10"] == r["dir"]]
    print(f"{'cost/side%':>10} " + " ".join(f"{'h'+str(h):>10}" for h in HORIZONS))
    for cost in (0.0005, 0.0003, 0.0002, 0.0001, 0.00005, 0.0):
        cells = []
        for h in HORIZONS:
            vals = np.array([r["fwd"][h] for r in sel if h in r["fwd"]], dtype=float)
            cells.append(f"{(vals.mean() - 2 * cost) * 100:+10.4f}" if len(vals) else f"{'—':>10}")
        print(f"{cost*100:10.3f} " + " ".join(cells))

    print("\n=== сделок в день при c1>=0.60 & 10m same ===")
    for ticker, rows in enriched.items():
        sel = [r for r in rows if r["conf1"] >= 0.60 and r["dir10"] == r["dir"]]
        if not sel:
            print(f"{ticker}: 0")
            continue
        days = len({r["begin"][:10] for r in rows})
        print(f"{ticker}: {len(sel)} signals / {days} days = {len(sel)/max(days,1):.2f} в день")


if __name__ == "__main__":
    main()
