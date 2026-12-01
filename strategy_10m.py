#!/usr/bin/env python3
"""Бэктест стратегии на сигнале 10m-модели с исполнением по 1m-свечам.

Почему 10m, а не 1m: out-of-sample edge 1m-модели на её горизонте (10 минут)
составляет ~0.003% и не покрывает издержки, а у 10m-модели на горизонте
100 минут — ~0.02% (t≈2.3). Поэтому вход даёт 10m-модель, а 1m используется
только для подтверждения направления и точного момента входа.

Симуляция:
  * сигнал на закрытии 10m-свечи (begin + 10 минут);
  * вход по open первой 1m-свечи после сигнала;
  * тейк = threshold 10m (0.6%), стоп = stop_mult × threshold;
  * максимум max_minutes удержания, иначе выход по close;
  * одновременно открыта максимум одна позиция на тикер;
  * комиссия --cost на сторону.

usage:
  python strategy_10m.py --tickers IMOEX,SBER,GAZP --cost 0.0001
  python strategy_10m.py --grid
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
from datetime import timedelta

import numpy as np
import psycopg2

import backtest_strategy as B
import train_gpu as T

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")


def test_start(d, interval):
    _, labels, dates, _ = T.scan_samples(
        interval, d.base, {c: x[2] for c, x in d.ctx_items.items()},
        window_size=T.WINDOW_SIZE, horizon=d.horizon, threshold=d.base_threshold,
    )
    return dates[B.test_start_index(len(labels))]


def predict_map(d, ticker, interval, anchors):
    """pUp по индексам base-свечей, кеш в %TEMP%."""
    anchors = list(anchors)
    key = f"strat10_{ticker}_{interval}_{len(d.base)}_{len(anchors)}"
    path = os.path.join(B.TMP, key + ".npz")
    preds = None
    if os.path.exists(path):
        try:
            z = np.load(path)
            if np.array_equal(z["anchors"], np.asarray(anchors)):
                preds = z["preds"]
        except Exception:
            preds = None
    if preds is None:
        preds = d.predict(anchors)
        np.savez(path, anchors=np.asarray(anchors), preds=preds)
    return {d.base[a]["begin"]: float(p) for a, p in zip(anchors, preds) if math.isfinite(p)}


def collect(tickers):
    """Один раз считает все кандидаты на вход (не зависит от правил)."""
    B.load_env(os.path.join(ROOT, ".env"))
    conn = psycopg2.connect(os.environ["DB"])
    out = {}
    try:
        for ticker in tickers:
            d1 = B.IntervalData(conn, ticker, "1m")
            d10 = B.IntervalData(conn, ticker, "10m")
            d60 = B.IntervalData(conn, ticker, "60m")
            common = max(test_start(d1, "1m"), test_start(d10, "10m"),
                         test_start(d60, "60m"))
            s10 = max(bisect.bisect_left(d10.begins, common), T.WINDOW_SIZE)
            anchors10 = list(range(s10, len(d10.base) - 1 - d10.horizon + 1))
            pred10 = predict_map(d10, ticker, "10m", anchors10)

            deadlines, need1, need60 = [], set(), set()
            for a in anchors10:
                deadline = d10.base[a]["begin"] + timedelta(minutes=10)
                deadlines.append(deadline)
                pos1 = bisect.bisect_right(d1.begins, deadline - timedelta(minutes=1)) - 1
                if pos1 >= T.WINDOW_SIZE:
                    need1.add(pos1)
                pos60 = bisect.bisect_right(d60.begins, deadline - timedelta(minutes=60)) - 1
                if pos60 >= T.WINDOW_SIZE:
                    need60.add(pos60)
            pred1 = predict_map(d1, ticker, "1m", sorted(need1))
            pred60 = predict_map(d60, ticker, "60m", sorted(need60))

            rows = []
            for a, deadline in zip(anchors10, deadlines):
                dir10, conf10 = B.direction_of(pred10.get(d10.base[a]["begin"]))
                if dir10 is None:
                    continue
                pos1 = bisect.bisect_right(d1.begins, deadline - timedelta(minutes=1)) - 1
                if pos1 < T.WINDOW_SIZE:
                    continue
                dir1, conf1 = B.direction_of(pred1.get(d1.begins[pos1]))
                if dir1 is None:
                    continue
                pos60 = bisect.bisect_right(d60.begins, deadline - timedelta(minutes=60)) - 1
                dir60, _ = B.direction_of(pred60.get(d60.begins[pos60])) if pos60 >= 0 else (None, 0.0)
                entry_idx = bisect.bisect_left(d1.begins, deadline)
                if entry_idx >= len(d1.base):
                    continue
                if not B.in_session(d1.base[entry_idx]):
                    continue
                rows.append({
                    "entry_idx": entry_idx,
                    "dir10": dir10,
                    "conf10": conf10,
                    "dir1": dir1,
                    "conf1": conf1,
                    "dir60": dir60,
                    "signal_begin": d10.base[a]["begin"].isoformat(sep=" "),
                })
            out[ticker] = {"base1": d1.base, "threshold": d10.threshold, "rows": rows}
            print(f"{ticker}: OOS с {common}, кандидатов {len(rows)}", flush=True)
    finally:
        conn.close()
    return out


def simulate(base1, entry_idx, direction, threshold, stop_mult, max_minutes, cost):
    entry = base1[entry_idx]["open"]
    if not entry:
        return None
    sign = 1.0 if direction == "UP" else -1.0
    target = entry * (1.0 + sign * threshold)
    stop = entry * (1.0 - sign * threshold * stop_mult)
    deadline = base1[entry_idx]["begin"] + timedelta(minutes=max_minutes)
    exit_price = None
    exit_idx = entry_idx
    exit_reason = "time"
    for j in range(entry_idx, len(base1)):
        c = base1[j]
        if c["begin"] >= deadline:
            break
        if direction == "UP":
            hit_stop = c["low"] <= stop
            hit_target = c["high"] >= target
        else:
            hit_stop = c["high"] >= stop
            hit_target = c["low"] <= target
        if hit_stop:
            exit_price, exit_idx, exit_reason = stop, j, "stop"
            break
        if hit_target:
            exit_price, exit_idx, exit_reason = target, j, "target"
            break
        exit_idx, exit_price = j, c["close"]
    if exit_price is None:
        return None
    gross = sign * (exit_price - entry) / entry
    return {
        "entry_idx": entry_idx,
        "exit_idx": exit_idx,
        "entry": entry,
        "gross": gross,
        "net": gross - 2.0 * cost,
        "reason": exit_reason,
    }


def evaluate(candidates, params, cost):
    trades = []
    for ticker, item in candidates.items():
        base1 = item["base1"]
        busy_until = None
        for row in item["rows"]:
            if row["conf10"] < params["c10"]:
                continue
            if row["dir1"] != row["dir10"] or row["conf1"] < params["c1"]:
                continue
            if params["trend"] == "same" and row["dir60"] != row["dir10"]:
                continue
            if (params["trend"] == "not_opposite"
                    and row["dir60"] is not None and row["dir60"] != row["dir10"]):
                continue
            begin = base1[row["entry_idx"]]["begin"]
            if busy_until is not None and begin < busy_until:
                continue
            tr = simulate(base1, row["entry_idx"], row["dir10"], item["threshold"],
                          params["stop_mult"], params["max_minutes"], cost)
            if tr is None:
                continue
            tr.update({
                "ticker": ticker,
                "direction": row["dir10"],
                "conf10": row["conf10"],
                "conf1": row["conf1"],
                "signal_begin": row["signal_begin"],
            })
            trades.append(tr)
            busy_until = base1[min(tr["exit_idx"], len(base1) - 1)]["begin"] + timedelta(minutes=1)
    return trades


def summarize(trades):
    if not trades:
        return {"n": 0}
    net = np.array([t["net"] for t in trades])
    gross = np.array([t["gross"] for t in trades])
    equity = np.cumsum(net)
    peak = np.maximum.accumulate(equity)
    per_ticker = {}
    for ticker in sorted({t["ticker"] for t in trades}):
        x = np.array([t["net"] for t in trades if t["ticker"] == ticker])
        per_ticker[ticker] = {
            "n": int(len(x)),
            "net_mean": float(x.mean()),
            "win_rate": float((x > 0).mean()),
            "total": float(x.sum()),
        }
    return {
        "n": int(len(net)),
        "gross_mean": float(gross.mean()),
        "net_mean": float(net.mean()),
        "net_total": float(net.sum()),
        "win_rate": float((net > 0).mean()),
        "gross_win_rate": float((gross > 0).mean()),
        "avg_hold_min": float(np.mean([t["exit_idx"] - t["entry_idx"] for t in trades])),
        "stop_share": float(np.mean([t["reason"] == "stop" for t in trades])),
        "target_share": float(np.mean([t["reason"] == "target" for t in trades])),
        "max_drawdown": float((equity - peak).min()),
        "profit_factor": float(net[net > 0].sum() / -net[net < 0].sum())
        if (net < 0).any() else None,
        "per_ticker": per_ticker,
    }


def fmt(summary):
    s = summary
    if not s["n"]:
        return "n=0"
    return (f"n={s['n']:4d} gross={s['gross_mean']*100:+.4f}% "
            f"net={s['net_mean']*100:+.4f}% total={s['net_total']*100:+.2f}% "
            f"win={s['win_rate']*100:4.1f}% dd={s['max_drawdown']*100:+.2f}% "
            f"pf={s['profit_factor'] or 0:.2f} hold={s['avg_hold_min']:.0f}m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default="IMOEX,SBER,GAZP")
    ap.add_argument("--cost", type=float, default=0.0001)
    ap.add_argument("--c10", type=float, default=0.55)
    ap.add_argument("--c1", type=float, default=0.50)
    ap.add_argument("--trend", default="not_opposite",
                    choices=["none", "not_opposite", "same"])
    ap.add_argument("--stop-mult", type=float, default=1.5)
    ap.add_argument("--max-minutes", type=int, default=100)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--out", default=os.path.join(MODELS, "strategy_10m.json"))
    args = ap.parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

    candidates = collect(tickers)

    if args.grid:
        rules = []
        for c10 in (0.50, 0.55, 0.60, 0.65):
            for c1 in (0.50, 0.55, 0.60):
                for trend in ("none", "not_opposite", "same"):
                    for stop_mult in (1.0, 1.5, 2.0):
                        for max_minutes in (60, 100):
                            rules.append({
                                "c10": c10, "c1": c1, "trend": trend,
                                "stop_mult": stop_mult, "max_minutes": max_minutes,
                            })
        results = []
        for params in rules:
            for cost in (0.0005, 0.0002, 0.0001, 0.00005):
                trades = evaluate(candidates, params, cost)
                s = summarize(trades)
                if s["n"] < 20:
                    continue
                results.append({"params": params, "cost": cost, "summary": s})
        results.sort(key=lambda r: (r["summary"]["net_mean"], r["summary"]["n"]),
                     reverse=True)
        payload = {"tickers": tickers, "results": results}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print("\n=== top-25 by net_mean ===")
        for r in results[:25]:
            p, s = r["params"], r["summary"]
            print(f"cost={r['cost']*100:.3f}% c10={p['c10']} c1={p['c1']} "
                  f"{p['trend']:12s} stop={p['stop_mult']} hold={p['max_minutes']:3d} "
                  f"{fmt(s)}")
        print(f"\nsaved: {args.out} ({len(results)} variants)")
        return

    trades = evaluate(candidates, {
        "c10": args.c10, "c1": args.c1, "trend": args.trend,
        "stop_mult": args.stop_mult, "max_minutes": args.max_minutes,
    }, args.cost)
    s = summarize(trades)
    result = {
        "tickers": tickers,
        "cost_per_side": args.cost,
        "params": {
            "c10": args.c10, "c1": args.c1, "trend": args.trend,
            "stop_mult": args.stop_mult, "max_minutes": args.max_minutes,
        },
        "summary": s,
        "trades": trades,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\ncost={args.cost*100:.3f}%/side  c10={args.c10} c1={args.c1} "
          f"trend={args.trend} stop={args.stop_mult} hold<={args.max_minutes}m")
    print(fmt(s))
    for ticker, v in s["per_ticker"].items():
        print(f"  {ticker}: n={v['n']:4d} net={v['net_mean']*100:+.4f}% "
              f"win={v['win_rate']*100:.1f}% total={v['total']*100:+.2f}%")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
