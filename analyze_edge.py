#!/usr/bin/env python3
"""Диагностика edge: точность и доходность по корзинам уверенности.

Считает один раз прогнозы 1m/10m/60m на out-of-sample участке и сохраняет
таблицу сигналов в models/strategy_signals.json, затем печатает:

  * precision = доля случаев, где направление 1m совпало с меткой (0.3% цель);
  * coverage = доля сигналов с непустой меткой (остальные — flat);
  * gross_hold = средний forward-return за 10 минут в сторону сигнала;
  * gross_brk  = средний результат брекета ±threshold;
  * net = gross минус комиссия.

usage: python analyze_edge.py --tickers IMOEX,SBER,GAZP --stride 5
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os

import numpy as np
import psycopg2

import backtest_strategy as B
import train_gpu as T

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")


def cached_predict(d, ticker, interval, anchors, stride):
    """Кеш прогнозов: пересчёт 50k инференсов занимает минуты."""
    path = os.path.join(B.TMP, f"btpred_{ticker}_{interval}_{stride}.npz")
    if os.path.exists(path):
        try:
            z = np.load(path)
            if (z["anchors"].shape == (len(anchors),)
                    and int(z["n_base"]) == len(d.base)
                    and np.array_equal(z["anchors"], np.asarray(anchors))):
                return z["preds"]
        except Exception:
            pass
    preds = d.predict(anchors)
    np.savez(path, anchors=np.asarray(anchors), preds=preds, n_base=len(d.base))
    return preds


def collect(tickers, stride, cost):
    B.load_env(os.path.join(ROOT, ".env"))
    conn = psycopg2.connect(os.environ["DB"])
    out = {}
    try:
        for ticker in tickers:
            ticker_data = {i: B.IntervalData(conn, ticker, i) for i in ("1m", "10m", "60m")}
            data = {ticker: ticker_data}
            starts = {}
            for i in ("1m", "10m", "60m"):
                d = ticker_data[i]
                _, labels, dates, _ = T.scan_samples(
                    i, d.base, {c: x[2] for c, x in d.ctx_items.items()},
                    window_size=T.WINDOW_SIZE, horizon=d.horizon,
                    threshold=d.base_threshold,
                )
                starts[i] = dates[B.test_start_index(len(labels))]
            common = max(starts.values())
            print(f"{ticker}: common out-of-sample start {common}", flush=True)
            for i in ("1m", "10m", "60m"):
                d = ticker_data[i]
                s = max(bisect.bisect_left(d.begins, common), T.WINDOW_SIZE)
                last = len(d.base) - 1 - (d.horizon if i == "1m" else 0)
                step = stride if i == "1m" else 1
                anchors = list(range(s, last + 1, step))
                preds = cached_predict(d, ticker, i, anchors, step)
                d.pred = {
                    d.base[a]["begin"]: (a, float(p))
                    for a, p in zip(anchors, preds) if math.isfinite(p)
                }
                print(f"  {i}: {len(anchors)} anchors", flush=True)

            d1 = ticker_data["1m"]
            rows = []
            for begin, (idx, p1) in sorted(d1.pred.items()):
                candle = d1.base[idx]
                if not B.in_session(candle):
                    continue
                dir1, conf1 = B.direction_of(p1)
                if dir1 is None:
                    continue
                deadline = begin + B.timedelta(minutes=1)
                dir10, conf10 = B.direction_of(B.p_at(data, ticker, "10m", deadline))
                dir60, conf60 = B.direction_of(B.p_at(data, ticker, "60m", deadline))
                label = T.label_candle(d1.base, idx, d1.horizon, d1.base_threshold, "1m")
                sign = 1.0 if dir1 == "UP" else -1.0
                entry = d1.base[idx + 1]["open"] if idx + 1 < len(d1.base) else None
                if entry is None:
                    continue
                fwd_close = d1.base[idx + d1.horizon]["close"] / entry - 1.0
                brk = B.simulate_trade(d1.base, idx, dir1, d1.threshold, 1.0, 0.0)
                rows.append({
                    "begin": begin.isoformat(sep=" "),
                    "dir": dir1,
                    "conf1": conf1,
                    "dir10": dir10,
                    "conf10": conf10,
                    "dir60": dir60,
                    "conf60": conf60,
                    "label": label,
                    "gross_hold": sign * fwd_close,
                    "gross_brk": brk["gross"] if brk else None,
                })
            out[ticker] = rows
            print(f"  signals: {len(rows)}", flush=True)
    finally:
        conn.close()
    return out


def stats(rows, cost):
    if not rows:
        return {"n": 0}
    labeled = [r for r in rows if r["label"] != -1]
    prec = (
        float(np.mean([(r["label"] == 1) == (r["dir"] == "UP") for r in labeled]))
        if labeled else None
    )
    hold = np.array([r["gross_hold"] for r in rows], dtype=float)
    brk = np.array([r["gross_brk"] for r in rows if r["gross_brk"] is not None], dtype=float)
    return {
        "n": len(rows),
        "n_labeled": len(labeled),
        "coverage": len(labeled) / len(rows),
        "precision": prec,
        "hold_mean": float(hold.mean()),
        "hold_win": float((hold > 0).mean()),
        "hold_net": float(hold.mean()) - cost,
        "brk_mean": float(brk.mean()) if len(brk) else None,
        "brk_net": (float(brk.mean()) - cost) if len(brk) else None,
        "brk_win": float((brk > 0).mean()) if len(brk) else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default="IMOEX,SBER,GAZP")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--cost", type=float, default=0.001)
    ap.add_argument("--out", default=os.path.join(MODELS, "strategy_signals.json"))
    args = ap.parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

    data = collect(tickers, args.stride, args.cost)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"tickers": tickers, "stride": args.stride, "signals": data}, f,
                  ensure_ascii=False)
    print(f"saved {args.out}")

    all_rows = [r for rows in data.values() for r in rows]
    print("\n=== all tickers, by conf1 ===")
    for lo, hi in ((0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70),
                   (0.70, 0.80), (0.80, 1.01)):
        rows = [r for r in all_rows if lo <= r["conf1"] < hi]
        s = stats(rows, args.cost)
        if s["n"]:
            print(f"conf1 {lo:.2f}-{hi:.2f}: n={s['n']:5d} prec={s['precision'] or 0:.3f} "
                  f"cov={s['coverage']:.3f} hold={s['hold_mean']*100:+.4f}% "
                  f"hold_net={s['hold_net']*100:+.4f}% brk={s['brk_mean']*100:+.4f}% "
                  f"brk_net={s['brk_net']*100:+.4f}%")

    print("\n=== conf1>=0.60, by 10m confirmation ===")
    for name, pred in (
        ("10m same", lambda r: r["dir10"] == r["dir"]),
        ("10m same conf>=0.55", lambda r: r["dir10"] == r["dir"] and r["conf10"] >= 0.55),
        ("10m same conf>=0.60", lambda r: r["dir10"] == r["dir"] and r["conf10"] >= 0.60),
        ("60m same", lambda r: r["dir60"] == r["dir"]),
        ("10m+60m same", lambda r: r["dir10"] == r["dir"] and r["dir60"] == r["dir"]),
    ):
        rows = [r for r in all_rows if r["conf1"] >= 0.60 and pred(r)]
        s = stats(rows, args.cost)
        if s["n"]:
            print(f"{name:22s}: n={s['n']:5d} prec={s['precision'] or 0:.3f} "
                  f"cov={s['coverage']:.3f} hold={s['hold_mean']*100:+.4f}% "
                  f"hold_net={s['hold_net']*100:+.4f}% brk_net={s['brk_net']*100:+.4f}%")

    print("\n=== per ticker, conf1>=0.60 & 10m same ===")
    for ticker, rows in data.items():
        sel = [r for r in rows if r["conf1"] >= 0.60 and r["dir10"] == r["dir"]]
        s = stats(sel, args.cost)
        print(f"{ticker}: n={s['n']:5d} prec={s['precision'] or 0:.3f} "
              f"hold_net={s['hold_net']*100:+.4f}% brk_net={s['brk_net']*100:+.4f}%")


if __name__ == "__main__":
    main()
