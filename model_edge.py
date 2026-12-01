#!/usr/bin/env python3
"""Edge по каждой модели на её собственном горизонте, без перекрытия сделок.

Для интервала берутся анкоры с шагом horizon (сделки не перекрываются),
считается направленный forward-return за horizon свечей и t-статистика.
Дополнительно участок делится пополам, чтобы видеть стабильность edge.

usage: python model_edge.py [--tickers IMOEX,SBER,GAZP]
"""
from __future__ import annotations

import argparse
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


def tstat(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def report(interval, rows):
    if not rows:
        return
    print(f"\n--- {interval}: {len(rows)} неперекрывающихся сигналов ---")
    print(f"{'bucket':>16} {'n':>5} {'mean%':>9} {'t':>6} {'win%':>6} "
          f"{'1st half%':>10} {'2nd half%':>10}")
    buckets = [
        ("all", lambda r: True),
        ("conf 0.50-0.55", lambda r: r["conf"] < 0.55),
        ("conf 0.55-0.60", lambda r: 0.55 <= r["conf"] < 0.60),
        ("conf 0.60-0.65", lambda r: 0.60 <= r["conf"] < 0.65),
        ("conf >=0.65", lambda r: r["conf"] >= 0.65),
        ("conf>=.55 all dirs", lambda r: r["conf"] >= 0.55),
    ]
    for name, pred in buckets:
        sel = [r for r in rows if pred(r)]
        if len(sel) < 10:
            continue
        x = np.array([r["fwd"] for r in sel], dtype=float)
        half = len(x) // 2
        print(f"{name:>16} {len(x):5d} {x.mean()*100:+9.4f} {tstat(x):6.2f} "
              f"{(x > 0).mean()*100:6.1f} "
              f"{x[:half].mean()*100:+10.4f} {x[half:].mean()*100:+10.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default="IMOEX,SBER,GAZP")
    ap.add_argument("--intervals", default="1m,10m,60m")
    args = ap.parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    intervals = [i.strip() for i in args.intervals.split(",") if i.strip()]

    B.load_env(os.path.join(ROOT, ".env"))
    conn = psycopg2.connect(os.environ["DB"])
    try:
        for interval in intervals:
            all_rows = []
            for ticker in tickers:
                d = B.IntervalData(conn, ticker, interval)
                h = d.horizon
                _, labels, dates, _ = T.scan_samples(
                    interval, d.base, {c: x[2] for c, x in d.ctx_items.items()},
                    window_size=T.WINDOW_SIZE, horizon=h, threshold=d.base_threshold,
                )
                test_start = dates[B.test_start_index(len(labels))]
                first = max(B.bisect.bisect_left(d.begins, test_start), T.WINDOW_SIZE)
                last = len(d.base) - 1 - h
                # Шаг = horizon: сделки не перекрываются, только out-of-sample.
                anchors = list(range(first, last + 1, h))
                preds = cached_predict(d, ticker, interval, anchors, h)
                rows = []
                for idx, p in zip(anchors, preds):
                    if not math.isfinite(p):
                        continue
                    direction = "UP" if p > 0.5 else "DOWN"
                    conf = max(p, 1.0 - p)
                    entry = d.base[idx + 1]["open"]
                    if not entry:
                        continue
                    sign = 1.0 if direction == "UP" else -1.0
                    fwd = sign * (d.base[idx + h]["close"] / entry - 1.0)
                    rows.append({"conf": conf, "fwd": fwd, "ticker": ticker})
                all_rows.extend(rows)
                print(f"{ticker} {interval}: {len(rows)} сигналов, OOS с {test_start}",
                      flush=True)
            report(interval, all_rows)
            # По тикерам только для лучшей корзины.
            print(f"\n  {interval}, conf>=0.55, по тикерам:")
            for ticker in tickers:
                x = np.array([r["fwd"] for r in all_rows
                              if r["ticker"] == ticker and r["conf"] >= 0.55], dtype=float)
                if len(x) >= 10:
                    print(f"    {ticker}: n={len(x):4d} mean={x.mean()*100:+.4f}% "
                          f"t={tstat(x):+.2f} win={(x > 0).mean()*100:.1f}%")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
