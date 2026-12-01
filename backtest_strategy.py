#!/usr/bin/env python3
"""Диагностика 1m-модели: брекет-сделки на её горизонте и grid правил.

ВАЖНО: это не рекомендуемая стратегия. Out-of-sample edge 1m-модели на
10-минутном горизонте (~0.003%) меньше реальных издержек, поэтому grid ниже
почти всегда убыточен при --cost 0.0005 и выше. Рабочая стратегия — вход по
10m-сигналу с подтверждением 1m: см. strategy_10m.py и README.

Скрипт не торгует и не меняет модели. Он берёт только out-of-sample участок
(последние 15% размеченных свечей каждого интервала), считает прогнозы ONNX и
перебирает правила входа:

  * триггер — направление 1m и его уверенность;
  * подтверждение — направление 10m и его уверенность;
  * фильтр тренда — 60m (нет фильтра / не против / строго за);
  * опциональный фильтр волатильности по ATR(20) на 1m.

Сделка симулируется по OHLC следующих 10 минут: вход по open следующей свечи,
тейк на эффективном пороге 1m, стоп на stop_mult × порог, иначе выход по close
десятой свечи. Если в одной свече задеты и тейк, и стоп, считается стоп
(консервативно). Комиссия задаётся --cost на сторону.

Результат — models/strategy_backtest.json: агрегаты по всем тикерам и правила,
отсортированные по net-доходности на сделку с учётом числа сделок.

usage:
  python backtest_strategy.py --tickers IMOEX,SBER,GAZP --stride 5
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import tempfile
from datetime import timedelta

import numpy as np
import onnx
import onnxruntime as ort
import psycopg2

import train_gpu as T

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
TMP = os.path.join(tempfile.gettempdir(), "opencode")
os.makedirs(TMP, exist_ok=True)


def load_env(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def scaler_for(ticker, interval):
    with open(os.path.join(MODELS, f"scaler_{ticker}_{interval}.json"), encoding="utf-8") as f:
        return json.load(f)


def test_start_index(n):
    """Тот же test-срез, что в confidence_report_v4.py: последние 15%."""
    return min(n, int(n * (T.TRAIN_RATIO + T.VAL_RATIO)))


def make_dynamic(src, dst):
    m = onnx.load(src)
    for inp in m.graph.input:
        inp.type.tensor_type.shape.dim[0].dim_param = "batch"
    for out in m.graph.output:
        out.type.tensor_type.shape.dim[0].dim_param = "batch"
    onnx.save(m, dst)
    return dst


class IntervalData:
    def __init__(self, conn, ticker, interval):
        self.ticker = ticker
        self.interval = interval
        self.scaler = scaler_for(ticker, interval)
        self.base = T.load_candles(conn, interval, ticker, quiet=True)
        self.begins = T.context_begins(self.base)
        self.norm = T.normalize_candles(self.base, self.scaler)
        self.ctx_items = {}
        for ctx in T.CONTEXT_MAP.get(interval, []):
            ctx_candles = T.load_candles(conn, ctx, ticker, quiet=True)
            ctx_scaler = scaler_for(ticker, ctx)
            self.ctx_items[ctx] = (
                ctx_candles,
                T.normalize_candles(ctx_candles, ctx_scaler),
                T.context_begins(ctx_candles),
            )
        self.horizon = int(self.scaler.get("threshold_horizon") or self.scaler.get("horizon") or T.HORIZON)
        self.base_threshold = float(self.scaler.get("threshold_base") or T.THRESHOLD)
        self.threshold = float(self.scaler.get("threshold") or T.effective_threshold(
            self.base_threshold, interval, self.horizon
        ))
        src = os.path.join(MODELS, f"model_{ticker}_{interval}.onnx")
        dst = os.path.join(TMP, f"bt_{ticker}_{interval}_dyn.onnx")
        self.session = ort.InferenceSession(
            make_dynamic(src, dst), providers=["CPUExecutionProvider"]
        )
        self.input_names = [i.name for i in self.session.get_inputs()]

    def predict(self, anchors, batch_size=256):
        """pUp для анкоров (индексы base-свечей) в порядке anchors."""
        out = np.full(len(anchors), np.nan, dtype=np.float64)
        position = {idx: i for i, idx in enumerate(anchors)}
        for start in range(0, len(anchors), batch_size):
            chunk = anchors[start:start + batch_size]
            try:
                samples = T.build_windows(
                    self.interval, self.base, self.norm, self.ctx_items, chunk
                )
                kept = chunk
            except AssertionError:
                # Контекста не хватает у края истории — считаем по одному.
                samples = []
                kept = []
                for idx in chunk:
                    try:
                        samples.append(T.build_windows(
                            self.interval, self.base, self.norm, self.ctx_items, [idx]
                        )[0])
                        kept.append(idx)
                    except AssertionError:
                        pass
                if not samples:
                    continue
            feeds = {}
            for k, name in enumerate(self.input_names):
                feeds[name] = np.stack([s[k] for s in samples]).astype(np.float32)
            pred = self.session.run(None, feeds)[0].reshape(-1)
            for j, idx in enumerate(kept):
                out[position[idx]] = float(pred[j])
        return out


def atr_pct(candles, idx, period=20):
    """ATR(period) / close в долях цены на закрытии свечи idx."""
    if idx < period:
        return None
    trs = []
    for j in range(idx - period + 1, idx + 1):
        prev_close = candles[j - 1]["close"]
        tr = max(
            candles[j]["high"] - candles[j]["low"],
            abs(candles[j]["high"] - prev_close),
            abs(candles[j]["low"] - prev_close),
        )
        trs.append(tr)
    close = candles[idx]["close"]
    return (sum(trs) / len(trs)) / close if close > 0 else None


def simulate_trade(candles, idx, direction, threshold, stop_mult, cost):
    """Вход по open следующей свечи, брекет на horizon свечей."""
    entry_idx = idx + 1
    if entry_idx >= len(candles):
        return None
    entry = candles[entry_idx]["open"]
    if not (entry > 0):
        return None
    sign = 1.0 if direction == "UP" else -1.0
    target = entry * (1.0 + sign * threshold)
    stop = entry * (1.0 - sign * threshold * stop_mult)
    exit_price = None
    exit_idx = entry_idx
    for j in range(entry_idx, min(len(candles), entry_idx + 10)):
        c = candles[j]
        if direction == "UP":
            hit_stop = c["low"] <= stop
            hit_target = c["high"] >= target
        else:
            hit_stop = c["high"] >= stop
            hit_target = c["low"] <= target
        if hit_stop and hit_target:
            exit_price, exit_idx = stop, j
            break
        if hit_stop:
            exit_price, exit_idx = stop, j
            break
        if hit_target:
            exit_price, exit_idx = target, j
            break
        exit_idx = j
        exit_price = c["close"]
    if exit_price is None:
        return None
    gross = sign * (exit_price - entry) / entry
    net = gross - 2.0 * cost
    return {
        "entry_idx": entry_idx,
        "exit_idx": exit_idx,
        "net": net,
        "gross": gross,
    }


def load_predictions(conn, tickers, stride, batch_size):
    """Прогнозы на общем out-of-sample участке. Возвращает данные и pUp."""
    data = {}
    test_dates = {}
    for ticker in tickers:
        data[ticker] = {}
        for interval in ("1m", "10m", "60m"):
            data[ticker][interval] = IntervalData(conn, ticker, interval)
        for interval in ("1m", "10m", "60m"):
            d = data[ticker][interval]
            # Граница test-среза по размеченным свечам этого интервала.
            anchors_all, labels_all, dates_all, _ = T.scan_samples(
                interval, d.base, {ctx: item[2] for ctx, item in d.ctx_items.items()},
                window_size=T.WINDOW_SIZE, horizon=d.horizon, threshold=d.base_threshold,
            )
            if not labels_all:
                raise RuntimeError(f"{ticker} {interval}: нет размеченных свечей")
            test_dates[(ticker, interval)] = dates_all[test_start_index(len(labels_all))]
    common_start = max(test_dates.values())
    print(f"common out-of-sample start: {common_start}", flush=True)

    for ticker in tickers:
        for interval in ("1m", "10m", "60m"):
            d = data[ticker][interval]
            start_idx = bisect.bisect_left(d.begins, common_start)
            start_idx = max(start_idx, T.WINDOW_SIZE)
            last = len(d.base) - 1
            if interval == "1m":
                last -= d.horizon
            anchors = list(range(start_idx, last + 1, stride if interval == "1m" else 1))
            if not anchors:
                raise RuntimeError(f"{ticker} {interval}: пустой out-of-sample участок")
            print(
                f"{ticker} {interval}: anchors={len(anchors)} "
                f"{d.base[anchors[0]]['begin']} → {d.base[anchors[-1]]['begin']}",
                flush=True,
            )
            preds = d.predict(anchors, batch_size=batch_size)
            by_begin = {}
            for idx, p in zip(anchors, preds):
                if math.isfinite(p):
                    by_begin[d.base[idx]["begin"]] = (idx, float(p))
            data[ticker][interval].pred = by_begin
    return data, common_start, test_dates


def p_at(data, ticker, interval, deadline):
    """Прогноз последней полностью закрытой свечи interval к моменту deadline."""
    d = data[ticker][interval]
    step = timedelta(minutes=T.INTERVAL_MINUTES[interval])
    cutoff = deadline - step
    pos = bisect.bisect_right(d.begins, cutoff) - 1
    if pos < 0:
        return None
    begin = d.begins[pos]
    item = d.pred.get(begin)
    return item[1] if item else None


def direction_of(p):
    if p is None or not math.isfinite(p):
        return None, 0.0
    if p > 0.5:
        return "UP", p
    if p < 0.5:
        return "DOWN", 1.0 - p
    return None, 0.5


def in_session(candle):
    """Грубый фильтр торговой сессии MOEX без утреннего аукциона."""
    minutes = candle["begin"].hour * 60 + candle["begin"].minute
    return 10 * 60 <= minutes < 18 * 60 + 50


STOP_MULTS = (1.0, 1.5, 2.0)


def build_signals(data, tickers, cost):
    """Один раз считаем всё, что не зависит от правила входа."""
    signals = {}
    for ticker in tickers:
        d1 = data[ticker]["1m"]
        rows = []
        for begin, (idx, p1) in sorted(d1.pred.items(), key=lambda kv: kv[0]):
            candle = d1.base[idx]
            if not in_session(candle):
                continue
            dir1, conf1 = direction_of(p1)
            if dir1 is None:
                continue
            deadline = begin + timedelta(minutes=1)
            dir10, conf10 = direction_of(p_at(data, ticker, "10m", deadline))
            if dir10 is None:
                continue
            dir60, conf60 = direction_of(p_at(data, ticker, "60m", deadline))
            atr = atr_pct(d1.base, idx)
            label = T.label_candle(d1.base, idx, d1.horizon, d1.base_threshold, "1m")
            trades = {}
            for stop_mult in STOP_MULTS:
                trades[stop_mult] = simulate_trade(
                    d1.base, idx, dir1, d1.threshold, stop_mult, cost
                )
            rows.append({
                "begin": begin,
                "idx": idx,
                "direction": dir1,
                "conf1": conf1,
                "dir10": dir10,
                "conf10": conf10,
                "dir60": dir60,
                "atr": atr,
                "label_ok": None if label == -1 else (label == 1) == (dir1 == "UP"),
                "trades": trades,
            })
        signals[ticker] = rows
    return signals


def evaluate(data, signals, tickers, rule):
    trades = []
    labels = []
    per_ticker = {}
    stop_mult = rule["stop_mult"]
    for ticker in tickers:
        busy_until = None
        ticker_trades = []
        for row in signals[ticker]:
            begin = row["begin"]
            if busy_until is not None and begin < busy_until:
                continue
            if row["conf1"] < rule["c1"]:
                continue
            if row["dir10"] != row["direction"] or row["conf10"] < rule["c10"]:
                continue
            if rule["trend"] == "same" and row["dir60"] != row["direction"]:
                continue
            if rule["trend"] == "not_opposite" and row["dir60"] is not None and row["dir60"] != row["direction"]:
                continue
            atr = row["atr"]
            if rule.get("min_atr") is not None and (atr is None or atr < rule["min_atr"]):
                continue
            if rule.get("max_atr") is not None and (atr is None or atr > rule["max_atr"]):
                continue
            if row["label_ok"] is not None:
                labels.append(row["label_ok"])
            trade = row["trades"][stop_mult]
            if trade is None:
                continue
            trade = dict(trade)
            trade.update({
                "ticker": ticker,
                "begin": begin.isoformat(sep=" "),
                "direction": row["direction"],
                "conf1": row["conf1"],
                "conf10": row["conf10"],
            })
            ticker_trades.append(trade)
            trades.append(trade)
            # Не открываем новую позицию, пока живёт текущая.
            base = data[ticker]["1m"].base
            busy_until = base[min(trade["exit_idx"], len(base) - 1)]["begin"] + timedelta(minutes=1)
        if ticker_trades:
            nets = np.array([t["net"] for t in ticker_trades], dtype=float)
            per_ticker[ticker] = {
                "n": len(nets),
                "net_mean": float(nets.mean()),
                "win_rate": float((nets > 0).mean()),
            }

    nets = np.array([t["net"] for t in trades], dtype=float)
    if not len(nets):
        return {"n": 0, "rule": rule}
    wins = nets[nets > 0].sum()
    losses = -nets[nets < 0].sum()
    equity = np.cumsum(nets)
    peak = np.maximum.accumulate(equity)
    drawdown = float((equity - peak).min()) if len(equity) else 0.0
    return {
        "n": int(len(nets)),
        "net_mean": float(nets.mean()),
        "net_median": float(np.median(nets)),
        "win_rate": float((nets > 0).mean()),
        "profit_factor": float(wins / losses) if losses > 0 else None,
        "total_net": float(nets.sum()),
        "max_drawdown": drawdown,
        "sharpe": float(nets.mean() / nets.std(ddof=1) * math.sqrt(len(nets))) if len(nets) > 2 and nets.std(ddof=1) > 0 else None,
        "label_precision": float(np.mean(labels)) if labels else None,
        "label_n": len(labels),
        "per_ticker": per_ticker,
        "rule": rule,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", default="IMOEX,SBER,GAZP")
    parser.add_argument("--stride", type=int, default=5, help="шаг анкоров 1m")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--cost", type=float, default=0.0005, help="комиссия на сторону, 0.0005 = 0.05%%")
    parser.add_argument("--out", default=os.path.join(MODELS, "strategy_backtest.json"))
    args = parser.parse_args()
    load_env(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

    conn = psycopg2.connect(os.environ["DB"])
    conn.autocommit = True
    try:
        data, common_start, test_dates = load_predictions(
            conn, tickers, args.stride, args.batch
        )
    finally:
        conn.close()

    rules = []
    for c1 in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        for c10 in (0.50, 0.55, 0.60, 0.65, 0.70):
            for trend in ("none", "not_opposite", "same"):
                for stop_mult in (1.0, 1.5, 2.0):
                    rules.append({
                        "c1": c1, "c10": c10, "trend": trend,
                        "stop_mult": stop_mult, "min_atr": None, "max_atr": None,
                    })
    # Несколько вариантов фильтра волатильности для лучших базовых правил.
    for c1 in (0.60, 0.65, 0.70, 0.75):
        for c10 in (0.55, 0.60, 0.65):
            for min_atr in (0.0003, 0.0005, 0.0008):
                for max_atr in (0.0015, 0.0025, None):
                    rules.append({
                        "c1": c1, "c10": c10, "trend": "not_opposite",
                        "stop_mult": 1.5, "min_atr": min_atr, "max_atr": max_atr,
                    })

    signals = build_signals(data, tickers, args.cost)
    results = [evaluate(data, signals, tickers, rule) for rule in rules]
    results = [r for r in results if r["n"] >= 30]
    results.sort(key=lambda r: (r["net_mean"], r["n"]), reverse=True)
    payload = {
        "tickers": tickers,
        "stride": args.stride,
        "cost_per_side": args.cost,
        "common_start": str(common_start),
        "test_starts": {f"{k[0]}|{k[1]}": str(v) for k, v in test_dates.items()},
        "results": results[:80],
        "all_count": len(results),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"saved: {args.out} ({len(results)} rules)")
    for r in results[:15]:
        print(
            f"n={r['n']:5d} net={r['net_mean']*100:+.4f}% "
            f"win={r['win_rate']*100:5.1f}% pf={r['profit_factor'] or 0:.2f} "
            f"prec={r['label_precision']*100 if r['label_precision'] is not None else 0:5.1f}% "
            f"dd={r['max_drawdown']*100:+.2f}% {r['rule']}"
        )


if __name__ == "__main__":
    main()
