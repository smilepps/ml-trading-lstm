/**
 * alerts.js — движок торговых алертов «вход в позицию».
 *
 * Стратегия подобрана по out-of-sample бэктесту (strategy_10m.py):
 *   • ведущая модель — 10m: её горизонт 10 свечей = 100 минут, и именно на нём
 *     измеримый edge (~+0.02% на сделку после комиссии 0.01%/сторона);
 *   • 1m подтверждает направление и даёт момент входа (на своём горизонте
 *     10 минут edge ~0.003% — меньше любой реальной комиссии);
 *   • 60m-фильтр по умолчанию выключен: в бэктесте он снижал доходность.
 *
 * Условие алерта:
 *   1. 10m: direction UP/DOWN и confidence ≥ ALERT_CONFIDENCE_10M (0.55);
 *   2. 1m:  direction совпадает с 10m и confidence ≥ ALERT_CONFIDENCE (0.55);
 *   3. 60m: только если включён ALERT_TREND_FILTER (off/not_opposite/same).
 *
 * В алерте сразу посчитаны уровни:
 *   entry  = последняя цена закрытия 1m;
 *   target = entry ± threshold 10m (0.6%);
 *   stop   = entry ∓ threshold × ALERT_STOP_MULT;
 *   до ALERT_MAX_HOLD_MIN минут (по умолчанию 100 = горизонт 10m-модели).
 * Дополнительно считается breakeven win rate с учётом издержек: если он выше
 * ALERT_MAX_BREAKEVEN, алерт помечается lowEdge (инструмент слишком дорогой).
 *
 * Дедупликация: один алерт на закрытую 10m-свечу и направление. Кулдаун
 * (по умолчанию 15 минут) дополнительно гасит повторные алерты в ту же сторону.
 * По умолчанию включён режим «одна позиция на тикер»: пока не истекло
 * ALERT_MAX_HOLD_MIN от прошлого входа, новые входы не присылаются. Это
 * совпадает с симуляцией бэктеста; ALERT_ONE_POSITION=false отключает режим.
 *
 * Каналы доставки (оба сразу):
 *   1. SSE-событие type='alert' → браузерное уведомление (Notification API + звук)
 *   2. Windows Toast уведомление со звуком (node-notifier / PowerShell)
 */

const notifier = require('node-notifier');
const path = require('path');

const DEFAULT_CONFIDENCE = 0.55; // подтверждение 1m
const DEFAULT_CONFIDENCE_10M = 0.55; // ведущий сигнал 10m
const DEFAULT_COOLDOWN_MS = 15 * 60 * 1000; // 15 минут
const DEFAULT_STOP_MULT = 1.0;
const DEFAULT_MAX_HOLD_MIN = 100; // 10 свечей × 10 минут
const DEFAULT_COST_PER_SIDE = 0.0001; // 0.01% на сторону
const DEFAULT_MAX_BREAKEVEN = 0.58;
const DEFAULT_THRESHOLD = 0.006; // эффективный порог 10m-модели
const AGGREGATION_MS = 3000; // 3 секунды на сбор всех алертов цикла

const TREND_FILTERS = new Set(['off', 'not_opposite', 'same']);

function finite(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

class AlertEngine {
  constructor(options = {}) {
    this.enabled = options.enabled !== false;
    this.confidenceThreshold = clamp(
      finite(options.confidenceThreshold, DEFAULT_CONFIDENCE), 0.5, 1
    );
    this.confidence10Threshold = clamp(
      finite(options.confidence10Threshold, DEFAULT_CONFIDENCE_10M), 0.5, 1
    );
    this.cooldownMs = Math.max(0, finite(options.cooldownMs, DEFAULT_COOLDOWN_MS));
    this.trendFilter = TREND_FILTERS.has(options.trendFilter)
      ? options.trendFilter
      : 'off';
    this.stopMultiplier = clamp(finite(options.stopMultiplier, DEFAULT_STOP_MULT), 0.2, 10);
    this.maxHoldMinutes = clamp(
      Math.round(finite(options.maxHoldMinutes, DEFAULT_MAX_HOLD_MIN)), 1, 24 * 60
    );
    this.costPerSide = clamp(finite(options.costPerSide, DEFAULT_COST_PER_SIDE), 0, 0.01);
    this.maxBreakeven = clamp(finite(options.maxBreakeven, DEFAULT_MAX_BREAKEVEN), 0.5, 1);
    this.onePosition = options.onePosition !== false;
    this.sessionOnly = options.sessionOnly !== false;

    this.buffer = [];
    this.timer = null;
    this.cooldowns = new Map(); // ticker → { lastAlert: ms, lastDirection }
    this.lastSignals = new Map(); // ticker → ключ закрытой 10m-свечи + направление
    this.positionUntil = new Map(); // ticker → ms, пока «занята» позиция

    /** Колбэк сервера для рассылки через SSE: fn({type:'alert', ...}) */
    this.broadcast = null;
  }

  setBroadcast(fn) {
    this.broadcast = fn;
  }

  /**
   * Проверяет условия входа по одному тикеру на основе готовых предсказаний.
   * predictions — Map interval → prediction-объект (из inference_v4 / predictOne).
   */
  check(ticker, predictions) {
    if (!this.enabled) return;

    const p1 = predictions.get('1m');
    const p10 = predictions.get('10m');
    const p60 = predictions.get('60m');

    // Ведущий сигнал — 10m. Без него входа нет.
    if (!p10 || p10.error) return;
    const direction = p10.direction;
    if (direction !== 'UP' && direction !== 'DOWN') return;
    const conf10 = Number(p10.confidence);
    if (!Number.isFinite(conf10) || conf10 < this.confidence10Threshold) return;

    // 1m подтверждает направление и даёт точку входа.
    if (!p1 || p1.error) return;
    if (p1.direction !== direction) return;
    const conf1 = Number(p1.confidence);
    if (!Number.isFinite(conf1) || conf1 < this.confidenceThreshold) return;

    // 60m-фильтр опционален: в бэктесте он только уменьшал число сделок.
    if (this.trendFilter !== 'off') {
      if (!p60 || p60.error) return;
      if (this.trendFilter === 'same' && p60.direction !== direction) return;
      if (this.trendFilter === 'not_opposite'
          && p60.direction !== null && p60.direction !== direction) return;
    }

    // Вне торговой сессии MOEX (утренний аукцион и вечерняя сессия) бэктест
    // edge не измерял, поэтому по умолчанию там не алертим.
    if (this.sessionOnly && !this.inSession(p10.lastBegin)) return;

    const now = Date.now();

    // Один алерт на закрытую 10m-свечу и направление: монитор тикает каждую
    // минуту, но прогноз 10m меняется только на закрытии свечи. Сигнал
    // считается обработанным сразу, даже если его погасили onePosition или
    // кулдаун: иначе после их истечения можно опоздать на целую свечу.
    const signalKey = `${p10.lastBegin || ''}|${direction}`;
    if (this.lastSignals.get(ticker) === signalKey) return;
    this.lastSignals.set(ticker, signalKey);

    // Опционально: не спамить, пока формально живёт предыдущая позиция.
    if (this.onePosition) {
      const until = this.positionUntil.get(ticker);
      if (until && now < until) return;
    }

    // Кулдаун: не повторять ту же сторону слишком часто.
    const cd = this.cooldowns.get(ticker);
    if (cd && now - cd.lastAlert < this.cooldownMs && cd.lastDirection === direction) {
      return;
    }

    const alert = this.buildAlert(ticker, p1, p10, p60, now);
    this.cooldowns.set(ticker, { lastAlert: now, lastDirection: direction });
    if (this.onePosition) {
      this.positionUntil.set(ticker, now + this.maxHoldMinutes * 60 * 1000);
    }
    this.buffer.push(alert);
    this.scheduleFlush();
  }

  /** Уровни входа/цели/стопа и оценка издержек. */
  buildAlert(ticker, p1, p10, p60, now) {
    const direction = p10.direction;
    const threshold = Number(p10.threshold) > 0
      ? Number(p10.threshold)
      : DEFAULT_THRESHOLD;
    const close = Number(p1.lastClose);
    const entry = Number.isFinite(close) && close > 0 ? close : null;
    const sign = direction === 'UP' ? 1 : -1;

    const target = entry == null ? null : entry * (1 + sign * threshold);
    const stop = entry == null
      ? null
      : entry * (1 - sign * threshold * this.stopMultiplier);

    const costPct = 2 * this.costPerSide;
    const stopDistance = threshold * this.stopMultiplier;
    const breakevenWinRate = (stopDistance + costPct) / (threshold + stopDistance);

    return {
      ticker,
      side: direction === 'UP' ? 'LONG' : 'SHORT',
      direction,
      confidence: Number(p10.confidence),
      confidence10: Number(p10.confidence),
      confidence1: Number(p1.confidence),
      pUp: Number(p10.pUp),
      pDown: Number(p10.pDown),
      close: entry,
      entry,
      target,
      stop,
      threshold,
      stopMultiplier: this.stopMultiplier,
      maxHoldMinutes: this.maxHoldMinutes,
      expiresAt: now + this.maxHoldMinutes * 60 * 1000,
      costPct,
      breakevenWinRate,
      lowEdge: breakevenWinRate > this.maxBreakeven,
      lastBegin: p1.lastBegin || null,
      lastBegin10: p10.lastBegin || null,
      interval10: p10.direction || null,
      interval60: p60 && !p60.error ? (p60.direction || null) : null,
      ts: now,
    };
  }

  /**
   * Торговая сессия MOEX: 10:00–18:49 по времени сервера. Проверяем время
   * закрытия 10m-свечи (lastBegin + 10 минут) — именно тогда входим.
   */
  inSession(lastBegin10) {
    if (!lastBegin10) return true; // нет метки — не блокируем
    const d = lastBegin10 instanceof Date ? new Date(lastBegin10.getTime()) : new Date(lastBegin10);
    if (Number.isNaN(d.getTime())) return true;
    d.setMinutes(d.getMinutes() + 10);
    const minutes = d.getHours() * 60 + d.getMinutes();
    return minutes >= 10 * 60 && minutes < 18 * 60 + 50;
  }

  scheduleFlush() {
    if (this.timer) return;
    this.timer = setTimeout(() => this.flush(), AGGREGATION_MS);
  }

  /**
   * Отправляет все накопленные алерты одним уведомлением.
   */
  async flush() {
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }

    const alerts = this.buffer.splice(0, this.buffer.length);
    if (!alerts.length) return;

    await this.send(alerts);
  }

  /**
   * Отправляет уведомление через оба канала сразу.
   * Windows-уведомление отправляется fire-and-forget: не блокируем ответ API.
   */
  send(alerts) {
    const plural = alerts.length > 1;
    const dirEmoji = (a) => (a.side === 'LONG' || a.direction === 'UP' ? '🟢' : '🔴');

    const title = plural
      ? `🚀 Входы по сигналам (${alerts.length})`
      : `${dirEmoji(alerts[0])} ${alerts[0].side || (alerts[0].direction === 'UP' ? 'LONG' : 'SHORT')}: ${alerts[0].ticker}`;

    const body = alerts.map((a) => {
      const side = a.side || (a.direction === 'UP' ? 'LONG' : 'SHORT');
      const conf10 = Math.round((a.confidence10 ?? a.confidence) * 100);
      const conf1 = Math.round((a.confidence1 ?? a.confidence) * 100);
      let line = `${dirEmoji(a)} ${side} ${a.ticker}`;
      if (a.entry != null) line += ` @ ${a.entry}`;
      if (a.target != null && a.stop != null) {
        const tp = ((a.target / a.entry - 1) * 100);
        const sl = ((a.stop / a.entry - 1) * 100);
        const sign = (v) => (v >= 0 ? '+' : '');
        line += ` | тейк ${a.target.toFixed(2)} (${sign(tp)}${tp.toFixed(2)}%)`
          + ` | стоп ${a.stop.toFixed(2)} (${sign(sl)}${sl.toFixed(2)}%)`;
      }
      line += ` | до ${a.maxHoldMinutes} мин`;
      line += ` | 10m ${conf10}%, 1m ${conf1}%`;
      if (a.lowEdge) line += ' | ⚠ издержки высокие';
      return line;
    }).join('\n');

    // 1. Браузер через SSE (синхронно, чтобы клиент получил уведомление)
    if (this.broadcast) {
      try {
        this.broadcast({
          type: 'alert',
          title,
          body,
          alerts,
          sound: true,
          ts: Date.now(),
        });
      } catch (e) {
        /* SSE не критичен */
      }
    }

    // 2. Windows Toast с звуком — fire-and-forget, не ждём завершения
    this.sendWindowsToast(title, body).catch(() => {});
  }

  /**
   * Windows Toast уведомление через node-notifier.
   * Всегда резолвится по таймауту, чтобы не зависнуть навечно.
   */
  async sendWindowsToast(title, body) {
    const timeoutMs = 5000;
    let timer = null;
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('notifier timeout')), timeoutMs);
    });

    const notify = new Promise((resolve) => {
      notifier.notify(
        {
          title,
          message: body,
          sound: true,
          wait: false,
          icon: path.join(__dirname, 'public', 'favicon.ico'),
        },
        (err) => {
          if (err) {
            this.playSystemSound().finally(resolve);
          } else {
            resolve();
          }
        }
      );
    });

    try {
      await Promise.race([notify, timeout]);
    } catch (e) {
      // timeout или ошибка notifier — пробуем звук напрямую
      try {
        await this.playSystemSound();
      } catch {}
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  playSystemSound() {
    return new Promise((resolve) => {
      const { spawn } = require('child_process');
      const ps = '[System.Media.SystemSounds]::Exclamation.Play()';
      const child = spawn('powershell.exe', ['-Command', ps], { detached: false });
      let done = false;
      let timer = null;
      const finish = () => {
        if (done) return;
        done = true;
        if (timer) clearTimeout(timer);
        child.removeListener('close', finish);
        child.removeListener('error', finish);
        resolve();
      };
      child.once('close', finish);
      child.once('error', finish);
      timer = setTimeout(finish, 3000); // страховка на зависание
      if (typeof child.unref === 'function') child.unref();
    });
  }

  /** Тестовое уведомление (для проверки каналов). */
  async test() {
    const now = Date.now();
    const alerts = [this.buildAlert(
      'TEST',
      { lastClose: 100, lastBegin: new Date().toISOString(), confidence: 0.57, pUp: 0.57, pDown: 0.43 },
      { direction: 'UP', confidence: 0.62, pUp: 0.62, pDown: 0.38, threshold: DEFAULT_THRESHOLD,
        lastBegin: new Date().toISOString() },
      { direction: null },
      now
    )];
    await this.send(alerts);
    return alerts;
  }

  getStatus() {
    return {
      enabled: this.enabled,
      strategy: '10m-primary + 1m confirmation',
      confidenceThreshold: this.confidenceThreshold,
      confidence10Threshold: this.confidence10Threshold,
      cooldownMs: this.cooldownMs,
      trendFilter: this.trendFilter,
      stopMultiplier: this.stopMultiplier,
      maxHoldMinutes: this.maxHoldMinutes,
      costPerSide: this.costPerSide,
      maxBreakeven: this.maxBreakeven,
      onePosition: this.onePosition,
      sessionOnly: this.sessionOnly,
      aggregationMs: AGGREGATION_MS,
      bufferSize: this.buffer.length,
      cooldownCount: this.cooldowns.size,
      tickers: [...this.cooldowns.keys()],
    };
  }

  setEnabled(value) {
    this.enabled = Boolean(value);
  }

  setConfidenceThreshold(value) {
    const v = Number(value);
    if (Number.isFinite(v) && v > 0 && v <= 1) {
      this.confidenceThreshold = v;
      return true;
    }
    return false;
  }

  setConfidence10Threshold(value) {
    const v = Number(value);
    if (Number.isFinite(v) && v > 0 && v <= 1) {
      this.confidence10Threshold = v;
      return true;
    }
    return false;
  }

  setTrendFilter(value) {
    if (!TREND_FILTERS.has(value)) return false;
    this.trendFilter = value;
    return true;
  }

  setStopMultiplier(value) {
    const v = Number(value);
    if (Number.isFinite(v) && v >= 0.2 && v <= 10) {
      this.stopMultiplier = v;
      return true;
    }
    return false;
  }

  setMaxHoldMinutes(value) {
    const v = Number(value);
    if (Number.isFinite(v) && v >= 1 && v <= 24 * 60) {
      this.maxHoldMinutes = Math.round(v);
      return true;
    }
    return false;
  }

  setCostPerSide(value) {
    const v = Number(value);
    if (Number.isFinite(v) && v >= 0 && v <= 0.01) {
      this.costPerSide = v;
      return true;
    }
    return false;
  }

  setMaxBreakeven(value) {
    const v = Number(value);
    if (Number.isFinite(v) && v >= 0.5 && v <= 1) {
      this.maxBreakeven = v;
      return true;
    }
    return false;
  }

  setOnePosition(value) {
    this.onePosition = Boolean(value);
    if (!this.onePosition) this.positionUntil.clear();
    return true;
  }

  setSessionOnly(value) {
    this.sessionOnly = Boolean(value);
    return true;
  }

  setCooldownMinutes(value) {
    const v = Number(value);
    if (Number.isFinite(v) && v >= 0) {
      this.cooldownMs = v * 60 * 1000;
      return true;
    }
    return false;
  }
}

module.exports = {
  AlertEngine,
  DEFAULT_CONFIDENCE,
  DEFAULT_CONFIDENCE_10M,
  DEFAULT_COOLDOWN_MS,
  DEFAULT_STOP_MULT,
  DEFAULT_MAX_HOLD_MIN,
  DEFAULT_COST_PER_SIDE,
  DEFAULT_MAX_BREAKEVEN,
  AGGREGATION_MS,
};
