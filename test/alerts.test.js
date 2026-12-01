const test = require('node:test');
const assert = require('node:assert/strict');

const {
  AlertEngine,
  DEFAULT_CONFIDENCE,
  DEFAULT_CONFIDENCE_10M,
  DEFAULT_MAX_HOLD_MIN,
} = require('../alerts');

// Предсказание по одному интервалу. lastBegin по умолчанию одинаковый —
// для дедупликации по 10m-свече тесты меняют его явно.
function pred(direction, confidence = 0.9, lastBegin = '2026-01-01 10:00:00', extra = {}) {
  const pUp = direction === 'UP' ? confidence : (direction === 'DOWN' ? 1 - confidence : 0.5);
  return {
    direction,
    confidence: direction ? confidence : 0.5,
    pUp,
    pDown: 1 - pUp,
    lastClose: 100,
    lastBegin,
    threshold: 0.006,
    ...extra,
  };
}

function engineWithSpy(options = {}) {
  // onePosition выключен по умолчанию в тестах, чтобы проверять кулдаун и
  // агрегацию независимо; отдельный тест включает его явно.
  const e = new AlertEngine({ cooldownMs: 15 * 60 * 1000, onePosition: false, ...options });
  const sent = [];
  // Подменяем каналы: не шлём реальные уведомления в тестах.
  e.broadcast = (msg) => sent.push(msg);
  e.sendWindowsToast = async () => {};
  e._sent = sent;
  return e;
}

function predictions(map) {
  return new Map(Object.entries(map));
}

// Немедленно сливаем буфер (без ожидания 3 секунд).
async function flushNow(engine) {
  if (engine.timer) {
    clearTimeout(engine.timer);
    engine.timer = null;
  }
  await engine.flush();
}

test('вход LONG: 10m — ведущий сигнал, 1m подтверждает', async () => {
  const e = engineWithSpy();
  e.check('SBER', predictions({
    '1m': pred('UP', 0.57),
    '10m': pred('UP', 0.62),
    '60m': pred(null),
  }));
  assert.equal(e.buffer.length, 1);
  const a = e.buffer[0];
  assert.equal(a.ticker, 'SBER');
  assert.equal(a.side, 'LONG');
  assert.equal(a.direction, 'UP');
  assert.equal(a.confidence10, 0.62);
  assert.equal(a.confidence1, 0.57);

  await flushNow(e);
  assert.equal(e._sent.length, 1);
  assert.equal(e._sent[0].type, 'alert');
  assert.equal(e._sent[0].alerts.length, 1);
  assert.match(e._sent[0].title, /LONG/);
});

test('вход SHORT: 10m DOWN и 1m DOWN', async () => {
  const e = engineWithSpy();
  e.check('GAZP', predictions({
    '1m': pred('DOWN', 0.60),
    '10m': pred('DOWN', 0.66),
    '60m': pred('DOWN', 0.7),
  }));
  assert.equal(e.buffer.length, 1);
  assert.equal(e.buffer[0].side, 'SHORT');
  assert.equal(e.buffer[0].target, 99.4);
  assert.equal(e.buffer[0].stop, 100.6);
});

test('уровни: entry/target/stop и breakeven с издержками', () => {
  const e = engineWithSpy({ costPerSide: 0.0001, stopMultiplier: 1.0 });
  e.check('IMOEX', predictions({
    '1m': pred('UP', 0.57),
    '10m': pred('UP', 0.62),
  }));
  const a = e.buffer[0];
  assert.equal(a.entry, 100);
  assert.ok(Math.abs(a.target - 100.6) < 1e-9);
  assert.ok(Math.abs(a.stop - 99.4) < 1e-9);
  assert.equal(a.maxHoldMinutes, DEFAULT_MAX_HOLD_MIN);
  assert.ok(Math.abs(a.breakevenWinRate - (0.006 + 0.0002) / 0.012) < 1e-9);
  assert.equal(a.lowEdge, false);
});

test('дорогой инструмент помечается lowEdge', () => {
  const e = engineWithSpy({ costPerSide: 0.005 });
  e.check('SBER', predictions({
    '1m': pred('UP', 0.57),
    '10m': pred('UP', 0.62),
  }));
  assert.equal(e.buffer[0].lowEdge, true);
});

test('нет входа: уверенность 10m ниже порога', () => {
  const e = engineWithSpy();
  e.check('SMLT', predictions({
    '1m': pred('UP', 0.9),
    '10m': pred('UP', 0.54),
    '60m': pred(null),
  }));
  assert.equal(e.buffer.length, 0);
});

test('нет входа: 1m не подтверждает 10m', () => {
  const e = engineWithSpy();
  e.check('NLMK', predictions({
    '1m': pred('DOWN', 0.9),
    '10m': pred('UP', 0.62),
    '60m': pred(null),
  }));
  assert.equal(e.buffer.length, 0);
});

test('нет входа: уверенность 1m ниже порога', () => {
  const e = engineWithSpy();
  e.check('VTBR', predictions({
    '1m': pred('UP', 0.54),
    '10m': pred('UP', 0.62),
    '60m': pred(null),
  }));
  assert.equal(e.buffer.length, 0);
});

test('нет входа: 10m нейтрал', () => {
  const e = engineWithSpy();
  e.check('IMOEX', predictions({
    '1m': pred('UP', 0.9),
    '10m': pred(null),
    '60m': pred(null),
  }));
  assert.equal(e.buffer.length, 0);
});

test('нет входа: 10m с ошибкой или отсутствует', () => {
  const e = engineWithSpy();
  e.check('IMOEX', predictions({
    '1m': pred('UP', 0.9),
    '10m': { error: 'нет модели' },
  }));
  assert.equal(e.buffer.length, 0);
  e.check('IMOEX', predictions({ '1m': pred('UP', 0.9) }));
  assert.equal(e.buffer.length, 0);
});

test('60m не мешает при выключенном фильтре (по умолчанию)', () => {
  const e = engineWithSpy();
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6),
    '10m': pred('UP', 0.65),
    '60m': pred('DOWN', 0.7),
  }));
  assert.equal(e.buffer.length, 1);
  assert.equal(e.buffer[0].interval60, 'DOWN');
});

test('60m обязателен, если включён фильтр not_opposite', () => {
  const e = engineWithSpy({ trendFilter: 'not_opposite' });
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65),
  }));
  assert.equal(e.buffer.length, 0, 'без 60m фильтр не пропускает');

  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65), '60m': pred('DOWN', 0.7),
  }));
  assert.equal(e.buffer.length, 0, '60m против — блок');

  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65), '60m': pred(null),
  }));
  assert.equal(e.buffer.length, 1, 'нейтральный 60m пропускает');
});

test('фильтр same требует совпадения 60m', () => {
  const e = engineWithSpy({ trendFilter: 'same' });
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65), '60m': pred(null),
  }));
  assert.equal(e.buffer.length, 0);
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65), '60m': pred('UP', 0.6),
  }));
  assert.equal(e.buffer.length, 1);
});

test('дедупликация: та же 10m-свеча не даёт второй алерт', async () => {
  const e = engineWithSpy({ cooldownMs: 0 });
  const p = predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65), '60m': pred(null),
  });
  e.check('SBER', p);
  assert.equal(e.buffer.length, 1);
  await flushNow(e);

  // Тот же lastBegin10, даже при других 1m-данных — не алертим повторно.
  e.check('SBER', predictions({
    '1m': pred('UP', 0.7, '2026-01-01 10:03:00'),
    '10m': pred('UP', 0.66, '2026-01-01 10:00:00'),
  }));
  assert.equal(e.buffer.length, 0);
});

test('новая 10m-свеча при нулевом кулдауне даёт новый алерт', () => {
  const e = engineWithSpy({ cooldownMs: 0 });
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65, '2026-01-01 10:00:00'),
  }));
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6, '2026-01-01 10:11:00'),
    '10m': pred('UP', 0.65, '2026-01-01 10:10:00'),
  }));
  assert.equal(e.buffer.length, 2);
});

test('кулдаун: повторный вход в ту же сторону блокируется', async () => {
  const e = engineWithSpy();
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65, '2026-01-01 10:00:00'),
  }));
  assert.equal(e.buffer.length, 1);
  await flushNow(e);

  e.check('SBER', predictions({
    '1m': pred('UP', 0.6, '2026-01-01 10:11:00'),
    '10m': pred('UP', 0.65, '2026-01-01 10:10:00'),
  }));
  assert.equal(e.buffer.length, 0);
});

test('кулдаун: смена направления разрешает вход', async () => {
  const e = engineWithSpy();
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65, '2026-01-01 10:00:00'),
  }));
  await flushNow(e);

  e.check('SBER', predictions({
    '1m': pred('DOWN', 0.6, '2026-01-01 10:11:00'),
    '10m': pred('DOWN', 0.65, '2026-01-01 10:10:00'),
  }));
  assert.equal(e.buffer.length, 1);
});

test('торговая сессия: вечер и закрытие 18:50 не алертят', () => {
  const e = engineWithSpy();
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6, '2026-01-01 20:09:00'),
    '10m': pred('UP', 0.65, '2026-01-01 20:00:00'),
  }));
  assert.equal(e.buffer.length, 0, 'вечерняя сессия исключена');

  e.check('SBER', predictions({
    '1m': pred('UP', 0.6, '2026-01-01 18:49:00'),
    '10m': pred('UP', 0.65, '2026-01-01 18:40:00'),
  }));
  assert.equal(e.buffer.length, 0, 'вход в 18:50 уже вне сессии');

  const e2 = engineWithSpy({ sessionOnly: false });
  e2.check('SBER', predictions({
    '1m': pred('UP', 0.6, '2026-01-01 20:09:00'),
    '10m': pred('UP', 0.65, '2026-01-01 20:00:00'),
  }));
  assert.equal(e2.buffer.length, 1, 'sessionOnly=false разрешает вечер');
});

test('onePosition: пока позиция жива, новых входов нет', async () => {
  const e = engineWithSpy({ onePosition: true, cooldownMs: 0, maxHoldMinutes: 100 });
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65, '2026-01-01 10:00:00'),
  }));
  assert.equal(e.buffer.length, 1);
  await flushNow(e);

  e.check('SBER', predictions({
    '1m': pred('DOWN', 0.6, '2026-01-01 10:11:00'),
    '10m': pred('DOWN', 0.65, '2026-01-01 10:10:00'),
  }));
  assert.equal(e.buffer.length, 0, 'позиция ещё не истекла');
});

test('агрегация: несколько тикеров уходят одним уведомлением', async () => {
  const e = engineWithSpy();
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65), '60m': pred(null),
  }));
  e.check('GAZP', predictions({
    '1m': pred('DOWN', 0.6), '10m': pred('DOWN', 0.66), '60m': pred('DOWN', 0.7),
  }));
  e.check('VTBR', predictions({
    '1m': pred('UP', 0.58), '10m': pred('UP', 0.63), '60m': pred('UP', 0.6),
  }));
  assert.equal(e.buffer.length, 3);

  await flushNow(e);
  assert.equal(e._sent.length, 1, 'должно уйти одно уведомление');
  assert.equal(e._sent[0].alerts.length, 3);
  assert.match(e._sent[0].title, /3/);
});

test('выключенный движок не создаёт алертов', () => {
  const e = engineWithSpy();
  e.setEnabled(false);
  e.check('SBER', predictions({
    '1m': pred('UP', 0.6), '10m': pred('UP', 0.65), '60m': pred(null),
  }));
  assert.equal(e.buffer.length, 0);
});

test('настройки: пороги, фильтр, стоп, удержание, издержки, кулдаун', () => {
  const e = new AlertEngine();
  assert.equal(e.confidenceThreshold, DEFAULT_CONFIDENCE);
  assert.equal(e.confidence10Threshold, DEFAULT_CONFIDENCE_10M);
  assert.equal(e.trendFilter, 'off');
  assert.equal(e.onePosition, true, 'по умолчанию одна позиция на тикер');
  assert.equal(e.sessionOnly, true, 'по умолчанию только основная сессия');

  assert.equal(e.setConfidenceThreshold(0.8), true);
  assert.equal(e.confidenceThreshold, 0.8);
  assert.equal(e.setConfidenceThreshold(1.5), false);
  assert.equal(e.setConfidenceThreshold(0), false);

  assert.equal(e.setConfidence10Threshold(0.6), true);
  assert.equal(e.confidence10Threshold, 0.6);
  assert.equal(e.setConfidence10Threshold(0), false);

  assert.equal(e.setTrendFilter('same'), true);
  assert.equal(e.trendFilter, 'same');
  assert.equal(e.setTrendFilter('bogus'), false);

  assert.equal(e.setStopMultiplier(1.5), true);
  assert.equal(e.stopMultiplier, 1.5);
  assert.equal(e.setStopMultiplier(0), false);

  assert.equal(e.setMaxHoldMinutes(60), true);
  assert.equal(e.maxHoldMinutes, 60);
  assert.equal(e.setMaxHoldMinutes(0), false);

  assert.equal(e.setCostPerSide(0.0002), true);
  assert.equal(e.costPerSide, 0.0002);
  assert.equal(e.setCostPerSide(-1), false);

  assert.equal(e.setMaxBreakeven(0.6), true);
  assert.equal(e.maxBreakeven, 0.6);
  assert.equal(e.setMaxBreakeven(0.2), false);

  assert.equal(e.setOnePosition(true), true);
  assert.equal(e.onePosition, true);
  assert.equal(e.setOnePosition(false), true);
  assert.equal(e.onePosition, false);

  assert.equal(e.setSessionOnly(false), true);
  assert.equal(e.sessionOnly, false);
  assert.equal(e.setSessionOnly(true), true);
  assert.equal(e.sessionOnly, true);

  assert.equal(e.setCooldownMinutes(30), true);
  assert.equal(e.cooldownMs, 30 * 60 * 1000);
  assert.equal(e.setCooldownMinutes(-1), false);
});

test('getStatus отдаёт параметры стратегии', () => {
  const e = new AlertEngine({ confidence10Threshold: 0.6, maxHoldMinutes: 90 });
  const s = e.getStatus();
  assert.equal(s.confidence10Threshold, 0.6);
  assert.equal(s.maxHoldMinutes, 90);
  assert.equal(s.strategy, '10m-primary + 1m confirmation');
  assert.equal(s.trendFilter, 'off');
});
