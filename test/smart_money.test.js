const test = require('node:test');
const assert = require('node:assert/strict');

const {
  computeSmartMoney,
  dayDiff,
  moscowToday,
  netSideOf,
  shiftDate,
} = require('../smart_money');

function record(kind, ticker, clgroup, fields) {
  return {
    kind,
    ticker,
    clgroup,
    ts: `${fields.date} 19:50:00`,
    trade_date: fields.date,
    pos_long: fields.posLong,
    pos_short: fields.posShort,
    pos: fields.net,
    pos_long_num: fields.personsLong,
    pos_short_num: fields.personsShort,
  };
}

function nearly(actual, expected, epsilon = 1e-6) {
  assert.ok(
    Math.abs(Number(actual) - expected) <= epsilon,
    `ожидалось ${expected}, получено ${actual}`
  );
}

function sampleRecords() {
  return [
    record('latest', 'IMOEX', 'YUR', { date: '2026-11-11', posLong: 200, posShort: -300, net: -100, personsLong: 10, personsShort: 20 }),
    record('latest', 'IMOEX', 'FIZ', { date: '2026-11-11', posLong: 400, posShort: -300, net: 100, personsLong: 40, personsShort: 30 }),
    record('prev', 'IMOEX', 'YUR', { date: '2026-11-10', posLong: 100, posShort: -200, net: -100, personsLong: 8, personsShort: 18 }),
    record('prev', 'IMOEX', 'FIZ', { date: '2026-11-10', posLong: 300, posShort: -200, net: 100, personsLong: 38, personsShort: 28 }),
  ];
}

test('netSideOf: знак нетто-позиции', () => {
  assert.equal(netSideOf(5), 'LONG');
  assert.equal(netSideOf(-5), 'SHORT');
  assert.equal(netSideOf(0), 'FLAT');
  assert.equal(netSideOf(null), null);
});

test('даты: разница, сдвиг и московское «сегодня»', () => {
  assert.equal(dayDiff('2026-11-11', '2026-11-10'), 1);
  assert.equal(dayDiff('2026-11-11', '2026-11-08'), 3);
  assert.equal(dayDiff('2026-11-10', '2026-11-11'), -1);
  assert.equal(shiftDate('2026-11-26', -14), '2026-11-12');
  assert.equal(moscowToday(new Date('2026-11-26T12:00:00Z')), '2026-11-26');
});

test('computeSmartMoney: нетто, объём, доли и дельты FIZ/YUR', () => {
  const data = computeSmartMoney(sampleRecords(), {
    now: new Date('2026-11-26T12:00:00Z'),
    embargoDays: 14,
  });

  assert.equal(data.rows.length, 1);
  assert.equal(data.asOf, '2026-11-11 19:50:00');
  assert.equal(data.asOfDate, '2026-11-11');
  assert.equal(data.prevAsOf, '2026-11-10');
  assert.equal(data.today, '2026-11-26');
  assert.equal(data.availableTill, '2026-11-12');
  assert.equal(data.embargoDays, 14);
  assert.equal(data.behindAvailable, 1);

  const row = data.rows[0];
  assert.equal(row.ticker, 'IMOEX');
  assert.equal(row.status, 'ok');
  assert.equal(row.daysBetween, 1);
  assert.equal(row.daysBehind, 0);
  assert.equal(row.netSide, 'SHORT');
  assert.equal(row.prevNetSide, 'SHORT');
  assert.equal(row.netSideChanged, false);

  const yur = row.groups.YUR;
  assert.equal(yur.posLong, 200);
  assert.equal(yur.posShort, -300);
  assert.equal(yur.net, -100);
  assert.equal(yur.gross, 500);
  assert.equal(yur.personsLong, 10);
  assert.equal(yur.personsShort, 20);
  assert.equal(yur.persons, 30);

  // Дельты к предыдущему торговому дню.
  assert.equal(yur.deltas.net, 0);
  assert.equal(yur.deltas.gross, 200);
  assert.equal(yur.deltas.persons, 4);
  assert.equal(yur.deltas.posLong, 100);
  assert.equal(yur.deltas.posShort, -100);

  // Перевес внутри группы: −100 / 500.
  nearly(yur.ratios.contracts, -0.2);
  nearly(yur.ratios.contractsShare, 500 / 1200 * 100);
  nearly(yur.ratios.persons, 10 / 30);
  nearly(yur.ratios.personsShare, 30);

  // Доля объёма была 300 / 800, доля клиентов — 26 / 92.
  nearly(yur.ratioDeltas.contracts, -0.2 - (-100 / 300));
  nearly(yur.ratioDeltas.contractsShare, 500 / 1200 * 100 - 300 / 800 * 100);
  nearly(yur.ratioDeltas.persons, 10 / 30 - 8 / 26);
  nearly(yur.ratioDeltas.personsShare, 30 - 26 / 92 * 100);

  const fiz = row.groups.FIZ;
  assert.equal(fiz.net, 100);
  assert.equal(fiz.gross, 700);
  assert.equal(fiz.persons, 70);
  assert.equal(fiz.netSide, 'LONG');
  nearly(fiz.ratios.contracts, 100 / 700);
  nearly(fiz.ratios.contractsShare, 700 / 1200 * 100);
  nearly(fiz.ratios.personsShare, 70);
});

test('computeSmartMoney: разворот юрлиц и отставший тикер', () => {
  const data = computeSmartMoney([
    ...sampleRecords(),
    record('latest', 'GAZP', 'YUR', { date: '2026-11-10', posLong: 300, posShort: -100, net: 200, personsLong: 5, personsShort: 5 }),
    record('latest', 'GAZP', 'FIZ', { date: '2026-11-10', posLong: 100, posShort: -300, net: -200, personsLong: 10, personsShort: 10 }),
    record('prev', 'GAZP', 'YUR', { date: '2026-11-09', posLong: 100, posShort: -300, net: -200, personsLong: 4, personsShort: 6 }),
    record('prev', 'GAZP', 'FIZ', { date: '2026-11-09', posLong: 300, posShort: -100, net: 200, personsLong: 9, personsShort: 11 }),
  ], { now: new Date('2026-11-26T12:00:00Z') });

  assert.equal(data.asOfDate, '2026-11-11');
  const gazp = data.rows.find((r) => r.ticker === 'GAZP');
  assert.equal(gazp.netSide, 'LONG');
  assert.equal(gazp.prevNetSide, 'SHORT');
  assert.equal(gazp.netSideChanged, true);
  assert.equal(gazp.daysBehind, 1);
  assert.equal(gazp.status, 'stale');
});

test('computeSmartMoney: без предыдущего дня и без данных', () => {
  const data = computeSmartMoney([
    record('latest', 'NLMK', 'YUR', { date: '2026-11-11', posLong: 50, posShort: -50, net: 0, personsLong: 2, personsShort: 2 }),
    record('latest', 'NLMK', 'FIZ', { date: '2026-11-11', posLong: 50, posShort: -50, net: 0, personsLong: 8, personsShort: 8 }),
  ], { now: new Date('2026-11-26T12:00:00Z') });

  const row = data.rows[0];
  assert.equal(row.status, 'no_prev');
  assert.equal(row.daysBetween, null);
  assert.equal(row.prevDate, null);
  assert.equal(row.groups.YUR.deltas.net, null);
  assert.equal(row.groups.YUR.ratioDeltas.contractsShare, null);
  nearly(row.groups.YUR.ratios.contractsShare, 50);

  const empty = computeSmartMoney([], { now: new Date('2026-11-26T12:00:00Z') });
  assert.deepEqual(empty.rows, []);
  assert.equal(empty.asOf, null);
  assert.equal(empty.asOfDate, null);
  assert.equal(empty.behindAvailable, null);
});

test('computeSmartMoney: неполный набор групп и исторический срез', () => {
  const data = computeSmartMoney([
    record('latest', 'SBER', 'YUR', { date: '2026-11-05', posLong: 10, posShort: -5, net: 5, personsLong: 1, personsShort: 1 }),
  ], { now: new Date('2026-11-26T12:00:00Z'), date: '2026-11-05' });

  const row = data.rows[0];
  assert.equal(row.status, 'partial');
  assert.equal(row.groups.YUR.ratios.contractsShare, 100);
  assert.equal(row.groups.FIZ.net, null);
  assert.equal(data.behindAvailable, null);
});
