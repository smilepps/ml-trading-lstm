/**
 * smart_money.js — «Умные деньги»: открытые позиции физлиц (FIZ) и юрлиц (YUR).
 *
 * Источник — таблица open_interest, которую refresh_data.js наполняет из MOEX ISS
 * (analyticalproducts/futoi). Снимки приходят каждые 5 минут; MOEX отдаёт историю
 * с задержкой 14 дней, поэтому «свежий» снимок здесь — это последний доступный,
 * а не сегодняшний.
 *
 * Для каждого тикера берётся последний снимок и последний снимок предыдущего
 * торгового дня (weekend/праздники пропускаются автоматически). Сравнение даёт
 * дельты нетто-позиции, объёма контрактов и числа клиентов, а также доли групп
 * в общем объёме и в общем числе клиентов.
 *
 * Термины:
 *   - нетто-позиция (pos) — long + short (short в БД отрицательный);
 *   - объём (gross) — long + |short|, то есть все открытые контракты группы;
 *   - доля объёма — gross группы / суммарный gross FIZ+YUR;
 *   - доля клиентов — число клиентов группы / суммарное число клиентов.
 *
 * Ничего не торгует: модуль только читает БД и отдаёт данные для панели.
 */

// Эмбарго бесплатного доступа MOEX настраивается через MOEX_OI_EMBARGO_DAYS.
// По умолчанию 0 — «свежий» снимок это последний доступный на сегодня, без
// вычитания 14 дней.
const DEFAULT_EMBARGO_DAYS = (() => {
  const raw = process.env.MOEX_OI_EMBARGO_DAYS;
  const value = raw === undefined || raw === '' ? 0 : Number(raw);
  return Number.isFinite(value) && value >= 0 ? Math.floor(value) : 0;
})();
const MOSCOW_TIME_ZONE = process.env.MOEX_TIMEZONE || 'Europe/Moscow';

function num(value) {
  if (value === null || value === undefined || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function diff(current, previous) {
  return current === null || current === undefined ||
    previous === null || previous === undefined
    ? null
    : current - previous;
}

function netSideOf(net) {
  if (net === null || net === undefined) return null;
  if (net > 0) return 'LONG';
  if (net < 0) return 'SHORT';
  return 'FLAT';
}

function parseDate(value) {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(value || ''));
  if (!m) return null;
  return Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
}

/** Разница в календарных днях: a − b. */
function dayDiff(a, b) {
  const ta = parseDate(a);
  const tb = parseDate(b);
  if (ta === null || tb === null) return null;
  return Math.round((ta - tb) / 86400000);
}

function shiftDate(date, days) {
  const t = parseDate(date);
  if (t === null) return null;
  return new Date(t + days * 86400000).toISOString().slice(0, 10);
}

/** Сегодняшняя дата по Москве в формате YYYY-MM-DD. */
function moscowToday(now = new Date()) {
  // en-CA у Intl.DateTimeFormat даёт ISO-подобный порядок YYYY-MM-DD.
  return new Intl.DateTimeFormat('en-CA', {
    timeZone: MOSCOW_TIME_ZONE,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(now);
}

function dateText(value) {
  return value == null ? null : String(value).slice(0, 10);
}

function normalizeSnapshot(row) {
  const posLong = num(row.pos_long);
  const posShort = num(row.pos_short);
  const net = num(row.pos) ?? (
    posLong === null && posShort === null ? null : (posLong || 0) + (posShort || 0)
  );
  const gross = posLong === null && posShort === null
    ? null
    : (posLong || 0) + Math.abs(posShort || 0);
  const personsLong = num(row.pos_long_num);
  const personsShort = num(row.pos_short_num);
  const persons = personsLong === null && personsShort === null
    ? null
    : (personsLong || 0) + (personsShort || 0);

  return {
    ts: row.ts ? String(row.ts).slice(0, 19) : null,
    tradeDate: dateText(row.trade_date),
    posLong,
    posShort,
    net,
    gross,
    personsLong,
    personsShort,
    persons,
  };
}

function totalsOf(groups) {
  let gross = 0;
  let persons = 0;
  let hasGross = false;
  let hasPersons = false;
  for (const group of Object.values(groups)) {
    if (!group) continue;
    if (group.gross !== null) {
      gross += group.gross;
      hasGross = true;
    }
    if (group.persons !== null) {
      persons += group.persons;
      hasPersons = true;
    }
  }
  return {
    gross: hasGross ? gross : null,
    persons: hasPersons ? persons : null,
  };
}

function ratioOf(group, totals) {
  if (!group) {
    return { contracts: null, contractsShare: null, persons: null, personsShare: null };
  }
  return {
    // Перевес внутри группы: нетто / все открытые контракты, от −1 до 1.
    contracts: group.gross ? group.net / group.gross : null,
    contractsShare: totals.gross ? (group.gross / totals.gross) * 100 : null,
    // Доля лонгующих клиентов внутри группы: 0..1.
    persons: group.persons ? group.personsLong / group.persons : null,
    personsShare: totals.persons ? (group.persons / totals.persons) * 100 : null,
  };
}

function groupOf(current, previous, currentTotals, previousTotals) {
  const ratios = ratioOf(current, currentTotals);
  const prevRatios = ratioOf(previous, previousTotals);
  const netSide = current ? netSideOf(current.net) : null;
  const prevNetSide = previous ? netSideOf(previous.net) : null;

  return {
    posLong: current ? current.posLong : null,
    posShort: current ? current.posShort : null,
    net: current ? current.net : null,
    gross: current ? current.gross : null,
    personsLong: current ? current.personsLong : null,
    personsShort: current ? current.personsShort : null,
    persons: current ? current.persons : null,
    deltas: {
      posLong: diff(current?.posLong, previous?.posLong),
      posShort: diff(current?.posShort, previous?.posShort),
      net: diff(current?.net, previous?.net),
      gross: diff(current?.gross, previous?.gross),
      personsLong: diff(current?.personsLong, previous?.personsLong),
      personsShort: diff(current?.personsShort, previous?.personsShort),
      persons: diff(current?.persons, previous?.persons),
    },
    ratios,
    ratioDeltas: {
      contracts: diff(ratios.contracts, prevRatios.contracts),
      contractsShare: diff(ratios.contractsShare, prevRatios.contractsShare),
      persons: diff(ratios.persons, prevRatios.persons),
      personsShare: diff(ratios.personsShare, prevRatios.personsShare),
    },
    netSide,
    prevNetSide,
    netSideChanged: Boolean(netSide && prevNetSide && netSide !== prevNetSide),
  };
}

/**
 * Собирает ответ панели из строк БД.
 *
 * Ожидаемые поля строки: kind ('latest' | 'prev'), ticker, clgroup, ts,
 * trade_date, pos_long, pos_short, pos, pos_long_num, pos_short_num.
 * Функция чистая (не ходит в БД), поэтому её удобно проверять тестами.
 */
function computeSmartMoney(records, options = {}) {
  const embargoDays = Number.isFinite(Number(options.embargoDays))
    ? Number(options.embargoDays)
    : DEFAULT_EMBARGO_DAYS;
  const requestedDate = options.date ? String(options.date).slice(0, 10) : null;
  const today = moscowToday(options.now instanceof Date ? options.now : new Date());
  const availableTill = shiftDate(today, -embargoDays);

  const byTicker = new Map();
  for (const row of records || []) {
    const ticker = String(row.ticker || '').trim().toUpperCase();
    const group = String(row.clgroup || '').trim().toUpperCase();
    if (!ticker || (group !== 'FIZ' && group !== 'YUR')) continue;
    if (row.kind !== 'latest' && row.kind !== 'prev') continue;

    if (!byTicker.has(ticker)) {
      byTicker.set(ticker, { ticker, latest: {}, prev: {} });
    }
    byTicker.get(ticker)[row.kind][group] = normalizeSnapshot(row);
  }

  const rows = [];
  for (const item of byTicker.values()) {
    const latestYur = item.latest.YUR || null;
    const latestFiz = item.latest.FIZ || null;
    const prevYur = item.prev.YUR || null;
    const prevFiz = item.prev.FIZ || null;

    const latestGroups = { YUR: latestYur, FIZ: latestFiz };
    const prevGroups = { YUR: prevYur, FIZ: prevFiz };
    const hasLatest = Boolean(latestYur || latestFiz);
    if (!hasLatest) continue;

    const currentTotals = totalsOf(latestGroups);
    const previousTotals = totalsOf(prevGroups);
    const groups = {
      YUR: groupOf(latestYur, prevYur, currentTotals, previousTotals),
      FIZ: groupOf(latestFiz, prevFiz, currentTotals, previousTotals),
    };

    const snapshots = [latestYur, latestFiz].filter(Boolean);
    const previous = [prevYur, prevFiz].filter(Boolean);
    const tradeDate = snapshots.map((s) => s.tradeDate).filter(Boolean).sort().pop() || null;
    const prevDate = previous.map((s) => s.tradeDate).filter(Boolean).sort().pop() || null;
    const ts = snapshots.map((s) => s.ts).filter(Boolean).sort().pop() || null;

    const smart = groups.YUR.netSide
      ? groups.YUR
      : (groups.FIZ.netSide ? groups.FIZ : groups.YUR);

    rows.push({
      ticker: item.ticker,
      // Уточняется ниже, когда известна общая asOf-дата.
      status: 'ok',
      ts,
      tradeDate,
      prevDate,
      daysBetween: dayDiff(tradeDate, prevDate),
      daysBehind: 0,
      groups,
      netSide: smart.netSide,
      prevNetSide: smart.prevNetSide,
      netSideChanged: smart.netSideChanged,
      hasBothGroups: Boolean(latestYur && latestFiz),
      hasPrev: Boolean(prevYur || prevFiz),
    });
  }

  // Общая дата среза — самый свежий снимок среди всех тикеров. По ней же
  // помечаем тикеры, которые отстали (например, по ним давно не было futoi).
  const asOfDate = rows.map((r) => r.tradeDate).filter(Boolean).sort().pop() || null;
  const asOf = rows
    .filter((r) => r.tradeDate === asOfDate && r.ts)
    .map((r) => r.ts)
    .sort()
    .pop() || null;
  const prevAsOf = rows.map((r) => r.prevDate).filter(Boolean).sort().pop() || null;

  for (const row of rows) {
    row.daysBehind = asOfDate && row.tradeDate ? Math.max(0, dayDiff(asOfDate, row.tradeDate)) : 0;
    if (!row.hasBothGroups) row.status = 'partial';
    else if (!row.hasPrev) row.status = 'no_prev';
    else if (row.daysBehind > 0) row.status = 'stale';
    else row.status = 'ok';
    delete row.hasBothGroups;
    delete row.hasPrev;
  }

  const behindAvailable = requestedDate || !asOfDate
    ? null
    : Math.max(0, dayDiff(availableTill, asOfDate));

  return {
    asOf,
    asOfDate,
    prevAsOf,
    today,
    availableTill,
    embargoDays,
    behindAvailable,
    rows,
  };
}

const SMART_MONEY_SQL = `
  WITH latest AS (
    SELECT t.ticker, g.clgroup, l.ts, l.ts::date AS trade_date,
           l.pos_long, l.pos_short, l.pos, l.pos_long_num, l.pos_short_num
    FROM tickers t
    CROSS JOIN (VALUES ('FIZ'), ('YUR')) AS g(clgroup)
    CROSS JOIN LATERAL (
      SELECT o.ts, o.pos_long, o.pos_short, o.pos, o.pos_long_num, o.pos_short_num
      FROM open_interest o
      WHERE o.ticker = t.ticker
        AND o.clgroup = g.clgroup
        AND ($1::date IS NULL OR o.ts < ($1::date + 1))
      ORDER BY o.ts DESC
      LIMIT 1
    ) l
  ),
  prev AS (
    SELECT l.ticker, l.clgroup, p.ts, p.ts::date AS trade_date,
           p.pos_long, p.pos_short, p.pos, p.pos_long_num, p.pos_short_num
    FROM latest l
    CROSS JOIN LATERAL (
      SELECT o.ts, o.pos_long, o.pos_short, o.pos, o.pos_long_num, o.pos_short_num
      FROM open_interest o
      WHERE o.ticker = l.ticker
        AND o.clgroup = l.clgroup
        AND o.ts < date_trunc('day', l.ts)
      ORDER BY o.ts DESC
      LIMIT 1
    ) p
  )
  SELECT 'latest' AS kind, ticker, clgroup,
         to_char(ts, 'YYYY-MM-DD HH24:MI:SS') AS ts,
         to_char(trade_date, 'YYYY-MM-DD') AS trade_date,
         pos_long, pos_short, pos, pos_long_num, pos_short_num
  FROM latest
  UNION ALL
  SELECT 'prev' AS kind, ticker, clgroup,
         to_char(ts, 'YYYY-MM-DD HH24:MI:SS') AS ts,
         to_char(trade_date, 'YYYY-MM-DD') AS trade_date,
         pos_long, pos_short, pos, pos_long_num, pos_short_num
  FROM prev
  ORDER BY ticker, kind, clgroup
`;

/**
 * Читает последние и предыдущие снимки FIZ/YUR из open_interest.
 *
 * @param {import('pg').Client} client
 * @param {{date?: string|null, embargoDays?: number, now?: Date}} [options]
 *   date — срез на конец указанного торгового дня (YYYY-MM-DD).
 */
async function loadSmartMoney(client, options = {}) {
  const date = options.date ? String(options.date).slice(0, 10) : null;
  const result = await client.query(SMART_MONEY_SQL, [date]);
  return computeSmartMoney(result.rows, {
    date,
    embargoDays: options.embargoDays,
    now: options.now,
  });
}

module.exports = {
  DEFAULT_EMBARGO_DAYS,
  computeSmartMoney,
  loadSmartMoney,
  // Экспортируются для тестов и возможного переиспользования.
  dayDiff,
  moscowToday,
  netSideOf,
  shiftDate,
};
