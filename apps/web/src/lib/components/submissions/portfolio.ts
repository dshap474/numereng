/** Shared-round correlations. USAGE: pairHistory(first, second). */
import type { HistorySeries } from './history';

// --------------------------------------------------------------------------- //
// Pairwise observations and tie-aware correlation
// --------------------------------------------------------------------------- //
function ranks(values: number[]): number[] {
  const sorted = values.map((value, index) => ({ value, index })).sort((a, b) => a.value - b.value);
  const result = new Array<number>(values.length);
  for (let i = 0; i < sorted.length; ) {
    let end = i + 1;
    while (end < sorted.length && sorted[end].value === sorted[i].value) end++;
    for (let j = i; j < end; j++) result[sorted[j].index] = (i + end - 1) / 2;
    i = end;
  }
  return result;
}

export function correlation(x: number[], y: number[], method = 'pearson'): number | null {
  if (x.length < 3 || x.length !== y.length) return null;
  if (method === 'spearman') {
    x = ranks(x);
    y = ranks(y);
  }
  const mx = x.reduce((a, b) => a + b, 0) / x.length;
  const my = y.reduce((a, b) => a + b, 0) / y.length;
  let xy = 0,
    xx = 0,
    yy = 0;
  for (let i = 0; i < x.length; i++) {
    xy += (x[i] - mx) * (y[i] - my);
    xx += (x[i] - mx) ** 2;
    yy += (y[i] - my) ** 2;
  }
  return xx > 0 && yy > 0 ? Math.max(-1, Math.min(1, xy / Math.sqrt(xx * yy))) : null;
}

export function pairHistory(a: HistorySeries, b: HistorySeries) {
  const right = new Map(b.points.map((p) => [p.round, p.value]));
  return a.points.flatMap((p) => {
    const y = right.get(p.round);
    return y === undefined ? [] : [{ round: p.round, x: p.value, y }];
  });
}
