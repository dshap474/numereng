/**
 * Pairwise score-correlation heatmap for the Portfolio view, windowed to the cells in view.
 *
 * USAGE:
 *   <CorrelationMatrix label="NEUTRAL_BMC" names={names} matrix={matrix} onPick={pickPair} />
 *
 * Every model selected is a row and a column, so a 59-model portfolio is ~3,500 buttons whose
 * style, layout and paint dominated the tab. The grid keeps the full scroll extent and sticky
 * headers, but mounts only the cells in view plus a small overscan.
 */

import './CorrelationMatrix.css';
import { Button } from 'numereng-ui';
import { memo, useLayoutEffect, useRef, useState } from 'react';
import { DASH, formatNumber } from './format';

// --------------------------------------------------------------------------- //
// Geometry
// --------------------------------------------------------------------------- //

/** Cell pitch in px; keep in sync with the grid tracks in CorrelationMatrix.css. */
const COLUMN = 56;
const ROW = 44;
/** Cells mounted beyond each edge, so ordinary scrolling never shows an empty edge. */
const OVERSCAN = 4;
/** Below this overlap a pair is drawn faded. */
const THIN = 20;

export interface MatrixCell {
  a: string;
  b: string;
  n: number;
  r: number | null;
  first?: number;
  last?: number;
}

interface Window {
  row0: number;
  row1: number;
  col0: number;
  col1: number;
}

function span(offset: number, extent: number, pitch: number, count: number): [number, number] {
  return [
    Math.max(0, Math.floor(offset / pitch) - OVERSCAN),
    Math.min(count, Math.ceil((offset + extent) / pitch) + OVERSCAN),
  ];
}

function heat(r: number | null): string {
  return r === null
    ? 'transparent'
    : `rgba(${r < 0 ? '251,146,60' : '56,189,248'},${0.06 + Math.abs(r) * 0.44})`;
}

// --------------------------------------------------------------------------- //
// Cells
// --------------------------------------------------------------------------- //

const PairCell = memo(function PairCell({
  cell,
  row,
  column,
  onPick,
}: {
  cell: MatrixCell;
  row: number;
  column: number;
  onPick: (a: string, b: string) => void;
}) {
  const className = [
    'correlation-matrix-cell',
    cell.n < THIN ? 'is-thin' : '',
    cell.n === 0 ? 'is-empty' : '',
  ]
    .filter(Boolean)
    .join(' ');
  return (
    <Button
      variant="control"
      aria-label={`${cell.a} and ${cell.b}: ${formatNumber(cell.r, 3)}, ${cell.n} shared rounds`}
      title={`${cell.a} × ${cell.b}\n${cell.n} shared rounds · ${cell.first ?? DASH}–${cell.last ?? DASH}${cell.n < THIN ? '\nThin overlap' : ''}`}
      disabled={cell.a === cell.b}
      onClick={() => onPick(cell.a, cell.b)}
      className={className}
      style={{ gridRow: row + 2, gridColumn: column + 2, background: heat(cell.r) }}
    >
      {formatNumber(cell.r, 2)}
      <small>{`n=${cell.n}`}</small>
    </Button>
  );
});

// --------------------------------------------------------------------------- //
// Matrix
// --------------------------------------------------------------------------- //

export default memo(function CorrelationMatrix({
  label,
  names,
  matrix,
  onPick,
}: {
  label: string;
  names: string[];
  matrix: MatrixCell[][];
  onPick: (a: string, b: string) => void;
}) {
  const size = names.length;
  const scroller = useRef<HTMLDivElement>(null);
  // A first guess sized for a typical viewport; the layout effect corrects it before paint.
  const [view, updateView] = useState<Window>(() => ({
    row0: 0,
    row1: Math.min(size, 20),
    col0: 0,
    col1: Math.min(size, 28),
  }));
  useLayoutEffect(() => {
    const element = scroller.current;
    if (!element) return;
    let frame = 0;
    const measure = () => {
      frame = 0;
      const [row0, row1] = span(element.scrollTop, element.clientHeight, ROW, size);
      const [col0, col1] = span(element.scrollLeft, element.clientWidth, COLUMN, size);
      updateView((current) =>
        current.row0 === row0 &&
        current.row1 === row1 &&
        current.col0 === col0 &&
        current.col1 === col1
          ? current
          : { row0, row1, col0, col1 },
      );
    };
    const schedule = () => {
      frame ||= requestAnimationFrame(measure);
    };
    measure();
    element.addEventListener('scroll', schedule, { passive: true });
    const observer = new ResizeObserver(schedule);
    observer.observe(element);
    return () => {
      element.removeEventListener('scroll', schedule);
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [size]);

  const cells = [];
  for (let i = view.row0; i < Math.min(view.row1, size); i++)
    for (let j = view.col0; j < Math.min(view.col1, size); j++) {
      const cell = matrix[i]?.[j];
      if (cell)
        cells.push(<PairCell key={`${i}:${j}`} cell={cell} row={i} column={j} onPick={onPick} />);
    }

  return (
    <div ref={scroller} className="correlation-matrix-scroll">
      <figure
        aria-label={`${label} correlation matrix`}
        className="correlation-matrix"
        style={{ gridTemplateColumns: `max-content repeat(${size}, ${COLUMN}px)` }}
      >
        <div className="correlation-matrix-corner">{label}</div>
        {names.map((name, j) => (
          <div key={name} className="correlation-matrix-column" style={{ gridColumn: j + 2 }}>
            {name}
          </div>
        ))}
        {names.map((name, i) => (
          <div key={name} className="correlation-matrix-row" style={{ gridRow: i + 2 }}>
            {name}
          </div>
        ))}
        {cells}
      </figure>
    </div>
  );
});
