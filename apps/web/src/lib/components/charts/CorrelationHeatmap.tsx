import { Fragment, useMemo } from 'react';

interface Props {
  labels: string[];
  matrix: (number | null)[][];
  className?: string;
}
export default function CorrelationHeatmap(props: Props) {
  function color(value: number | null): string {
    if (value === null) {
      return 'rgb(203,213,225)';
    }
    // Blue (-1) -> White (0) -> Red (+1)
    const clamped = Math.max(-1, Math.min(1, value));
    const t = (clamped + 1) / 2; // normalize to [0, 1]
    if (t < 0.5) {
      const s = t / 0.5;
      const r = Math.round(59 + s * (255 - 59));
      const g = Math.round(130 + s * (255 - 130));
      const b = Math.round(246 + s * (255 - 246));
      return `rgb(${r},${g},${b})`;
    } else {
      const s = (t - 0.5) / 0.5;
      const r = Math.round(255 - s * (255 - 239));
      const g = Math.round(255 - s * (255 - 68));
      const b = Math.round(255 - s * (255 - 68));
      return `rgb(${r},${g},${b})`;
    }
  }
  const { labels, matrix, className = '' } = props;
  const n = useMemo(() => labels.length, [labels]);
  const cellSize = useMemo(() => Math.min(40, 300 / Math.max(n, 1)), [n]);
  const labelWidth = useMemo(
    () => Math.min(120, Math.max(...labels.map((l) => l.length * 6), 40)),
    [labels],
  );
  return (
    <section
      aria-label="Correlation heatmap"
      className={[`w-full overflow-auto ${className}`].filter(Boolean).join(' ')}
    >
      {n === 0 ? (
        <div className="flex h-full items-center justify-center text-muted-foreground text-sm">
          {'No data'}
        </div>
      ) : (
        <svg
          width={labelWidth + n * cellSize + 10}
          height={labelWidth + n * cellSize + 10}
          className="mx-auto"
        >
          {labels.length
            ? Array.from(labels).map((label, j) => (
                <Fragment key={j}>
                  <text
                    x={labelWidth + j * cellSize + cellSize / 2}
                    y={labelWidth - 4}
                    textAnchor="end"
                    transform={`rotate(-45, ${labelWidth + j * cellSize + cellSize / 2}, ${labelWidth - 4})`}
                    className="fill-muted-foreground text-[9px]"
                  >
                    {label.length > 15 ? `${label.slice(0, 15)}..` : label}
                  </text>
                </Fragment>
              ))
            : null}
          {labels.length
            ? Array.from(labels).map((rowLabel, i) => (
                <Fragment key={i}>
                  <text
                    x={labelWidth - 4}
                    y={labelWidth + i * cellSize + cellSize / 2 + 3}
                    textAnchor="end"
                    className="fill-muted-foreground text-[9px]"
                  >
                    {rowLabel.length > 15 ? `${rowLabel.slice(0, 15)}..` : rowLabel}
                  </text>
                  {(matrix[i] ?? []).length
                    ? Array.from(matrix[i] ?? []).map((value, j) => (
                        <Fragment key={j}>
                          <rect
                            x={labelWidth + j * cellSize}
                            y={labelWidth + i * cellSize}
                            width={cellSize - 1}
                            height={cellSize - 1}
                            fill={color(value)}
                            rx="2"
                          >
                            <title>
                              {labels[i]}
                              {' vs '}
                              {labels[j]}
                              {': '}
                              {value === null ? 'n/a' : value.toFixed(3)}
                            </title>
                          </rect>
                          {cellSize >= 24 ? (
                            <text
                              x={labelWidth + j * cellSize + cellSize / 2 - 0.5}
                              y={labelWidth + i * cellSize + cellSize / 2 + 3}
                              textAnchor="middle"
                              className={[
                                `text-[8px] ${value !== null && Math.abs(value) > 0.7 ? 'fill-white' : 'fill-foreground'}`,
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {value === null ? '-' : value.toFixed(2)}
                            </text>
                          ) : null}
                        </Fragment>
                      ))
                    : null}
                </Fragment>
              ))
            : null}
        </svg>
      )}
    </section>
  );
}
