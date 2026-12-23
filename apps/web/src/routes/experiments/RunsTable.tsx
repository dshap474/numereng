import { Button, Input } from 'numereng-ui';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import { Fragment, useEffect, useMemo, useState } from 'react';
import type { WorkspaceRun } from '$lib/api/client';
import {
  metricDescription,
  metricNumber,
  metricShortLabel,
  targetLabel,
  UNITY_ALL_METRICS,
} from '$lib/metrics/canonical';
import { CHURN_LOWER_IS_BETTER } from './payout';
export default function RunsTable(props: {
  runs: WorkspaceRun[];
  columns: string[];
  defaultHidden?: string[];
  storageKey: string;
  labels?: Record<string, string>;
  descriptions?: Record<string, string>;
  highlight?: Set<string>;
  onSelect: (run: WorkspaceRun) => void;
}) {
  function setHidden(column: string, isHidden: boolean) {
    const next = new Set(hidden);
    if (isHidden) next.add(column);
    else next.delete(column);
    hidden = next;
    updateHidden(hidden);
    try {
      localStorage.setItem(
        `numereng:allruns:hidden-columns:${storageKey}`,
        JSON.stringify([...next]),
      );
    } catch {
      /* optional */
    }
  }
  function toggleSort(column: string) {
    if (activeSort === column) {
      sortDirection = sortDirection === 'desc' ? 'asc' : 'desc';
      updateSortDirection(sortDirection);
    } else {
      sortColumn = column;
      updateSortColumn(sortColumn);
      sortDirection = LOWER_IS_BETTER.has(column) ? 'asc' : 'desc';
      updateSortDirection(sortDirection);
    }
  }
  function tint(column: string, value: number | null): string | undefined {
    if (!heatmap || value == null) return undefined;
    const range = ranges.get(column);
    if (!range) return undefined;
    let ratio = (value - range.min) / (range.max - range.min);
    if (LOWER_IS_BETTER.has(column)) ratio = 1 - ratio;
    const signed = ratio * 2 - 1;
    const alpha = Math.abs(signed) * 0.09;
    return alpha > 0
      ? `rgba(${signed >= 0 ? '34, 197, 94' : '239, 68, 68'}, ${alpha.toFixed(3)})`
      : undefined;
  }
  function formatValue(column: string, value: number): string {
    if (column.endsWith('_n_dates')) return value.toFixed(0);
    return value.toFixed(
      column.startsWith('neutral_benchmark_contribution') && column.endsWith('_mean') ? 6 : 4,
    );
  }
  function columnLabel(column: string): string {
    return labels[column] ?? metricShortLabel(column);
  }
  function columnDescription(column: string): string {
    if (descriptions[column]) return descriptions[column];
    return metricDescription(column);
  }
  function runLabel(run: WorkspaceRun): string {
    return run.run_name ?? run.config_label?.replace(/\.json$/, '') ?? run.run_id;
  }
  const _defaultdefaultHidden = useMemo<NonNullable<(typeof props)['defaultHidden']>>(() => [], []);
  const _defaultlabels = useMemo<NonNullable<(typeof props)['labels']>>(() => ({}), []);
  const _defaultdescriptions = useMemo<NonNullable<(typeof props)['descriptions']>>(() => ({}), []);
  const {
    runs,
    columns,
    defaultHidden = _defaultdefaultHidden,
    storageKey,
    labels = _defaultlabels,
    descriptions = _defaultdescriptions,
    highlight,
    onSelect,
  } = props;

  // --------------------------------------------------------------------------- //
  // Column visibility, sorting and paging
  // --------------------------------------------------------------------------- //
  const PAGE_SIZE = 150;
  const LOWER_IS_BETTER = new Set<string>([
    'bmc_std',
    'corr_std',
    'fnc_std',
    'mmc_std',
    'cwmm_std',
    'max_drawdown',
    ...UNITY_ALL_METRICS.filter((key) => key.endsWith('_std') || key.endsWith('_max_drawdown')),
    ...CHURN_LOWER_IS_BETTER,
  ]);
  let [hidden, updateHidden] = useState<Set<string>>(() => new Set());
  let [pickerOpen, updatePickerOpen] = useState(() => false);
  let [heatmap, updateHeatmap] = useState(() => true);
  let [sortColumn, updateSortColumn] = useState(() => '');
  let [sortDirection, updateSortDirection] = useState<'asc' | 'desc'>(() => 'desc');
  let [visibleCount, updateVisibleCount] = useState(() => PAGE_SIZE);
  let [query, updateQuery] = useState(() => '');
  const visibleColumns = useMemo(
    () => columns.filter((column) => !hidden.has(column)),
    [columns, hidden],
  );
  const activeSort = useMemo(
    () => (visibleColumns.includes(sortColumn) ? sortColumn : (visibleColumns[0] ?? '')),
    [visibleColumns, sortColumn],
  );
  const searched = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return runs;
    return runs.filter((run) =>
      [
        run.run_id,
        run.config_label,
        run.experiment_name,
        run.experiment_id,
        run.model_type,
        run.target_train,
        run.feature_set,
      ]
        .join(' ')
        .toLowerCase()
        .includes(needle),
    );
  }, [query, runs]);
  const sorted = useMemo(() => {
    const direction = sortDirection === 'desc' ? 1 : -1;
    return searched.toSorted((a, b) => {
      const av = metricNumber(a.metrics, activeSort);
      const bv = metricNumber(b.metrics, activeSort);
      if (av == null) return bv == null ? 0 : 1;
      if (bv == null) return -1;
      return (bv - av) * direction;
    });
  }, [sortDirection, searched, activeSort]);
  const ranges = useMemo(() => {
    const result = new Map<
      string,
      {
        min: number;
        max: number;
      }
    >();
    for (const column of visibleColumns) {
      let min = Infinity;
      let max = -Infinity;
      for (const run of sorted) {
        const value = metricNumber(run.metrics, column);
        if (value == null || Number.isNaN(value)) continue;
        min = Math.min(min, value);
        max = Math.max(max, value);
      }
      if (Number.isFinite(min) && max > min)
        result.set(column, {
          min,
          max,
        });
    }
    return result;
  }, [visibleColumns, sorted]);
  useEffect(() => {
    const key = `numereng:allruns:hidden-columns:${storageKey}`;
    hidden = new Set(defaultHidden);
    updateHidden(hidden);
    sortColumn = '';
    updateSortColumn(sortColumn);
    visibleCount = PAGE_SIZE;
    updateVisibleCount(visibleCount);
    try {
      const parsed = JSON.parse(localStorage.getItem(key) ?? 'null');
      if (Array.isArray(parsed)) {
        hidden = new Set(parsed.filter((item) => typeof item === 'string'));
        updateHidden(hidden);
      }
    } catch {
      /* Browser storage is optional. */
    }
  }, [storageKey, defaultHidden]);
  return (
    <div className="flex min-h-0 flex-1 flex-col bg-card">
      <div className="flex flex-wrap items-center gap-3 border-b border-border px-4 py-2.5 text-xs">
        <Input
          type="search"
          value={query}
          onChange={(event) => {
            const next = event.currentTarget.value;
            query = next;
            updateQuery(query);
          }}
          placeholder="Filter runs, configs, experiments, models"
          aria-label="Filter runs"
          className="w-72 max-w-full rounded-md border border-border bg-background/40 px-2.5 py-1.5 text-xs placeholder:text-muted-foreground/60 focus:outline-none focus:ring-1 focus:ring-ring"
        />
        <span className="text-muted-foreground tabular-nums">
          {sorted.length}
          {' runs'}
        </span>
        <div className="ml-auto flex items-center gap-2">
          <Button
            variant="control"
            type="button"
            aria-pressed={heatmap}
            onClick={() => {
              heatmap = !heatmap;
              updateHeatmap(heatmap);
              return heatmap;
            }}
            className={[
              `rounded-md border border-border px-2.5 py-1 ${heatmap ? 'bg-muted text-foreground' : 'text-muted-foreground'} hover:bg-muted`,
            ]
              .filter(Boolean)
              .join(' ')}
          >
            {'Heatmap'}
          </Button>
          <div className="relative">
            <Button
              variant="control"
              type="button"
              aria-expanded={pickerOpen}
              onClick={() => {
                pickerOpen = !pickerOpen;
                updatePickerOpen(pickerOpen);
                return pickerOpen;
              }}
              className="rounded-md border border-border px-2.5 py-1 text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              {'Columns'}
            </Button>
            {pickerOpen ? (
              <fieldset
                aria-label="Metric columns"
                className="absolute right-0 top-full z-40 mt-2 max-h-80 w-60 overflow-auto rounded-lg border border-border bg-card p-2 shadow-lg"
              >
                {columns.length
                  ? Array.from(columns).map((column, __index) => (
                      <Fragment key={column}>
                        <label
                          title={columnDescription(column)}
                          className="flex cursor-pointer items-center gap-2 rounded px-2 py-1 hover:bg-white/5"
                        >
                          <Input
                            type="checkbox"
                            checked={!hidden.has(column)}
                            onChange={(event) => setHidden(column, !event.currentTarget.checked)}
                            className="h-3 w-3 accent-white"
                          />
                          <span
                            className={[
                              `tabular-nums ${highlight?.has(column) ? 'text-orange-400' : ''}`,
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {columnLabel(column)}
                          </span>
                        </label>
                      </Fragment>
                    ))
                  : null}
              </fieldset>
            ) : null}
          </div>
        </div>
      </div>
      <div className="min-h-0 flex-1 overflow-auto">
        <Table className="w-max min-w-full border-separate border-spacing-0 text-sm leading-[1.35]">
          <TableHeader>
            <TableRow>
              <TableHead
                scope="col"
                className="sticky left-0 top-0 z-30 w-[340px] min-w-[340px] border-b border-r border-border bg-card px-4 py-3 text-left text-[11px] font-medium tracking-wide text-muted-foreground"
              >
                {'Run · experiment'}
              </TableHead>
              {visibleColumns.length
                ? Array.from(visibleColumns).map((column, __index) => (
                    <Fragment key={column}>
                      <TableHead
                        scope="col"
                        title={columnDescription(column)}
                        aria-sort={
                          activeSort === column
                            ? sortDirection === 'asc'
                              ? 'ascending'
                              : 'descending'
                            : 'none'
                        }
                        className={[
                          `sticky top-0 z-20 min-w-[92px] border-b border-border/70 bg-card px-3 text-right text-[11px] font-medium tracking-wide ${highlight?.has(column) ? 'text-orange-400' : 'text-muted-foreground'} hover:text-foreground`,
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <Button
                          variant="control"
                          type="button"
                          onClick={() => toggleSort(column)}
                          className="h-full w-full py-3 text-right"
                        >
                          {columnLabel(column)}
                          {activeSort === column ? (sortDirection === 'desc' ? ' ↓' : ' ↑') : ''}
                        </Button>
                      </TableHead>
                    </Fragment>
                  ))
                : null}
            </TableRow>
          </TableHeader>
          <TableBody>
            {sorted.slice(0, visibleCount).length ? (
              Array.from(sorted.slice(0, visibleCount)).map((run, __index) => (
                <Fragment key={`${run.experiment_id}:${run.run_id}`}>
                  <TableRow
                    onClick={() => onSelect(run)}
                    className="group cursor-pointer odd:bg-white/[0.015] hover:bg-white/[0.03]"
                  >
                    <TableCell className="sticky left-0 z-10 w-[340px] min-w-[340px] max-w-[340px] border-b border-r border-border bg-card px-4 py-2">
                      <Button
                        variant="control"
                        type="button"
                        onClick={(event) => {
                          event.stopPropagation();
                          onSelect(run);
                        }}
                        className="block w-full text-left"
                      >
                        <span className="flex items-center gap-2">
                          {run.is_champion ? (
                            <span className="rounded bg-amber-400/15 px-1.5 py-0.5 text-[9px] uppercase tracking-wide text-amber-200">
                              {'Champion'}
                            </span>
                          ) : null}
                          {(run.status ?? '').toUpperCase() === 'FAILED' ? (
                            <span className="rounded bg-red-500/20 px-1.5 py-0.5 text-[9px] uppercase tracking-wide text-red-300">
                              {'Failed'}
                            </span>
                          ) : null}
                          <span className="truncate font-mono text-[12px] font-medium">
                            {runLabel(run)}
                          </span>
                        </span>
                        <span className="mt-0.5 block truncate text-[10px] text-muted-foreground">
                          {run.experiment_name ?? run.experiment_id}
                        </span>
                        <span className="block truncate text-[10px] text-muted-foreground/70">
                          {run.model_type ?? '-'}
                          {' · '}
                          {targetLabel(run)}
                          {' · '}
                          {run.feature_set ?? '-'}
                          {' · '}
                          {run.created_at?.slice(0, 10)}
                        </span>
                      </Button>
                    </TableCell>
                    {visibleColumns.length
                      ? Array.from(visibleColumns).map((column, __index) => (
                          <Fragment key={column}>
                            {(() => {
                              const value = metricNumber(run.metrics, column);
                              return (
                                <TableCell
                                  className="min-w-[92px] border-b border-border/40 px-3 text-right align-middle tabular-nums"
                                  style={{
                                    backgroundColor: tint(column, value),
                                  }}
                                >
                                  {value == null || Number.isNaN(value) ? (
                                    <span className="text-muted-foreground/40">{'—'}</span>
                                  ) : (
                                    formatValue(column, value)
                                  )}
                                </TableCell>
                              );
                            })()}
                          </Fragment>
                        ))
                      : null}
                  </TableRow>
                </Fragment>
              ))
            ) : (
              <TableRow>
                <TableCell
                  colSpan={visibleColumns.length + 1}
                  className="px-4 py-8 text-center text-sm text-muted-foreground"
                >
                  {'No runs match.'}
                </TableCell>
              </TableRow>
            )}
          </TableBody>
        </Table>
        {sorted.length > visibleCount ? (
          <div className="sticky left-0 flex justify-center py-4">
            <Button
              variant="control"
              type="button"
              onClick={() => {
                visibleCount += PAGE_SIZE;
                updateVisibleCount(visibleCount);
                return visibleCount;
              }}
              className="rounded-md border border-border px-4 py-1.5 text-xs text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              {'Show '}
              {Math.min(PAGE_SIZE, sorted.length - visibleCount)}
              {' more of '}
              {sorted.length - visibleCount}
            </Button>
          </div>
        ) : null}
      </div>
    </div>
  );
}
