import { LoadingSkeleton } from 'numereng-ui';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import type * as React from 'react';
import { Fragment, useMemo } from 'react';
import type { SubmissionItem } from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import Select from '$lib/components/ui/Select';
import {
  formatNumber,
  formatShortDate,
  formatStatusLabel,
  latestScore,
  listMetric,
  roundNumber,
  type ScoreFamily,
  type SubmissionSortKey,
  signToneClass,
} from './format';

// ----------------------------------------------------------------------- //
// Props
// ----------------------------------------------------------------------- //

interface Props {
  loading?: boolean;
  items: SubmissionItem[];
  selected: string | null;
  sortKey: SubmissionSortKey;
  scoreFamily: ScoreFamily;
  onSelect: (modelName: string) => void;
  onSortChange: (sortKey: SubmissionSortKey) => void;
}
export default function SubmissionModelTable(
  props: Props & {
    onScoreFamilyChange?: (value: NonNullable<Props['scoreFamily']>) => void;
  },
) {
  function rowTone(item: SubmissionItem): string {
    if ((item.summary.resolving_round_count ?? 0) > 0) return 'border-l-sky-400/70';
    if ((item.summary.resolved_round_count ?? 0) > 0) return 'border-l-emerald-400/80';
    return 'border-l-transparent';
  }

  // ----------------------------------------------------------------------- //
  // Row navigation
  // ----------------------------------------------------------------------- //

  function activateRow(item: SubmissionItem): void {
    onSelect(item.model_name);
  }
  function onRowKeydown(event: KeyboardEvent | React.KeyboardEvent, item: SubmissionItem): void {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    event.preventDefault();
    activateRow(item);
  }
  let {
    loading = false,
    items,
    selected,
    sortKey,
    scoreFamily,
    onSelect,
    onSortChange,
    onScoreFamilyChange,
  } = props;
  const mmc = useMemo(() => listMetric(scoreFamily, 'mmc'), [scoreFamily]);
  const corr = useMemo(() => listMetric(scoreFamily, 'corr'), [scoreFamily]);
  const mmcLabel = useMemo(
    () => (scoreFamily === 'neutral' ? 'Neutral MMC' : 'MMC20'),
    [scoreFamily],
  );
  const corrLabel = useMemo(
    () => (scoreFamily === 'neutral' ? 'Neutral CORR' : 'CORR20'),
    [scoreFamily],
  );
  const sortOptions = useMemo(
    () => [
      {
        value: 'live_since',
        label: 'live since',
      },
      {
        value: 'name',
        label: 'name',
      },
      {
        value: 'mmc',
        label: mmcLabel,
      },
      {
        value: 'corr',
        label: corrLabel,
      },
      {
        value: 'rounds',
        label: 'slot rounds',
      },
    ],
    [mmcLabel, corrLabel],
  );

  // ----------------------------------------------------------------------- //
  // Aggregates
  // ----------------------------------------------------------------------- //

  const snapshotRounds = useMemo(
    () => [...new Set(items.map((item) => roundNumber(item.summary.latest_round)))],
    [items],
  );
  const totals = useMemo(
    () => ({
      models: items.length,
      resolved: items.reduce((sum, item) => sum + (item.summary.resolved_round_count ?? 0), 0),
      resolving: items.reduce((sum, item) => sum + (item.summary.resolving_round_count ?? 0), 0),
      missingMetadata: items.filter((item) => item.summary.has_upload_metadata === false).length,
    }),
    [items],
  );
  return (
    <section className="flex min-h-0 flex-col border-b-[1.5px] border-white/12 bg-[#111115] xl:border-r-[1.5px] xl:border-b-0">
      <div className="flex min-h-[88px] shrink-0 flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-card px-5 py-4">
        <div>
          <h2 className="text-base font-semibold text-foreground">
            {'Models '}
            <span className="ml-1.5 text-sm font-normal tabular-nums text-muted-foreground">
              {loading ? <LoadingSkeleton variant="text" width="3ch" /> : totals.models}
            </span>
          </h2>
          <p className="mt-1 flex flex-wrap gap-x-3 text-xs text-muted-foreground">
            {snapshotRounds.length === 1 && snapshotRounds[0] !== '—' ? (
              <span>
                {'Round '}
                {snapshotRounds[0]}
              </span>
            ) : null}
            <span className="tabular-nums">
              {loading ? <LoadingSkeleton variant="text" width="4ch" /> : totals.resolved}
              {' resolved model-rounds'}
            </span>
            <span className="tabular-nums">
              {loading ? <LoadingSkeleton variant="text" width="3ch" /> : totals.resolving}
              {' resolving'}
            </span>
            {totals.missingMetadata > 0 ? (
              <span className="text-amber-300/90">
                {totals.missingMetadata}
                {' without upload metadata'}
              </span>
            ) : null}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-muted-foreground">
            {' Scores '}
            <div className="w-28">
              <Select
                options={[
                  {
                    value: 'neutral',
                    label: 'v6 neutral',
                  },
                  {
                    value: 'classic',
                    label: 'Classic 20D',
                  },
                ]}
                value={(() => scoreFamily)()}
                onValueChange={(next) => {
                  ((value) => {
                    scoreFamily = value as ScoreFamily;
                    onScoreFamilyChange?.(scoreFamily);
                    return scoreFamily;
                  })(next);
                }}
                size="sm"
                ariaLabel="Slot score family"
                disabled={loading}
              ></Select>
            </div>
          </label>
          <label className="flex items-center gap-2 text-xs text-muted-foreground">
            {' Sort '}
            <div className="w-32">
              <Select
                options={sortOptions}
                value={(() => sortKey)()}
                onValueChange={(next) => {
                  ((value) => onSortChange(value as SubmissionSortKey))(next);
                }}
                size="sm"
                ariaLabel="Sort submitted models"
                disabled={loading}
              ></Select>
            </div>
          </label>
        </div>
      </div>
      <div className="max-h-[28rem] min-h-0 flex-1 overflow-auto xl:max-h-none">
        <Table className="w-full min-w-[36rem] table-fixed text-left text-sm">
          <TableHeader className="sticky top-0 z-10 bg-card text-[11px] uppercase tracking-[0.16em] text-muted-foreground shadow-[inset_0_-1px_0_rgba(255,255,255,0.08)]">
            <TableRow>
              <TableHead className="w-[38%] px-5 py-3 font-medium">{'Model'}</TableHead>
              <TableHead
                title="Current upload live since"
                className="w-[15%] px-3 py-3 font-medium whitespace-nowrap"
              >
                {'Live since'}
              </TableHead>
              <TableHead className="w-[11%] px-3 py-3 text-right font-medium">
                {'Slot rounds'}
              </TableHead>
              <TableHead className="w-[18%] px-3 py-3 text-right font-medium">{mmcLabel}</TableHead>
              <TableHead className="w-[18%] px-5 py-3 text-right font-medium">
                {corrLabel}
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody className="divide-y divide-white/6">
            {loading ? (
              <TableRow>
                <TableCell colSpan={5} className="p-5">
                  <LoadingState variant="list" label="Loading submitted models" rows={10} />
                </TableCell>
              </TableRow>
            ) : null}
            {items.length
              ? Array.from(items).map((item, __index) => (
                  <Fragment key={item.model_name}>
                    <TableRow
                      aria-selected={selected === item.model_name}
                      tabIndex={0}
                      title={`View ${item.model_name} live scores`}
                      onClick={() => activateRow(item)}
                      onKeyDown={(event) => onRowKeydown(event, item)}
                      className={[
                        `cursor-pointer border-l-2 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-white/30 ${selected === item.model_name ? 'bg-white/[0.07] shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)]' : 'hover:bg-white/[0.035]'} ${rowTone(item)}`,
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <TableCell className="px-5 py-3">
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            aria-pressed={selected === item.model_name}
                            title={item.model_name}
                            className="font-mono text-sm font-semibold text-foreground"
                          >
                            {item.model_name}
                          </button>
                          {item.summary.data_version ? (
                            <span className="shrink-0 rounded border border-white/10 px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
                              {item.summary.data_version}
                            </span>
                          ) : null}
                          {item.summary.has_upload_metadata === false ? (
                            <span
                              title="upload metadata not recorded on this machine"
                              aria-label="upload metadata not recorded on this machine"
                              className="shrink-0 text-[11px] text-amber-300/90"
                              role="img"
                            >
                              {'!'}
                            </span>
                          ) : null}
                        </div>
                        <div className="mt-1 flex min-w-0 items-center gap-1.5 text-[11px] text-muted-foreground">
                          {(item.summary.source_package_id ?? item.summary.source_experiment_id) ? (
                            <>
                              <span
                                title={
                                  item.summary.source_package_id ??
                                  item.summary.source_experiment_id ??
                                  undefined
                                }
                                className="min-w-0 truncate font-mono"
                              >
                                {item.summary.source_package_id ??
                                  item.summary.source_experiment_id}
                              </span>
                              <span aria-hidden="true" className="text-white/20">
                                {'·'}
                              </span>
                            </>
                          ) : null}
                          <span className="shrink-0">
                            {formatStatusLabel(
                              item.summary.status ??
                                item.summary.refresh_status ??
                                item.summary.role,
                            )}
                          </span>
                        </div>
                      </TableCell>
                      <TableCell className="truncate px-3 py-3 font-mono text-xs text-muted-foreground">
                        {formatShortDate(item.summary.live_started_at)}
                      </TableCell>
                      <TableCell className="px-3 py-3 text-right font-mono tabular-nums text-foreground">
                        {item.summary.round_count}
                      </TableCell>
                      <TableCell
                        className={[
                          `px-3 py-3 text-right font-mono tabular-nums ${signToneClass(latestScore(item, mmc))}`,
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {formatNumber(latestScore(item, mmc))}
                      </TableCell>
                      <TableCell
                        className={[
                          `px-5 py-3 text-right font-mono tabular-nums ${signToneClass(latestScore(item, corr))}`,
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {formatNumber(latestScore(item, corr))}
                      </TableCell>
                    </TableRow>
                  </Fragment>
                ))
              : null}
          </TableBody>
        </Table>
      </div>
    </section>
  );
}
