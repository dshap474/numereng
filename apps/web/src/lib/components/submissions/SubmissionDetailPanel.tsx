import { Button } from 'numereng-ui';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import { Fragment, useMemo, useState } from 'react';
import type {
  SubmissionDetail,
  SubmissionItem,
  SubmissionRound,
  SubmissionUpload,
} from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import Select from '$lib/components/ui/Select';
import { AppLink } from '$lib/react/navigation';
import {
  DASH,
  formatDate,
  formatNumber,
  formatPercentile,
  formatShortDate,
  formatStatusLabel,
  isScoredRound,
  type LiveRoundMetricKey,
  meanMetric,
  neutralMetrics,
  roundNumber,
  roundState,
  roundWindow,
  signToneClass,
} from './format';
import SubmissionTrajectoryChart from './SubmissionTrajectoryChart';

// ----------------------------------------------------------------------- //
// Props and local state
// ----------------------------------------------------------------------- //

interface Props {
  item: SubmissionItem | null;
  detail: SubmissionDetail | null;
  loading: boolean;
  error?: string | null;
  onRetry?: () => void;
  showHeader?: boolean;
}
export default function SubmissionDetailPanel(props: Props) {
  function displayValue(label: string, value: string): string {
    // Paths recorded on other machines keep their full value in the tooltip.
    const workspaceIndex = label === 'Package path' ? value.search(/\.numereng[\\/]/) : -1;
    return workspaceIndex > 0 ? value.slice(workspaceIndex) : value;
  }
  function experimentHref(experimentId: string): string {
    return `/experiments/${encodeURIComponent(experimentId)}`;
  }
  const { item, detail, loading, error = null, onRetry, showHeader = true } = props;
  const neutralColumns = Object.entries(neutralMetrics).map(([key, label]) => ({
    key: key as LiveRoundMetricKey,
    label,
  }));
  const metricOptions = [
    ...neutralColumns.map(({ key, label }) => ({
      value: key,
      label,
    })),
    {
      value: 'mmc20',
      label: 'MMC20',
    },
    {
      value: 'corr20',
      label: 'CORR20',
    },
    {
      value: 'mmc60',
      label: 'MMC60',
    },
    {
      value: 'corr60',
      label: 'CORR60',
    },
    {
      value: 'mmc',
      label: 'MMC',
    },
    {
      value: 'corr',
      label: 'CORR',
    },
    {
      value: 'bmc',
      label: 'BMC',
    },
    {
      value: 'fnc',
      label: 'FNC',
    },
  ];
  const allColumns: {
    key: LiveRoundMetricKey;
    label: string;
  }[] = [
    ...neutralColumns,
    {
      key: 'mmc20',
      label: 'MMC20',
    },
    {
      key: 'corr20',
      label: 'CORR20',
    },
    {
      key: 'mmc60',
      label: 'MMC60',
    },
    {
      key: 'corr60',
      label: 'CORR60',
    },
    {
      key: 'bmc',
      label: 'BMC',
    },
    {
      key: 'corr',
      label: 'CORR',
    },
    {
      key: 'fnc',
      label: 'FNC',
    },
  ];
  let [preferredMetric, updatePreferredMetric] = useState<string | null>(() => null);

  // ----------------------------------------------------------------------- //
  // Derived views
  // ----------------------------------------------------------------------- //

  const rounds = useMemo<SubmissionRound[]>(() => detail?.rounds ?? [], [detail]);
  const hasNeutral = useMemo(
    () => rounds.some((row) => neutralColumns.some(({ key }) => typeof row[key] === 'number')),
    [rounds],
  );
  const trajectoryMetric = useMemo(
    () => preferredMetric ?? (hasNeutral ? 'neutral_mmc' : 'mmc20'),
    [preferredMetric, hasNeutral],
  );
  const scoreColumns = useMemo(
    () => allColumns.filter(({ key }) => rounds.some((row) => typeof row[key] === 'number')),
    [rounds],
  );
  const scoredRounds = useMemo(() => rounds.filter((row) => isScoredRound(row)), [rounds]);
  const resolvedRounds = useMemo(
    () => rounds.filter((row) => roundState(row).toLowerCase() === 'resolved'),
    [rounds],
  );
  const resolvingRounds = useMemo(
    () => rounds.filter((row) => roundState(row).toLowerCase() === 'resolving'),
    [rounds],
  );
  const uploads = useMemo<SubmissionUpload[]>(() => {
    const raw = detail?.metadata?.uploads;
    return Array.isArray(raw)
      ? (raw.filter((entry) => entry && typeof entry === 'object') as SubmissionUpload[])
      : [];
  }, [detail]);
  const metadataRows = useMemo(() => {
    const summary = item?.summary;
    if (!summary)
      return [] as {
        label: string;
        value: string;
        display: string;
        mono?: boolean;
      }[];
    const candidates: {
      label: string;
      value: unknown;
      mono?: boolean;
    }[] = [
      {
        label: 'Model id',
        value: summary.model_id,
        mono: true,
      },
      {
        label: 'Upload id',
        value: summary.upload_id,
        mono: true,
      },
      {
        label: 'Uploaded at',
        value: summary.uploaded_at ? formatDate(summary.uploaded_at) : null,
      },
      {
        label: 'Upload live since',
        value: summary.live_started_at ? formatDate(summary.live_started_at) : null,
      },
      {
        label: 'Live ended',
        value: summary.live_ended_at ? formatDate(summary.live_ended_at) : null,
      },
      {
        label: 'Data version',
        value: summary.data_version,
      },
      {
        label: 'Docker image',
        value: summary.docker_image,
      },
      {
        label: 'Source experiment',
        value: summary.source_experiment_id,
        mono: true,
      },
      {
        label: 'Package id',
        value: summary.source_package_id,
        mono: true,
      },
      {
        label: 'Package path',
        value: summary.source_package_path,
        mono: true,
      },
      {
        label: 'Pulled at',
        value: summary.pulled_at ? formatDate(summary.pulled_at) : null,
      },
      {
        label: 'Refresh source',
        value: summary.refresh_source,
      },
      {
        label: 'Latest resolved round',
        value: summary.latest_resolved_round,
      },
      {
        label: 'Latest scored slot round',
        value: summary.latest_scored_round_number,
      },
    ];
    return candidates
      .filter((row) => row.value !== null && row.value !== undefined && row.value !== '')
      .map((row) => ({
        label: row.label,
        value: String(row.value),
        display: displayValue(row.label, String(row.value)),
        mono: row.mono === true,
      }));
  }, [item]);
  const aggregates = useMemo(
    () =>
      hasNeutral
        ? neutralColumns.map(({ key, label }) => ({
            label: `Mean ${label}`,
            value: meanMetric(scoredRounds, key),
          }))
        : [
            {
              label: 'Resolved MMC20',
              value: meanMetric(resolvedRounds, 'mmc20'),
            },
            {
              label: 'Resolved CORR20',
              value: meanMetric(resolvedRounds, 'corr20'),
            },
            {
              label: 'Scored MMC20',
              value: meanMetric(scoredRounds, 'mmc20'),
            },
            {
              label: 'Scored CORR20',
              value: meanMetric(scoredRounds, 'corr20'),
            },
          ],
    [hasNeutral, scoredRounds, resolvedRounds],
  );
  return (
    <section className="flex min-h-0 flex-col bg-[#111115]">
      {!item ? (
        <div className="flex flex-1 items-center justify-center px-6 py-10 text-center text-sm text-muted-foreground">
          {' Select a model to see its deployment metadata and live rounds. '}
        </div>
      ) : (
        <>
          {showHeader ? (
            <div className="flex min-h-[88px] shrink-0 flex-col justify-center border-b border-white/10 bg-card px-5 py-4">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <h2 className="truncate font-mono text-base font-semibold text-foreground">
                    {item.model_name}
                  </h2>
                  <p className="mt-1 text-xs text-muted-foreground">
                    {formatStatusLabel(item.summary.status ?? item.summary.refresh_status)}
                  </p>
                </div>
                <span className="shrink-0 pt-0.5 text-xs tabular-nums text-muted-foreground">
                  {loading
                    ? 'Loading…'
                    : `${rounds.length} slot ${rounds.length === 1 ? 'round' : 'rounds'}`}
                </span>
              </div>
            </div>
          ) : null}
          <div className="min-h-0 flex-1 overflow-y-auto">
            {item.summary.has_upload_metadata === false ? (
              <p className="border-b border-white/8 bg-amber-400/[0.06] px-5 py-3 text-xs text-amber-200/90">
                {
                  ' Upload metadata not recorded on this machine. Only the refreshed live-round snapshot is available. '
                }
              </p>
            ) : null}
            {metadataRows.length > 0 ? (
              <div className="@container border-b border-white/8">
                <dl className="grid grid-cols-1 gap-x-6 gap-y-3 px-5 py-4 @sm:grid-cols-2 @3xl:grid-cols-3 @6xl:grid-cols-4">
                  {metadataRows.length
                    ? Array.from(metadataRows).map((row, __index) => (
                        <Fragment key={row.label}>
                          <div className="min-w-0">
                            <dt className="text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
                              {row.label}
                            </dt>
                            <dd
                              title={row.value}
                              className={[
                                `mt-0.5 min-w-0 truncate text-xs text-foreground ${row.mono ? 'font-mono' : ''}`,
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {row.label === 'Source experiment' ? (
                                <AppLink
                                  href={experimentHref(row.value)}
                                  className="underline decoration-white/20 underline-offset-2 hover:text-foreground"
                                >
                                  {row.value}
                                </AppLink>
                              ) : (
                                row.display
                              )}
                            </dd>
                          </div>
                        </Fragment>
                      ))
                    : null}
                </dl>
              </div>
            ) : null}
            {uploads.length > 1 ? (
              <div className="border-b border-white/8">
                <h3 className="px-5 pt-4 pb-2 text-sm font-semibold text-foreground">
                  {'Upload history'}
                </h3>
                <Table className="w-full table-fixed text-left text-sm">
                  <TableHeader className="bg-white/[0.025] text-[11px] uppercase tracking-[0.16em] text-muted-foreground">
                    <TableRow>
                      <TableHead className="w-[46%] px-5 py-2 font-medium">{'Upload'}</TableHead>
                      <TableHead className="w-[27%] px-3 py-2 font-medium">
                        {'Live started'}
                      </TableHead>
                      <TableHead className="w-[27%] px-5 py-2 font-medium">
                        {'Live ended'}
                      </TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody className="divide-y divide-white/6">
                    {uploads.length
                      ? Array.from(uploads).map((upload, index) => (
                          <Fragment key={upload.upload_id ?? index}>
                            <TableRow>
                              <TableCell
                                title={upload.upload_id ?? ''}
                                className="truncate px-5 py-2 font-mono text-xs text-foreground"
                              >
                                {upload.upload_id ?? DASH}
                              </TableCell>
                              <TableCell className="px-3 py-2 text-xs text-muted-foreground">
                                {formatShortDate(upload.live_started_at)}
                              </TableCell>
                              <TableCell className="px-5 py-2 text-xs text-muted-foreground">
                                {formatShortDate(upload.live_ended_at)}
                              </TableCell>
                            </TableRow>
                          </Fragment>
                        ))
                      : null}
                  </TableBody>
                </Table>
              </div>
            ) : null}
            {error ? (
              <p role="alert" className="px-5 py-5 text-sm text-red-300">
                {error}
                {onRetry ? (
                  <Button
                    variant="control"
                    onClick={onRetry}
                    className="underline underline-offset-2"
                  >
                    {'Retry'}
                  </Button>
                ) : null}
              </p>
            ) : loading ? (
              <div className="p-5">
                <LoadingState variant="chart" label="Loading round snapshot"></LoadingState>
              </div>
            ) : rounds.length === 0 ? (
              <div className="px-5 py-5">
                <p className="text-sm font-medium text-foreground">{'Awaiting live scores.'}</p>
                <p className="mt-1 text-sm text-muted-foreground">
                  {loading
                    ? 'Loading round snapshot.'
                    : 'No live rounds have been pulled for this model yet. Refresh with `uv run numereng submissions refresh`.'}
                </p>
              </div>
            ) : (
              <>
                <div className="grid grid-cols-2 border-b border-white/8 sm:grid-cols-3 xl:grid-cols-6">
                  <div className="border-r border-b border-white/6 px-4 py-3">
                    <p className="text-[11px] text-muted-foreground">{'Resolved'}</p>
                    <p className="mt-1 font-mono text-base tabular-nums text-foreground">
                      {resolvedRounds.length}
                    </p>
                  </div>
                  <div className="border-r border-b border-white/6 px-4 py-3">
                    <p className="text-[11px] text-muted-foreground">{'Resolving'}</p>
                    <p className="mt-1 font-mono text-base tabular-nums text-foreground">
                      {resolvingRounds.length}
                    </p>
                  </div>
                  {aggregates.length
                    ? Array.from(aggregates).map((aggregate, __index) => (
                        <Fragment key={aggregate.label}>
                          <div className="border-r border-b border-white/6 px-4 py-3">
                            <p className="text-[11px] text-muted-foreground">{aggregate.label}</p>
                            <p
                              className={[
                                `mt-1 font-mono text-base tabular-nums ${signToneClass(aggregate.value)}`,
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {formatNumber(aggregate.value)}
                            </p>
                          </div>
                        </Fragment>
                      ))
                    : null}
                </div>
                <div className="border-b border-white/8 px-5 py-4">
                  <SubmissionTrajectoryChart
                    rounds={rounds}
                    metric={trajectoryMetric as LiveRoundMetricKey}
                    label={
                      metricOptions.find((option) => option.value === trajectoryMetric)?.label ??
                      'MMC20'
                    }
                    actions={() => (
                      <>
                        <div className="w-32">
                          <Select
                            options={metricOptions}
                            value={(() => trajectoryMetric)()}
                            onValueChange={(next) => {
                              ((value) => {
                                preferredMetric = value;
                                updatePreferredMetric(preferredMetric);
                                return preferredMetric;
                              })(next);
                            }}
                            size="xs"
                            ariaLabel="Trajectory metric"
                          ></Select>
                        </div>
                      </>
                    )}
                  ></SubmissionTrajectoryChart>
                </div>
                <div className="overflow-x-auto">
                  <Table className="w-full text-left text-sm">
                    <TableHeader className="sticky top-0 z-10 bg-card text-[11px] uppercase tracking-[0.16em] text-muted-foreground shadow-[inset_0_-1px_0_rgba(255,255,255,0.08)]">
                      <TableRow>
                        <TableHead className="px-5 py-2 font-medium">{'Round'}</TableHead>
                        <TableHead className="px-2 py-2 font-medium">{'State'}</TableHead>
                        {scoreColumns.length
                          ? Array.from(scoreColumns).map((column, __index) => (
                              <Fragment key={column.key}>
                                <TableHead className="px-2 py-2 text-right font-medium">
                                  {column.label}
                                </TableHead>
                              </Fragment>
                            ))
                          : null}
                      </TableRow>
                    </TableHeader>
                    <TableBody className="divide-y divide-white/6">
                      {rounds.length
                        ? Array.from(rounds).map((row, __index) => (
                            <Fragment key={roundNumber(row)}>
                              <TableRow>
                                <TableCell className="px-5 py-2">
                                  <div className="font-mono tabular-nums text-foreground">
                                    {roundNumber(row)}
                                  </div>
                                  <div className="mt-0.5 text-[11px] whitespace-nowrap text-muted-foreground">
                                    {roundWindow(row)}
                                  </div>
                                </TableCell>
                                <TableCell className="px-2 py-2 whitespace-nowrap">
                                  <span
                                    className={[
                                      `rounded px-1.5 py-0.5 text-[11px] ${roundState(row).toLowerCase() === 'resolved' ? 'bg-emerald-400/12 text-emerald-300' : 'bg-sky-400/12 text-sky-300'}`,
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {roundState(row)}
                                  </span>
                                  {row.is_estimate === true ? (
                                    <span
                                      title="estimated score"
                                      className="ml-1 text-[10px] text-muted-foreground"
                                    >
                                      {'est.'}
                                    </span>
                                  ) : null}
                                </TableCell>
                                {scoreColumns.length
                                  ? Array.from(scoreColumns).map((column, __index) => (
                                      <Fragment key={column.key}>
                                        <TableCell className="px-2 py-2 text-right last:pr-5">
                                          <div
                                            className={[
                                              `font-mono tabular-nums ${signToneClass(row[column.key])}`,
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {formatNumber(row[column.key])}
                                          </div>
                                          {formatPercentile(row[`${column.key}_percentile`]) ? (
                                            <div className="mt-0.5 font-mono text-[10px] text-muted-foreground">
                                              {formatPercentile(row[`${column.key}_percentile`])}
                                            </div>
                                          ) : null}
                                        </TableCell>
                                      </Fragment>
                                    ))
                                  : null}
                              </TableRow>
                            </Fragment>
                          ))
                        : null}
                    </TableBody>
                  </Table>
                </div>
              </>
            )}
          </div>
        </>
      )}
    </section>
  );
}
