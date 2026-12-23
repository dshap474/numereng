/**
 * Page-wide time coordination: one date range every chart follows and one hover date every
 * chart marks, with no state threading through the page.
 *
 * Wrap a dashboard in ChartTimeGroupProvider. Every chart that brushes through useChartBrush
 * shows the group's range (the last 3M, 1Y or 3Y of its own data, or all of it); dragging a
 * chart's brush overrides it there until the next range pick. Charts whose plot host joins the
 * group draw a hover line at the date under the pointer in any other chart; the tooltip stays
 * with the chart under the pointer.
 *
 * USAGE:
 *   <ChartTimeGroupProvider>
 *     <WorkspaceToolbar title="Chart controls"><ChartTimeRangeToolbar /></WorkspaceToolbar>
 *     <MultiSeriesTimeChart ... />
 *   </ChartTimeGroupProvider>
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useState,
  useSyncExternalStore,
} from 'react';

import {
  ChartToggleGroup,
  type ChartToggleOption,
  type ChartToolbarVariant,
} from './ChartToggleGroup';

// --------------------------------------------------------------------------- #
// Types and constants
// --------------------------------------------------------------------------- #

export type ChartTimeRange = '3m' | '1y' | '3y' | 'all';

export interface ChartTimeGroupProviderProps {
  initialRange?: ChartTimeRange;
  children: ReactNode;
}

interface SharedHover {
  time: number;
  source: string;
}

interface HoverStore {
  get: () => SharedHover | null;
  set: (value: SharedHover | null) => void;
  subscribe: (listener: () => void) => () => void;
}

interface ChartTimeGroupContextValue {
  range: ChartTimeRange;
  /** Bumps on every pick, so picking the current range again clears per-chart overrides. */
  revision: number;
  setRange: (range: ChartTimeRange) => void;
  hover: HoverStore;
}

const DAY_MS = 86_400_000;
const RANGE_DAYS: Readonly<Record<Exclude<ChartTimeRange, 'all'>, number>> = {
  '3m': 91,
  '1y': 365,
  '3y': 1095,
};
const RANGE_OPTIONS: readonly ChartToggleOption<ChartTimeRange>[] = [
  { value: '3m', label: '3M', ariaLabel: 'Last 3 months' },
  { value: '1y', label: '1Y', ariaLabel: 'Last year' },
  { value: '3y', label: '3Y', ariaLabel: 'Last 3 years' },
  { value: 'all', label: 'All', ariaLabel: 'Full history' },
];

// --------------------------------------------------------------------------- #
// Context
// --------------------------------------------------------------------------- #

const ChartTimeGroupContext = createContext<ChartTimeGroupContextValue | null>(null);

function createHoverStore(): HoverStore {
  let value: SharedHover | null = null;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set: (next) => {
      if (next?.time === value?.time && next?.source === value?.source) return;
      value = next;
      for (const listener of listeners) listener();
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

export function ChartTimeGroupProvider({
  initialRange = 'all',
  children,
}: ChartTimeGroupProviderProps) {
  const [selection, setSelection] = useState({ range: initialRange, revision: 0 });
  const [hover] = useState(createHoverStore);
  const setRange = useCallback(
    (range: ChartTimeRange) =>
      setSelection((current) => ({ range, revision: current.revision + 1 })),
    [],
  );
  const value = useMemo(
    () => ({ range: selection.range, revision: selection.revision, setRange, hover }),
    [hover, selection, setRange],
  );
  return <ChartTimeGroupContext.Provider value={value}>{children}</ChartTimeGroupContext.Provider>;
}

/** The enclosing time group, or null outside a provider. */
export function useChartTimeGroup(): ChartTimeGroupContextValue | null {
  return useContext(ChartTimeGroupContext);
}

// --------------------------------------------------------------------------- #
// Range
// --------------------------------------------------------------------------- #

/**
 * The window a range shows over `data` (dates ascending): its last N days, or undefined for
 * the full history, including when the data is shorter than the window.
 */
export function chartTimeRangeDomain(
  range: ChartTimeRange,
  data: readonly { date: Date }[],
): [Date, Date] | undefined {
  if (range === 'all') return undefined;
  const first = data[0]?.date;
  const last = data.at(-1)?.date;
  if (!first || !last) return undefined;
  const start = last.getTime() - RANGE_DAYS[range] * DAY_MS;
  return start <= first.getTime() ? undefined : [new Date(start), last];
}

/** Master range picker for the enclosing group. */
export function ChartTimeRangeToolbar({ variant = 'rail' }: { variant?: ChartToolbarVariant }) {
  const group = useContext(ChartTimeGroupContext);
  if (!group) throw new Error('ChartTimeRangeToolbar must render inside ChartTimeGroupProvider');
  return (
    <ChartToggleGroup
      ariaLabel="Date range"
      options={RANGE_OPTIONS}
      value={group.range}
      onChange={group.setRange}
      variant={variant}
    />
  );
}

// --------------------------------------------------------------------------- #
// Hover
// --------------------------------------------------------------------------- #

const NO_HOVER = () => null;
const NO_SUBSCRIBE = () => () => {};

/**
 * Joins the group's shared hover. Returns the time another chart is hovering (null when
 * none, or when this chart is the source) and `publish`, which this chart calls with the
 * time under its own pointer, or null when the pointer leaves.
 */
export function useChartHoverSync(): {
  sharedTime: number | null;
  publish: (time: number | null) => void;
} {
  const group = useContext(ChartTimeGroupContext);
  const source = useId();
  const store = group?.hover;
  // No hover exists while server rendering, so its snapshot is always empty.
  const shared = useSyncExternalStore(
    store?.subscribe ?? NO_SUBSCRIBE,
    store?.get ?? NO_HOVER,
    NO_HOVER,
  );
  const publish = useCallback(
    (time: number | null) => {
      if (!store) return;
      if (time !== null) store.set({ time, source });
      else if (store.get()?.source === source) store.set(null);
    },
    [source, store],
  );
  // A chart that unmounts mid-hover must not leave its line on every other chart.
  useEffect(() => () => publish(null), [publish]);
  return { sharedTime: shared && shared.source !== source ? shared.time : null, publish };
}
