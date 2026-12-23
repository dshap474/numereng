/**
 * Public data contracts shared by numereng-charts primitives.
 *
 * USAGE:
 *   const series: NumerengSeries = { key: 'pnl', label: 'PnL', points: [] };
 */

// --------------------------------------------------------------------------- #
// Public contracts
// --------------------------------------------------------------------------- #

export type NumerengValueFormat =
  | 'number'
  | 'integer'
  | 'percent'
  | 'currency'
  | ((value: number) => string);

export interface NumerengPoint {
  date: Date;
  value: number | null;
  active?: boolean;
}

export interface NumerengSeries {
  key: string;
  label: string;
  color?: string;
  axis?: 'primary' | 'secondary' | 'tertiary';
  /** Dim semantic-grey dashed line, omitted from legends; hidden axis unless a shared scale is requested. */
  isBenchmark?: boolean;
  valueFormat?: NumerengValueFormat;
  points: readonly NumerengPoint[];
}

export interface NumerengPadding {
  top: number;
  right: number;
  bottom: number;
  left: number;
}
