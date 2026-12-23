/**
 * Value-to-text rendering for the public `NumerengSeries.valueFormat` contract.
 *
 * USAGE:
 *   formatNumerengValue(0.0123, 'percent'); // "1.2300%"
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { NumerengValueFormat } from '../types/contracts';
import { formatTooltipValue } from './multiSeriesModel';

// --------------------------------------------------------------------------- #
// Formatting
// --------------------------------------------------------------------------- #

const INTEGER_FORMAT = new Intl.NumberFormat();

/** Renders a series value with its declared format; unset formats fall back to `number`. */
export function formatNumerengValue(value: number, format: NumerengValueFormat = 'number'): string {
  if (typeof format === 'function') return format(value);
  if (format === 'integer') return INTEGER_FORMAT.format(Math.round(value));
  if (format === 'percent') return formatTooltipValue(value, 'percent');
  if (format === 'currency') return formatTooltipValue(value, 'money');
  return formatTooltipValue(value, 'number');
}
