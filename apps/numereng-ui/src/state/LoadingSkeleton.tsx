/**
 * Shared, geometry-stable loading placeholders for query-backed regions. They are
 * visible on the first pending frame and pulse only when motion is permitted.
 *
 * USAGE:
 *   <LoadingSkeleton variant="card" count={3} />
 *   <LoadingSkeleton variant="chart" announce={false} />
 *   <LoadingSkeleton variant="segmented" announce={false} />   // a segmented row whose options load
 *   <LoadingSkeleton variant="text" width="12ch" announce={false} /> // inline, one line of text
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { NUMERENG_CHART_ASPECT_RATIO } from '../charts/core/geometry';
import { cn } from '../lib/cn';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface LoadingSkeletonProps {
  variant?: 'card' | 'chart' | 'line' | 'segmented' | 'table' | 'text';
  count?: number;
  /**
   * `text` only: about as wide as the text it stands in for (e.g. `12ch`), so nothing moves
   * when that text lands. It sits inline and is exactly one line of the surrounding type.
   */
  width?: string;
  announce?: boolean;
  label?: string;
  className?: string;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function LoadingSkeleton({
  variant = 'line',
  count = 1,
  announce = true,
  label = 'Loading content',
  width,
  className,
}: LoadingSkeletonProps) {
  const items = Array.from({ length: count }, (_, i) => i);
  // Keep one shared marker for pending regions without delaying their visibility.
  const accessibilityProps = announce
    ? ({ role: 'status', 'aria-label': label, 'data-loading-placeholder': '' } as const)
    : ({ 'aria-hidden': true, 'data-loading-placeholder': '' } as const);
  if (variant === 'table') {
    return (
      <div
        className={cn(
          'overflow-hidden rounded-surface bg-secondary/40 motion-safe:animate-pulse',
          className,
        )}
        {...accessibilityProps}
      >
        <div className="grid h-8 grid-cols-4 gap-4 border-b border-border-subtle bg-secondary/40 px-3 py-2">
          {Array.from({ length: 4 }, (_, index) => (
            <span key={index} className="rounded-badge bg-secondary" />
          ))}
        </div>
        {items.map((item) => (
          <div
            key={item}
            className="grid h-8 grid-cols-4 gap-4 border-b border-border-subtle px-3 py-2 last:border-b-0"
          >
            {Array.from({ length: 4 }, (_, index) => (
              <span key={index} className="rounded-badge bg-secondary/60" />
            ))}
          </div>
        ))}
      </div>
    );
  }
  if (variant === 'text') {
    return (
      <span
        className={cn(
          'inline-block rounded-badge bg-secondary/60 motion-safe:animate-pulse',
          className,
        )}
        style={{ width }}
        {...accessibilityProps}
      >
        {'\u00a0'}
      </span>
    );
  }
  if (variant === 'chart') {
    return (
      <div
        className={cn('rounded-surface bg-secondary/40 motion-safe:animate-pulse', className)}
        style={{ aspectRatio: `${NUMERENG_CHART_ASPECT_RATIO} / 1` }}
        {...accessibilityProps}
      />
    );
  }
  if (variant === 'segmented') {
    // A SegmentedControl's track: one control height plus its 1.5-step inset on each side.
    return (
      <div
        className={cn('rounded-control bg-secondary/40 motion-safe:animate-pulse', className)}
        style={{ height: 'calc(var(--control-height) + 3 * var(--space-1))' }}
        {...accessibilityProps}
      />
    );
  }
  if (variant === 'card') {
    return (
      <div
        className={cn(
          'grid grid-cols-[repeat(auto-fill,minmax(11rem,1fr))] gap-3 motion-safe:animate-pulse',
          className,
        )}
        {...accessibilityProps}
      >
        {items.map((i) => (
          <div key={i} className="h-24 rounded-surface bg-secondary/40" />
        ))}
      </div>
    );
  }
  return (
    <div className={cn('space-y-2 motion-safe:animate-pulse', className)} {...accessibilityProps}>
      {items.map((i) => (
        <div key={i} className="h-4 rounded-badge bg-secondary/60" />
      ))}
    </div>
  );
}
