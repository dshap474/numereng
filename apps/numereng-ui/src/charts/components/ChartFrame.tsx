/**
 * Reusable chart frame preserving Viz header, body, and footer geometry.
 *
 * USAGE:
 *   <ChartFrame title="Equity"><LineChart ... /></ChartFrame>
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ComponentType, ReactNode } from 'react';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface ChartFrameProps {
  title?: ReactNode;
  /** Heading element rendered for `title`; default 3 keeps existing callers unchanged. */
  headingLevel?: 2 | 3 | 4;
  titleAccessory?: ReactNode;
  titlePrefix?: ReactNode;
  titlePrefixComponent?: ComponentType;
  subtitle?: ReactNode;
  actions?: ReactNode;
  footer?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
}

function classes(...values: Array<string | undefined>): string {
  return values.filter(Boolean).join(' ');
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function ChartFrame({
  title,
  headingLevel = 3,
  titleAccessory,
  titlePrefix,
  titlePrefixComponent: TitlePrefixComponent,
  subtitle,
  actions,
  footer,
  children,
  className,
  bodyClassName,
}: ChartFrameProps) {
  const Heading = `h${headingLevel}` as 'h2' | 'h3' | 'h4';
  return (
    <section className={classes('numereng-chart-frame', className)}>
      {TitlePrefixComponent || titlePrefix || title || titleAccessory || subtitle || actions ? (
        <div className="numereng-chart-frame-header">
          <div className="numereng-chart-frame-heading">
            {TitlePrefixComponent ? <TitlePrefixComponent /> : titlePrefix}
            <div className="numereng-chart-frame-labels">
              {title ? <Heading className="numereng-chart-frame-title">{title}</Heading> : null}
              {titleAccessory ? (
                <span className="numereng-chart-frame-title-accessory">{titleAccessory}</span>
              ) : null}
              {subtitle ? <span className="numereng-chart-frame-subtitle">{subtitle}</span> : null}
            </div>
          </div>
          {actions ? <div className="numereng-chart-frame-actions">{actions}</div> : null}
        </div>
      ) : null}
      <div className={classes('numereng-chart-frame-body', bodyClassName)}>{children}</div>
      {footer ? <div className="numereng-chart-frame-footer">{footer}</div> : null}
    </section>
  );
}
