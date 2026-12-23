import { Fragment, useMemo } from 'react';
import type { RunEvent } from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';

// --------------------------------------------------------------------------- //
// Timeline state
// --------------------------------------------------------------------------- //

export default function RunDetailTimelineSection(props: {
  loading?: boolean;
  error?: string | null;
  events?: RunEvent[];
}) {
  function formatTime(value: string | undefined | null): string {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleString();
  }
  function formatPayload(payload: Record<string, unknown> | undefined): string {
    if (!payload) return '';
    const text = JSON.stringify(payload);
    if (text.length <= 200) return text;
    return `${text.slice(0, 200)}...`;
  }
  // --------------------------------------------------------------------------- //
  // Timeline state
  // --------------------------------------------------------------------------- //
  const _defaultevents = useMemo<NonNullable<(typeof props)['events']>>(() => [], []);
  const { loading = false, error = null, events = _defaultevents } = props;
  return (
    <div className="bg-card border border-border rounded-lg p-5">
      <h3 className="text-sm font-semibold mb-3">{'Run Timeline'}</h3>
      {loading ? (
        <LoadingState variant="list" label="Loading timeline"></LoadingState>
      ) : error ? (
        <p className="text-sm text-negative">{error}</p>
      ) : events.length > 0 ? (
        <div className="space-y-2 max-h-[540px] overflow-y-auto pr-1">
          {[...events].reverse().length
            ? Array.from([...events].reverse()).map((event, __index) => (
                <Fragment key={event.id}>
                  <div className="rounded-md border border-border bg-muted/20 px-3 py-2">
                    <div className="flex items-center justify-between gap-3">
                      <span className="text-xs font-medium text-foreground">
                        {event.event_type}
                      </span>
                      <span className="text-[11px] text-muted-foreground">
                        {formatTime(event.created_at)}
                      </span>
                    </div>
                    {event.payload && Object.keys(event.payload).length > 0 ? (
                      <p className="mt-1 text-[11px] text-muted-foreground font-mono break-all">
                        {formatPayload(event.payload)}
                      </p>
                    ) : null}
                  </div>
                </Fragment>
              ))
            : null}
        </div>
      ) : (
        <p className="text-sm text-muted-foreground">{'No events recorded.'}</p>
      )}
    </div>
  );
}
