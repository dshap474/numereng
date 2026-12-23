import { Fragment, useMemo } from 'react';

interface Component {
  run_id: string;
  weight: number | null;
  rank: number | null;
}
interface Props {
  components: Component[];
  className?: string;
}
export default function EnsembleWeightsChart(props: Props) {
  const { components, className = '' } = props;
  const sorted = useMemo(
    () =>
      [...components]
        .filter((c) => c.weight != null && c.weight > 0)
        .sort((a, b) => (b.weight ?? 0) - (a.weight ?? 0)),
    [components],
  );
  const maxWeight = useMemo(() => Math.max(...sorted.map((c) => c.weight ?? 0), 0.01), [sorted]);
  return (
    <section
      aria-label="Ensemble weights chart"
      className={[`w-full ${className}`].filter(Boolean).join(' ')}
    >
      {sorted.length === 0 ? (
        <div className="flex h-full items-center justify-center text-muted-foreground text-sm">
          {'No components'}
        </div>
      ) : (
        <div className="space-y-2">
          {sorted.length
            ? Array.from(sorted).map((comp, __index) => (
                <Fragment key={comp.run_id}>
                  <div className="flex items-center gap-3 text-xs">
                    <span
                      title={comp.run_id}
                      className="w-28 truncate font-mono text-[10px] text-muted-foreground"
                    >
                      {comp.run_id.length > 18 ? `${comp.run_id.slice(0, 18)}...` : comp.run_id}
                    </span>
                    <div className="flex-1 h-5 bg-muted/30 rounded-sm overflow-hidden">
                      <div
                        className="h-full w-full bg-primary/70 rounded-sm origin-left transition-transform"
                        style={{
                          transform: `scaleX(${(comp.weight ?? 0) / maxWeight})`,
                        }}
                      ></div>
                    </div>
                    <span className="w-12 text-right tabular-nums font-medium">
                      {((comp.weight ?? 0) * 100).toFixed(1)}
                      {'% '}
                    </span>
                  </div>
                </Fragment>
              ))
            : null}
        </div>
      )}
    </section>
  );
}
