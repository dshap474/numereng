import { LoadingSkeleton } from 'numereng-ui';
export interface LoadingStateProps {
  variant?: 'table' | 'chart' | 'document' | 'cards' | 'list';
  label?: string;
  rows?: number;
  compact?: boolean;
}
export default function LoadingState({
  variant = 'table',
  label = 'Loading data',
  rows = 5,
  compact = false,
}: LoadingStateProps) {
  const kind =
    variant === 'document' || variant === 'list' ? 'line' : variant === 'cards' ? 'card' : variant;
  return (
    <div className={compact ? 'nui-loading compact' : 'nui-loading'} aria-busy="true">
      <LoadingSkeleton variant={kind} label={label} count={rows} />
    </div>
  );
}
