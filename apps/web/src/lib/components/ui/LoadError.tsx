import { ErrorPanel } from 'numereng-ui';
export interface LoadErrorProps {
  message?: string;
  onRetry?: () => void;
}
export default function LoadError({
  message = 'This view could not be loaded.',
  onRetry = () => window.location.reload(),
}: LoadErrorProps) {
  return <ErrorPanel message={message} onRetry={onRetry} />;
}
