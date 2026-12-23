import {
  Component,
  type CSSProperties,
  type EffectCallback,
  type ElementType,
  Fragment,
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react';
export type Snippet<T extends unknown[] = []> = (...args: T) => ReactNode;
export function renderSlot<T extends unknown[]>(
  slot: Snippet<T> | ReactNode | undefined,
  ...args: T
): ReactNode {
  return typeof slot === 'function' ? slot(...args) : slot;
}
export function AsyncContent<T>({
  value,
  pending,
  rejected,
  children,
}: {
  value: T | PromiseLike<T>;
  pending?: ReactNode;
  rejected?: (error: unknown) => ReactNode;
  children: (value: Awaited<T>) => ReactNode;
}) {
  const [result, setResult] = useState<{
    source: unknown;
    value?: Awaited<T>;
    error?: unknown;
    status: 'pending' | 'ready' | 'error';
  }>({
    source: value,
    status: 'pending',
  });
  useEffect(() => {
    let active = true;
    Promise.resolve(value).then(
      (next) => {
        if (active)
          setResult({
            source: value,
            value: next,
            status: 'ready',
          });
      },
      (error) => {
        if (active)
          setResult({
            source: value,
            error,
            status: 'error',
          });
      },
    );
    return () => {
      active = false;
    };
  }, [value]);
  if (result.source !== value || result.status === 'pending') return pending;
  if (result.status === 'error') return rejected?.(result.error);
  return children(result.value as Awaited<T>);
}
const identityKeys = new WeakMap<object, number>();
let nextKey = 0;
function identityKey(value: unknown): string | number {
  if (value !== null && (typeof value === 'object' || typeof value === 'function')) {
    if (!identityKeys.has(value)) identityKeys.set(value, ++nextKey);
    return identityKeys.get(value)!;
  }
  return String(value);
}
export function KeyedContent({ identity, children }: { identity: unknown; children: ReactNode }) {
  return <Fragment key={identityKey(identity)}>{children}</Fragment>;
}
export class ViewErrorBoundary extends Component<
  {
    fallback: ReactNode;
    children: ReactNode;
  },
  {
    failed: boolean;
  }
> {
  state = {
    failed: false,
  };
  static getDerivedStateFromError() {
    return {
      failed: true,
    };
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}
export function WindowEvents(
  props: { [K in keyof WindowEventMap as `on${K}`]?: (event: WindowEventMap[K]) => void },
) {
  const latest = useRef(props as Record<string, ((event: never) => void) | undefined>);
  latest.current = props as Record<string, ((event: never) => void) | undefined>;
  const names = Object.keys(props).join(',');
  useEffect(() => {
    const entries = names
      .split(',')
      .filter(Boolean)
      .map((name) => {
        const listener = (event: Event) => latest.current[name]?.(event as never);
        const type = name.slice(2).toLowerCase();
        window.addEventListener(type, listener);
        return {
          type,
          listener,
        };
      });
    return () => {
      for (const { type, listener } of entries) window.removeEventListener(type, listener);
    };
  }, [names]);
  return null;
}
export function DynamicElement({
  as: Tag,
  children,
  ...props
}: {
  as: ElementType;
  children?: ReactNode;
  [key: string]: unknown;
}) {
  return <Tag {...props}>{children}</Tag>;
}
export function parseStyle(value: string | undefined): CSSProperties {
  if (!value) return {};
  return Object.fromEntries(
    value
      .split(';')
      .map((rule) => {
        const colon = rule.indexOf(':');
        if (colon < 0) return null;
        const key = rule.slice(0, colon).trim();
        return [
          key.startsWith('--') ? key : key.replace(/-([a-z])/g, (_, c: string) => c.toUpperCase()),
          rule.slice(colon + 1).trim(),
        ];
      })
      .filter((entry): entry is [string, string] => entry !== null),
  );
}
export function useElementRef<T extends Element>(onElement: (element: T | null) => void) {
  const latest = useRef(onElement);
  latest.current = onElement;
  return useCallback((element: T | null) => {
    latest.current(element);
  }, []);
}
export function useResizeRef(onWidth: (width: number) => void) {
  const latest = useRef(onWidth);
  latest.current = onWidth;
  const observer = useRef<ResizeObserver | null>(null);
  useEffect(() => () => observer.current?.disconnect(), []);
  return useCallback((element: HTMLElement | null) => {
    observer.current?.disconnect();
    if (!element) return;
    const update = () => latest.current(element.clientWidth);
    update();
    observer.current = new ResizeObserver(update);
    observer.current.observe(element);
  }, []);
}
export function useMount(callback: EffectCallback) {
  useEffect(callback, []);
}
export function useUnmount(callback: () => void) {
  const latest = useRef(callback);
  latest.current = callback;
  useEffect(() => () => latest.current(), []);
}
export function untrack<T>(callback: () => T): T {
  return callback();
}
export function nextFrame(): Promise<void> {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}
