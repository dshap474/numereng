/** React host for the existing component regression scenarios. */
import { type ComponentType, type Ref, useImperativeHandle, useState } from 'react';
import { flushSync } from 'react-dom';
import { BrowserRouter } from 'react-router';
import { NumerengRouterProvider } from 'numereng-ui';
import { routerAdapter } from '../../src/App';

const modules = import.meta.glob<{ default: ComponentType<Record<string, unknown>> }>('../../src/lib/components/**/*.tsx');
export interface HarnessHandle {
  show(path: string, props: Record<string, unknown>): Promise<void>;
  update(props: Record<string, unknown>): Promise<void>;
}
export default function Host({ ref }: { ref: Ref<HarnessHandle> }) {
  const [selection, setSelection] = useState<{ path: string; View: ComponentType<Record<string, unknown>>; props: Record<string, unknown> } | null>(null);
  useImperativeHandle(ref, () => ({
    async show(path, props) {
      const module = await modules[`../../src/lib/components/${path}.tsx`]!();
      flushSync(() => setSelection({ path, View: module.default, props }));
    },
    async update(props) {
      flushSync(() => setSelection(previous => previous ? { ...previous, props: { ...previous.props, ...props } } : null));
    },
  }), []);
  const View = selection?.View;
  return <BrowserRouter><NumerengRouterProvider adapter={routerAdapter}><div style={{ width: 900, height: 700, padding: 24, overflow: 'auto' }}>
    {View && selection && <View key={selection.path} {...selection.props} onValueChange={(value: string) => setSelection(previous => previous ? { ...previous, props: { ...previous.props, value } } : null)} />}
  </div></NumerengRouterProvider></BrowserRouter>;
}
