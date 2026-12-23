/** Native form select using the kit's input geometry and focus treatment. */
import type { ComponentPropsWithRef } from 'react';
import { cn } from '../lib/cn';
import { type ControlSize, controlSizeClass } from './control-size';
import './Input.css';

export interface NativeSelectProps extends Omit<ComponentPropsWithRef<'select'>, 'size'> {
  size?: ControlSize;
}
export function NativeSelect({ size, className, ...props }: NativeSelectProps) {
  return <select className={cn('ui-input', controlSizeClass(size), className)} {...props} />;
}
