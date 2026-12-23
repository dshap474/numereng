import { SelectControl, type SelectControlOption } from 'numereng-ui';
export interface SelectOption extends SelectControlOption {
  value: string;
  label: string;
}
export interface SelectProps {
  id?: string;
  options: SelectOption[];
  value?: string;
  onValueChange?: (value: NonNullable<string>) => void;
  placeholder?: string;
  disabled?: boolean;
  size?: 'xs' | 'sm' | 'md';
  tone?: 'default' | 'sidebar';
  align?: 'left' | 'right';
  ariaLabel?: string;
  className?: string;
  menuClass?: string;
}
export default function Select({
  id,
  options,
  value = '',
  onValueChange,
  placeholder = 'Select',
  disabled,
  size = 'sm',
  ariaLabel,
  className,
}: SelectProps) {
  return (
    <SelectControl
      id={id}
      options={options}
      value={value}
      onValueChange={onValueChange}
      placeholder={placeholder}
      disabled={disabled}
      size={size}
      ariaLabel={ariaLabel}
      className={className}
    />
  );
}
