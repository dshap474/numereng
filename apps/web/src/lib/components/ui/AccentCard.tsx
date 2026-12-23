import './AccentCard.css';
import { AppLink } from '$lib/react/navigation';
import { DynamicElement, renderSlot, type Snippet } from '$lib/react/view';
export default function AccentCard(props: {
  href?: string | null;
  className?: string;
  accentClass?: string;
  paddingClass?: string;
  roundedClass?: string;
  children: Snippet;
}) {
  const {
    href = null,
    className = '',
    accentClass = 'border-l-transparent',
    paddingClass = 'px-4 py-4',
    roundedClass = 'rounded-[1.1rem]',
    children,
  } = props;
  return (
    <DynamicElement
      as={href ? AppLink : 'div'}
      href={href ?? undefined}
      className={[
        `accent-card block border border-white/7 border-l ${roundedClass} ${paddingClass} ${accentClass} ${className}`,
        'nui-1p5it4',
      ]
        .filter(Boolean)
        .join(' ')}
    >
      {renderSlot(children)}
    </DynamicElement>
  );
}
