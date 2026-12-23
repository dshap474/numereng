import './ReaderWorkspace.css';
import { renderSlot, type Snippet } from '$lib/react/view';
export default function ReaderWorkspace(props: {
  sidebarWidthClass?: string;
  contentClass?: string;
  sidebar?: Snippet;
  children?: Snippet;
}) {
  const { sidebarWidthClass = 'w-[17rem]', contentClass = '', sidebar, children } = props;
  return (
    <div
      className={['reader-workspace -m-8 -mt-14 md:-mt-8 flex h-dvh bg-background', 'nui-1bb5h40']
        .filter(Boolean)
        .join(' ')}
    >
      <aside
        className={[
          `reader-local-rail ${sidebarWidthClass} flex-shrink-0 overflow-hidden`,
          'nui-1bb5h40',
        ]
          .filter(Boolean)
          .join(' ')}
      >
        {renderSlot(sidebar)}
      </aside>
      <div
        className={[`reader-content-region ${contentClass}`, 'nui-1bb5h40']
          .filter(Boolean)
          .join(' ')}
      >
        <div className={['reader-content-shell', 'nui-1bb5h40'].filter(Boolean).join(' ')}>
          {renderSlot(children)}
        </div>
      </div>
    </div>
  );
}
