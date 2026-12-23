import { renderSlot, type Snippet } from '$lib/react/view';

// --------------------------------------------------------------------------- //
// Sidebar properties
// --------------------------------------------------------------------------- //

export default function ReaderSidebar(props: {
  title: string;
  toolbar?: Snippet;
  children?: Snippet;
}) {
  // --------------------------------------------------------------------------- //
  // Sidebar properties
  // --------------------------------------------------------------------------- //

  const { title, toolbar, children } = props;
  return (
    <div className="flex h-full flex-col">
      <div className="reader-sidebar-header">
        <h2 className="reader-sidebar-title">{title}</h2>
        {toolbar ? <div className="reader-sidebar-toolbar">{renderSlot(toolbar)}</div> : null}
      </div>
      <div className="reader-sidebar-content">{renderSlot(children)}</div>
    </div>
  );
}
