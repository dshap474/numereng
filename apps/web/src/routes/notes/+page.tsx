import './+page.css';
import { Button } from 'numereng-ui';
import {
  type MouseEvent,
  memo,
  type ReactNode,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';
import type { DocResponse, NumeraiDocNode } from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import { researchLabel } from '$lib/components/ui/reader/labels';
import NoteTreeItem from '$lib/components/ui/reader/NoteTreeItem';
import ReaderSidebar from '$lib/components/ui/reader/ReaderSidebar';
import ReaderWorkspace from '$lib/components/ui/reader/ReaderWorkspace';
import { renderMarkdown } from '$lib/markdown/render';
import { useGoto, usePage } from '$lib/react/navigation';
import DesignSpaceView, { warmDesignSpace } from './DesignSpaceView';
import {
  isFresh,
  loadNote,
  loadTree,
  peekNote,
  peekTree,
  pendingNoteRequests,
  researchVersion,
  subscribeResearch,
  WARM_MS,
} from './researchCache';
import { buildResearchIndex, firstNoteInFolder } from './researchIndex';

// --------------------------------------------------------------------------- //
// Rendered documents survive remounts; content identity decides reuse
// --------------------------------------------------------------------------- //
const WIDE_PROSE_FILES = new Set([
  'DESIGN-SPACE.md',
  'CURRENT.md',
  'ideas-ledger.md',
  'closed-questions.md',
  'partial-analyses.md',
]);
const HTML_LIMIT = 64;
const htmlCache = new Map<string, { content: string; html: string }>();

function isDesignSpacePath(path: string): boolean {
  return (path.split('/').pop() ?? '').toUpperCase() === 'DESIGN-SPACE.MD';
}

function noteHtml(path: string, note: DocResponse): string {
  if (!note.exists) return '<p>Note not found.</p>';
  const hit = htmlCache.get(path);
  if (hit?.content === note.content) return hit.html;
  let html: string;
  try {
    html = renderMarkdown(note.content, { surface: 'notes', currentPath: path, hideTitle: true });
  } catch {
    html = '<p>Failed to parse markdown.</p>';
  }
  htmlCache.delete(path);
  htmlCache.set(path, { content: note.content, html });
  for (const key of htmlCache.keys()) {
    if (htmlCache.size <= HTML_LIMIT) break;
    htmlCache.delete(key);
  }
  return html;
}

/** Render ahead of selection so a click only commits DOM. */
function warmRender(path: string, note: DocResponse): void {
  if (isDesignSpacePath(path)) warmDesignSpace(note.content, path);
  else noteHtml(path, note);
}

const idle: (callback: () => void) => () => void =
  typeof requestIdleCallback === 'function'
    ? (callback) => {
        const id = requestIdleCallback(callback, { timeout: 500 });
        return () => cancelIdleCallback(id);
      }
    : (callback) => {
        const id = setTimeout(callback, 16);
        return () => clearTimeout(id);
      };

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback;
}

/** Archive sections and folders along a deep link start expanded. */
function initialExpanded(path: string): { sections: Set<string>; folders: Set<string> } {
  const parts = path.split('/').slice(0, -1);
  const folders = new Set(parts.map((_, index) => parts.slice(0, index + 1).join('/')));
  const sections = new Set(['topics']);
  if (parts[0]) sections.add(parts[0]);
  return { sections, folders };
}

const ignore = () => {};
const NO_FOLDERS = new Set<string>();

type TreeRowProps = {
  item: NumeraiDocNode;
  selectedPath: string;
  expandedFolders: Set<string>;
  onToggleFolder: (folderKey: string) => void;
  onSelect: (path: string) => void;
  onPrefetch: (path: string) => void;
  onCopy: (path: string) => void;
  copyStatus: 'idle' | 'copied' | 'error';
  copiedPath: string | null;
};

/** Pass each row only the state it can show, so a selection re-renders two rows, not the tree. */
function rowPath(item: NumeraiDocNode, path: string | null): string | null {
  if (!path) return null;
  if (!item.children) return item.path === path ? path : null;
  return !item.path || path.startsWith(`${item.path}/`) ? path : null;
}

const TreeRow = memo(function TreeRow(props: TreeRowProps) {
  return <NoteTreeItem depth={0} {...props} />;
});

const chevronPath = 'M8.25 4.5l7.5 7.5-7.5 7.5';

function Chevron({ open }: { open: boolean }) {
  return (
    <svg
      fill="none"
      viewBox="0 0 24 24"
      stroke="currentColor"
      strokeWidth="2"
      className={`reader-chevron ${open ? 'rotate-90' : ''}`}
    >
      <path strokeLinecap="round" strokeLinejoin="round" d={chevronPath} />
    </svg>
  );
}

// --------------------------------------------------------------------------- //
// Research reader
// --------------------------------------------------------------------------- //
export default function Page(_props: Record<string, never>) {
  const page = usePage();
  const goto = useGoto();
  const gotoRef = useRef(goto);
  gotoRef.current = goto;
  useSyncExternalStore(subscribeResearch, researchVersion);
  const tree = peekTree()?.value ?? null;
  const index = useMemo(() => (tree ? buildResearchIndex(tree) : null), [tree]);
  const rawPath = page.url.searchParams.get('path') || '';
  // Folder links (`v6/topics/`) resolve to the folder's first note once the tree is known.
  const requestedPath = rawPath.endsWith('/')
    ? (tree ? firstNoteInFolder(tree, rawPath) : null) || ''
    : rawPath;
  const selectedPath = requestedPath || index?.defaultPath || '';
  const note = selectedPath ? (peekNote(selectedPath)?.value ?? null) : null;

  const [expanded] = useState(() => initialExpanded(requestedPath));
  const [expandedSections, setExpandedSections] = useState(expanded.sections);
  const [expandedFolders, setExpandedFolders] = useState(expanded.folders);
  const [treeError, setTreeError] = useState('');
  const [noteError, setNoteError] = useState<{ path: string; message: string } | null>(null);
  const [copy, setCopy] = useState<{ path: string; status: 'copied' | 'error' } | null>(null);
  const copyTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const selectedRef = useRef(selectedPath);
  selectedRef.current = selectedPath;

  // ------------------------------------------------------------------------- //
  // Stale-while-revalidate: cached data renders first, the network only updates it
  // ------------------------------------------------------------------------- //
  const refreshTree = useCallback(() => {
    if (isFresh(peekTree())) return;
    loadTree().then(
      () => setTreeError(''),
      (error: unknown) => {
        if (!peekTree()) setTreeError(errorMessage(error, 'Failed to load notes tree'));
      },
    );
  }, []);
  const refreshNote = useCallback((path: string) => {
    if (!path || isFresh(peekNote(path))) return;
    loadNote(path).then(
      () => setNoteError((current) => (current?.path === path ? null : current)),
      (error: unknown) => {
        if (!peekNote(path) && selectedRef.current === path)
          setNoteError({ path, message: errorMessage(error, 'Failed to load note') });
      },
    );
  }, []);

  useEffect(() => {
    refreshTree();
    const onVisible = () => {
      if (document.visibilityState !== 'visible') return;
      refreshTree();
      refreshNote(selectedRef.current);
    };
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      document.removeEventListener('visibilitychange', onVisible);
      clearTimeout(copyTimer.current);
    };
  }, [refreshTree, refreshNote]);

  useEffect(() => refreshNote(selectedPath), [selectedPath, refreshNote]);

  // Once the selected document is up, fetch and render pinned notes one idle slot at a time.
  const selectedReady = note !== null;
  useEffect(() => {
    if (!index || !selectedReady) return;
    const queue = [...index.coreNotes, ...index.topicNotes]
      .map((item) => item.path)
      .filter((path): path is string => Boolean(path));
    let cancel = ignore;
    let active = true;
    const next = () => {
      cancel = idle(() => {
        const path = queue.shift();
        if (!active || !path) return;
        const cached = peekNote(path);
        if (cached && isFresh(cached, WARM_MS)) {
          warmRender(path, cached.value);
          next();
          return;
        }
        loadNote(path).then(
          (value) => {
            if (!active) return;
            warmRender(path, value);
            next();
          },
          () => active && next(),
        );
      });
    };
    next();
    return () => {
      active = false;
      cancel();
    };
  }, [index, selectedReady]);

  // A new document starts at the top. Clicks reset the scroll before the commit, while layout
  // is clean; resetting after it would force a synchronous reflow of the whole new document.
  const shownPath = note ? selectedPath : '';
  const scrolledFor = useRef(shownPath);
  const scrolledAway = useRef(false);
  const resetScroll = useCallback((path: string) => {
    scrolledFor.current = path;
    if (!scrolledAway.current) return;
    scrolledAway.current = false;
    document.querySelector('.reader-content-region')?.scrollTo({ top: 0 });
  }, []);
  useEffect(() => {
    const region = document.querySelector('.reader-content-region');
    const onScroll = () => {
      scrolledAway.current = (region?.scrollTop ?? 0) > 0;
    };
    region?.addEventListener('scroll', onScroll, { passive: true });
    return () => region?.removeEventListener('scroll', onScroll);
  }, []);
  useLayoutEffect(() => {
    // Back/forward changes the document without a click; only then reset after the commit.
    if (shownPath && scrolledFor.current !== shownPath) resetScroll(shownPath);
  }, [shownPath, resetScroll]);

  // ------------------------------------------------------------------------- //
  // Interaction handlers
  // ------------------------------------------------------------------------- //
  const selectNote = useCallback(
    (path: string) => {
      if (path === selectedRef.current) return;
      setNoteError(null);
      resetScroll(path);
      void gotoRef.current(`/notes?path=${encodeURIComponent(path)}`, {
        replaceState: true,
        noScroll: true,
        keepFocus: true,
      });
    },
    [resetScroll],
  );
  // Links inside rendered markdown are plain anchors; route app links without a page reload.
  const followDocumentLink = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (event.defaultPrevented || event.button !== 0) return;
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      const anchor = event.target instanceof Element ? event.target.closest('a[href]') : null;
      if (!(anchor instanceof HTMLAnchorElement) || anchor.hasAttribute('download')) return;
      if (anchor.target && anchor.target !== '_self') return;
      const url = new URL(anchor.href, window.location.href);
      if (url.origin !== window.location.origin || url.pathname.startsWith('/api/')) return;
      event.preventDefault();
      if (url.pathname === '/notes') resetScroll(url.searchParams.get('path') ?? '');
      void gotoRef.current(`${url.pathname}${url.search}${url.hash}`);
    },
    [resetScroll],
  );
  const prefetchNote = useCallback((path: string) => {
    if (path === selectedRef.current || pendingNoteRequests() >= 3) return;
    if (!isFresh(peekNote(path))) loadNote(path).catch(ignore);
  }, []);
  const toggleSection = useCallback((heading: string) => {
    setExpandedSections((current) => {
      const next = new Set(current);
      if (!next.delete(heading)) next.add(heading);
      return next;
    });
  }, []);
  const toggleFolder = useCallback((folderKey: string) => {
    setExpandedFolders((current) => {
      const next = new Set(current);
      if (!next.delete(folderKey)) next.add(folderKey);
      return next;
    });
  }, []);
  const copyNoteContent = useCallback(async (path: string) => {
    let status: 'copied' | 'error' = 'copied';
    try {
      const value = peekNote(path)?.value ?? (await loadNote(path));
      if (!value.exists) throw new Error('Note not found');
      await navigator.clipboard.writeText(value.content);
    } catch {
      status = 'error';
    }
    setCopy({ path, status });
    clearTimeout(copyTimer.current);
    copyTimer.current = setTimeout(() => setCopy(null), 1500);
  }, []);

  // ------------------------------------------------------------------------- //
  // Derived view state
  // ------------------------------------------------------------------------- //
  const selectedFilename = selectedPath.split('/').pop() || '';
  const isDesignSpaceDoc = isDesignSpacePath(selectedPath);
  const rendered = useMemo(
    () => (note && !isDesignSpaceDoc ? noteHtml(selectedPath, note) : ''),
    [note, isDesignSpaceDoc, selectedPath],
  );
  const selectedTitle = selectedPath
    ? researchLabel(selectedFilename || 'Selected document', selectedPath)
    : 'Research';
  const selectedBreadcrumb = selectedPath
    .split('/')
    .slice(0, -1)
    .map((part) => researchLabel(part))
    .join(' / ');
  const copyStatus = copy?.status ?? 'idle';
  const copiedPath = copy?.path ?? null;

  const treeItems = (items: NumeraiDocNode[], className: string) => (
    <ul className={className}>
      {items.map((item) => {
        const rowCopiedPath = rowPath(item, copiedPath);
        return (
          <li key={item.path || item.title}>
            <TreeRow
              item={item}
              selectedPath={rowPath(item, selectedPath) ?? ''}
              expandedFolders={item.children ? expandedFolders : NO_FOLDERS}
              onToggleFolder={toggleFolder}
              onSelect={selectNote}
              onPrefetch={prefetchNote}
              onCopy={copyNoteContent}
              copyStatus={rowCopiedPath ? copyStatus : 'idle'}
              copiedPath={rowCopiedPath}
            />
          </li>
        );
      })}
    </ul>
  );

  let sidebarBody: ReactNode = null;
  if (!index) {
    if (!treeError)
      sidebarBody = <LoadingState variant="list" label="Loading research" rows={6} compact />;
  } else if (
    index.coreNotes.length === 0 &&
    index.topicNotes.length === 0 &&
    index.archiveSections.length === 0 &&
    index.rootFiles.length === 0
  ) {
    sidebarBody = (
      <div className="px-2 py-3 text-sm text-muted-foreground">No research documents yet.</div>
    );
  } else {
    sidebarBody = (
      <>
        {index.coreNotes.length > 0 ? (
          <section className="reader-section-block border-b border-white/6 pb-4">
            <div className="reader-section-label reader-section-label-static">
              <span>Global Elimination</span>
            </div>
            {treeItems(index.coreNotes, 'mt-1 space-y-1')}
          </section>
        ) : null}
        {index.topicNotes.length > 0 ? (
          <section className="reader-section-block border-b border-white/6 pb-4">
            <Button
              variant="control"
              type="button"
              aria-expanded={expandedSections.has('topics')}
              onClick={() => toggleSection('topics')}
              className="reader-section-label"
            >
              <span>Topic Ledgers</span>
              <Chevron open={expandedSections.has('topics')} />
            </Button>
            {expandedSections.has('topics') ? treeItems(index.topicNotes, 'mt-1 space-y-1') : null}
          </section>
        ) : null}
        {index.archiveSections.map((section) => (
          <section key={section.heading} className="reader-section-block">
            <Button
              variant="control"
              type="button"
              aria-expanded={expandedSections.has(section.heading)}
              onClick={() => toggleSection(section.heading)}
              className="reader-section-label reader-section-label-archive"
            >
              <span title={section.heading}>{researchLabel(section.heading)}</span>
              <Chevron open={expandedSections.has(section.heading)} />
            </Button>
            {expandedSections.has(section.heading)
              ? treeItems(section.items, 'mt-2 space-y-1')
              : null}
          </section>
        ))}
        {index.rootFiles.length > 0 ? (
          <section className="reader-section-block">
            {treeItems(index.rootFiles, 'space-y-1')}
          </section>
        ) : null}
      </>
    );
  }

  let documentBody: ReactNode;
  if (!selectedPath) {
    documentBody =
      !index && !treeError ? (
        <LoadingState variant="document" label="Loading research" rows={10} />
      ) : index ? (
        <div className="py-6 text-sm text-muted-foreground">Select a note from the sidebar.</div>
      ) : null;
  } else if (note && isDesignSpaceDoc) {
    documentBody = <DesignSpaceView content={note.content} currentPath={selectedPath} />;
  } else if (note) {
    documentBody = (
      <div
        className={[
          'prose-dark reader-prose text-sm nui-cdwcqh',
          WIDE_PROSE_FILES.has(selectedFilename) ? 'reader-prose-wide' : '',
        ]
          .filter(Boolean)
          .join(' ')}
      >
        <span className="raw-html" dangerouslySetInnerHTML={{ __html: rendered }} />
      </div>
    );
  } else if (noteError?.path === selectedPath) {
    documentBody = (
      <div className="reader-alert reader-alert-danger mb-4">
        {noteError.message}
        <Button
          variant="control"
          type="button"
          onClick={() => {
            setNoteError(null);
            refreshNote(selectedPath);
          }}
          className="ml-2 underline"
        >
          retry
        </Button>
      </div>
    );
  } else {
    documentBody = <LoadingState variant="document" label="Loading note" rows={10} />;
  }

  return (
    <ReaderWorkspace
      sidebar={() => (
        <ReaderSidebar
          title="Research"
          toolbar={() =>
            index?.activeRegime ? (
              <span className="reader-sidebar-pill">{researchLabel(index.activeRegime)}</span>
            ) : null
          }
        >
          {() => sidebarBody}
        </ReaderSidebar>
      )}
    >
      {() => (
        <>
          <div className="reader-content-header">
            <div>
              <h1 className="reader-content-title">{selectedTitle}</h1>
              {selectedBreadcrumb ? (
                <div className="reader-content-meta">{selectedBreadcrumb}</div>
              ) : null}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {selectedPath ? (
                <Button
                  variant="control"
                  type="button"
                  onClick={() => void copyNoteContent(selectedPath)}
                  className="reader-secondary-button"
                >
                  {copiedPath === selectedPath && copyStatus === 'copied'
                    ? ' Copied '
                    : copiedPath === selectedPath && copyStatus === 'error'
                      ? ' Copy failed '
                      : ' Copy markdown '}
                </Button>
              ) : null}
            </div>
          </div>
          {/* biome-ignore lint/a11y/useKeyWithClickEvents: anchors keep native keyboard activation */}
          <div className="reader-document-region" onClick={followDocumentLink}>
            {treeError ? (
              <div className="reader-alert reader-alert-danger mb-4">
                {treeError}
                <Button
                  variant="control"
                  type="button"
                  onClick={() => {
                    setTreeError('');
                    refreshTree();
                  }}
                  className="ml-2 underline"
                >
                  retry
                </Button>
                <Button
                  variant="control"
                  type="button"
                  onClick={() => setTreeError('')}
                  className="ml-2 underline"
                >
                  dismiss
                </Button>
              </div>
            ) : null}
            {documentBody}
          </div>
        </>
      )}
    </ReaderWorkspace>
  );
}
