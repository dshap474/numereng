import { Button } from 'numereng-ui';
import { Fragment, useEffect, useMemo, useState } from 'react';
import { createApi, type NumeraiDocNode, type NumeraiDocTree } from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import { renderMarkdown } from '$lib/markdown/render';
import { AppLink, useGoto, usePage } from '$lib/react/navigation';
import { researchLabel } from './labels';
import ReaderSidebar from './ReaderSidebar';
import ReaderWorkspace from './ReaderWorkspace';

// --------------------------------------------------------------------------- //
// Collection state
// --------------------------------------------------------------------------- //
type DocVariant = 'numereng' | 'numerai';
export default function DocCollectionView(props: { variant: DocVariant }) {
  async function loadTree(signal: AbortSignal) {
    const api = createApi(globalThis.fetch, signal);
    loading = true;
    updateLoading(loading);
    error = '';
    updateError(error);
    try {
      const next =
        variant === 'numerai' ? await api.getNumeraiDocTree() : await api.getNumerengDocTree();
      if (signal.aborted) return;
      tree = next;
      updateTree(tree);
      if (tree) {
        expandedSections = new Set(tree.sections.map((s) => s.heading));
        updateExpandedSections(expandedSections);
        expandedForumYears = new Set();
        updateExpandedForumYears(expandedForumYears);
      }
    } catch (e) {
      if (!signal.aborted) {
        error = e instanceof Error ? e.message : 'Failed to load doc tree';
        updateError(error);
      }
    } finally {
      if (!signal.aborted) {
        loading = false;
        updateLoading(loading);
      }
    }
  }
  async function loadContent(path: string, signal: AbortSignal) {
    const api = createApi(globalThis.fetch, signal);
    docLoading = true;
    updateDocLoading(docLoading);
    const requestedPath = (path || DEFAULT_DOC_PATH).trim() || DEFAULT_DOC_PATH;
    try {
      const res =
        variant === 'numerai'
          ? await api.getNumeraiDocContent(requestedPath)
          : await api.getNumerengDocContent(requestedPath);
      if (signal.aborted) return;
      loadedPath = requestedPath;
      updateLoadedPath(loadedPath);
      if (res.exists) {
        content = res.content;
        updateContent(content);
        docNotice = '';
        updateDocNotice(docNotice);
        return;
      }
      if (variant === 'numerai' && res.missing_reason === 'docs_not_downloaded') {
        content =
          '*Numerai docs are not preinstalled in this workspace.*\n\nRun `uv run numereng docs sync numerai` to download the official docs locally.';
        updateContent(content);
        docNotice = '';
        updateDocNotice(docNotice);
        return;
      }
      if (requestedPath !== DEFAULT_DOC_PATH) {
        const fallback =
          variant === 'numerai'
            ? await api.getNumeraiDocContent(DEFAULT_DOC_PATH)
            : await api.getNumerengDocContent(DEFAULT_DOC_PATH);
        if (signal.aborted) return;
        if (fallback.exists) {
          loadedPath = DEFAULT_DOC_PATH;
          updateLoadedPath(loadedPath);
          content = fallback.content;
          updateContent(content);
          docNotice = `Document not found: ${requestedPath}. Showing ${DEFAULT_DOC_PATH} instead.`;
          updateDocNotice(docNotice);
          goto(`${variantConfig.baseHref}?path=${encodeURIComponent(DEFAULT_DOC_PATH)}`, {
            replaceState: true,
            noScroll: true,
          });
          return;
        }
      }
      content = `*Document not found: ${requestedPath}*`;
      updateContent(content);
    } catch (e) {
      if (signal.aborted) return;
      content = `*Error loading document: ${e instanceof Error ? e.message : 'unknown'}*`;
      updateContent(content);
    } finally {
      if (!signal.aborted) {
        docLoading = false;
        updateDocLoading(docLoading);
      }
    }
  }
  function selectDoc(path: string) {
    docNotice = '';
    updateDocNotice(docNotice);
    goto(`${variantConfig.baseHref}?path=${encodeURIComponent(path)}`, {
      replaceState: true,
      noScroll: true,
    });
  }
  function toggleSection(heading: string) {
    const next = new Set(expandedSections);
    if (next.has(heading)) next.delete(heading);
    else next.add(heading);
    expandedSections = next;
    updateExpandedSections(expandedSections);
  }
  function toggleForumYear(year: string) {
    const next = new Set(expandedForumYears);
    if (next.has(year)) next.delete(year);
    else next.add(year);
    expandedForumYears = next;
    updateExpandedForumYears(expandedForumYears);
  }
  function isSelected(nodePath: string | null): boolean {
    return nodePath === selectedPath;
  }
  function findNodeTitle(nodes: NumeraiDocNode[], path: string): string | null {
    for (const node of nodes) {
      if (node.path === path) return node.title;
      if (node.children) {
        const childTitle = findNodeTitle(node.children, path);
        if (childTitle) return childTitle;
      }
    }
    return null;
  }
  const page = usePage();
  const goto = useGoto();
  const { variant } = props;
  let [tree, updateTree] = useState<NumeraiDocTree | null>(() => null);
  let [content, updateContent] = useState(() => '');
  let [loadedPath, updateLoadedPath] = useState(() => '');
  let [loading, updateLoading] = useState(() => true);
  let [docLoading, updateDocLoading] = useState(() => true);
  let [error, updateError] = useState(() => '');
  let [docNotice, updateDocNotice] = useState(() => '');
  let [expandedSections, updateExpandedSections] = useState<Set<string>>(() => new Set());
  let [expandedForumYears, updateExpandedForumYears] = useState<Set<string>>(() => new Set());
  // The Numereng book opens index.md; the upstream Numerai mirror keeps its README.md.
  const DEFAULT_DOC_PATH = variant === 'numerai' ? 'README.md' : 'index.md';
  const variantConfig = useMemo(() => {
    if (variant === 'numerai') {
      return {
        baseHref: '/docs/numerai',
        label: 'Numerai',
        emptyHint:
          'Run `uv run numereng docs sync numerai` to download the official docs into this workspace.',
      };
    }
    return {
      baseHref: '/docs',
      label: 'Numereng',
      emptyHint: 'Numereng guide docs not found at docs/numereng/.',
    };
  }, [variant]);
  const selectedPath = useMemo(
    () => page.url.searchParams.get('path') || DEFAULT_DOC_PATH,
    [page, DEFAULT_DOC_PATH],
  );
  const selectedTitle = useMemo(() => {
    const segments = selectedPath.split('/');
    const filename = segments.pop()?.replace(/\.md$/i, '');
    const folder = segments.pop();
    const fallback = /^(README|INDEX)$/i.test(filename ?? '')
      ? folder
        ? researchLabel(folder)
        : `${variantConfig.label} documentation`
      : filename || variantConfig.label;
    if (!tree) return fallback;
    for (const section of tree.sections) {
      const found = findNodeTitle(section.items, selectedPath);
      if (found) return found;
    }
    return fallback;
  }, [selectedPath, variantConfig, tree]);
  const rendered = useMemo(() => {
    try {
      return renderMarkdown(content, {
        surface: variant === 'numerai' ? 'docs_numerai' : 'docs',
        currentPath: loadedPath,
        hideTitle: true,
      });
    } catch {
      return '<p>Failed to parse markdown.</p>';
    }
  }, [content, variant, loadedPath]);

  // --------------------------------------------------------------------------- //
  // Collection and document lifecycles
  // --------------------------------------------------------------------------- //
  useEffect(() => {
    void variant;
    const controller = new AbortController();
    void loadTree(controller.signal);
    return () => controller.abort();
  }, [variant]);
  useEffect(() => {
    void variant;
    const controller = new AbortController();
    void loadContent(selectedPath, controller.signal);
    return () => controller.abort();
  }, [variant, selectedPath]);
  return (
    <ReaderWorkspace
      sidebar={() => (
        <>
          <ReaderSidebar
            title={variantConfig.label}
            toolbar={() => (
              <>
                <nav aria-label="Docs collection" className="reader-collection-switch">
                  <AppLink
                    href="/docs"
                    aria-current={variant === 'numereng' ? 'page' : undefined}
                    className="reader-collection-link"
                  >
                    {' Numereng '}
                  </AppLink>
                  <AppLink
                    href="/docs/numerai"
                    aria-current={variant === 'numerai' ? 'page' : undefined}
                    className="reader-collection-link"
                  >
                    {' Numerai '}
                  </AppLink>
                </nav>
              </>
            )}
          >
            {() => (
              <>
                {loading ? (
                  <LoadingState
                    variant="list"
                    label="Loading collection"
                    rows={6}
                    compact={true}
                  ></LoadingState>
                ) : tree ? (
                  tree.sections.length ? (
                    Array.from(tree.sections).map((section, __index) => (
                      <Fragment key={__index}>
                        {(() => {
                          const isArchive = section.heading === 'Forum Archive';
                          return (
                            <section className="reader-section-block">
                              <Button
                                variant="control"
                                type="button"
                                onClick={() => toggleSection(section.heading)}
                                className={[
                                  `reader-section-label ${isArchive ? 'reader-section-label-archive' : ''}`,
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <span>{section.heading}</span>
                                <svg
                                  fill="none"
                                  viewBox="0 0 24 24"
                                  stroke="currentColor"
                                  strokeWidth="2"
                                  className={[
                                    `reader-chevron ${expandedSections.has(section.heading) ? 'rotate-90' : ''}`,
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <path
                                    strokeLinecap="round"
                                    strokeLinejoin="round"
                                    d="M8.25 4.5l7.5 7.5-7.5 7.5"
                                  ></path>
                                </svg>
                              </Button>
                              {expandedSections.has(section.heading) ? (
                                <ul className="mt-2 space-y-1">
                                  {section.items.length
                                    ? Array.from(section.items).map((item, __index) => (
                                        <Fragment key={__index}>
                                          <li>
                                            {isArchive && item.children ? (
                                              <Button
                                                variant="control"
                                                type="button"
                                                onClick={() => toggleForumYear(item.title)}
                                                className="reader-archive-year"
                                              >
                                                <span>{item.title}</span>
                                                <svg
                                                  fill="none"
                                                  viewBox="0 0 24 24"
                                                  stroke="currentColor"
                                                  strokeWidth="2"
                                                  className={[
                                                    `reader-chevron ${expandedForumYears.has(item.title) ? 'rotate-90' : ''}`,
                                                  ]
                                                    .filter(Boolean)
                                                    .join(' ')}
                                                >
                                                  <path
                                                    strokeLinecap="round"
                                                    strokeLinejoin="round"
                                                    d="M8.25 4.5l7.5 7.5-7.5 7.5"
                                                  ></path>
                                                </svg>
                                              </Button>
                                            ) : item.path ? (
                                              <Button
                                                variant="control"
                                                type="button"
                                                onClick={() => item.path && selectDoc(item.path)}
                                                className={[
                                                  `reader-nav-row ${isSelected(item.path) ? 'reader-nav-row-active' : ''}`,
                                                ]
                                                  .filter(Boolean)
                                                  .join(' ')}
                                              >
                                                <span className="reader-nav-title">
                                                  {item.title}
                                                </span>
                                              </Button>
                                            ) : (
                                              <div className="reader-nav-label">{item.title}</div>
                                            )}
                                            {item.children &&
                                            (!isArchive || expandedForumYears.has(item.title)) ? (
                                              <ul className="mt-1 space-y-1 pl-3">
                                                {item.children.length
                                                  ? Array.from(item.children).map(
                                                      (child, __index) => (
                                                        <Fragment key={__index}>
                                                          <li>
                                                            {child.path ? (
                                                              <Button
                                                                variant="control"
                                                                type="button"
                                                                onClick={() =>
                                                                  child.path &&
                                                                  selectDoc(child.path)
                                                                }
                                                                className={[
                                                                  `reader-nav-row reader-nav-row-child ${isSelected(child.path) ? 'reader-nav-row-active' : ''}`,
                                                                ]
                                                                  .filter(Boolean)
                                                                  .join(' ')}
                                                              >
                                                                <span className="reader-nav-title">
                                                                  {child.title}
                                                                </span>
                                                              </Button>
                                                            ) : (
                                                              <div className="reader-nav-label reader-nav-label-child">
                                                                {child.title}
                                                              </div>
                                                            )}
                                                          </li>
                                                        </Fragment>
                                                      ),
                                                    )
                                                  : null}
                                              </ul>
                                            ) : null}
                                          </li>
                                        </Fragment>
                                      ))
                                    : null}
                                </ul>
                              ) : null}
                            </section>
                          );
                        })()}
                      </Fragment>
                    ))
                  ) : null
                ) : null}
              </>
            )}
          </ReaderSidebar>
        </>
      )}
    >
      {() => (
        <>
          <div className="reader-content-header">
            <div>
              <h1 className="reader-content-title">{selectedTitle}</h1>
              {selectedPath.includes('/') ? (
                <div className="reader-content-meta">{selectedPath}</div>
              ) : null}
            </div>
          </div>
          {error ? (
            <div className="reader-alert reader-alert-danger">
              {error}
              <p className="mt-2 text-muted-foreground">{variantConfig.emptyHint}</p>
            </div>
          ) : (
            <>
              {docNotice ? (
                <div className="reader-alert reader-alert-warning">{docNotice}</div>
              ) : null}
              {docLoading && loadedPath !== selectedPath ? (
                <LoadingState variant="document" label="Loading document" rows={10}></LoadingState>
              ) : (
                <div
                  aria-busy={docLoading}
                  className={[
                    'prose-dark reader-prose text-sm',
                    docLoading ? 'reader-prose-loading' : '',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <span
                    className="raw-html"
                    dangerouslySetInnerHTML={{
                      __html: rendered,
                    }}
                  />
                </div>
              )}
            </>
          )}
        </>
      )}
    </ReaderWorkspace>
  );
}
