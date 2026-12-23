import { Button } from 'numereng-ui';
import { Fragment, useEffect, useMemo, useState } from 'react';
import ExperimentDocHeader from '$lib/components/ui/ExperimentDocHeader';
import LoadingState from '$lib/components/ui/LoadingState';
import { type ExperimentDocContext, extractExperimentDocHeader } from '$lib/markdown/experiment';
import { type MarkdownSurface, renderMarkdown } from '$lib/markdown/render';
export default function MarkdownDoc(props: {
  label: string;
  load: (signal?: AbortSignal) => Promise<{
    content: string;
    exists: boolean;
  }>;
  save?: ((content: string) => Promise<void>) | null;
  tabs?: Array<{
    key: string;
    label: string;
  }>;
  activeTab?: string | null;
  onTabChange?: ((key: string) => void) | null;
  borderless?: boolean;
  linkSurface?: MarkdownSurface | null;
  linkCurrentPath?: string | null;
  experimentHref?: string | null;
  variant?: 'default' | 'experiment';
  experimentContext?: ExperimentDocContext | null;
  readOnly?: boolean;
  untrusted?: boolean;
  readOnlyMessage?: string;
}) {
  function startEditing() {
    if (readOnly) return;
    draft = content;
    updateDraft(draft);
    editing = true;
    updateEditing(editing);
  }
  function cancelEditing() {
    editing = false;
    updateEditing(editing);
    draft = '';
    updateDraft(draft);
  }
  async function saveDoc() {
    if (readOnly || save == null) return;
    saving = true;
    updateSaving(saving);
    error = null;
    updateError(error);
    try {
      await save(draft);
      content = draft;
      updateContent(content);
      exists = true;
      updateExists(exists);
      editing = false;
      updateEditing(editing);
    } catch (err) {
      error = err instanceof Error ? err.message : 'Failed to save document.';
      updateError(error);
    } finally {
      saving = false;
      updateSaving(saving);
    }
  }
  const _defaulttabs = useMemo<NonNullable<(typeof props)['tabs']>>(() => [], []);
  const {
    label,
    load,
    save = null,
    tabs = _defaulttabs,
    activeTab = null,
    onTabChange = null,
    borderless = false,
    linkSurface = null,
    linkCurrentPath = null,
    experimentHref = null,
    variant = 'default',
    experimentContext = null,
    readOnly = false,
    untrusted = false,
    readOnlyMessage = 'Read-only mode: editing is disabled.',
  } = props;
  let [content, updateContent] = useState(() => '');
  let [exists, updateExists] = useState(() => false);
  let [editing, updateEditing] = useState(() => false);
  let [draft, updateDraft] = useState(() => '');
  let [loading, updateLoading] = useState(() => true);
  let [saving, updateSaving] = useState(() => false);
  let [error, updateError] = useState<string | null>(() => null);
  const experimentDoc = useMemo(() => {
    if (variant !== 'experiment') return null;
    return extractExperimentDocHeader(content);
  }, [variant, content]);
  const rendered = useMemo(() => {
    try {
      const markdownBody = experimentDoc?.body ?? content;
      return renderMarkdown(markdownBody, {
        surface: linkSurface,
        currentPath: linkCurrentPath ?? label,
        experimentHref,
        untrusted,
      });
    } catch {
      return '<p>Failed to parse markdown.</p>';
    }
  }, [experimentDoc, content, linkSurface, linkCurrentPath, label, experimentHref, untrusted]);

  // --------------------------------------------------------------------------- //
  // Document request lifecycle
  // --------------------------------------------------------------------------- //
  useEffect(() => {
    const controller = new AbortController();
    loading = true;
    updateLoading(loading);
    error = null;
    updateError(error);
    load(controller.signal)
      .then((result) => {
        if (controller.signal.aborted) return;
        content = result.content;
        updateContent(content);
        exists = result.exists;
        updateExists(exists);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        error = err instanceof Error ? err.message : 'Failed to load document.';
        updateError(error);
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          loading = false;
          updateLoading(loading);
        }
      });
    return () => controller.abort();
  }, [load]);
  return (
    <div
      className={[
        borderless
          ? 'bg-background overflow-hidden flex-1 min-h-0 flex flex-col'
          : 'border border-border rounded-lg bg-card overflow-hidden h-[700px] flex flex-col',
      ]
        .filter(Boolean)
        .join(' ')}
    >
      {tabs.length > 0 ? (
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-border bg-muted/20">
          <div className="flex items-center gap-1">
            {tabs.length
              ? Array.from(tabs).map((tab, __index) => (
                  <Fragment key={tab.key}>
                    <Button
                      variant="control"
                      type="button"
                      onClick={() => onTabChange?.(tab.key)}
                      className={[
                        `px-2.5 py-1 rounded text-xs font-medium transition-colors ${activeTab === tab.key ? 'bg-card text-foreground border border-border' : 'text-muted-foreground hover:text-foreground'}`,
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {tab.label}
                    </Button>
                  </Fragment>
                ))
              : null}
          </div>
          {!readOnly ? (
            <div className="flex gap-2">
              {editing ? (
                <>
                  <Button
                    variant="control"
                    type="button"
                    disabled={saving}
                    onClick={cancelEditing}
                    className="px-2.5 py-1 rounded border border-border text-xs text-muted-foreground hover:text-foreground"
                  >
                    {'Cancel'}
                  </Button>
                  <Button
                    variant="control"
                    type="button"
                    disabled={saving}
                    onClick={() => void saveDoc()}
                    className="px-2.5 py-1 rounded bg-primary text-primary-foreground text-xs font-medium disabled:opacity-50"
                  >
                    {saving ? 'Saving...' : 'Save'}
                  </Button>
                </>
              ) : (
                <Button
                  variant="control"
                  type="button"
                  disabled={loading}
                  onClick={startEditing}
                  className="px-2.5 py-1 rounded border border-border text-xs text-muted-foreground hover:text-foreground"
                >
                  {'Edit'}
                </Button>
              )}
            </div>
          ) : null}
        </div>
      ) : null}
      <div className="px-6 py-5 flex-1 min-h-0 overflow-y-auto">
        {readOnly && !editing && readOnlyMessage.trim().length > 0 ? (
          <p className="mb-3 text-xs text-amber-300">{readOnlyMessage}</p>
        ) : null}
        {tabs.length === 0 ? (
          !readOnly ? (
            <div className="float-right sticky top-0 z-10 flex gap-2 ml-4">
              {editing ? (
                <>
                  <Button
                    variant="control"
                    type="button"
                    disabled={saving}
                    onClick={cancelEditing}
                    className="px-2.5 py-1 rounded border border-border text-xs text-muted-foreground hover:text-foreground bg-card"
                  >
                    {'Cancel'}
                  </Button>
                  <Button
                    variant="control"
                    type="button"
                    disabled={saving}
                    onClick={() => void saveDoc()}
                    className="px-2.5 py-1 rounded bg-primary text-primary-foreground text-xs font-medium disabled:opacity-50"
                  >
                    {saving ? 'Saving...' : 'Save'}
                  </Button>
                </>
              ) : (
                <Button
                  variant="control"
                  type="button"
                  disabled={loading}
                  onClick={startEditing}
                  className="px-2.5 py-1 rounded border border-border text-xs text-muted-foreground hover:text-foreground bg-card"
                >
                  {'Edit'}
                </Button>
              )}
            </div>
          ) : null
        ) : null}
        {loading ? (
          <LoadingState variant="document" label="Loading document" rows={8}></LoadingState>
        ) : error ? (
          <p className="text-sm text-negative">{error}</p>
        ) : editing ? (
          <textarea
            value={draft}
            onChange={(event) => {
              const next = event.currentTarget.value;
              draft = next;
              updateDraft(draft);
            }}
            className="w-full min-h-[300px] rounded-md border border-border bg-background p-3 text-sm font-mono resize-y focus:outline-none focus:ring-1 focus:ring-ring"
          ></textarea>
        ) : content ? (
          <>
            {variant === 'experiment' && experimentContext ? (
              <ExperimentDocHeader
                title={experimentDoc?.title ?? null}
                headerEntries={experimentDoc?.headerEntries ?? []}
                context={experimentContext}
              ></ExperimentDocHeader>
            ) : null}
            {rendered.trim().length > 0 ? (
              <div className="prose-dark text-sm">
                <span
                  className="raw-html"
                  dangerouslySetInnerHTML={{
                    __html: rendered,
                  }}
                />
              </div>
            ) : null}
          </>
        ) : (
          <p className="text-sm text-muted-foreground italic">
            {' No '}
            {label.toLowerCase()}
            {' yet.'}
            {readOnly ? '' : ' Click Edit to create one.'}
          </p>
        )}
      </div>
    </div>
  );
}
