import './DesignSpaceView.css';
import { memo, useDeferredValue, useMemo, useState } from 'react';
import { renderMarkdown } from '$lib/markdown/render';
import { AppLink } from '$lib/react/navigation';
import {
  type DimensionStatus,
  type ParsedDesignSpace,
  parseDesignSpace,
} from './designSpaceParser';

// --------------------------------------------------------------------------- //
// Design space reader: open questions first, then dimensions as a ruled list
// --------------------------------------------------------------------------- //

type StatusFilter = 'all' | DimensionStatus;

const STATUS_LABEL: Record<DimensionStatus, string> = {
  open: 'Open',
  locked: 'Locked',
  closed: 'Closed',
};

const FILTERS: StatusFilter[] = ['all', 'open', 'locked', 'closed'];

// --------------------------------------------------------------------------- //
// Parsed documents and rendered cells survive remounts and filter changes
// --------------------------------------------------------------------------- //
const PARSE_LIMIT = 4;
const SNIPPET_LIMIT = 1024;
const parsedCache = new Map<string, { content: string; parsed: ParsedDesignSpace | null }>();
const snippetCache = new Map<string, string>();

function trimOldest(cache: Map<string, unknown>, limit: number): void {
  for (const key of cache.keys()) {
    if (cache.size <= limit) break;
    cache.delete(key);
  }
}

function parsedFor(content: string, currentPath: string): ParsedDesignSpace | null {
  const hit = parsedCache.get(currentPath);
  if (hit?.content === content) return hit.parsed;
  const parsed = parseDesignSpace(content);
  parsedCache.delete(currentPath);
  parsedCache.set(currentPath, { content, parsed });
  trimOldest(parsedCache, PARSE_LIMIT);
  return parsed;
}

function snippetHtml(markdown: string, currentPath: string): string {
  const key = `${currentPath}\n${markdown}`;
  let html = snippetCache.get(key);
  if (html === undefined) {
    html = renderMarkdown(markdown, { surface: 'notes', currentPath });
    snippetCache.set(key, html);
    trimOldest(snippetCache, SNIPPET_LIMIT);
  }
  return html;
}

/** Parse and render every cell ahead of time so opening Design Space only commits DOM. */
export function warmDesignSpace(content: string, currentPath: string): void {
  const parsed = parsedFor(content, currentPath);
  if (!parsed) {
    snippetHtml(content, currentPath);
    return;
  }
  if (parsed.introMarkdown) snippetHtml(parsed.introMarkdown, currentPath);
  for (const q of parsed.openQuestions) {
    snippetHtml(q.evidenceMarkdown, currentPath);
    snippetHtml(q.distinguishingMarkdown, currentPath);
  }
  for (const dim of parsed.dimensions) snippetHtml(dim.detailsMarkdown, currentPath);
}

const Markdown = memo(function Markdown({
  markdown,
  currentPath,
}: {
  markdown: string;
  currentPath: string;
}) {
  const html = snippetHtml(markdown, currentPath);
  return <div className="ds-prose prose-dark" dangerouslySetInnerHTML={{ __html: html }} />;
});

// Titles are short markdown: render `code` spans and drop the backticks.
function InlineCode({ text }: { text: string }) {
  return (
    <>
      {text
        .split('`')
        .map((part, index) => (index % 2 === 1 ? <code key={index}>{part}</code> : part))}
    </>
  );
}

export default function DesignSpaceView(props: { content: string; currentPath: string }) {
  const { content, currentPath } = props;
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [query, setQuery] = useState('');
  const parsed = useMemo(() => parsedFor(content, currentPath), [content, currentPath]);
  // Typing stays responsive; the list filters in a deferred render.
  const needle = useDeferredValue(query).trim().toLowerCase();

  const dimensions = useMemo(() => {
    if (!parsed) return [];
    return parsed.dimensions.filter((dim) => {
      if (statusFilter !== 'all' && !dim.statuses.includes(statusFilter)) return false;
      if (!needle) return true;
      return `${dim.name} ${dim.statusRaw} ${dim.detailsMarkdown} ${dim.experimentsRaw}`
        .toLowerCase()
        .includes(needle);
    });
  }, [parsed, statusFilter, needle]);

  const questions = useMemo(() => {
    if (!parsed) return [];
    if (!needle) return parsed.openQuestions;
    return parsed.openQuestions.filter((q) =>
      `${q.question} ${q.evidenceMarkdown} ${q.distinguishingMarkdown}`
        .toLowerCase()
        .includes(needle),
    );
  }, [parsed, needle]);

  if (!parsed) {
    return <Markdown markdown={content} currentPath={currentPath} key={`${currentPath}:raw`} />;
  }

  const countFor = (filter: StatusFilter) =>
    filter === 'all' ? parsed.counts.total : parsed.counts[filter];
  const budgetKb = (parsed.byteSize / 1024).toFixed(1);
  const budgetState = parsed.byteSize > 25_600 ? 'over' : parsed.byteSize > 22_500 ? 'warn' : 'ok';
  const showQuestions = statusFilter === 'all' || statusFilter === 'open';

  return (
    <div className="ds-doc">
      {parsed.introMarkdown ? (
        <div className="ds-intro">
          <Markdown markdown={parsed.introMarkdown} currentPath={currentPath} />
        </div>
      ) : null}

      <div className="ds-toolbar">
        <fieldset className="ds-filters" aria-label="Filter dimensions by status">
          {FILTERS.map((filter) => (
            <button
              key={filter}
              type="button"
              className="ds-filter"
              data-status={filter}
              aria-pressed={statusFilter === filter}
              onClick={() => setStatusFilter(filter)}
            >
              {filter === 'all' ? 'All' : STATUS_LABEL[filter]}
              <span className="ds-filter-count">{countFor(filter)}</span>
            </button>
          ))}
        </fieldset>
        <input
          type="search"
          className="ds-search"
          placeholder="Search"
          value={query}
          onChange={(event) => setQuery(event.currentTarget.value)}
          aria-label="Search the design space"
        />
        <span
          className="ds-budget"
          data-state={budgetState}
          title="DESIGN-SPACE.md size cap enforced by just memory-check"
        >
          {budgetKb} / 25 KB
        </span>
      </div>

      {showQuestions ? (
        <section className="ds-section" aria-labelledby="ds-questions-title">
          <header className="ds-section-head">
            <h2 id="ds-questions-title">Open questions</h2>
            <span>{questions.length}</span>
          </header>
          {questions.length === 0 ? (
            <p className="ds-empty">No open questions match.</p>
          ) : (
            <ol className="ds-list">
              {questions.map((q, index) => (
                <li key={q.question} className="ds-item">
                  <h3 className="ds-item-title">
                    <span className="ds-question-number">{index + 1}</span>
                    <InlineCode text={q.question} />
                  </h3>
                  <dl className="ds-question-body">
                    <dt>Evidence</dt>
                    <dd>
                      <Markdown markdown={q.evidenceMarkdown} currentPath={currentPath} />
                    </dd>
                    <dt>Decisive test</dt>
                    <dd>
                      <Markdown markdown={q.distinguishingMarkdown} currentPath={currentPath} />
                    </dd>
                  </dl>
                </li>
              ))}
            </ol>
          )}
        </section>
      ) : null}

      <section className="ds-section" aria-labelledby="ds-dimensions-title">
        <header className="ds-section-head">
          <h2 id="ds-dimensions-title">Dimensions</h2>
          <span>
            {dimensions.length === parsed.counts.total
              ? dimensions.length
              : `${dimensions.length} of ${parsed.counts.total}`}
          </span>
        </header>
        {dimensions.length === 0 ? (
          <p className="ds-empty">No dimensions match.</p>
        ) : (
          <ul className="ds-list">
            {dimensions.map((dim) => {
              const qualified = dim.statusRaw.includes('(') || dim.statusRaw.includes('/');
              return (
                <li key={dim.name} className="ds-item">
                  <div className="ds-item-head">
                    <h3 className="ds-item-title">
                      <InlineCode text={dim.name} />
                    </h3>
                    <span className="ds-statuses">
                      {dim.statuses.map((status) => (
                        <span key={status} className="ds-status" data-status={status}>
                          {STATUS_LABEL[status]}
                        </span>
                      ))}
                    </span>
                  </div>
                  {qualified ? (
                    <p className="ds-qualifier">{dim.statusRaw.replace(/`/g, '')}</p>
                  ) : null}
                  <Markdown markdown={dim.detailsMarkdown} currentPath={currentPath} />
                  {dim.experimentIds.length > 0 ? (
                    <p className="ds-experiments">
                      {dim.experimentIds.map((id) => (
                        <AppLink
                          key={id}
                          href={`/experiments/${encodeURIComponent(id)}`}
                          title={`Open experiment ${id}`}
                        >
                          {id.replace(/^20\d{2}-/, '')}
                        </AppLink>
                      ))}
                    </p>
                  ) : null}
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
}
