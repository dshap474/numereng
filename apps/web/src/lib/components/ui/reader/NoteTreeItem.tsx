import { Button } from 'numereng-ui';
import { Fragment } from 'react';
import type { NumeraiDocNode } from '$lib/api/client';
import { parseStyle } from '$lib/react/view';
import { researchLabel } from './labels';
import SelfTree from './NoteTreeItem';

// --------------------------------------------------------------------------- //
// Tree properties and selection
// --------------------------------------------------------------------------- //

export default function NoteTreeItem(props: {
  item: NumeraiDocNode;
  depth?: number;
  selectedPath: string;
  expandedFolders: Set<string>;
  onToggleFolder: (folderKey: string) => void;
  onSelect: (path: string) => void;
  onPrefetch?: (path: string) => void;
  onCopy: (path: string) => void;
  copyStatus?: 'idle' | 'copied' | 'error';
  copiedPath?: string | null;
}) {
  function isSelected(path: string | null): boolean {
    return path === selectedPath;
  }
  // --------------------------------------------------------------------------- //
  // Tree properties and selection
  // --------------------------------------------------------------------------- //

  const {
    item,
    depth = 0,
    selectedPath,
    expandedFolders,
    onToggleFolder,
    onSelect,
    onPrefetch,
    onCopy,
    copyStatus = 'idle',
    copiedPath = null,
  } = props;
  return (
    <>
      {item.children ? (
        (() => {
          const folderKey = item.path ?? item.title;
          return (
            <div className="reader-folder-block">
              <Button
                variant="control"
                type="button"
                aria-expanded={expandedFolders.has(folderKey)}
                onClick={() => onToggleFolder(folderKey)}
                className="reader-folder-row"
                style={{
                  ...parseStyle(`padding-left: calc(0.8rem + ${depth} * 0.72rem)`),
                }}
              >
                <span className="reader-folder-title">{researchLabel(item.title)}</span>
                <svg
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth="2"
                  className={[`reader-chevron ${expandedFolders.has(folderKey) ? 'rotate-90' : ''}`]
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
              {expandedFolders.has(folderKey) ? (
                <ul className="mt-1 space-y-1">
                  {item.children.length
                    ? Array.from(item.children).map((child, __index) => (
                        <Fragment key={child.path || child.title}>
                          <li>
                            <SelfTree
                              item={child}
                              depth={depth + 1}
                              selectedPath={selectedPath}
                              expandedFolders={expandedFolders}
                              onToggleFolder={onToggleFolder}
                              onSelect={onSelect}
                              onPrefetch={onPrefetch}
                              onCopy={onCopy}
                              copyStatus={copyStatus}
                              copiedPath={copiedPath}
                            ></SelfTree>
                          </li>
                        </Fragment>
                      ))
                    : null}
                </ul>
              ) : null}
            </div>
          );
        })()
      ) : item.path ? (
        <div
          className={[`reader-note-row ${isSelected(item.path) ? 'reader-note-row-active' : ''}`]
            .filter(Boolean)
            .join(' ')}
        >
          <Button
            variant="control"
            type="button"
            aria-current={isSelected(item.path) ? 'page' : undefined}
            onPointerEnter={() => onPrefetch?.(item.path!)}
            onFocus={() => onPrefetch?.(item.path!)}
            onClick={() => onSelect(item.path!)}
            className="reader-note-select"
            style={{
              ...parseStyle(`padding-left: calc(0.8rem + ${depth} * 0.72rem)`),
            }}
          >
            <div className="reader-note-title">{researchLabel(item.title, item.path)}</div>
          </Button>
          <Button
            variant="control"
            type="button"
            title="Copy note content"
            aria-label="Copy note content"
            onClick={(e) => {
              e.preventDefault();
              onCopy(item.path!);
            }}
            className={[
              `reader-note-copy ${copiedPath === item.path && copyStatus === 'copied' ? 'text-positive' : copiedPath === item.path && copyStatus === 'error' ? 'text-negative' : ''}`,
            ]
              .filter(Boolean)
              .join(' ')}
          >
            {copiedPath === item.path && copyStatus === 'copied' ? (
              <svg
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth="2"
                className="h-3.5 w-3.5"
              >
                <path strokeLinecap="round" strokeLinejoin="round" d="M4.5 12.75l6 6 9-13.5"></path>
              </svg>
            ) : copiedPath === item.path && copyStatus === 'error' ? (
              <svg
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth="2"
                className="h-3.5 w-3.5"
              >
                <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12"></path>
              </svg>
            ) : (
              <svg
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth="1.8"
                className="h-3.5 w-3.5"
              >
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1"
                ></path>
              </svg>
            )}
          </Button>
        </div>
      ) : null}
    </>
  );
}
