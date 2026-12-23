/** Derive the Research sidebar model from the notes tree. USAGE: buildResearchIndex(filterNotesTree(raw)). */
import type { NumeraiDocNode, NumeraiDocTree } from '$lib/api/client';

// --------------------------------------------------------------------------- //
// Visible notes
// --------------------------------------------------------------------------- //
const HIDDEN_NOTE_STEMS = new Set(['CLAUDE', 'AGENTS', 'README', 'INDEX']);
const ACTIVE_CORE_ORDER = [
  'DESIGN-SPACE.md',
  'CURRENT.md',
  'ideas-ledger.md',
  'partial-analyses.md',
  'closed-questions.md',
  'calibration/live-local-calibration.md',
];

function isHiddenNoteFile(node: NumeraiDocNode): boolean {
  if (node.children && node.children.length > 0) return false;
  const name = node.path ? (node.path.split('/').pop() ?? node.path) : node.title;
  return HIDDEN_NOTE_STEMS.has(name.replace(/\.md$/i, '').toUpperCase());
}

function filterNoteNodes(nodes: NumeraiDocNode[]): NumeraiDocNode[] {
  const out: NumeraiDocNode[] = [];
  for (const node of nodes) {
    if (isHiddenNoteFile(node)) continue;
    if (node.children && node.children.length > 0) {
      const children = filterNoteNodes(node.children);
      if (children.length > 0) out.push({ ...node, children });
      continue;
    }
    out.push(node);
  }
  return out;
}

export function filterNotesTree(tree: NumeraiDocTree): NumeraiDocTree {
  return {
    current_path: tree.current_path ?? null,
    sections: tree.sections
      .map((section) => ({ ...section, items: filterNoteNodes(section.items) }))
      .filter((section) => section.items.length > 0),
  };
}

// --------------------------------------------------------------------------- //
// Active regime workbench + archive hierarchy
// --------------------------------------------------------------------------- //
export interface ResearchIndex {
  activeRegime: string;
  coreNotes: NumeraiDocNode[];
  topicNotes: NumeraiDocNode[];
  archiveSections: Array<{ heading: string; items: NumeraiDocNode[] }>;
  rootFiles: NumeraiDocNode[];
  defaultPath: string;
}

function flattenNodes(nodes: NumeraiDocNode[], out: NumeraiDocNode[] = []): NumeraiDocNode[] {
  for (const node of nodes) {
    if (node.children && node.children.length > 0) flattenNodes(node.children, out);
    else if (node.path) out.push(node);
  }
  return out;
}

function prunePinned(nodes: NumeraiDocNode[], pinned: Set<string>): NumeraiDocNode[] {
  const out: NumeraiDocNode[] = [];
  for (const node of nodes) {
    if (node.children && node.children.length > 0) {
      const children = prunePinned(node.children, pinned);
      if (children.length > 0) out.push({ ...node, children });
    } else if (node.path && !pinned.has(node.path)) {
      out.push(node);
    }
  }
  return out;
}

/** First note (by title) inside a folder path such as `v6/topics/`, for folder links. */
export function firstNoteInFolder(tree: NumeraiDocTree, folder: string): string | null {
  const prefix = folder.endsWith('/') ? folder : `${folder}/`;
  const notes = flattenNodes(tree.sections.flatMap((section) => section.items))
    .filter((node) => node.path?.startsWith(prefix))
    .sort((a, b) => a.title.localeCompare(b.title));
  return notes[0]?.path ?? null;
}

const indexes = new WeakMap<NumeraiDocTree, ResearchIndex>();

/** Memoized per tree object, so the cache, prefetch and page share one derivation. */
export function buildResearchIndex(tree: NumeraiDocTree): ResearchIndex {
  const cached = indexes.get(tree);
  if (cached) return cached;
  const allFiles = flattenNodes(tree.sections.flatMap((section) => section.items));
  const current = tree.current_path;
  const designSpace = allFiles.find((n) => n.path?.endsWith('/DESIGN-SPACE.md'))?.path;
  const activeRegime = current?.includes('/')
    ? current.split('/')[0]
    : designSpace
      ? designSpace.split('/')[0]
      : '';

  const coreNotes: NumeraiDocNode[] = [];
  const topicNotes: NumeraiDocNode[] = [];
  if (activeRegime) {
    const prefix = `${activeRegime}/`;
    const byRel = new Map<string, NumeraiDocNode>();
    for (const node of allFiles) {
      if (node.path?.startsWith(prefix)) byRel.set(node.path.slice(prefix.length), node);
    }
    for (const rel of ACTIVE_CORE_ORDER) {
      const match = byRel.get(rel);
      if (match) coreNotes.push(match);
    }
    // Include any additional top-level active regime markdown docs cleanly.
    for (const [rel, node] of byRel) {
      if (!rel.includes('/') && !ACTIVE_CORE_ORDER.includes(rel)) coreNotes.push(node);
    }
    const topicPrefix = `${activeRegime}/topics/`;
    topicNotes.push(...allFiles.filter((n) => n.path?.startsWith(topicPrefix)));
    topicNotes.sort((a, b) => a.title.localeCompare(b.title));
  }

  const pinned = new Set(
    [...coreNotes, ...topicNotes].map((n) => n.path).filter((p): p is string => Boolean(p)),
  );
  const folderSections = tree.sections.filter((s) => s.heading !== 'Notes');
  const apiRootItems = tree.sections.find((s) => s.heading === 'Notes')?.items ?? [];
  const baseSections =
    folderSections.length > 0
      ? folderSections
      : apiRootItems
          .filter((n) => n.children && n.children.length > 0)
          .map((n) => ({ heading: n.title, items: n.children ?? [] }));
  const archiveSections = baseSections
    .map((section) => ({ heading: section.heading, items: prunePinned(section.items, pinned) }))
    .filter((section) => section.items.length > 0)
    .sort((a, b) => {
      // Keep supporting notes above older frozen archives, or alphabetically.
      if (a.heading === 'v5' && b.heading !== 'v5') return 1;
      if (b.heading === 'v5' && a.heading !== 'v5') return -1;
      return a.heading.localeCompare(b.heading);
    });
  const roots = folderSections.length > 0 ? apiRootItems : apiRootItems.filter((n) => !n.children);
  const rootFiles = roots.filter((item) => !item.path || !pinned.has(item.path));

  const defaultNote =
    coreNotes.find((n) => n.path?.endsWith('/DESIGN-SPACE.md')) ??
    (current ? allFiles.find((n) => n.path === current) : undefined) ??
    allFiles.find((n) => n.path?.split('/').pop() === 'CURRENT.md') ??
    coreNotes[0];

  const index: ResearchIndex = {
    activeRegime,
    coreNotes,
    topicNotes,
    archiveSections,
    rootFiles,
    defaultPath: defaultNote?.path ?? '',
  };
  indexes.set(tree, index);
  return index;
}
