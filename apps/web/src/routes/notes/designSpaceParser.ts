/** Parse DESIGN-SPACE.md markdown into structured dimensions and open questions. USAGE: parseDesignSpace(markdown). */

// --------------------------------------------------------------------------- //
// Types
// --------------------------------------------------------------------------- //

export type DimensionStatus = 'open' | 'locked' | 'closed';

export interface DesignSpaceDimension {
  name: string;
  statusRaw: string;
  statuses: DimensionStatus[];
  detailsMarkdown: string;
  experimentsRaw: string;
  experimentIds: string[];
}

export interface DesignSpaceQuestion {
  question: string;
  evidenceMarkdown: string;
  distinguishingMarkdown: string;
}

export interface ParsedDesignSpace {
  introMarkdown: string;
  dimensions: DesignSpaceDimension[];
  openQuestions: DesignSpaceQuestion[];
  byteSize: number;
  counts: {
    total: number;
    open: number;
    locked: number;
    closed: number;
  };
}

// --------------------------------------------------------------------------- //
// Markdown table parsing helpers
// --------------------------------------------------------------------------- //

const EXPERIMENT_ID_RE = /\b20\d{2}-\d{2}-\d{2}_[a-z0-9][a-z0-9_-]*/gi;

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  const cells: string[] = [];
  let current = '';
  let escaped = false;
  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (escaped) {
      current += ch;
      escaped = false;
      continue;
    }
    if (ch === '\\') {
      escaped = true;
      current += ch;
      continue;
    }
    if (ch === '|') {
      cells.push(current.trim());
      current = '';
      continue;
    }
    current += ch;
  }
  cells.push(current.trim());
  return cells;
}

function isSeparatorRow(line: string): boolean {
  const cells = splitTableRow(line);
  return cells.length > 0 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
}

function parseFirstTable(sectionLines: string[]): string[][] {
  const rows: string[][] = [];
  let inTable = false;
  let sawSeparator = false;
  for (const line of sectionLines) {
    const trimmed = line.trim();
    if (trimmed.startsWith('|') && trimmed.includes('|')) {
      if (!inTable) {
        inTable = true;
        continue; // skip header row
      }
      if (!sawSeparator && isSeparatorRow(trimmed)) {
        sawSeparator = true;
        continue;
      }
      if (sawSeparator) {
        rows.push(splitTableRow(trimmed));
      }
    } else if (inTable && sawSeparator) {
      break;
    }
  }
  return rows;
}

function extractStatuses(statusRaw: string): DimensionStatus[] {
  const lower = statusRaw.toLowerCase();
  const out: DimensionStatus[] = [];
  if (/\bopen\b/.test(lower)) out.push('open');
  if (/\blocked\b/.test(lower)) out.push('locked');
  if (/\bclosed\b/.test(lower)) out.push('closed');
  return out;
}

function extractExperimentIds(raw: string): string[] {
  const seen = new Set<string>();
  const matches = raw.match(EXPERIMENT_ID_RE) ?? [];
  for (const id of matches) {
    if (!seen.has(id)) seen.add(id);
  }
  return [...seen];
}

// --------------------------------------------------------------------------- //
// Entry point
// --------------------------------------------------------------------------- //

export function parseDesignSpace(markdown: string): ParsedDesignSpace | null {
  const lines = markdown.split(/\r?\n/);
  const introLines: string[] = [];
  const sections = new Map<string, string[]>();
  let currentHeading: string | null = null;

  for (const line of lines) {
    const h1 = /^#\s+/.test(line);
    if (h1 && currentHeading === null && introLines.length === 0) {
      continue;
    }
    const h2Match = line.match(/^##\s+(.+?)\s*$/);
    if (h2Match) {
      currentHeading = h2Match[1].trim().toLowerCase();
      if (!sections.has(currentHeading)) sections.set(currentHeading, []);
      continue;
    }
    if (currentHeading === null) {
      introLines.push(line);
    } else {
      sections.get(currentHeading)?.push(line);
    }
  }

  const dimLines = sections.get('dimensions') ?? [];
  const questionLines = sections.get('open questions') ?? [];
  const rawDimensions = parseFirstTable(dimLines);
  const rawQuestions = parseFirstTable(questionLines);

  if (rawDimensions.length === 0 && rawQuestions.length === 0) {
    return null;
  }

  const dimensions: DesignSpaceDimension[] = rawDimensions
    .filter((cells) => cells.length >= 3)
    .map((cells) => {
      const statusRaw = cells[1] ?? '';
      const experimentsRaw = cells[3] ?? '';
      return {
        name: cells[0] ?? '',
        statusRaw,
        statuses: extractStatuses(statusRaw),
        detailsMarkdown: cells[2] ?? '',
        experimentsRaw,
        experimentIds: extractExperimentIds(experimentsRaw),
      };
    });

  const openQuestions: DesignSpaceQuestion[] = rawQuestions
    .filter((cells) => cells.length >= 3)
    .map((cells) => ({
      question: cells[0] ?? '',
      evidenceMarkdown: cells[1] ?? '',
      distinguishingMarkdown: cells[2] ?? '',
    }));

  const byteSize = new TextEncoder().encode(markdown).length;

  return {
    introMarkdown: introLines.join('\n').trim(),
    dimensions,
    openQuestions,
    byteSize,
    counts: {
      total: dimensions.length,
      open: dimensions.filter((d) => d.statuses.includes('open')).length,
      locked: dimensions.filter((d) => d.statuses.includes('locked')).length,
      closed: dimensions.filter((d) => d.statuses.includes('closed')).length,
    },
  };
}
