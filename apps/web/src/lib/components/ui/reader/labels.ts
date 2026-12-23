/** Humanize research labels while preserving experiment identifiers. USAGE: researchLabel('DESIGN-SPACE.md'). */

// --------------------------------------------------------------------------- //
// Research display names
// --------------------------------------------------------------------------- //

const SPECIAL_LABELS: Record<string, string> = {
  'DESIGN-SPACE': 'Design Space',
  CURRENT: 'Current Frontier',
  'ideas-ledger': 'Ideas & Elimination',
  'closed-questions': 'Closed Questions',
  'partial-analyses': 'Tier-0 & Partial Analyses',
  'live-local-calibration': 'Live Calibration',
  v6: 'Unity v6',
  v5: 'Frozen v5 Archive',
  notes: 'Supporting Notes',
};

/** Pass `path` for documents so same-named findings carry their folder's name. */
export function researchLabel(label: string, path?: string | null): string {
  const stem = label.replace(/\.md$/i, '');
  if (stem in SPECIAL_LABELS) return SPECIAL_LABELS[stem];
  if (/^(README|INDEX)$/i.test(stem)) return 'Overview';
  if (stem.toUpperCase() === 'FINDINGS') {
    const folder = path?.split('/').at(-2);
    return folder ? `Findings · ${researchLabel(folder)}` : 'Findings';
  }
  if (/^\d{4}-\d{2}-\d{2}[_-]/.test(stem)) return stem;
  return stem
    .replace(/^__|__$/g, '')
    .replace(/[-_]+/g, ' ')
    .replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
}
