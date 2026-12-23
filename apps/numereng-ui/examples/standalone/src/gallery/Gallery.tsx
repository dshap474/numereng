/**
 * Chart gallery: every numereng-ui chart with deterministic synthetic data, in fixed-width
 * cards, with a light/dark toggle and a phase filter. It is the long-term visual check
 * for the chart engine; `.dev/webgpu-port/screenshot.mjs` captures each card.
 *
 * USAGE:
 *   /gallery                         every chart, dark
 *   /gallery?scheme=light            light tokens
 *   /gallery?only=line-basic,sparkline
 *   /gallery?phase=1                 one port phase
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { PageHeader, PageShell, SegmentedControl } from 'numereng-ui';
import { useLayoutEffect, useState } from 'react';

import { type GalleryEntry, LINE_GALLERY } from './lineGallery';
import { OTHER_GALLERY } from './otherGallery';

// --------------------------------------------------------------------------- #
// Setup
// --------------------------------------------------------------------------- #

type Scheme = 'dark' | 'light';

export const GALLERY: readonly GalleryEntry[] = [...LINE_GALLERY, ...OTHER_GALLERY];

/** Card width the screenshots are taken at, so every capture has the same geometry. */
const CARD_WIDTH = 960;

const SCHEME_OPTIONS = [
  { value: 'dark' as const, label: 'Dark' },
  { value: 'light' as const, label: 'Light' },
];

function readScheme(): Scheme {
  return new URLSearchParams(window.location.search).get('scheme') === 'light' ? 'light' : 'dark';
}

function applyScheme(scheme: Scheme) {
  const root = document.documentElement;
  root.dataset.exampleScheme = scheme;
  root.style.colorScheme = scheme;
  window.dispatchEvent(new Event('qf:chart-theme-change'));
}

function visibleEntries(): readonly GalleryEntry[] {
  const params = new URLSearchParams(window.location.search);
  const only = params.get('only')?.split(',').filter(Boolean);
  const phase = params.get('phase');
  return GALLERY.filter(
    (entry) => (!only || only.includes(entry.id)) && (!phase || entry.phase === phase),
  );
}

// --------------------------------------------------------------------------- #
// Page
// --------------------------------------------------------------------------- #

export function Gallery() {
  const [scheme, setScheme] = useState<Scheme>(readScheme);
  const [entries] = useState(visibleEntries);
  useLayoutEffect(() => applyScheme(scheme), [scheme]);
  return (
    <PageShell>
      <PageHeader title="Chart gallery" subtitle={`${entries.length} charts`} />
      <SegmentedControl
        ariaLabel="Colour scheme"
        options={SCHEME_OPTIONS}
        value={scheme}
        onValueChange={setScheme}
      />
      {entries.map((entry) => (
        <div
          key={entry.id}
          data-gallery-item={entry.id}
          data-gallery-hover={entry.hover?.join(',')}
          style={{ width: CARD_WIDTH }}
        >
          <p className="text-fg-tertiary" style={{ fontSize: 12, marginBottom: 4 }}>
            {entry.phase} / {entry.id} / {entry.title}
          </p>
          {entry.render()}
        </div>
      ))}
    </PageShell>
  );
}
