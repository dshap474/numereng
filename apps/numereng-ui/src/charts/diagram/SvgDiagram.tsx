/**
 * Pre-rendered SVG diagram (e.g. ELK-routed D2 export) framed with the same fit modes
 * as `MermaidDiagram`: `fit="width"` scales down to the container; `fit="natural"` renders
 * at intrinsic pixel dimensions inside a scroll area.
 *
 * USAGE:
 *   import { SvgDiagram } from 'numereng-ui/charts/diagram';
 *   <SvgDiagram label="Strategy pipeline" src={pipelineUrl} fit="width" />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { cn } from '../../lib/cn';

import './MermaidDiagram.css';

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export interface SvgDiagramProps {
  /** Bundled or static URL of the pre-rendered SVG diagram. */
  src: string;
  /** Accessible name of the diagram. */
  label: string;
  fit?: 'width' | 'natural';
  className?: string;
}

export function SvgDiagram({ src, label, fit = 'width', className }: SvgDiagramProps) {
  return (
    <figure className={cn('numereng-diagram', className)} data-fit={fit} aria-label={label}>
      <div className="numereng-diagram-canvas">
        <img src={src} alt={label} decoding="async" />
      </div>
    </figure>
  );
}
