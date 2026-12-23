/**
 * Portable diagram chart module: Mermaid text rendered in the browser (themed from chart tokens)
 * and pre-rendered SVG diagrams (e.g. D2 ELK exports). SVG only; no WebGPU.
 * USAGE: import { MermaidDiagram, SvgDiagram } from 'numereng-ui/charts/diagram';
 */

// --------------------------------------------------------------------------- #
// Public API
// --------------------------------------------------------------------------- #

export { MermaidDiagram, type MermaidDiagramProps } from './MermaidDiagram';
export { SvgDiagram, type SvgDiagramProps } from './SvgDiagram';
