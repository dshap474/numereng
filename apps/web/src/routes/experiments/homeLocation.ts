// Remembers the experiments home query (version, tab) so detail pages can return to the same view.
let lastHomeSearch = '';

export function rememberExperimentsHome(search: string): void {
  lastHomeSearch = search;
}

export function experimentsHomeHref(): string {
  return `/experiments${lastHomeSearch}`;
}
