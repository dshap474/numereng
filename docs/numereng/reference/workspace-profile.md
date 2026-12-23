# Workspace paths

Runtime storage and research locations are resolved by `numereng.config.workspace`.
One runtime root holds experiments, datasets, runs, submissions, caches, scratch,
and SQLite. The research collection has its own configured root.

## Active profile

The profile in `src/numereng/config/workspace.json` shipped with this checkout is:

```json
{
  "store": {
    "root": ".numereng"
  },
  "research": {
    "root": ".numereng/notes",
    "current": "__RESEARCH_MEMORY__/CURRENT.md",
    "findings": "__RESEARCH_MEMORY__",
    "calibration": "__RESEARCH_MEMORY__/scoring",
    "ideas": "hypotheses",
    "projects": "research",
    "reports": "research/research-briefs"
  }
}
```

Paths are relative to the workspace. Fields within `research` are relative to that
collection's `root`. Partial profiles inherit the public defaults: runtime
`.numereng/`, research `.numereng/notes/`, and current findings under
`__RESEARCH_MEMORY__`. Unknown fields, absolute paths, and parent traversal are rejected.

## Resolve paths in code

```python
from numereng.config.workspace import resolve_research_paths, resolve_runtime_root

paths = resolve_research_paths(".")
print(resolve_runtime_root("."))
print(paths.root)
print(paths.current)
print(paths.findings)
print(paths.reports)
```

The dashboard, store tools, and research reader use the same profile. Existing
`/notes` routes stay stable even when research lives in a visible root collection.

Legacy `.numereng/...` paths recorded in configs and manifests are resolved through
this profile. Keep frozen evidence and its hashes intact; resolve recorded paths at
read time instead of rewriting the original receipts.

Application source is in `apps/api` and `apps/web`. The API facade and CLI share the
Python implementation under `src/numereng`. See the [project layout](../getting-started/project-layout.md)
and [runtime reference](runtime-artifacts.md).
