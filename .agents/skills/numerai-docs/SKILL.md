---
name: numereng::numerai-docs
description: "Search, summarize, and sync the local Numerai docs mirror (docs/numerai/) and community/forum archive for v6 tournament, scoring, data, upload, and staking questions."
user-invocable: true
argument-hint: "<question | sync>"
---

# Numerai Docs (Search & Sync)

Use this skill to answer Numerai tournament/API/scoring questions from the local mirror or to refresh `docs/numerai/` from upstream.

## Source Hierarchy

1. **Official mirror (authoritative):** `docs/numerai/` (start with `docs/numerai/SUMMARY.md`, then `numerai-tournament/`, `numerai-signals/`, or `numerai-crypto/`).
2. **Community/forum archive (supporting context only — never official policy):** `docs/numerai-community/forum/INDEX.md`, `docs/numerai-community/community/`.

## Searching

Prefer targeted search over reading whole files:

```bash
grep -rniE "nbmc|nmmc|ncorr|jupiter|unity|v6|benchmark|upload|pickle|stake" docs/numerai/numerai-tournament
```

- Cite exact local paths and label each claim as `official docs` vs `forum/community`.
- Flag potential staleness when asked about fast-changing rules, live API fields, or current payouts.

## Syncing the Official Mirror

To refresh `docs/numerai/` from upstream while preserving `docs/numerai-community/`:

```bash
uv run numereng docs sync numerai
```

Then inspect `git status --short docs/numerai/`, check `docs/numerai/SUMMARY.md` for structural changes, commit explicit paths under `docs/numerai/`, and leave `docs/numerai-community/` untouched.
