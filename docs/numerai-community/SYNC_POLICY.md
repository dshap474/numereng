# Numerai docs sync policy

- Source: <https://github.com/numerai/docs.git>
- Official mirror: `docs/numerai/`
- Local collections: `docs/numerai-community/`
- Refresh: `uv run numereng docs sync numerai`
- Local receipt: `docs/.numerai-sync-meta.json` (gitignored)

`docs/numerai/` contains the complete upstream checkout except Git internals.
This includes community-authored pages published by the official docs repository.
Do not edit upstream pages in place or add local files to this directory.

Refresh skips identical files, replaces changed files atomically, and prunes files
absent upstream. It writes no local policy, ignore file, or receipt inside the
mirror. The receipt records the source revision and UTC sync time.

Local articles, Council material, and forum downloads belong in
`docs/numerai-community/`. Before the first refresh of an older checkout, the
command moves known legacy local paths there. It merges identical duplicates
and stops on conflicting content without overwriting either version.
Subsequent refreshes leave the separate collections untouched. Back up any other
local changes before refreshing. Forum scraping is a separate command.

The dashboard reads both directories and retains existing archive URLs. Upstream
navigation is unmodified. Numereng is community-built and is not affiliated with,
endorsed by, or supported by Numerai.
