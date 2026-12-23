# Numerai community archive

Locally maintained reference material lives here, separately from the complete
[official upstream mirror](../numerai/README.md).

- [Saved articles and community resources](community/content/README.md)
- [Council of Elders archive](community/numerai-council-of-elders/README.md)
- [Forum archive](forum/INDEX.md) (downloaded locally; not tracked)
- [Official docs sync policy](SYNC_POLICY.md)

The official upstream repository also publishes community-authored pages under
`community/` and `community-content/`. Those upstream pages remain in
`docs/numerai/`; this directory holds our own collections and summaries.
The `.gitbook` link reuses upstream images referenced by archived pages.

Refresh the official mirror with `uv run numereng docs sync numerai`. Collect
forum posts separately with `uv run numereng numerai forum scrape`, which writes
to `docs/numerai-community/forum/` by default.
