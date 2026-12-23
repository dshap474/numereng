# Numerai Operations

The `numerai` and `docs` command families cover local Numerai docs sync, dataset/model/round queries, and deterministic forum scraping.

## Official Numerai Docs Mirror

```bash
uv run numereng docs sync numerai
```

This mirrors the official Numerai docs into `docs/numerai/` in the current checkout.

- Source: [`github.com/numerai/docs`](https://github.com/numerai/docs), its default branch.
- Refreshes upstream pages and their `.gitbook/assets/` images. The GitHub mirror's
  revision is recorded explicitly; it may lag the hosted documentation site.
- Preserves `community/` and `forum/` in full, together with `SYNC_POLICY.md`,
  `.gitignore`, and local sync metadata. Local archive trees take precedence.
- Skips byte-identical files, atomically replaces changed files, and prunes removed
  upstream paths outside the preserved trees. Keep local research in those archives.
- The docs reader adds local community indexes and the generated forum navigation
  separately from upstream `SUMMARY.md`; refreshing keeps those collections visible.

See [SYNC_POLICY.md](../../numerai-community/SYNC_POLICY.md). Avoid editing mirrored upstream
pages by hand; `docs/.numerai-sync-meta.json` records the source revision and refresh time.

## Datasets

List available datasets:

```bash
uv run numereng numerai datasets list
```

Download one dataset file:

```bash
uv run numereng numerai datasets download \
  --filename v5.2/train.parquet
```

The default destination preserves the filename below the configured datasets root:
`.numereng/datasets/v5.2/train.parquet`. `--dest-path`, when supplied, names the complete
destination file, for example `.numereng/datasets/v5.2/train.parquet`.

Training also needs the version's feature metadata and validation inputs. Download
the other required files by their exact dataset names. Classic benchmark scoring
needs a configured [baseline](baselines.md); official benchmark-model files alone
do not create an active benchmark. Unity requires its matched neutralizer and
benchmark sidecars; see [Unity setup](../unity-readiness.md#scoring-without-training).

Use `--round` or `--tournament <classic|signals|crypto>` when needed.

## Models And Current Round

```bash
uv run numereng numerai models
uv run numereng numerai round current
```

These are useful before submissions and hosted model uploads.

## Forum Scraping

Incremental scrape:

```bash
uv run numereng numerai forum scrape
```

Full refresh:

```bash
uv run numereng numerai forum scrape --full
```

By default, numereng writes forum artifacts under `docs/numerai-community/forum/`.

## Read Next

- [Installation](../getting-started/installation.md)
- [Dataset Tools](dataset-tools.md)
- [Submissions](submission.md)
