# One Prompt Generates 1,400 Features

- **Source:** [Numerai Engineering article](https://blog.numer.ai/one-prompt-generates-1-400-features/)
- **Published:** October 30, 2026
- **Saved:** November 2, 2026
- **Type:** Official Numerai blog; locally maintained summary.

## Summary

Unity's ticker identities allow historical features for each security. Numerai describes augmenting 1,040 inputs with 1,400 derived columns: four transformations applied to 350 selected features.

For each ticker and feature, calculate:

1. The current observation's percentile within a trailing year.
2. The difference between quarterly and annual moving averages (13 and 52 weeks).
3. Elapsed weeks after the maximum in the annual window.
4. Elapsed weeks after the most recent value change.

Use observations available by each date, preserve missing values for insufficient history, then cross-sectionally rank and discretize into five bins. Merge using `numerai_ticker` and `date`.

The reported LightGBM comparison covers 2019–2026: NCORR Sharpe was similar, while the augmented model improved NBMC. Numerai treats NBMC as an offline proxy for NMMC and suggests external information sources for further NCORR gains.

## Related material

- [Official example scripts](https://github.com/numerai/example-scripts) — repository linked by the article.
- [Tournament data](https://docs.numer.ai/numerai-tournament/data)
- [Scoring reference](https://docs.numer.ai/numerai-tournament/scoring)

This is source reference material. These reported results have not been reproduced in this workspace.
