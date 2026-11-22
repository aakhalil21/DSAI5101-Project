# Results dashboard

`index.html` is a single, self-contained page with six tabs: Overview, Leading predictors, Q2: linked answers, Young adults, Stories and Models.

## How to open it

Double-click `index.html`. It opens in your browser. No install or server is needed. Fonts load from Google Fonts. When you are offline, the page falls back to system fonts and still works.

## How to edit it

Every number on the page is in the `DATA` block near the top of the `<script>`, marked `EDIT CONTENT HERE`. Change a number there and it updates everywhere on the page. Do not edit numbers anywhere else.

Where each part of `DATA` comes from:

| `DATA` field | Source |
| --- | --- |
| `tiles` (440,111 rows) | Training + validation row counts, plus the test count in the main README (308,080 + 66,016 + 66,015) |
| `tiles` (9.03%), `ageRates` | Training split (`data/processed/observed/training.csv`), heart disease rate overall and by age band |
| `tiles` (34 predictors) | 38 predictors minus ChestScan, PneumoVaxEver, height and weight (`results/modelling/frozen_settings.json`) |
| `tiles` (AP 0.361, baseline 0.090), `models`, `metrics`, `totalCases` | `results/modelling/validation_metrics_three_models.csv` |
| `thresholds` | `results/modelling/validation_metrics.csv` (default 0.5 and chosen threshold rows for logistic regression) |
| `importance` | `results/modelling/predictor_importance.csv`, logistic regression, seed 42 |
| `agreement` | `results/modelling/predictor_importance.csv`, rank 1–5 for each model |
| `oddsRatios` | `results/modelling/odds_ratios.csv` |
| `q2` links (Q2: linked answers tab) | `results/q2/q2_associations.csv`, top 5 per predictor (`top5`), `measure` and `score_train`; all 25 are `confirmed` on validation |
| `q2` profiles and text (Q2: linked answers tab) | `results/q2/q2_link_profiles.csv`, training split; "fair or poor health" is the sum of the Fair and Poor shares |
| `factors` (Young adults tab) | `results/stories/age_band_profiles.csv`: the 12 factors with `enough_cases` at 18–39 and the highest training `risk_ratio`. "People (18–39)" is `n_with`; the rates are `rate_with` and `rate_without` for 18–39 and 65+, and `rate_with_valid` for 18–39, as percentages to 3 decimals (shown to 1) |
| `sexUnder40` (Young adults tab) | `results/stories/sex_under40.csv`: the `(overall)` rows for women and men, and the 5 factors whose training risk ratio differs most between women and men (at least 10 cases in each sex) |
| `stories` (odds ratios) | `results/stories/age_interactions.csv`, Model B, `odds_ratio` for 18-39 and 65+ (training and validation) |
| `stories` (deep-dive pill and line) | `results/stories/deep_dives.csv`: training `verdict` per story; the line quotes the `adjusted` rows (Mantel–Haenszel risk ratio per splitting variable vs the crude 18–39 ratio). Holds = every adjusted ratio keeps at least 67% of the crude one; partly explained = below 67% but still above 1; validation confirms when its CIs stay above 1 and contain the training value |
| `stories` (Recommended), `candidates` | `results/stories/story_log.csv` (`risk_ratio`, `risk_ratio_valid`, `pct_points`, `verdict`); the recommended shortlist is listed in section 11.1 of `notebooks/06_age_interactions.ipynb` |

## Placeholders still to fill

- **Final test results** (Models tab): test-split metrics, once all choices are frozen.

## Note

The numbers are training and validation results. The test split is not shown yet. All findings are associations from a single survey. They do not show cause.
