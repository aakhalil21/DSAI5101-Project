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
| `tiles` (AP 0.361, baseline 0.090), `models`, `metrics`, `totalCases` | `results/modelling/validation_metrics_three_models.csv`; the tile's AP is the primary model's (logistic regression) |
| `thresholds` | Logistic regression on the validation split at thresholds 0.50, 0.30, 0.2155 (chosen), 0.10 and 0.05: cases found and false alarms, accuracy, and the same counts per 1,000 respondents (as in Table IV of the final report); predict-no baseline from `validation_metrics_three_models.csv` |
| `importance` | `results/modelling/predictor_importance.csv`, logistic regression, seed 42 |
| `agreement` | `results/modelling/predictor_importance.csv`, rank 1–5 for each model |
| `oddsRatios` | `results/modelling/odds_ratios.csv`. These come from a **separate unpenalised logistic regression** with reference categories, fitted on the training split for interpretation (decision log 17 and 22). They are not the coefficients of the selected predictive pipeline (penalised, C = 0.1, standardised inputs) |
| `q2.*.cat` (Q2 tab, categorical links) | `results/q2/q2_associations.csv`: rows with `top5_categorical` = True (top 5 by Cramér's V per predictor, ranked by `rank_within_measure`), `score_train` |
| `q2.*.num` (Q2 tab, numeric links) | `results/q2/q2_associations.csv`: rows with `measure_group` = numeric (all 4 numeric candidates, ranked by eta, `rank_within_measure`), `score_train`. Shown in a separate block from the V links; the two measures are never on one sorted axis |
| `q2Meta` (Q2 tab) | `results/q2/q2_associations.csv`: `confirmed` counts over the 45 reported links (25 categorical, 20 numeric); `maxHalfWidth` is the largest distance from `score_train` to `ci_low_train` or `ci_high_train` |
| `q2` profiles and text (Q2 tab) | `results/q2/q2_link_profiles.csv`, training split; "fair or poor health" is the sum of the Fair and Poor shares |
| `factors` (Young adults tab) | `results/stories/age_band_profiles.csv`: the 12 factors with `enough_cases` at 18–39 and the highest training `risk_ratio`. "People (18–39)" is `n_with`; the rates are `rate_with` and `rate_without` for 18–39 and 65+, and `rate_with_valid` for 18–39, as percentages to 3 decimals (shown to 1) |
| `sexUnder40` (Young adults tab) | `results/stories/sex_under40.csv`: the `(overall)` rows for women and men, and the 5 factors whose training prevalence ratio (`risk_ratio`) differs most between women and men (at least 10 cases in each sex) |
| `stories` (odds ratios) | `results/stories/age_interactions.csv`, Model B, `odds_ratio` for 18-39 and 65+ (training and validation) |
| `stories` (deep-dive pill and line) | `results/stories/deep_dives.csv`: training `verdict` per story, quoted as is ("holds after adjustment", "weakened after adjusting for X"); the line quotes the `adjusted` rows (Mantel–Haenszel prevalence ratio per splitting variable vs the crude 18–39 ratio). Holds after adjustment = every adjusted ratio keeps at least 67% of the crude one; weakened = below 67% but still above 1; inconclusive = an adjusted interval includes 1. "Also observed in validation" = `validation_agrees` is yes (the validation CIs stay above 1 and contain the training value) |
| `stories` (Recommended), `candidates` | `results/stories/story_log.csv` (`risk_ratio`, `risk_ratio_valid`, `pct_points`, `verdict`); the recommended shortlist is listed in section 11.1 of `notebooks/06_age_interactions.ipynb` |
| `selection` (Models tab) | `results/modelling/validation_metrics_three_models.csv`, `average_precision` for gradient boosting and logistic regression; per-fold differences from `results/modelling/cv_training.csv`. The statement is decision log entry 21 as amended by entry 28 (the test split is used for logistic regression and the baseline only; gradient boosting and random forest stay on cross-validation and validation) |
| `cv` (Models tab) | `results/modelling/cv_training_summary.csv`, rows with `metric` = average_precision: `mean`, `sd`, `n_folds`, `min`, `max`; the last value is the validation AP from `validation_metrics_three_models.csv` |
| `deploy` (Models tab, "After deployment") | `docs/monitoring_plan.md`, summarised in 4 bullets |
| `test.metrics` (Models tab, "Final test results") | `results/test/test_metrics.csv`: for AP, ROC-AUC, precision, recall, F1 and accuracy, logistic regression's `test`, `test_ci_low`, `test_ci_high`, `validation`, `cv_min`, `cv_max`, and the baseline's `test` (95% bootstrap intervals, 2,000 resamples by duplicate group) |
| `test.apDiff` (Models tab) | `results/test/test_metrics.csv`, row `LR - baseline`, `average_precision`: `test`, `test_ci_low`, `test_ci_high` |
| `test.confusion` (Models tab) | `results/test/test_confusion.csv`, split = test, logistic regression: `cases`, `tp` (found), `fn` (missed), `alerts`, `fp` (false alarms), `fp + tn` (people without heart disease), `tn` |
| `test.subgroups` (Models tab) | `results/test/test_subgroups.csv`: `grouping`, `group`, `n`, `positives`, found = `recall` × `positives` (rounded), `recall` with its CI, `precision` |
| `ranks` (Leading predictors tab, "Validation rank" and "Test rank") | `results/test/test_importance.csv`: `validation_rank` and `test_rank` (logistic regression, permutation importance with the same settings on both splits) |
| `stories` (Stories tab, test pill and "Test check" line), `candidates` (Poor general health, "Test check" column) | `results/test/test_stories.csv`: `verdict` (replicates on test / does not replicate / too few cases on test, by the pre-registered criteria; the page shows "replicates on test" as "Met replication criteria on test"), `pr_18_39` with its CI, `young_cases_with`, the smallest `adj_*` ratio and its variable, and `pr_65plus` |

**`risk_ratio` columns hold prevalence ratios.** The data is cross-sectional (who reports heart disease now, not future risk), so every ratio of two rates in `results/stories/` is a prevalence ratio. The column names were kept so that nothing that reads them breaks. The same applies to `risk_ratio_valid`, `crude_rr` and `adjusted_rr`.

**Exploratory status.** The young-adult stories were found by searching many factors, and the validation split was used both to filter and to check them. The dashboard labels them "Exploratory". Only the test split is untouched.

## Test results

The Models tab shows the one-time test evaluation of logistic regression against the predict-no baseline (`notebooks/07_test_evaluation.ipynb`, plan in `results/test/preregistration.json`, decision log 28–30). Gradient boosting and random forest are not evaluated on test. The Stories tab shows which locked stories met our predefined replication criteria on test. The young-versus-older comparison uses point estimates of the two prevalence ratios; the difference between them was not formally tested.

## Note

Unless a panel says otherwise, the numbers are training or validation results. The one-time test results are on the Models tab (final test results) and the Stories tab (test check). All findings are associations from a single survey. They do not show cause. The full write-up is `reports/DSAI5101_Final_Report.pdf`.
