# Monitoring plan for the heart-disease model

Written 22 Nov 2026, before the test split was opened. This plan applies only if the model is used beyond this project. It covers Lecture 11, stage 9 (monitor and maintain).

**What is monitored:** the primary model (logistic regression, `models/logreg.joblib`) at its frozen threshold of 0.215. The same checks apply to the other saved models if one of them is used instead.

## 1. Check on new data before any real use

All of our data comes from one survey year (BRFSS 2022). Before the model is used for anything real, score it on BRFSS 2023 and later years and compare the results with the test results. A model can look good in the year it was built and fail somewhere else. The Epic sepsis model in Lecture 11 is the example: it was used in many hospitals before anyone checked it outside its development data, and it then caught far fewer cases than reported. No real use should start until this check passes.

## 2. Data drift: has the population changed?

For each new BRFSS year, compare these inputs with the training split. Use a histogram or bar chart for each one, plus a simple difference in shares:

| Input | What to compare | Alert limit |
| --- | --- | --- |
| Age mix | Share in each `AgeCategory` band | Any band's share moves by more than 3 percentage points |
| Smoking rate | Share of current smokers (every day + some days) | Moves by more than 2 points |
| General-health mix | Share in each `GeneralHealth` level | Any level moves by more than 3 points |
| Missing answers | Share missing for each of the 34 questions | Any question's missing share rises by more than 5 points, or a question goes missing completely |

An alert does not mean the model is wrong. It means the team should look at performance (section 4) before trusting the scores. The limits above are a starting point and should be agreed by the owner.

## 3. Concept drift: has the meaning changed?

- **Questionnaire changes.** BRFSS changes question wording, answer options and optional modules from year to year. Before scoring a new year, check that each of the 34 questions was asked in the same way. A changed question is treated as a new variable, not the old one.
- **Medical changes.** New diagnosis rules or treatments can change who reports heart attack or angina, and who reports conditions such as diabetes or kidney disease. The links the model learned can then weaken even if the inputs look the same.

## 4. Performance to track

Recompute these on every new survey year, at the frozen threshold:

- **Recall**: the share of people reporting heart disease that the model flags;
- **Precision**: the share of flagged people who report heart disease;
- **Average precision (AP)**: how well the model ranks people overall.

The true label is available because heart disease is self-reported in the same survey, so these can be computed right away. It is still a self-report, so it can contain the same errors as the inputs.

## 5. When to retrain

Retrain, or stop using the model until it has been reviewed, if any of these happens:

- AP falls more than an agreed amount below the test AP (suggested: 0.03);
- recall at the frozen threshold falls below an agreed floor (suggested: 0.40);
- any of the 34 questions is changed or dropped from the survey.

Retraining repeats the whole process (training, validation, a new untouched test set) and gets a new decision-log entry.

**Owner:** the project's **model owner** role (the team member responsible for the model) runs these checks for each new BRFSS year and decides whether to retrain. A **data steward** role checks the questionnaire changes in section 3.
