# Models for All: SIOP Machine Learning Competition

The model submitted by **Models for All** to the **2020–2021 Society for Industrial and Organizational Psychology (SIOP) Machine Learning Competition**.

The competition asked teams to select candidates while balancing predicted job performance, employee retention, and differences in selection rates between groups. This submission uses linear regression to predict several outcomes, combines those predictions into a single score, and selects the top half of candidates.

## Competition result

**Models For All finished in the top 10: 9th place on the private leaderboard, with a final score of 59.77.**

The result appears on slide 13, “Top Scores,” in the [organizers' competition overview and awards presentation](https://github.com/izk8/2021_SIOP_Machine_Learning_Winners/blob/main/2021%20SIOP%20ML%20Comp%20Deck.pdf#page=13).

For competition details, data documentation, and other teams' entries, see the [official competition archive](https://github.com/izk8/2021_SIOP_Machine_Learning_Winners).

## How the model works

The model combines predictions from several linear regressions:

1. Read the training data and replace missing values with zero.
2. Use the first 7,890 rows for the six performance outcomes, and the full training file for retention and the competition's `Protected_Group` variable.
3. Use the assessment and biographical columns as predictors, excluding the identifier, outcome columns, and final `split` column.
4. Fit each regression using an 80/20 train–test split with random seed 0.
5. Add the raw performance, retention, and group-status predictions into a total score.
6. Sort candidates by their total and select the top 50%.

The script then reports selection metrics for high performers, retained employees, and group representation. Its final combined metric weights performance and retention outcomes and subtracts a penalty for differences in group selection rates.

## What's in the repository?

| File | Purpose |
| --- | --- |
| [`model.py`](model.py) | Submitted regression-based model and local scoring script |
| [`train.csv`](train.csv) | Competition training data: 44,102 records and 130 columns |
| [`requirements.txt`](requirements.txt) | Dependency versions checked with the script |
| [`LICENSE`](LICENSE) | MIT license for the code |

The bundled CSV matches the [organizers' published training file](https://github.com/izk8/2021_SIOP_Machine_Learning_Winners/blob/main/data/train.csv) byte for byte.

## Run the model

The original script has been checked with **Python 3.11** and the dependency versions in `requirements.txt`.

From the repository directory:

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r requirements.txt
python model.py
```

Keep `train.csv` in the working directory. The script reads the data, fits the models, and prints its local selection metrics and combined score. Running it does not download data or submit predictions to the competition.

The output label `Final accuracy` refers to that combined local metric. The official private-leaderboard result is linked above.
