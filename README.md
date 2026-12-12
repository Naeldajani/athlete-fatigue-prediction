# Predicting athlete fatigue

Machine Learning project, Centrale Lyon, 2026. Nael El Dajani, Elliot Aimard Gaillot, Chloé Savy.

We predict the fatigue index (`fatigue_index`, from 15 to 270) of a football or basketball player at the end of a training session, from the measurements of that session. Sessions are split by athletes: athletes the model sees a lot, a bit, or never.

We compare a decision tree, a random forest, a linear regression and a Lasso. Final model: **Lasso**, R2 = 0.69 and RMSE = 14.3 on the test set, and still R2 = 0.66 on athletes never seen. Training load is by far the main driver of fatigue.

| Test group | R2 | RMSE |
|---|---|---|
| athletes seen a lot | 0.70 | 14.3 |
| athletes seen a bit | 0.68 | 13.2 |
| athletes never seen | 0.66 | 14.8 |

The athlete alone explains only about 2% of the fatigue: the model relies on the session, so it also works for a new player.

## Demo

The last cell of `2_Notebook_Regression.ipynb` opens a Gradio demo with two tabs:

- **Simulate a session**: choose the training and recovery values, get the predicted fatigue and a high injury risk alert.
- **Real athlete**: pick an athlete seen a lot, a bit or never, and compare the predicted fatigue with the real one on their test sessions.

## Files

- `data/multimodal_sports_injury_dataset_kaggle.csv`: the data (Kaggle)
- `functions.py`: the simple functions shared by the notebooks (load, fill missing values, prepare, split by athletes, scores)
- `1_Notebook_Preprocessing.ipynb`: data, missing values, choice of the target, correlations, split by athletes
- `2_Notebook_Regression.ipynb`: predicting the fatigue index (models, results by group of athletes, demo)
- `3_Notebook_Classification.ipynb`: predicting a high risk of injury (`injury_occurred` = 2 against 0 and 1) with SVC and logistic regression, and finding the fatigue threshold (≈ 77) from which the staff should take measures
- `pyproject.toml`, `uv.lock`: the Python environment (Python 3.12)
- `README.md`: this file

## Run

```sh
uv sync
uv run jupyter notebook   # open the notebooks in order: 1, 2, 3
```
