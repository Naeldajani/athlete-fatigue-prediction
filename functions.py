import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, root_mean_squared_error
from sklearn.model_selection import train_test_split


def load_data():
    df = pd.read_csv("data/multimodal_sports_injury_dataset_kaggle.csv")
    df = df[df["sport_type"].isin(["Soccer", "Basketball"])]
    return df.reset_index(drop=True)


def fill_missing(df):
    df = df.copy()
    for column in df.columns:
        if df[column].isna().sum() > 0:
            df[column] = df[column].fillna(df[column].median())
    return df


def prepare(rows, target="fatigue_index"):
    X = rows.drop(columns=["athlete_id", "session_id", "injury_occurred", target], errors="ignore")
    X["gender"] = (X["gender"] == "Male").astype(int)
    X["sport_type"] = (X["sport_type"] == "Soccer").astype(int)
    X["playing_surface"] = pd.Categorical(X["playing_surface"], categories=[0, 1, 2, 3, 4])
    return pd.get_dummies(X, columns=["playing_surface"], prefix="surface", drop_first=True, dtype=int)


def split_by_athletes(df):
    athletes = df["athlete_id"].unique()

    unseen = df[df["athlete_id"].isin(athletes[:5])]
    seen_a_bit = df[df["athlete_id"].isin(athletes[5:15])]
    seen_a_lot = df[df["athlete_id"].isin(athletes[15:])]

    lot_train, lot_test = train_test_split(seen_a_lot, test_size=0.15, random_state=42)

    bit_train, bit_rest = train_test_split(seen_a_bit, train_size=0.1, random_state=42)
    bit_test = bit_rest.sample(300, random_state=42)

    train_valid = pd.concat([lot_train, bit_train])
    train, valid = train_test_split(train_valid, test_size=0.25, random_state=42)

    tests = {"seen a lot": lot_test, "seen a bit": bit_test, "unseen": unseen}
    return train, valid, tests


def print_score(model, X_train, y_train, X_valid, y_valid):
    print("R2 train   :", round(model.score(X_train, y_train), 3))
    print("R2 valid   :", round(model.score(X_valid, y_valid), 3))
    print("RMSE valid :", round(root_mean_squared_error(y_valid, model.predict(X_valid)), 2))


def score_by_group(model, tests):
    for name, rows in tests.items():
        X, y = prepare(rows), rows["fatigue_index"]
        rmse = root_mean_squared_error(y, model.predict(X))
        print(f"{name:10s} | R2 = {model.score(X, y):.3f} | RMSE = {rmse:.2f} | {len(rows)} sessions")


def print_class_score(model, X, y):
    pred = model.predict(X)
    print("Balanced accuracy :", round(balanced_accuracy_score(y, pred), 3))
    print("Recall            :", round(recall_score(y, pred), 3), "(high risks found)")
    print("Precision         :", round(precision_score(y, pred), 3), "(alerts that are real high risks)")
    print("F1                :", round(f1_score(y, pred), 3))
