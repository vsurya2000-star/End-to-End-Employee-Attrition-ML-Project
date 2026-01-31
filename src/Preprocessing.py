# STEP 1 — preprocessing.py

import pandas as pd
from sklearn.model_selection import train_test_split

DROP_COLS = [
    "EmployeeNumber",
    "EmployeeCount",
    "StandardHours",
    "Over18"
]

def load_and_preprocess_data(DATA_PATH):
    df = pd.read_csv("HR-Employee-Attrition.csv")

    # drop useless columns
    df = df.drop(columns=DROP_COLS)

    # separate target
    X = df.drop("Attrition", axis=1)
    y = df["Attrition"]

    # categorical columns
    categorical_cols = X.select_dtypes(include="object").columns

    # one-hot encoding
    X_encoded = pd.get_dummies(
        X,
        columns=categorical_cols,
        drop_first=True
    )

    # train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test
