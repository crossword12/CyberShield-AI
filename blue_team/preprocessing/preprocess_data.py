import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")
test = pd.read_csv("data/processed/test_clean.csv")

def separate(df):
    X = df.drop(columns=["label"])
    X = X.replace([np.inf, -np.inf], np.nan)
    y = df["label"].to_numpy(dtype=np.int64)
    return X, y

X_train, y_train = separate(train)
X_val, y_val = separate(val)
X_test, y_test = separate(test)

categorical = ["proto", "service", "state"]
numerical = [c for c in X_train.columns if c not in categorical]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical),
    ("cat", categorical_pipeline, categorical)
])

# Ajustement uniquement sur le train
X_train_ready = preprocessor.fit_transform(X_train)
X_val_ready = preprocessor.transform(X_val)
X_test_ready = preprocessor.transform(X_test)

datasets = {
    "train": (X_train_ready, y_train),
    "validation": (X_val_ready, y_val),
    "test": (X_test_ready, y_test)
}

print("=== PRETRAITEMENT ===")
print("Variables numeriques :", len(numerical))
print("Variables categorielles :", len(categorical))

for name, (X, y) in datasets.items():
    X = X.astype(np.float32)
    assert np.isfinite(X).all()

    np.savez_compressed(
        f"data/processed/{name}.npz",
        X=X,
        y=y
    )

    print(name, ":", X.shape)

joblib.dump(preprocessor, "blue_team/models/preprocessor.joblib")

print("\nPretraitement sauvegarde avec succes.")
