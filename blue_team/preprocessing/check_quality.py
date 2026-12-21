import pandas as pd

train = pd.read_csv("data/raw/UNSW_NB15_training-set.csv")
test = pd.read_csv("data/raw/UNSW_NB15_testing-set.csv")

excluded = ["id", "attack_cat", "label"]

X_train = train.drop(columns=excluded)
X_test = test.drop(columns=excluded)

print("=== CONTROLE QUALITE ===")
print("Variables utilisables :", X_train.shape[1])
print("Doublons train :", X_train.duplicated().sum())
print("Doublons test :", X_test.duplicated().sum())

train_hash = pd.util.hash_pandas_object(X_train, index=False)
test_hash = pd.util.hash_pandas_object(X_test, index=False)

print("Observations train presentes dans test :",
      train_hash.isin(test_hash).sum())

print("Types identiques :", X_train.dtypes.equals(X_test.dtypes))
