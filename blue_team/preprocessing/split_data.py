import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("data/processed/train_clean.csv")
test = pd.read_csv("data/processed/test_clean.csv")

train, validation = train_test_split(
    data,
    test_size=0.20,
    random_state=42,
    stratify=data["label"]
)

features = [col for col in data.columns if col != "label"]

# Verifier l'absence de chevauchement
hashes = [
    set(pd.util.hash_pandas_object(df[features], index=False))
    for df in [train, validation, test]
]

assert hashes[0].isdisjoint(hashes[1])
assert hashes[0].isdisjoint(hashes[2])
assert hashes[1].isdisjoint(hashes[2])

train.to_csv("data/processed/train.csv", index=False)
validation.to_csv("data/processed/validation.csv", index=False)

print("=== SEPARATION DES DONNEES ===")
print("Train :", train.shape)
print("Validation :", validation.shape)
print("Test :", test.shape)

print("\nClasses train :")
print(train["label"].value_counts())

print("\nClasses validation :")
print(validation["label"].value_counts())

print("\nAucun chevauchement detecte.")
