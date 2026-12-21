import pandas as pd

train = pd.read_csv("data/raw/UNSW_NB15_training-set.csv")
test = pd.read_csv("data/raw/UNSW_NB15_testing-set.csv")

print("=== AVANT NETTOYAGE ===")
print("Train :", train.shape)
print("Test  :", test.shape)

# Supprimer les variables non utilisables
train = train.drop(columns=["id", "attack_cat"])
test = test.drop(columns=["id", "attack_cat"])

features = [col for col in train.columns if col != "label"]

# Supprimer les doublons exacts
train = train.drop_duplicates().reset_index(drop=True)
test = test.drop_duplicates().reset_index(drop=True)

# Reperer les observations d'entrainement contradictoires
train_hash = pd.util.hash_pandas_object(
    train[features], index=False
)

conflicts = train.groupby(train_hash)["label"].nunique()
ambiguous = conflicts[conflicts > 1].index

print("Observations train ambigues :",
      train_hash.isin(ambiguous).sum())

train = train.loc[
    ~train_hash.isin(ambiguous)
].reset_index(drop=True)

# Supprimer les chevauchements entre train et test
train_hash = pd.util.hash_pandas_object(
    train[features], index=False
)

test_hash = pd.util.hash_pandas_object(
    test[features], index=False
)

overlap = train_hash.isin(test_hash)

print("Chevauchements supprimes :", overlap.sum())

train = train.loc[~overlap].reset_index(drop=True)

# Sauvegarder les fichiers nettoyes
train.to_csv("data/processed/train_clean.csv", index=False)
test.to_csv("data/processed/test_clean.csv", index=False)

print("\n=== APRES NETTOYAGE ===")
print("Train :", train.shape)
print("Test  :", test.shape)
print("Variables explicatives :", len(features))

print("\nClasses train :")
print(train["label"].value_counts())

print("\nNettoyage termine avec succes.")
