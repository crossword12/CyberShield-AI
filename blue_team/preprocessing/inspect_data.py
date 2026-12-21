import pandas as pd

train = pd.read_csv("data/raw/UNSW_NB15_training-set.csv")
test = pd.read_csv("data/raw/UNSW_NB15_testing-set.csv")

print("=== DATASET UNSW-NB15 ===")
print("Entrainement :", train.shape)
print("Test :", test.shape)

print("\n=== COLONNES ===")
print(train.columns.tolist())

print("\n=== TYPES DE DONNEES ===")
print(train.dtypes.value_counts())

print("\n=== VALEURS MANQUANTES (TRAIN) ===")
print(train.isnull().sum().sum())

print("\n=== DOUBLONS (TRAIN) ===")
print(train.duplicated().sum())

print("\n=== DISTRIBUTION DES CLASSES (TRAIN) ===")
print(train["label"].value_counts())

print("\n=== CATEGORIES D'ATTAQUES (TRAIN) ===")
print(train["attack_cat"].value_counts())

print("\nColonnes identiques :", train.columns.equals(test.columns))
