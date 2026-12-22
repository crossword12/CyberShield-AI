# CyberShield AI

## AI-Powered Red Team & Blue Team

Projet académique — EMSI  
5e année du cycle ingénieur — Intelligence artificielle et cybersécurité  
Année universitaire 2026-2027

## Présentation

CyberShield AI est un prototype de centre opérationnel de sécurité
(SOC) intégrant l'intelligence artificielle, la détection d'intrusions,
l'évaluation adversariale et l'orchestration de réponses simulées.

Le projet repose sur une collaboration entre une Red Team et une
Blue Team dans un environnement de laboratoire autorisé.

## Aperçu de CyberShield AI

![Tableau de bord CyberShield AI](screenshots/interface_vue_globale.png)

## Fonctionnalités

- Détection d'intrusions réseau par apprentissage automatique.
- Comparaison de plusieurs modèles de classification.
- Optimisation du Random Forest et du seuil de détection SOC.
- Analyse des traces Red Team : authentification et DNS.
- Assistant de classification Red Team.
- Évaluation de robustesse avant et après défense.
- Validation des entrées et évaluation avec ART.
- Apprentissage par renforcement avec Q-learning.
- Playbooks SOAR et validation humaine.
- Journal d'audit et export CSV.
- Tableau de bord interactif Streamlit.

## Technologies

- Python 3.11
- NumPy et Pandas
- Scikit-learn
- PyTorch
- TensorFlow (expérimentation Red Team)
- Adversarial Robustness Toolbox (ART)
- Streamlit et Altair
- Matplotlib
- SQLite
- Pytest

## Architecture du projet

    ai-red-blue-team/
    |-- blue_team/
    |   |-- preprocessing/
    |   |-- models/
    |   |-- evaluation/
    |   `-- reinforcement_learning/
    |-- red_team/
    |   |-- scenarios/
    |   |-- assistant/
    |   `-- tensorflow_demo/
    |-- dashboard/
    |-- data/
    |-- docs/
    |-- results/
    |   |-- figures/
    |   `-- metrics/
    |-- robustness/
    |-- screenshots/
    |-- soar/
    |-- tests/
    |-- requirements.txt
    `-- README.md

## Installation

Depuis la racine du projet :

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

L'environnement Blue Team a été validé sur macOS.
Les dépendances spécifiques à la Red Team sont disponibles dans
data/red_team/final_results/requirements_red.txt.

Une adaptation des dépendances peut être nécessaire selon le système.

## Données et modèles

Le projet utilise le dataset UNSW-NB15 ainsi que des traces
de laboratoire fournies par la Red Team.

Les données volumineuses et les modèles entraînés ne sont pas
versionnés dans Git. Ils doivent être fournis séparément ou
régénérés à partir des scripts d'entraînement.

Avant de lancer le tableau de bord complet, les données préparées,
les modèles sauvegardés et les fichiers de résultats doivent être
disponibles dans leurs répertoires respectifs.

## Lancement de l'application

    streamlit run dashboard/app.py

Adresse locale : http://localhost:8501

Le tableau de bord comporte six espaces :

1. Vue globale
2. Détection
3. Gestion des incidents
4. Modèles IA
5. Robustesse et apprentissage par renforcement
6. Journal d'audit

## Principaux résultats

### Détection réseau

Le modèle RF SOC atteint sur le jeu de test final :

- Accuracy : 79,67 %
- Précision : 64,54 %
- Rappel : 98,63 %
- F1-score : 78,03 %
- ROC-AUC : 0,9655

### Robustesse

L'évaluation finale porte sur 53 952 observations par scénario,
avec des perturbations contrôlées de 5 %, 10 % et 20 %
sur les variables sjit et djit.

- F1-score initial : 78,03 %
- F1-score protégé : 78,06 %
- Variation maximale des prédictions protégées : 0 %
- Couverture : 100 %

Sur la validation, les huit évaluations ART concordent
avec les prédictions scikit-learn.

### Apprentissage par renforcement

Après 20 000 épisodes d'entraînement en simulation :

- Récompense moyenne de la politique fixe : 1,287
- Récompense moyenne du Q-learning : 1,523
- Gain relatif : 18,34 %

## Tests unitaires

    python -m pytest -v

Résultat final : 35 tests réussis sur 35 (27 Blue Team et 8 Red Team).

Les tests couvrent les playbooks, la validation des entrées,
la gestion des événements DNS et le journal d'audit.

## Limites et cadre éthique

Le projet est destiné exclusivement à un environnement académique
et à des expérimentations autorisées.

Les réponses SOAR sont simulées et soumises à validation humaine.
Aucune action de blocage réel n'est exécutée.

La robustesse observée est limitée aux perturbations étudiées.
Elle ne constitue pas une garantie de résistance à toutes
les attaques adversariales.

Les résultats obtenus en laboratoire ne garantissent pas
des performances identiques dans un environnement de production.


## Reproductibilité des expérimentations

Les commandes suivantes sont à exécuter depuis la racine du dépôt,
dans un environnement Python 3.11 avec les dépendances installées.

### 1. Préparation des données UNSW-NB15

Récupérer les fichiers originaux UNSW-NB15 depuis leur source officielle
et les placer dans data/raw/ :

- UNSW_NB15_training-set.csv
- UNSW_NB15_testing-set.csv

```bash
mkdir -p data/raw data/processed

python blue_team/preprocessing/clean_data.py
python blue_team/preprocessing/split_data.py
python blue_team/preprocessing/preprocess_data.py
```

La séparation entraînement/validation est stratifiée,
avec une graine aléatoire fixée à 42.

### 2. Modèles Blue Team

Les modèles entraînés ne sont pas versionnés dans Git.
Ils peuvent être récupérés séparément auprès de l'équipe ou
régénérés avec les scripts disponibles dans blue_team/models/
et robustness/train_defended_rf.py.

Pour reproduire la démonstration avec les modèles originaux,
restaurer les artefacts dans blue_team/models/.

La version utilisée de scikit-learn est 1.9.1.

### 3. Assistant Red Team

Les traces synthétiques sont disponibles dans data/red_team/.

Les deux modèles de l'assistant peuvent être régénérés avec :

```bash
python red_team/assistant/train_models.py
```

Les modèles sont enregistrés dans red_team/assistant/models/.

### 4. Perturbations de validation

```bash
mkdir -p robustness/blue_team_reference/data/processed

cp data/processed/validation.csv robustness/blue_team_reference/data/processed/

python robustness/red_team/generate_perturbations.py

mkdir -p data/red_team/robustness

cp robustness/red_team/validation_variants/validation_*.csv data/red_team/robustness/
```

Les variantes sont générées avec une graine fixée à 42,
en préservant les étiquettes et les autres caractéristiques.

### 5. Validation du projet intégré

```bash
python -m pytest -v
```

Résultat constaté après intégration :

- Blue Team : 27/27
- Red Team : 8/8
- Total : 35/35

### 6. Lancement de la démonstration

```bash
streamlit run dashboard/app.py
```

Les réponses SOAR restent simulées et soumises à validation humaine.
