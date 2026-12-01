# Détection de fraude par carte bancaire (MLP et autoencodeur)

Projet Deep Learning — MIT Nabeul, 2025–2026 · Réalisé par **Raboudi Chaima** · Encadré par **Dridi Amani**

## Objectif
Détecter les transactions frauduleuses (0,17 % des transactions) sans bloquer les clients honnêtes, en comparant l'apprentissage supervisé (MLP) et la détection d'anomalies (autoencodeur).
Le critère principal est l'**AUC-PR** : l'accuracy est trompeuse ici (un modèle qui répond toujours « normal » atteint 99,83 % sans détecter aucune fraude).

## Données
[Credit Card Fraud Detection — ULB / Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) : 284 807 transactions, dont 492 fraudes. Les variables `V1` à `V28` sont anonymisées par ACP ; seules `Time` et `Amount` sont lisibles.
Le fichier `creditcard.csv` (~150 Mo) n'est **pas** dans ce dépôt : voir `data/README.md`.

## Méthode
- Découpage stratifié : entraînement 64 %, validation 16 %, test 20 % ; `StandardScaler` ajusté sur l'entraînement uniquement.
- Modèles : régression logistique (référence), MLP avec pondération des classes, MLP avec SMOTE (appliqué sur l'entraînement uniquement), autoencodeur entraîné sur les transactions normales, XGBoost (bonus).
- Le seuil de décision est choisi sur la **validation** (meilleur rappel avec une précision d'au moins 80 %, sinon meilleur F1) puis appliqué au test. Le test ne sert jamais à choisir un modèle ni un seuil.

## Résultats (jeu de test, seuil choisi sur la validation)

| Modèle | AUC-PR | Précision | Rappel | Fraudes détectées (sur 98) | Fausses alertes |
|---|---|---|---|---|---|
| Régression logistique | 0,712 | 0,777 | 0,816 | 80 | 23 |
| **MLP (class_weight) — retenu** | **0,755** | 0,709 | **0,847** | **83** | 34 |
| MLP (SMOTE) | 0,770 | 0,752 | 0,776 | 76 | 25 |
| Autoencodeur | 0,419 | 0,383 | 0,551 | 54 | 87 |
| XGBoost (bonus) | 0,714 | 0,762 | 0,816 | 80 | 25 |

Le MLP avec pondération est retenu car il a la meilleure AUC-PR sur la **validation** (0,745). Il détecte 83 fraudes sur 98 pour 34 fausses alertes (0,41 fausse alerte par fraude détectée). Avec seulement 98 fraudes dans le test, des écarts de un à trois cas entre modèles ne sont pas significatifs.

![Courbes précision-rappel des 5 modèles](results/courbes_pr_xgboost.png)

## Installation et lancement

**Dans Google Colab (méthode utilisée dans le projet)**
1. Télécharger `creditcard.csv` depuis Kaggle et le placer dans Google Drive : `MyDrive/Projet_Fraude_Bancaire/creditcard.csv`.
2. Importer `notebooks/Detection_Fraude_Carte_Bancaire.ipynb` dans Colab.
3. Menu *Exécution → Redémarrer la session et tout exécuter* (autoriser l'accès à Drive). Les graines aléatoires sont fixées (42) : les résultats sont reproductibles.

**En local**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Detection_Fraude_Carte_Bancaire.ipynb
```
Dans le notebook, supprimer la cellule `drive.mount(...)` et remplacer le chemin du fichier CSV par le chemin local (`data/creditcard.csv`).

## Structure du dépôt
```
├── data/        instructions de téléchargement (le CSV n'est pas poussé)
├── notebooks/   notebook complet (exploration, modèles, comparaison, bonus)
├── results/     figures et tableaux de résultats
├── docs/        rapport (PDF)
├── README.md
└── requirements.txt
```

## Limites
Variables anonymisées, deux jours de transactions seulement, 1 081 doublons conservés (dont 19 fraudes), faible nombre de fraudes dans la validation (79) et le test (98), XGBoost non optimisé.

## 🚀 Installation et lancement

### Prérequis
- Python 3.10+ et pip

### Installation
```bash
git clone https://github.com/chaima-raboudi/fraud-detection-deep-learning.git
cd fraud-detection-deep-learning
pip install -r requirements.txt
