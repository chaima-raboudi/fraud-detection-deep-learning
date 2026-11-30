# Détection de fraude par carte bancaire — Deep Learning

Détection de transactions frauduleuses sur un jeu de données fortement déséquilibré (0,17 % de fraudes) via plusieurs approches de Machine Learning et de Deep Learning : régression logistique (baseline), MLP avec pondération des classes, MLP avec SMOTE, autoencodeur, et XGBoost (bonus).

---

## 🎯 Objectif

Comparer plusieurs approches de détection de fraude sur données fortement déséquilibrées, avec deux questions centrales :
1. **Quel apport le Deep Learning peut-il offrir par rapport à un baseline simple ?**
2. **Comment choisir un seuil de décision qui limite les fausses alertes tout en détectant un maximum de fraudes ?**

Le critère principal d'évaluation est l'**AUC-PR** (aire sous la courbe précision-rappel), plus adaptée que l'accuracy dans un contexte déséquilibré.

---

## 📊 Données

- **Source** : [Credit Card Fraud Detection — Kaggle / ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **284 807 transactions** sur 2 jours, dont **492 fraudes** (0,17 %)
- **31 colonnes** : `Time`, `V1`–`V28` (anonymisées par ACP), `Amount`, `Class` (cible)
- Aucune valeur manquante, 1 081 doublons conservés (justifié dans le rapport)

⚠️ **Le fichier `creditcard.csv` (~150 Mo) n'est pas versionné.** Pour reproduire :
1. Télécharger `creditcard.csv` sur [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (compte Kaggle requis)
2. Le placer dans `data/creditcard.csv`
3. Dans le notebook, adapter le chemin : `df = pd.read_csv('data/creditcard.csv')`

---

## 🧠 Approches comparées

| Modèle | Type | Technique clé |
|---|---|---|
| Régression logistique | Supervisé (baseline) | `class_weight="balanced"` |
| MLP (class_weight) | Supervisé (deep) | Dense 32 → Dropout → Dense 16 → Dense 1 |
| MLP (SMOTE) | Supervisé (deep) | Suréchantillonnage `imbalanced-learn` |
| Autoencodeur | Non supervisé | 30 → 14 → 7 → 14 → 30, entraîné sur normales uniquement |
| XGBoost (bonus) | Supervisé (arbres) | `scale_pos_weight` + early stopping |

**Protocole** :
- Split stratifié **train (64 %) / validation (16 %) / test (20 %)**
- Normalisation (`StandardScaler`) ajustée **uniquement sur train**
- SMOTE appliqué **uniquement sur train**
- Seuil de décision choisi **sur validation** (précision ≥ 80 %, sinon F1 max)
- Le **test** n'est utilisé qu'une seule fois, pour l'évaluation finale

---

## 📈 Résultats (jeu de test, 98 fraudes sur 56 962 transactions)

| Modèle | AUC-PR val | AUC-PR test | Précision | Rappel | TP | FN | FP |
|---|---|---|---|---|---|---|---|
| Régression logistique | 0,679 | 0,712 | 0,777 | 0,816 | 80 | 18 | 23 |
| **MLP (class_weight)** ⭐ | **0,745** | 0,755 | 0,709 | **0,847** | **83** | 15 | 34 |
| MLP (SMOTE) | 0,729 | **0,770** | 0,752 | 0,776 | 76 | 22 | 25 |
| Autoencodeur | 0,276 | 0,419 | 0,383 | 0,551 | 54 | 44 | 87 |
| XGBoost (bonus) | 0,729 | 0,714 | 0,762 | 0,816 | 80 | 18 | 25 |

**Modèle retenu** : MLP avec pondération des classes (meilleure AUC-PR de validation).
- Détecte **83 fraudes sur 98** (rappel 84,7 %)
- Génère **34 fausses alertes** (précision 70,9 %)
- Soit **0,41 fausse alerte par fraude détectée**
- **Gain vs baseline** : +6,6 pts AUC-PR en validation, +4,3 pts en test

### Questions du cahier des charges — réponses
- **Accuracy d'un modèle qui prédit « jamais de fraude »** : **99,83 %** (mais 0 fraude détectée — l'accuracy est trompeuse)
- **Combien de fausses alertes pour détecter une fraude de plus ?** : en comparant la LR (80 TP, 23 FP) au MLP (83 TP, 34 FP), **11/3 ≈ 3,67 fausses alertes supplémentaires par fraude détectée en plus**

---

## 🖼️ Figures clés

**Répartition des classes :**
![Répartition des classes](results/repartition_classes.png)

**Courbe d'apprentissage de l'autoencodeur :**
![Courbe d'apprentissage Autoencoder](results/courbe_apprentissage_autoencoder.png)

**Distribution des erreurs de reconstruction :**
![Distribution des erreurs](results/distribution_erreurs.png)

**Courbes précision-rappel :**
![Courbes PR](results/courbes_pr.png)

**Effet du seuil :**
![Effet du seuil](results/effet_seuil.png)

**Courbes PR avec XGBoost :**
![Courbes PR XGBoost](results/courbes_pr_xgboost.png)

---

## 🚀 Installation et lancement

### Prérequis
- Python 3.10+ et pip

### Installation
```bash
git clone https://github.com/chaima-raboudi/fraud-detection-deep-learning.git
cd fraud-detection-deep-learning
pip install -r requirements.txt
