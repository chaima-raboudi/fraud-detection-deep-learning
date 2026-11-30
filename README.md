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
3. Dans le notebook, adapter le chemin :
   ```python
   df = pd.read_csv('data/creditcard.csv')
