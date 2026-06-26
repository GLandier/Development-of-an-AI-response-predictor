# Suivi d'avancement du projet

Dernière mise à jour : 25 mai 2026  
Branche actuelle : `algos`  
Notebook principal : `Projet_AGA.ipynb`

## Objectif du projet

Le projet analyse un dataset de clients.

Objectifs principaux :

- nettoyer et comprendre les données ;
- prédire la réponse à une campagne marketing ;
- segmenter les clients ;
- comparer plusieurs modèles ;
- préparer un rendu final en HTML.

## Fichiers importants

- `Projet_AGA.ipynb` : notebook principal du projet.
- `README.md` : explication pédagogique du dataset et du code.
- `data/dataset_client.csv` : dataset client.
- `data/info_client.pdf` : description du dataset.
- `Projet fondement de lIA2025-2026.pdf` : sujet du projet.
- `modele_final.pkl` : pipeline Stacking sauvegardé avec joblib (généré à l'exécution).

## Ce qui est fait

### 1. Chargement du dataset

Le CSV est bien chargé avec `sep="\t"`.

Le fichier avait un format spécial : chaque ligne était entourée de guillemets.

Le notebook retire ces guillemets avant de lire les données.

### 2. Analyse rapide du dataset

- `shape`, `info`, valeurs manquantes, doublons, valeurs uniques
- répartition de `Response`, `Education`, `Marital_Status`

Constats importants :

- dataset initial : `2240` lignes et `29` colonnes
- `Response = 1` est minoritaire (14.91%)
- `Z_CostContact` et `Z_Revenue` sont constantes
- `YOLO`, `Absurd`, `Alone` sont des valeurs rares dans `Marital_Status`

### 3. Nettoyage

- copie de `data` vers `df`
- suppression des doublons
- conversion de `Dt_Customer` en date
- remplacement de `YOLO`, `Absurd`, `Alone` par `Autre`
- création de `Age`
- suppression des âges supérieurs à 100
- suppression du revenu extrême `666666`
- suppression de `ID`, `Z_CostContact`, `Z_Revenue`
- suppression simple des lignes avec valeurs manquantes

Après nettoyage : `2209` clients.

### 4. Variables créées

- `Age`
- `Enfants_total`
- `Depenses_total`
- `Achats_total`
- `Campagnes_acceptees`
- `Anciennete_client`

### 5. Analyse descriptive

- statistiques simples
- comparaison selon `Response`
- comparaison `Education` / `Response`
- comparaison `Marital_Status` / `Response`
- corrélations avec `Response`

### 6. Visualisations

- histogramme des revenus
- histogramme des dépenses totales
- boxplot des dépenses selon `Response`
- graphique `Education` / `Response`
- heatmap de corrélation

### 7. Pipeline de preprocessing

Pipeline sklearn complet :

- `SimpleImputer` pour les valeurs manquantes
- `StandardScaler` pour les variables numériques
- `OrdinalEncoder` pour `Education`
- `OneHotEncoder` pour `Marital_Status`
- `ColumnTransformer` pour appliquer chaque traitement aux bonnes colonnes

### 8. Classification sur `Response`

Modèles testés : Logistic Regression, KNN, Random Forest, SVM.

| Modèle | Accuracy | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| SVM | 0.855 | 0.791 | 0.624 | 0.906 |
| Logistic Regression | 0.844 | 0.836 | 0.619 | 0.912 |
| KNN | 0.864 | 0.343 | 0.434 | 0.744 |
| Random Forest | 0.882 | 0.254 | 0.395 | 0.877 |

### 9. Matrices de confusion et courbes ROC

Ajoutées pour SVM et Logistic Regression.

### 10. Clustering K-Means

- méthode du coude + score de silhouette → `k = 4`
- visualisation PCA
- analyse du taux de réponse par cluster
- 4 profils identifiés : clients premium, clients moyens actifs, familles modestes, clients moins réactifs

### 11. Régression logistique sur `Income_high`

- `Income` transformé en variable binaire (seuil = médiane)
- Accuracy : 0.9118 | ROC-AUC : 0.9734
- GridSearchCV : meilleurs params `C=1, penalty=l2, solver=liblinear`
- Importance des variables (coefficients)

### 12. Régression numérique sur `Income`

- cible : `Income` comme valeur numérique continue
- modèles testés : Linear Regression, Ridge, KNN Regressor, Random Forest Regressor
- métriques : RMSE, MAE, R²
- graphique valeurs réelles vs prédites pour le meilleur modèle

### 13. Clustering hiérarchique (HCA)

- méthode Ward sur les mêmes variables que K-Means
- dendrogramme sur un échantillon de 200 clients
- coupure à `k = 4` pour rester cohérent avec K-Means
- tableau croisé K-Means vs HCA pour comparer les segments

### 14. Optimisation, Voting et Stacking sur `Response`

- GridSearchCV sur Logistic Regression (param `C`, `solver`, `penalty`)
- VotingClassifier soft (LR + SVM + RF)
- StackingClassifier (LR + SVM + RF, méta-modèle LR, cv=5)
- tableau récapitulatif comparant tous les modèles

### 15. Déploiement

- pipeline Stacking sauvegardé avec `joblib.dump`
- rechargement et vérification
- explication monitoring et réentraînement

### Conclusion générale

Ajoutée à la fin du notebook — résume les résultats et les enseignements du projet.

## Ce qui reste à faire

```
1. Exécuter le notebook de haut en bas (Kernel > Restart & Run All)
2. Vérifier qu'aucune cellule ne plante
3. Exporter en HTML : jupyter nbconvert --to html Projet_AGA.ipynb
4. Rendre le fichier HTML avant le mercredi 27 mai minuit
```

## Statut global

Le contenu du notebook est **complet**. Il couvre toutes les étapes du sujet :
nettoyage, EDA, visualisations, classification, clustering (K-Means + HCA),
régression numérique, GridSearch, Voting, Stacking, déploiement.

Il manque uniquement l'exécution finale et l'export HTML.
