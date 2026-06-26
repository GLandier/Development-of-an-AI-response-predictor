# Projet IA - analyse client

Ce projet analyse un dataset de clients.

Le but est simple :

- comprendre les clients ;
- nettoyer les données ;
- créer quelques variables utiles ;
- faire une première analyse ;
- préparer la suite avec les modèles de machine learning.

## Dataset

Le fichier utilisé est :

```text
data/dataset_client.csv
```

Il contient `2240` clients et `29` colonnes.

Chaque ligne représente un client.

Les infos principales sont :

- `Year_Birth` : année de naissance ;
- `Education` : niveau d'étude ;
- `Marital_Status` : situation familiale ;
- `Income` : revenu ;
- `Kidhome` et `Teenhome` : enfants et ados à la maison ;
- `Dt_Customer` : date d'inscription ;
- `Recency` : jours depuis le dernier achat ;
- `MntWines`, `MntFruits`, etc. : dépenses par type de produit ;
- `NumWebPurchases`, `NumCatalogPurchases`, etc. : achats par canal ;
- `AcceptedCmp1` à `AcceptedCmp5` : anciennes campagnes acceptées ;
- `Response` : réponse à la dernière campagne.

`Response` est la cible pour la classification.

Le fichier est séparé avec des tabulations, donc on lit avec :

```python
sep="\t"
```

Il y a aussi un petit souci : chaque ligne est entourée de guillemets.

On enlève ces guillemets avant de lire le fichier.

## 1. Chargement des données

```python
import pandas as pd
```

Charge `pandas`.

On l'utilise pour lire et manipuler les données.

```python
import numpy as np
```

Charge `numpy`.

Il sert pour les calculs numériques.

```python
import matplotlib.pyplot as plt
```

Charge `matplotlib`.

Il sert à afficher les graphiques.

```python
import seaborn as sns
```

Charge `seaborn`.

Il sert à faire des graphiques plus simples et plus propres.

```python
import io
```

Charge `io`.

Il sert à lire du texte comme si c'était un fichier.

```python
sns.set_theme(style="whitegrid")
```

Définit le style des graphiques.

`whitegrid` ajoute une grille claire.

```python
chemin = "data/dataset_client.csv"
```

Stocke le chemin du dataset dans une variable.

C'est plus pratique que de répéter le chemin partout.

```python
with open(chemin, "r", encoding="utf-8") as fichier:
    texte = fichier.read()
```

Ouvre le fichier en lecture.

`encoding="utf-8"` évite les soucis d'accents.

`fichier.read()` lit tout le fichier.

Le contenu est stocké dans `texte`.

```python
texte = "\n".join(
    ligne[1:-1] if ligne.startswith('"') and ligne.endswith('"') else ligne
    for ligne in texte.splitlines()
)
```

Découpe le fichier ligne par ligne.

Si une ligne commence et finit par `"`, on enlève ces deux guillemets.

`ligne[1:-1]` garde tout sauf le premier et le dernier caractère.

`"\n".join(...)` reconstruit le fichier avec des retours à la ligne.

On fait ça car le CSV est mal emballé.

```python
data = pd.read_csv(io.StringIO(texte), sep="\t")
```

Lit le texte comme un CSV.

`io.StringIO(texte)` transforme le texte en faux fichier.

`sep="\t"` indique que les colonnes sont séparées par des tabulations.

Le résultat est stocké dans `data`.

```python
data.head()
```

Affiche les 5 premières lignes.

Ça permet de vérifier que le fichier est bien lu.

```python
data.shape
```

Affiche le nombre de lignes et de colonnes.

Ici, on attend environ `2240` lignes et `29` colonnes.

## 2. Petit tour du dataset

```python
data.info()
```

Affiche les colonnes, les types et les valeurs non nulles.

C'est utile pour voir les colonnes numériques et textuelles.

```python
data.isna().sum().sort_values(ascending=False)
```

Compte les valeurs manquantes par colonne.

`sort_values(ascending=False)` met les colonnes avec le plus de manquants en haut.

```python
data.duplicated().sum()
```

Compte les lignes doublons.

Si le résultat est `0`, il n'y a pas de doublon complet.

```python
data.nunique().sort_values()
```

Compte le nombre de valeurs différentes par colonne.

Ça aide à repérer les colonnes constantes.

Dans notre dataset, `Z_CostContact` et `Z_Revenue` sont constantes.

```python
data["Response"].value_counts(normalize=True).mul(100).round(2)
```

Calcule la proportion de chaque valeur de `Response`.

`normalize=True` donne des pourcentages.

`mul(100)` transforme en pourcentage.

`round(2)` garde 2 chiffres après la virgule.

On voit que la classe `1` est minoritaire.

```python
data["Education"].value_counts()
```

Compte les niveaux d'étude.

Ça permet de voir les catégories présentes.

```python
data["Marital_Status"].value_counts()
```

Compte les situations familiales.

Ça montre aussi les valeurs bizarres comme `YOLO`, `Absurd`, `Alone`.

## 3. Nettoyage simple

```python
df = data.copy()
```

Crée une copie de `data`.

On garde `data` intact.

On travaille sur `df`.

```python
df = df.drop_duplicates()
```

Supprime les doublons.

Même s'il n'y en a pas, c'est une étape propre.

```python
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
```

Transforme la date client en vraie date Python.

`dayfirst=True` veut dire que le jour est avant le mois.

```python
df["Marital_Status"] = df["Marital_Status"].replace({
    "YOLO": "Autre",
    "Absurd": "Autre",
    "Alone": "Autre"
})
```

Remplace les valeurs rares ou bizarres.

On les met dans une catégorie simple : `Autre`.

Ça évite d'avoir des catégories inutiles avec 2 ou 3 clients.

```python
df["Age"] = 2014 - df["Year_Birth"]
```

Crée l'âge du client.

On utilise `2014` car les dernières dates du dataset sont en 2014.

C'est plus parlant que l'année de naissance.

```python
df = df[df["Age"] <= 100]
```

Garde seulement les clients avec un âge réaliste.

Les âges au-dessus de 100 sont des valeurs aberrantes.

```python
df = df[df["Income"] < 200000]
```

Enlève le revenu énorme `666666`.

C'est un outlier très fort.

Il peut fausser les graphiques et les modèles.

```python
df = df.drop(columns=["ID", "Z_CostContact", "Z_Revenue"])
```

Supprime les colonnes inutiles.

`ID` est juste un identifiant.

`Z_CostContact` et `Z_Revenue` sont constantes.

Elles n'aident pas à analyser.

```python
df = df.dropna()
```

Supprime les lignes avec des valeurs manquantes.

Ici, il y en a très peu.

C'est donc acceptable pour une première analyse simple.

Pour les modèles, on pourra faire mieux avec un `SimpleImputer`.

```python
df.shape
```

Affiche la nouvelle taille du dataset après nettoyage.

```python
df.isna().sum().sum()
```

Compte toutes les valeurs manquantes restantes.

On veut obtenir `0`.

```python
df.describe().T
```

Affiche les statistiques des colonnes numériques.

`.T` transpose le tableau pour le rendre plus lisible.

## 4. Colonnes utiles

```python
colonnes_depenses = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds"
]
```

Crée la liste des colonnes de dépenses.

On les regroupe pour calculer une dépense totale.

```python
colonnes_achats = [
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases"
]
```

Crée la liste des colonnes d'achats.

On les regroupe pour calculer un nombre total d'achats.

```python
colonnes_campagnes = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5"
]
```

Crée la liste des anciennes campagnes.

On les regroupe pour savoir combien de campagnes un client a déjà acceptées.

```python
df["Enfants_total"] = df["Kidhome"] + df["Teenhome"]
```

Additionne les enfants et les ados à la maison.

Cette colonne résume la taille familiale.

```python
df["Depenses_total"] = df[colonnes_depenses].sum(axis=1)
```

Additionne toutes les dépenses produit par client.

`axis=1` veut dire qu'on somme sur les colonnes.

```python
df["Achats_total"] = df[colonnes_achats].sum(axis=1)
```

Additionne les achats par canal.

Ça donne une idée de l'activité globale du client.

```python
df["Campagnes_acceptees"] = df[colonnes_campagnes].sum(axis=1)
```

Compte le nombre d'anciennes campagnes acceptées.

Un client qui a déjà accepté peut répondre encore.

```python
df["Anciennete_client"] = (df["Dt_Customer"].max() - df["Dt_Customer"]).dt.days
```

Calcule depuis combien de jours le client est inscrit.

On prend la date la plus récente du dataset comme référence.

`.dt.days` transforme l'écart en nombre de jours.

```python
df[["Age", "Income", "Enfants_total", "Depenses_total", "Achats_total", "Campagnes_acceptees", "Anciennete_client"]].head()
```

Affiche les nouvelles colonnes.

Ça sert à vérifier que les calculs sont bons.

## 5. Analyse simple

```python
df[["Age", "Income", "Recency", "Enfants_total", "Depenses_total", "Achats_total", "NumWebVisitsMonth"]].describe().round(2)
```

Affiche les statistiques principales.

On regarde l'âge, le revenu, la récence, les enfants, les dépenses et les achats.

`round(2)` rend les nombres plus lisibles.

```python
df.groupby("Response")[["Income", "Age", "Recency", "Enfants_total", "Depenses_total", "Achats_total", "Campagnes_acceptees"]].mean().round(2)
```

Compare les moyennes selon `Response`.

Ça montre les différences entre clients qui répondent et clients qui ne répondent pas.

```python
pd.crosstab(df["Education"], df["Response"], normalize="index").mul(100).round(2)
```

Compare `Education` et `Response`.

`normalize="index"` calcule le pourcentage dans chaque niveau d'étude.

```python
pd.crosstab(df["Marital_Status"], df["Response"], normalize="index").mul(100).round(2)
```

Compare la situation familiale et la réponse.

Ça aide à voir quels profils répondent le plus.

```python
df.corr(numeric_only=True)["Response"].abs().sort_values(ascending=False).head(12)
```

Calcule les corrélations avec `Response`.

`abs()` ignore le sens positif ou négatif.

`sort_values(ascending=False)` met les plus fortes corrélations en haut.

`head(12)` garde les 12 premières.

## 6. Graphiques

```python
plt.figure(figsize=(8, 4))
```

Crée une figure de taille `8 x 4`.

```python
sns.histplot(df["Income"], bins=35, kde=True)
```

Affiche la distribution des revenus.

`bins=35` découpe les valeurs en 35 groupes.

`kde=True` ajoute une courbe de tendance.

```python
plt.title("Revenus des clients")
plt.xlabel("Revenu")
plt.ylabel("Nombre de clients")
plt.show()
```

Ajoute un titre.

Ajoute le nom de l'axe horizontal.

Ajoute le nom de l'axe vertical.

Affiche le graphique.

Le même principe est utilisé pour les autres graphiques.

```python
sns.histplot(df["Depenses_total"], bins=35, kde=True)
```

Affiche la distribution des dépenses totales.

On voit si la plupart des clients dépensent peu ou beaucoup.

```python
sns.boxplot(data=df, x="Response", y="Depenses_total")
```

Compare les dépenses selon la réponse.

C'est utile pour voir si les clients qui répondent dépensent plus.

```python
sns.countplot(data=df, x="Education", hue="Response", order=["Basic", "2n Cycle", "Graduation", "Master", "PhD"])
```

Compte les clients par niveau d'étude.

`hue="Response"` sépare les réponses `0` et `1`.

`order=...` impose un ordre logique aux niveaux d'étude.

```python
colonnes_corr = [
    "Income",
    "Age",
    "Recency",
    "Enfants_total",
    "Depenses_total",
    "Achats_total",
    "Campagnes_acceptees",
    "Response"
]
```

Choisit les colonnes pour la matrice de corrélation.

On garde seulement les variables importantes.

```python
sns.heatmap(df[colonnes_corr].corr(), annot=True, fmt=".2f", cmap="coolwarm")
```

Affiche une heatmap des corrélations.

`annot=True` écrit les valeurs dans les cases.

`fmt=".2f"` garde 2 chiffres après la virgule.

`cmap="coolwarm"` choisit les couleurs.

## 7. Pipeline de preprocessing

Cette partie prépare les données pour les futurs modèles.

Un modèle ne comprend pas directement les textes.

Il faut donc transformer les colonnes en nombres.

On traite aussi les valeurs manquantes et l'échelle des nombres.

```python
from sklearn.compose import ColumnTransformer
```

Charge `ColumnTransformer`.

Il sert à appliquer des traitements différents selon les colonnes.

```python
from sklearn.pipeline import Pipeline
```

Charge `Pipeline`.

Il sert à enchaîner plusieurs étapes.

Exemple : remplir les valeurs manquantes, puis normaliser.

```python
from sklearn.impute import SimpleImputer
```

Charge `SimpleImputer`.

Il sert à remplacer les valeurs manquantes.

```python
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
```

Charge les outils de transformation.

`StandardScaler` normalise les nombres.

`OrdinalEncoder` transforme une catégorie ordonnée en nombre.

`OneHotEncoder` transforme une catégorie sans ordre en plusieurs colonnes.

```python
X = df.drop(columns=["Response", "Dt_Customer"])
```

Crée les variables explicatives.

On enlève `Response` car c'est la cible.

On enlève `Dt_Customer` car les dates brutes ne passent pas directement dans ce pipeline.

```python
y = df["Response"]
```

Crée la cible.

Ici, on veut prédire si le client répond à la campagne.

```python
colonnes_ordinales = ["Education"]
```

Définit les colonnes avec un ordre logique.

`Education` a un ordre : `Basic`, `2n Cycle`, `Graduation`, `Master`, `PhD`.

```python
colonnes_nominales = ["Marital_Status"]
```

Définit les colonnes texte sans ordre.

`Marital_Status` n'a pas d'ordre naturel.

```python
colonnes_numeriques = X.drop(columns=colonnes_ordinales + colonnes_nominales).columns.tolist()
```

Récupère toutes les colonnes numériques.

On enlève les colonnes texte avant.

`.tolist()` transforme les noms en liste Python.

```python
ordre_education = [["Basic", "2n Cycle", "Graduation", "Master", "PhD"]]
```

Définit l'ordre des niveaux d'étude.

C'est important pour `OrdinalEncoder`.

```python
pipeline_numerique = Pipeline([
    ("imputation", SimpleImputer(strategy="median")),
    ("normalisation", StandardScaler())
])
```

Crée le pipeline pour les colonnes numériques.

`SimpleImputer(strategy="median")` remplace les valeurs manquantes par la médiane.

La médiane est robuste aux valeurs extrêmes.

`StandardScaler()` met les nombres sur une échelle comparable.

C'est utile pour les modèles comme KNN, SVM ou régression.

```python
pipeline_education = Pipeline([
    ("imputation", SimpleImputer(strategy="most_frequent")),
    ("ordinal", OrdinalEncoder(categories=ordre_education))
])
```

Crée le pipeline pour `Education`.

`most_frequent` remplace un manque par la valeur la plus fréquente.

`OrdinalEncoder` transforme les niveaux en nombres ordonnés.

Exemple : `Basic` devient plus petit que `PhD`.

```python
pipeline_marital = Pipeline([
    ("imputation", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
```

Crée le pipeline pour `Marital_Status`.

`OneHotEncoder` crée une colonne par catégorie.

Exemple : `Married`, `Single`, `Divorced`, etc.

`handle_unknown="ignore"` évite une erreur si une nouvelle catégorie arrive plus tard.

```python
preprocessing = ColumnTransformer([
    ("numerique", pipeline_numerique, colonnes_numeriques),
    ("education", pipeline_education, colonnes_ordinales),
    ("marital", pipeline_marital, colonnes_nominales)
])
```

Regroupe tous les traitements.

Les colonnes numériques vont dans `pipeline_numerique`.

`Education` va dans `pipeline_education`.

`Marital_Status` va dans `pipeline_marital`.

```python
X_prepare = preprocessing.fit_transform(X)
```

Applique le preprocessing sur `X`.

`fit` apprend les règles.

Exemple : médiane, moyenne, écart-type, catégories.

`transform` applique ces règles.

Le résultat est prêt pour les modèles.

```python
X_prepare.shape
```

Affiche la taille des données préparées.

Il peut y avoir plus de colonnes qu'avant.

C'est normal à cause du `OneHotEncoder`.

```python
noms_colonnes_preparees = preprocessing.get_feature_names_out()
```

Récupère les noms des colonnes après transformation.

C'est utile pour comprendre ce que le pipeline a créé.

```python
noms_colonnes_preparees[:20]
```

Affiche les 20 premières colonnes préparées.

Ça permet de vérifier que le preprocessing est propre.

## Ce qu'on observe

- Le dataset est assez propre.
- Il y a peu de valeurs manquantes.
- `Response` est déséquilibrée.
- Beaucoup plus de clients ont `Response = 0`.
- Les clients avec `Response = 1` dépensent plus en moyenne.
- Les anciennes campagnes acceptées sont liées à `Response`.
- Les revenus et les dépenses semblent importants.
- Les colonnes constantes ne servent à rien.
- Les outliers doivent être traités avant les modèles.

## Pourquoi ces choix

On calcule `Age` car c'est plus clair que `Year_Birth`.

On enlève les âges au-dessus de 100 car ils sont peu réalistes.

On enlève `Income = 666666` car il écrase les autres revenus.

On enlève `ID` car ce n'est pas une vraie information client.

On enlève les colonnes constantes car elles n'apprennent rien.

On regroupe les statuts bizarres dans `Autre` pour simplifier.

On crée des totaux pour avoir des variables plus faciles à analyser.

On garde `Response` car c'est la cible de classification.

## Suite du projet

La suite logique :

1. Faire un pipeline de preprocessing.
2. Encoder les colonnes texte.
3. Normaliser les colonnes numériques.
4. Faire une classification sur `Response`.
5. Faire une régression sur `Income`.
6. Faire un clustering client.
7. Optimiser les modèles avec `GridSearchCV`.
8. Tester `Voting` et `Stacking`.
9. Exporter le notebook final en HTML.
