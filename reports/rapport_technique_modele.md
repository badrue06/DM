# Fiche Technique du Modele

## Contexte Methodologique
Le pipeline combine une étape non supervisee (TF-IDF + K-Means) et une étape supervisee (LSTM) pour l'analyse d'opinions.
Les labels emotionnels sont des pseudo-labels heuristiques bases sur les notes et mots-cles.

## Niveau 1 - Evaluation interne du clustering
- Silhouette finale (K=4): 0.053
- Davies-Bouldin final (K=4): 4.298
- Silhouette par K: 0.109, 0.089, 0.086, 0.062, 0.058, 0.063
- Davies-Bouldin par K: 2.874, 3.502, 3.514, 3.253, 3.881, 3.570
- Visualisation: `visualisations/clustering_evaluation.png`

## Niveau 2 - Evaluation externe du classifieur LSTM
- Baseline TF-IDF + Logistic Regression Accuracy: 75.59%
- Baseline TF-IDF + Logistic Regression Macro-F1: 0.762
- LSTM Validation Accuracy: 76.31%
- LSTM Validation Macro-F1: 0.774
- Meilleur Macro-F1 validation pendant l'entraînement: 0.774
- Courbes d'apprentissage: `visualisations/lstm_learning_curves.png`
- Matrice de confusion validation: `visualisations/lstm_confusion_matrix_validation.png`

### Detail par classe
- Colère: precision=0.78, recall=0.89, f1=0.83
- Déception: precision=0.78, recall=0.81, f1=0.80
- Attente: precision=0.79, recall=0.67, f1=0.73
- Joie: precision=0.65, recall=0.86, f1=0.74

## Niveau 3 - Alignement clustering vs classification
- Pureté (Purity): 0.503
- Adjusted Rand Index: 0.043
- Nombre d'echantillons relies: 59999
Emotions dominantes par cluster:
- Cluster 0: Attente (51.0%)
- Cluster 1: Attente (43.9%)
- Cluster 2: Déception (49.4%)
- Cluster 3: Déception (55.7%)

## Lecture Rapide
Une bonne evaluation ici repose surtout sur la combinaison de: silhouette/DBI pour le clustering, macro-F1 et matrice de confusion pour le LSTM, puis purity/ARI pour verifier si les clusters reflètent bien les emotions.