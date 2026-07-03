# Rapport Final - Fouille d'Opinions E-Commerce

Date de generation: 2026-06-21 20:10

## 1. Donnees
- Total avis analyses: 59999
- Francais: 30000
- Anglais: 29999

## 2. Distribution des Notes
- 1 etoile(s): 11884 avis
- 2 etoile(s): 11920 avis
- 3 etoile(s): 11872 avis
- 4 etoile(s): 12090 avis
- 5 etoile(s): 12233 avis

## 3. Segments Emotionnels
### Attente
- Volume: 24530 avis (40.9%)
- Note moyenne: 3.84/5
- Action marketing: Reengagement, clarification des promesses produit.

### Déception
- Volume: 24468 avis (40.8%)
- Note moyenne: 1.86/5
- Action marketing: Analyse qualite produit et suivi post-achat.

### Joie
- Volume: 7948 avis (13.2%)
- Note moyenne: 4.64/5
- Action marketing: Fidelisation, avis publics, parrainage et cross-selling.

### Colère
- Volume: 3053 avis (5.1%)
- Note moyenne: 1.38/5
- Action marketing: Priorite support client, remboursement ou geste commercial.

## 4. Modelisation et Explicabilite
Le projet compare une baseline TF-IDF a un LSTM sequence, puis genere une explication LIME.
- Courbes d'apprentissage: `visualisations/lstm_learning_curves.png`
- Matrice de confusion validation: `visualisations/lstm_confusion_matrix_validation.png`
- Matrice de confusion test: `visualisations/lstm_confusion_matrix_test.png`
- Evaluation clustering: `visualisations/clustering_evaluation.png`
- Interpretation clustering: `reports/cluster_interpretation.md`
- Nuages de mots par cluster: `visualisations/clusters/`
- Explication LIME: `visualisations/lime_explanation.html`

## 5. Note Methodologique
Les emotions sont des pseudo-labels construits par regles a partir des notes et mots-cles.
Pour annoncer 90% d'accuracy, il faut preciser que la mesure porte sur ces pseudo-labels.

## 6. Resume Technique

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