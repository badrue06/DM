# Rapport Final - Fouille d'Opinions E-Commerce

Date de generation: 2026-07-05 15:56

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
### Déception
- Volume: 24255 avis (40.4%)
- Note moyenne: 1.85/5
- Action marketing: Analyse qualite produit et suivi post-achat.

### Attente
- Volume: 22664 avis (37.8%)
- Note moyenne: 3.81/5
- Action marketing: Reengagement, clarification des promesses produit.

### Joie
- Volume: 9788 avis (16.3%)
- Note moyenne: 4.57/5
- Action marketing: Fidelisation, avis publics, parrainage et cross-selling.

### Colère
- Volume: 3292 avis (5.5%)
- Note moyenne: 1.49/5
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
- Silhouette finale (K=4): 0.049
- Davies-Bouldin final (K=4): 4.408
- Silhouette par K: 0.109, 0.075, 0.040, 0.043, 0.068, 0.059
- Davies-Bouldin par K: 2.869, 3.750, 4.821, 4.002, 3.218, 3.573
- Visualisation: `visualisations/clustering_evaluation.png`

## Niveau 2 - Evaluation externe du classifieur LSTM
- Baseline TF-IDF + Logistic Regression Accuracy: 75.76%
- Baseline TF-IDF + Logistic Regression Macro-F1: 0.770
- LSTM Validation Accuracy: 75.64%
- LSTM Validation Macro-F1: 0.773
- Meilleur Macro-F1 validation pendant l'entraînement: 0.773
- Courbes d'apprentissage: `visualisations/lstm_learning_curves.png`
- Matrice de confusion validation: `visualisations/lstm_confusion_matrix_validation.png`

### Detail par classe
- Colère: precision=0.75, recall=0.89, f1=0.81
- Déception: precision=0.79, recall=0.76, f1=0.77
- Attente: precision=0.71, recall=0.72, f1=0.71
- Joie: precision=0.79, recall=0.79, f1=0.79

## Niveau 3 - Alignement clustering vs classification
- Pureté (Purity): 0.414
- Adjusted Rand Index: 0.015
- Nombre d'echantillons relies: 59999
Emotions dominantes par cluster:
- Cluster 0: Déception (45.4%)
- Cluster 1: Attente (39.1%)
- Cluster 2: Déception (37.0%)
- Cluster 3: Déception (42.9%)

## Lecture Rapide
Une bonne evaluation ici repose surtout sur la combinaison de: silhouette/DBI pour le clustering, macro-F1 et matrice de confusion pour le LSTM, puis purity/ARI pour verifier si les clusters reflètent bien les emotions.