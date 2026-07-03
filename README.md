# Sujet 2 - Fouille d'Opinions et Emotions E-Commerce

Projet Data Mining sur avis clients Amazon Reviews Multi. Le pipeline couvre:

- EDA et visualisations
- Pretraitement: abbreviations, emojis, negations, lemmatisation SpaCy
- Clustering non supervise TF-IDF + K-Means
- Pseudo-labellisation: colere, joie, deception, attente
- Classification sequence avec LSTM
- Evaluation en 3 niveaux:
  - clustering interne: silhouette, Davies-Bouldin;
  - classification externe: confusion matrix, macro-F1, courbes d'apprentissage;
  - alignement global: purete et adjusted rand index.
- Explicabilite LIME
- Rapport automatique pour le marketing

## Structure

```text
Projet/
  src/                 scripts et modules Python
  data/raw/            fichiers JSONL telecharges
  data/processed/      CSV generes par le pipeline
  models/              modele Keras, tokenizer, metadata
  visualisations/      graphiques et LIME
  reports/             rapports Markdown
  requirements.txt
```

## Installation

```bash
cd Projet
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download fr_core_news_sm
python -m spacy download en_core_web_sm
```

## Execution simple

Le plus simple est de lancer le pipeline interactif:

```bash
python src/run_pipeline.py
```

Le script verifie automatiquement les fichiers deja generes. Si le modele existe deja,
il demande dans le terminal si tu veux le reentrainer ou seulement le tester.

Les principaux artefacts generes sont:

- `visualisations/clustering_evaluation.png`
- `visualisations/lstm_learning_curves.png`
- `visualisations/lstm_confusion_matrix_validation.png`
- `visualisations/lstm_confusion_matrix_test.png`
- `reports/clustering_metrics.json`
- `reports/alignment_metrics.json`

## Execution manuelle

Lancer les phases dans cet ordre:

```bash
python src/eda.py
python src/preprocess_data.py
python src/cluster_reviews.py
python src/label_emotions.py
python src/train_model.py
python src/generate_report.py
python src/predict_examples.py
python src/evaluate_model.py
```

## Note sur l'accuracy

Les emotions sont des pseudo-labels construits avec les notes et quelques mots-cles. Il est donc possible d'obtenir une bonne accuracy sur ces labels, mais il faut l'annoncer comme une performance sur pseudo-labels, pas comme une validation humaine des emotions.

Pour un rendu plus academique, structure le rapport en 3 niveaux:

1. Niveau 1: evaluation interne du clustering avec silhouette et Davies-Bouldin.
2. Niveau 2: evaluation externe du LSTM avec matrice de confusion, macro-F1, et learning curves.
3. Niveau 3: alignement entre clusters et emotions avec purete et adjusted rand index.

Pour viser 90%, il faut surtout:

- augmenter la taille d'entrainement;
- garder les classes equilibrees;
- enrichir les regles de pseudo-labels;
- tester TF-IDF + Logistic Regression, souvent plus fort que LSTM sur ce type de texte court;
- ne pas utiliser `stars` comme feature du modele final, sinon la metrique est artificielle.
