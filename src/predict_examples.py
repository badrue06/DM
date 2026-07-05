import pickle
import sys
from pathlib import Path

import numpy as np
import spacy
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Ajouter le dossier src au chemin Python
sys.path.insert(0, str(Path(__file__).parent))

# Importer depuis src/config.py et src/text_preprocessing.py
from config import CLASS_NAMES_FR, MAX_LEN, MODEL_FILE, TOKENIZER_FILE
from text_preprocessing import clean_and_lemmatize


EXAMPLES = [
    "Ce produit est absolument fantastique, je le recommande vivement !",
    "La qualite est mediocre et l'article est arrive casse. Tres decu.",
    "Il est correct, fait le travail mais sans plus.",
    "Pire achat de ma vie, ne l'achetez pas, c'est une arnaque totale.",
    "Je suis tres heureux de cette commande, le service client est top.",
]


def predict_examples():
    if not MODEL_FILE.exists() or not TOKENIZER_FILE.exists():
        raise FileNotFoundError("Modele introuvable. Lance d'abord l'entrainement.")

    model = tf.keras.models.load_model(MODEL_FILE)
    with open(TOKENIZER_FILE, "rb") as handle:
        tokenizer = pickle.load(handle)

    nlp_fr = spacy.load("fr_core_news_sm", disable=["ner", "parser"])
    cleaned = [clean_and_lemmatize(text, nlp_fr) for text in EXAMPLES]
    padded = pad_sequences(tokenizer.texts_to_sequences(cleaned), maxlen=MAX_LEN)
    probs = model.predict(padded, verbose=0)
    preds = np.argmax(probs, axis=1)

    for text, clean, pred, prob in zip(EXAMPLES, cleaned, preds, probs):
        print(f"\nAvis: {text}")
        print(f"Nettoye: {clean}")
        print(f"Prediction: {CLASS_NAMES_FR[pred]} ({prob[pred]:.2%})")


if __name__ == "__main__":
    predict_examples()