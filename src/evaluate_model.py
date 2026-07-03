import pickle
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spacy
import tensorflow as tf
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import (
    CLASS_NAMES_FR,
    MAX_LEN,
    MODEL_FILE,
    RANDOM_STATE,
    RAW_DIR,
    REPORT_DIR,
    TEST_CONFUSION_MATRIX_FILE,
    TOKENIZER_FILE,
)
from emotion_rules import assign_emotion, explain_emotion_rule
from text_preprocessing import clean_and_lemmatize


def plot_confusion_matrix(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES_FR,
        yticklabels=CLASS_NAMES_FR,
    )
    plt.title("Matrice de confusion - Test reel")
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.tight_layout()
    plt.savefig(TEST_CONFUSION_MATRIX_FILE)
    plt.close()


def load_test_data(lang, sample_size=500):
    url = f"https://huggingface.co/datasets/mteb/amazon_reviews_multi/resolve/main/{lang}/test.jsonl"
    local_file = RAW_DIR / f"amazon_test_{lang}.jsonl"
    if not local_file.exists():
        urllib.request.urlretrieve(url, local_file)

    df = pd.read_json(local_file, lines=True)
    df = df.sample(n=min(sample_size, len(df)), random_state=RANDOM_STATE).reset_index(drop=True)
    df = df.rename(columns={"text": "review_body", "label": "stars"})
    df["stars"] = df["stars"] + 1
    df["langage"] = lang
    return df


def evaluate():
    model = tf.keras.models.load_model(MODEL_FILE)
    with open(TOKENIZER_FILE, "rb") as handle:
        tokenizer = pickle.load(handle)

    nlp_fr = spacy.load("fr_core_news_sm", disable=["ner", "parser"])
    nlp_en = spacy.load("en_core_web_sm", disable=["ner", "parser"])

    df = pd.concat([load_test_data("fr"), load_test_data("en")], ignore_index=True)
    mask_fr = df["langage"].eq("fr")
    df.loc[mask_fr, "cleaned_text"] = [
        clean_and_lemmatize(text, nlp_fr) for text in df.loc[mask_fr, "review_body"]
    ]
    df.loc[~mask_fr, "cleaned_text"] = [
        clean_and_lemmatize(text, nlp_en) for text in df.loc[~mask_fr, "review_body"]
    ]
    df["target"], df["emotion_name"] = zip(*df.apply(assign_emotion, axis=1))

    sequences = tokenizer.texts_to_sequences(df["cleaned_text"].astype(str).values)
    padded = pad_sequences(sequences, maxlen=MAX_LEN)
    probs = model.predict(padded, verbose=0)
    pred = np.argmax(probs, axis=1)

    acc = accuracy_score(df["target"], pred)
    macro_f1 = f1_score(df["target"], pred, average="macro")
    print(f"Accuracy test reel: {acc:.2%}")
    print(f"Macro-F1 test reel: {macro_f1:.3f}")
    print(classification_report(df["target"], pred, target_names=CLASS_NAMES_FR, zero_division=0))
    plot_confusion_matrix(df["target"], pred)

    df["predicted_label"] = pred
    df["predicted_emotion"] = [CLASS_NAMES_FR[i] for i in pred]
    df["predicted_confidence"] = probs.max(axis=1)
    df["true_emotion"] = df["emotion_name"]
    df["rule_reason"] = df.apply(explain_emotion_rule, axis=1)
    df["is_error"] = df["target"] != df["predicted_label"]

    errors = df[df["is_error"]].copy()
    errors_file = REPORT_DIR / "misclassified_reviews.csv"
    errors[
        [
            "id",
            "langage",
            "stars",
            "review_body",
            "cleaned_text",
            "true_emotion",
            "predicted_emotion",
            "predicted_confidence",
            "rule_reason",
        ]
    ].to_csv(errors_file, index=False)

    print(f"\nErrors: {len(errors)}/{len(df)}")
    print(f"Misclassified reviews saved to: {errors_file}")

    print("\nTop 10 confident wrong predictions:")
    cols = ["stars", "true_emotion", "predicted_emotion", "predicted_confidence", "review_body", "rule_reason"]
    for _, row in errors.sort_values("predicted_confidence", ascending=False).head(10)[cols].iterrows():
        print("\n---")
        print(f"stars={row['stars']} | true={row['true_emotion']} | pred={row['predicted_emotion']} | conf={row['predicted_confidence']:.2%}")
        print(f"review={str(row['review_body'])[:350]}")
        print(f"reason={row['rule_reason']}")


if __name__ == "__main__":
    evaluate()
