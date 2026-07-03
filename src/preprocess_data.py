import pandas as pd
import spacy

from config import PREPROCESSED_FILE, SAMPLE_FILE
from text_preprocessing import clean_and_lemmatize


def preprocess():
    print("Chargement des modeles SpaCy...")
    nlp_fr = spacy.load("fr_core_news_sm", disable=["ner", "parser"])
    nlp_en = spacy.load("en_core_web_sm", disable=["ner", "parser"])

    df = pd.read_csv(SAMPLE_FILE)
    df = df.dropna(subset=["review_body"]).copy()

    print(f"Pretraitement de {len(df)} avis...")
    mask_fr = df["langage"].eq("fr")
    df.loc[mask_fr, "cleaned_text"] = [
        clean_and_lemmatize(text, nlp_fr) for text in df.loc[mask_fr, "review_body"]
    ]
    df.loc[~mask_fr, "cleaned_text"] = [
        clean_and_lemmatize(text, nlp_en) for text in df.loc[~mask_fr, "review_body"]
    ]

    df = df.dropna(subset=["cleaned_text"])
    df = df[df["cleaned_text"].str.len() > 0]
    df.to_csv(PREPROCESSED_FILE, index=False)
    print(f"Donnees pretraitees sauvegardees: {PREPROCESSED_FILE}")


if __name__ == "__main__":
    preprocess()
