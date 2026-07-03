import re

import emoji


NEGATIONS = {
    "pas",
    "ne",
    "not",
    "no",
    "never",
    "ni",
    "aucun",
    "aucune",
    "jamais",
    "rien",
    "sans",
}

ABBREVIATIONS = {
    "pb": "probleme",
    "probl": "probleme",
    "svp": "s il vous plait",
    "stp": "s il te plait",
    "bcp": "beaucoup",
    "tjrs": "toujours",
    "tjs": "toujours",
    "qd": "quand",
    "pk": "pourquoi",
    "pcq": "parce que",
    "ras": "rien a signaler",
    "hs": "hors service",
    "lol": "rire",
    "idk": "i do not know",
    "dont": "do not",
    "doesnt": "does not",
    "didnt": "did not",
    "isnt": "is not",
    "wasnt": "was not",
    "wont": "will not",
    "cant": "can not",
}


def expand_abbreviations(text):
    words = str(text).split()
    return " ".join(ABBREVIATIONS.get(word.lower(), word) for word in words)


def normalize_text(text):
    text = emoji.demojize(str(text), language="fr")
    text = text.replace(":", " ").replace("_", " ")
    text = expand_abbreviations(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_and_lemmatize(text, nlp_model):
    text = normalize_text(text)
    doc = nlp_model(text)
    tokens = []

    for token in doc:
        if not token.is_alpha or token.is_space or token.is_punct:
            continue
        if token.is_stop and token.text not in NEGATIONS:
            continue
        lemma = token.lemma_.strip().lower()
        if lemma:
            tokens.append(lemma)

    return " ".join(tokens)
