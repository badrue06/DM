import pandas as pd

from config import EMOTIONS_FILE, PREPROCESSED_FILE
from emotion_rules import assign_emotion


def label_emotions():
    df = pd.read_csv(PREPROCESSED_FILE).dropna(subset=["cleaned_text", "stars"]).copy()
    df["emotion_label"], df["emotion_name"] = zip(*df.apply(assign_emotion, axis=1))

    print("Distribution des pseudo-labels emotionnels:")
    print(df["emotion_name"].value_counts())
    print("\nNote: ces labels sont heuristiques, pas des annotations humaines.")

    df.to_csv(EMOTIONS_FILE, index=False)
    print(f"Labels sauvegardes: {EMOTIONS_FILE}")


if __name__ == "__main__":
    label_emotions()
