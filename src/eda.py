import urllib.request

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

from config import RAW_DIR, SAMPLE_FILE, VIS_DIR


plt.style.use("seaborn-v0_8-darkgrid")


def load_and_sample_data(lang, sample_size=30000):
    print(f"Chargement Amazon Reviews Multi ({lang})...")
    url = f"https://huggingface.co/datasets/mteb/amazon_reviews_multi/resolve/main/{lang}/train.jsonl"
    local_file = RAW_DIR / f"amazon_train_{lang}.jsonl"

    if not local_file.exists():
        print(f"Telechargement vers {local_file}...")
        urllib.request.urlretrieve(url, local_file)

    df = pd.read_json(local_file, lines=True)
    df = df.sample(n=min(sample_size, len(df)), random_state=42).reset_index(drop=True)
    df["langage"] = lang
    df = df.rename(columns={"text": "review_body", "label": "stars"})
    df["stars"] = df["stars"] + 1
    return df


def perform_eda():
    df = pd.concat(
        [load_and_sample_data("fr"), load_and_sample_data("en")],
        ignore_index=True,
    )
    df["review_length"] = df["review_body"].astype(str).str.split().str.len()

    print(df[["review_body", "stars", "langage"]].head())
    print(df[["stars", "langage"]].value_counts().sort_index())

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="stars", hue="langage")
    plt.title("Distribution des notes par langue")
    plt.xlabel("Note")
    plt.ylabel("Nombre d'avis")
    plt.tight_layout()
    plt.savefig(VIS_DIR / "distribution_stars.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="stars", y="review_length", hue="langage")
    plt.title("Longueur des avis par note")
    plt.ylabel("Nombre de mots")
    plt.ylim(0, 200)
    plt.tight_layout()
    plt.savefig(VIS_DIR / "longueur_avis_stars.png")
    plt.close()

    for lang in ["fr", "en"]:
        text = " ".join(df.loc[df["langage"] == lang, "review_body"].astype(str))
        wc = WordCloud(width=900, height=450, background_color="white", max_words=120).generate(text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Nuage de mots - {lang.upper()}")
        plt.tight_layout()
        plt.savefig(VIS_DIR / f"wordcloud_{lang}.png")
        plt.close()

    df.to_csv(SAMPLE_FILE, index=False)
    print(f"Donnees sauvegardees: {SAMPLE_FILE}")


if __name__ == "__main__":
    perform_eda()
