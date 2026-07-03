import json
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import Normalizer
from wordcloud import WordCloud

from config import CLUSTERED_FILE, CLUSTERING_METRICS_FILE, PREPROCESSED_FILE, RANDOM_STATE, REPORT_DIR, VIS_DIR


def build_cluster_space(texts):
    word_vectorizer = TfidfVectorizer(
        max_features=15000,
        min_df=3,
        max_df=0.85,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    char_vectorizer = TfidfVectorizer(
        max_features=12000,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        sublinear_tf=True,
    )
    tfidf = FeatureUnion([("word", word_vectorizer), ("char", char_vectorizer)])
    reducer = make_pipeline(TruncatedSVD(n_components=50, random_state=RANDOM_STATE), Normalizer(copy=False))
    X_tfidf = tfidf.fit_transform(texts)
    X_reduced = reducer.fit_transform(X_tfidf)
    return tfidf, reducer, X_tfidf, X_reduced


def plot_cluster_wordclouds(df):
    cluster_dir = VIS_DIR / "clusters"
    cluster_dir.mkdir(parents=True, exist_ok=True)
    for cluster_id, group in df.groupby("cluster_id"):
        text = " ".join(group["cleaned_text"].astype(str))
        if not text.strip():
            continue
        wc = WordCloud(
            width=1200,
            height=600,
            background_color="white",
            colormap="viridis",
            max_words=120,
        ).generate(text)
        plt.figure(figsize=(12, 6))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Cluster {cluster_id} - Nuage de mots")
        plt.tight_layout()
        plt.savefig(cluster_dir / f"cluster_{cluster_id}_wordcloud.png")
        plt.close()


def top_terms_by_cluster(df, word_matrix, terms, top_n=12):
    summaries = {}
    for cluster_id in sorted(df["cluster_id"].unique()):
        mask = df["cluster_id"].eq(cluster_id).to_numpy()
        if not mask.any():
            continue
        centroid = word_matrix[mask].mean(axis=0)
        centroid = centroid.A1 if hasattr(centroid, "A1") else centroid
        top_idx = centroid.argsort()[::-1][:top_n]
        summaries[int(cluster_id)] = [str(terms[i]) for i in top_idx]
    return summaries


def run_clustering():
    df = pd.read_csv(PREPROCESSED_FILE).dropna(subset=["cleaned_text"]).copy()
    sample_size = min(5000, len(df))
    sample = df.sample(n=sample_size, random_state=RANDOM_STATE)

    tfidf, reducer, X_tfidf, X_reduced = build_cluster_space(df["cleaned_text"].astype(str))
    sample_tfidf = tfidf.transform(sample["cleaned_text"].astype(str))
    sample_reduced = reducer.transform(sample_tfidf)

    k_values = range(2, 8)
    wcss, sil_scores, dbi_scores = [], [], []

    for k in k_values:
        model = MiniBatchKMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            batch_size=1024,
            n_init=10,
        )
        model.fit(X_reduced)
        labels = model.predict(sample_reduced)
        wcss.append(float(model.inertia_))
        sil_scores.append(float(silhouette_score(sample_reduced, labels)))
        dbi_scores.append(float(davies_bouldin_score(sample_reduced, labels)))
        print(f"K={k} | WCSS={model.inertia_:.0f} | Silhouette={sil_scores[-1]:.3f} | DBI={dbi_scores[-1]:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(list(k_values), wcss, marker="o")
    axes[0].set_title("Methode du coude")
    axes[1].plot(list(k_values), sil_scores, marker="o", color="green")
    axes[1].set_title("Silhouette")
    axes[2].plot(list(k_values), dbi_scores, marker="o", color="red")
    axes[2].set_title("Davies-Bouldin")
    for ax in axes:
        ax.set_xlabel("K")
    plt.tight_layout()
    plt.savefig(VIS_DIR / "clustering_evaluation.png")
    plt.close()

    final_model = MiniBatchKMeans(n_clusters=4, random_state=RANDOM_STATE, batch_size=1024, n_init=20)
    df["cluster_id"] = final_model.fit_predict(X_reduced)

    sample_final = sample.copy()
    sample_final_reduced = reducer.transform(tfidf.transform(sample_final["cleaned_text"].astype(str)))
    sample_final_labels = final_model.predict(sample_final_reduced)
    final_silhouette = float(silhouette_score(sample_final_reduced, sample_final_labels))
    final_dbi = float(davies_bouldin_score(sample_final_reduced, sample_final_labels))

    word_vectorizer = tfidf.transformer_list[0][1]
    word_matrix = word_vectorizer.transform(df["cleaned_text"].astype(str))
    terms = word_vectorizer.get_feature_names_out()
    top_terms = top_terms_by_cluster(df, word_matrix, terms)

    lines = ["# Cluster Interpretation", ""]
    for cluster_id in sorted(top_terms):
        cluster_text = " ".join(df.loc[df["cluster_id"].eq(cluster_id), "cleaned_text"].astype(str))
        freq = Counter(cluster_text.split()).most_common(3)
        lines.append(f"## Cluster {cluster_id}")
        lines.append(f"- Top terms: {', '.join(top_terms[cluster_id])}")
        if freq:
            lines.append(f"- Frequent tokens: {', '.join(word for word, _ in freq)}")
        lines.append("")
    (REPORT_DIR / "cluster_interpretation.md").write_text("\n".join(lines), encoding="utf-8")

    plot_cluster_wordclouds(df)
    df.to_csv(CLUSTERED_FILE, index=False)
    print(f"Clusters sauvegardes: {CLUSTERED_FILE}")

    metrics = {
        "k_values": list(k_values),
        "wcss": wcss,
        "silhouette": sil_scores,
        "davies_bouldin": dbi_scores,
        "final_k": 4,
        "final_silhouette": final_silhouette,
        "final_davies_bouldin": final_dbi,
        "top_terms": top_terms,
    }
    CLUSTERING_METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Metriques clustering sauvegardees: {CLUSTERING_METRICS_FILE}")


if __name__ == "__main__":
    run_clustering()
