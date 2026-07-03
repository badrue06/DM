import json
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from lime.lime_text import LimeTextExplainer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Bidirectional,
    Concatenate,
    Dense,
    Dropout,
    Embedding,
    GlobalAveragePooling1D,
    GlobalMaxPooling1D,
    LSTM,
    SpatialDropout1D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from config import (
    CLASS_NAMES_FR,
    ALIGNMENT_METRICS_FILE,
    CLUSTERED_FILE,
    CLUSTERING_METRICS_FILE,
    EMOTIONS_FILE,
    MAX_LEN,
    MAX_WORDS,
    MODEL_DIR,
    MODEL_FILE,
    RANDOM_STATE,
    TECHNICAL_REPORT,
    TOKENIZER_FILE,
TRAINING_CURVES_FILE,
    VAL_CONFUSION_MATRIX_FILE,
    VIS_DIR,
)


def purity_score(y_true, y_pred):
    contingency = pd.crosstab(pd.Series(y_true, name="true"), pd.Series(y_pred, name="cluster"))
    if contingency.empty:
        return 0.0
    return float(contingency.max(axis=0).sum() / contingency.to_numpy().sum())


def plot_training_history(history):
    epochs = range(1, len(history.history["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, history.history["accuracy"], label="Train")
    axes[0].plot(epochs, history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy par epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs, history.history["loss"], label="Train")
    axes[1].plot(epochs, history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss par epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    if "val_macro_f1" in history.history:
        axes[2].plot(epochs, history.history["val_macro_f1"], label="Validation Macro-F1", color="purple")
        axes[2].set_title("Macro-F1 par epoch")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Macro-F1")
        axes[2].legend()
    else:
        axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(TRAINING_CURVES_FILE)
    plt.close()


def plot_confusion(y_true, y_pred, path, title):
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
    plt.title(title)
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def load_alignment_metrics():
    if not CLUSTERED_FILE.exists() or not EMOTIONS_FILE.exists():
        return None

    clustered = pd.read_csv(CLUSTERED_FILE, usecols=["id", "cluster_id"])
    emotions = pd.read_csv(EMOTIONS_FILE, usecols=["id", "emotion_label", "emotion_name"])
    merged = emotions.merge(clustered, on="id", how="inner")
    if merged.empty:
        return None

    purity = purity_score(merged["emotion_label"], merged["cluster_id"])
    ari = adjusted_rand_score(merged["emotion_label"], merged["cluster_id"])

    cluster_breakdown = (
        merged.groupby("cluster_id")["emotion_name"]
        .value_counts(normalize=True)
        .rename("share")
        .reset_index()
        .sort_values(["cluster_id", "share"], ascending=[True, False])
    )
    dominant_emotions = []
    for cluster_id, group in cluster_breakdown.groupby("cluster_id"):
        top = group.iloc[0]
        dominant_emotions.append(
            {
                "cluster_id": int(cluster_id),
                "dominant_emotion": str(top["emotion_name"]),
                "share": float(top["share"]),
            }
        )

    metrics = {
        "purity": float(purity),
        "adjusted_rand_index": float(ari),
        "n_samples": int(len(merged)),
        "dominant_emotions": dominant_emotions,
    }
    ALIGNMENT_METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def build_lstm_model():
    inputs = tf.keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = Embedding(MAX_WORDS, 128)(inputs)
    x = SpatialDropout1D(0.2)(x)
    x = Bidirectional(LSTM(64, return_sequences=True, dropout=0.2))(x)
    max_pool = GlobalMaxPooling1D()(x)
    avg_pool = GlobalAveragePooling1D()(x)
    x = Concatenate()([max_pool, avg_pool])
    x = Dense(96, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(4, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class MacroF1Callback(Callback):
    def __init__(self, validation_data):
        super().__init__()
        self.x_val, self.y_val = validation_data

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        probs = self.model.predict(self.x_val, verbose=0)
        pred = np.argmax(probs, axis=1)
        macro_f1 = f1_score(self.y_val, pred, average="macro")
        logs["val_macro_f1"] = macro_f1
        print(f" - val_macro_f1: {macro_f1:.4f}")


def train_baseline(X_train, X_val, y_train, y_val):
    word_tfidf = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char_tfidf = TfidfVectorizer(max_features=30000, analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    features = FeatureUnion([("word", word_tfidf), ("char", char_tfidf)])

    X_train_vec = features.fit_transform(X_train)
    X_val_vec = features.transform(X_val)

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        C=3.0,
        n_jobs=1,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train_vec, y_train)
    pred = clf.predict(X_val_vec)
    return accuracy_score(y_val, pred), f1_score(y_val, pred, average="macro")


def train():
    df = pd.read_csv(EMOTIONS_FILE).dropna(subset=["cleaned_text", "emotion_label"]).copy()
    X = df["cleaned_text"].astype(str).values
    y = df["emotion_label"].astype(int).values

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("Distribution des classes:")
    print(pd.Series(y_train).value_counts(normalize=True).sort_index())

    baseline_acc, baseline_f1 = train_baseline(X_train, X_val, y_train, y_val)
    print(f"Baseline TF-IDF LogisticRegression | Accuracy={baseline_acc:.3f} | Macro-F1={baseline_f1:.3f}")

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)
    X_train_pad = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN)
    X_val_pad = pad_sequences(tokenizer.texts_to_sequences(X_val), maxlen=MAX_LEN)

    weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
    class_weights = {int(cls): float(weight) for cls, weight in zip(np.unique(y_train), weights)}

    model = build_lstm_model()
    callbacks = [
        MacroF1Callback((X_val_pad, y_val)),
        EarlyStopping(monitor="val_macro_f1", patience=3, mode="max", restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]

    history = model.fit(
        X_train_pad,
        y_train,
        validation_data=(X_val_pad, y_val),
        epochs=12,
        batch_size=256,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    plot_training_history(history)

    probs = model.predict(X_val_pad, verbose=0)
    pred = np.argmax(probs, axis=1)
    acc = accuracy_score(y_val, pred)
    f1 = f1_score(y_val, pred, average="macro")
    report = classification_report(y_val, pred, target_names=CLASS_NAMES_FR, output_dict=True, zero_division=0)
    plot_confusion(y_val, pred, VAL_CONFUSION_MATRIX_FILE, "Matrice de confusion - Validation")

    print(f"LSTM | Accuracy={acc:.3f} | Macro-F1={f1:.3f}")
    print(classification_report(y_val, pred, target_names=CLASS_NAMES_FR, zero_division=0))

    cluster_metrics = {}
    if CLUSTERING_METRICS_FILE.exists():
        cluster_metrics = json.loads(CLUSTERING_METRICS_FILE.read_text(encoding="utf-8"))
    alignment_metrics = load_alignment_metrics()

    model.save(MODEL_FILE)
    with open(TOKENIZER_FILE, "wb") as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

    metadata = {
        "max_words": MAX_WORDS,
        "max_len": MAX_LEN,
        "class_names": CLASS_NAMES_FR,
        "validation_accuracy": float(acc),
        "validation_macro_f1": float(f1),
        "baseline_accuracy": float(baseline_acc),
        "baseline_macro_f1": float(baseline_f1),
        "epochs_trained": len(history.history["loss"]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "best_val_loss": float(min(history.history["val_loss"])),
        "best_val_macro_f1": float(max(history.history.get("val_macro_f1", [f1]))),
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    def predict_proba(texts):
        seq = tokenizer.texts_to_sequences(texts)
        pads = pad_sequences(seq, maxlen=MAX_LEN)
        return model.predict(pads, verbose=0)

    explainer = LimeTextExplainer(class_names=CLASS_NAMES_FR)
    idx = min(42, len(X_val) - 1)
    exp = explainer.explain_instance(X_val[idx], predict_proba, num_features=8)
    exp.save_to_file(VIS_DIR / "lime_explanation.html")

    lines = [
        "# Fiche Technique du Modele",
        "",
        "## Contexte Methodologique",
        "Le pipeline combine une étape non supervisee (TF-IDF + K-Means) et une étape supervisee (LSTM) pour l'analyse d'opinions.",
        "Les labels emotionnels sont des pseudo-labels heuristiques bases sur les notes et mots-cles.",
        "",
        "## Niveau 1 - Evaluation interne du clustering",
    ]

    if cluster_metrics:
        lines.extend(
            [
                f"- Silhouette finale (K=4): {cluster_metrics.get('final_silhouette', 0):.3f}",
                f"- Davies-Bouldin final (K=4): {cluster_metrics.get('final_davies_bouldin', 0):.3f}",
                f"- Silhouette par K: {', '.join(f'{v:.3f}' for v in cluster_metrics.get('silhouette', []))}",
                f"- Davies-Bouldin par K: {', '.join(f'{v:.3f}' for v in cluster_metrics.get('davies_bouldin', []))}",
                "- Visualisation: `visualisations/clustering_evaluation.png`",
            ]
        )
    else:
        lines.append("- Metriques de clustering indisponibles au moment de la generation du rapport.")

    lines.extend(
        [
            "",
            "## Niveau 2 - Evaluation externe du classifieur LSTM",
            f"- Baseline TF-IDF + Logistic Regression Accuracy: {baseline_acc:.2%}",
            f"- Baseline TF-IDF + Logistic Regression Macro-F1: {baseline_f1:.3f}",
            f"- LSTM Validation Accuracy: {acc:.2%}",
            f"- LSTM Validation Macro-F1: {f1:.3f}",
            f"- Meilleur Macro-F1 validation pendant l'entraînement: {max(history.history.get('val_macro_f1', [f1])):.3f}",
            "- Courbes d'apprentissage: `visualisations/lstm_learning_curves.png`",
            "- Matrice de confusion validation: `visualisations/lstm_confusion_matrix_validation.png`",
            "",
            "### Detail par classe",
        ]
    )
    for name in CLASS_NAMES_FR:
        scores = report[name]
        lines.append(f"- {name}: precision={scores['precision']:.2f}, recall={scores['recall']:.2f}, f1={scores['f1-score']:.2f}")

    lines.extend(
        [
            "",
            "## Niveau 3 - Alignement clustering vs classification",
        ]
    )
    if alignment_metrics:
        lines.extend(
            [
                f"- Pureté (Purity): {alignment_metrics['purity']:.3f}",
                f"- Adjusted Rand Index: {alignment_metrics['adjusted_rand_index']:.3f}",
                f"- Nombre d'echantillons relies: {alignment_metrics['n_samples']}",
                "Emotions dominantes par cluster:",
            ]
        )
        for item in alignment_metrics.get("dominant_emotions", []):
            lines.append(f"- Cluster {item['cluster_id']}: {item['dominant_emotion']} ({item['share']:.1%})")
    else:
        lines.append("- Alignement indisponible (fichiers cluster/emotion non trouves ou merge vide).")

    lines.extend(
        [
            "",
            "## Lecture Rapide",
            "Une bonne evaluation ici repose surtout sur la combinaison de: silhouette/DBI pour le clustering, macro-F1 et matrice de confusion pour le LSTM, puis purity/ARI pour verifier si les clusters reflètent bien les emotions.",
        ]
    )

    TECHNICAL_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Modele sauvegarde: {MODEL_FILE}")
    print(f"Rapport sauvegarde: {TECHNICAL_REPORT}")


if __name__ == "__main__":
    train()
