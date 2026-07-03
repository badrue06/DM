import datetime as dt

import pandas as pd

from config import EMOTIONS_FILE, MARKETING_REPORT, TECHNICAL_REPORT, VIS_DIR


def generate_report():
    df = pd.read_csv(EMOTIONS_FILE)
    total = len(df)
    lang_counts = df["langage"].value_counts().to_dict()
    star_counts = df["stars"].value_counts().sort_index().to_dict()
    emotion_counts = df["emotion_name"].value_counts().to_dict()
    avg_stars = df.groupby("emotion_name")["stars"].mean().to_dict()

    model_summary = ""
    if TECHNICAL_REPORT.exists():
        model_summary = TECHNICAL_REPORT.read_text(encoding="utf-8")

    lines = [
        "# Rapport Final - Fouille d'Opinions E-Commerce",
        "",
        f"Date de generation: {dt.datetime.now():%Y-%m-%d %H:%M}",
        "",
        "## 1. Donnees",
        f"- Total avis analyses: {total}",
        f"- Francais: {lang_counts.get('fr', 0)}",
        f"- Anglais: {lang_counts.get('en', 0)}",
        "",
        "## 2. Distribution des Notes",
    ]

    for stars, count in star_counts.items():
        lines.append(f"- {int(stars)} etoile(s): {count} avis")

    lines.extend(["", "## 3. Segments Emotionnels"])
    actions = {
        "Colère": "Priorite support client, remboursement ou geste commercial.",
        "Déception": "Analyse qualite produit et suivi post-achat.",
        "Attente": "Reengagement, clarification des promesses produit.",
        "Joie": "Fidelisation, avis publics, parrainage et cross-selling.",
    }

    for emotion, count in emotion_counts.items():
        pct = count / total * 100
        lines.extend(
            [
                f"### {emotion}",
                f"- Volume: {count} avis ({pct:.1f}%)",
                f"- Note moyenne: {avg_stars.get(emotion, 0):.2f}/5",
                f"- Action marketing: {actions.get(emotion, 'Analyse qualitative complementaire.')}",
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Modelisation et Explicabilite",
            "Le projet compare une baseline TF-IDF a un LSTM sequence, puis genere une explication LIME.",
            "- Courbes d'apprentissage: `visualisations/lstm_learning_curves.png`",
            "- Matrice de confusion validation: `visualisations/lstm_confusion_matrix_validation.png`",
            "- Matrice de confusion test: `visualisations/lstm_confusion_matrix_test.png`",
            "- Evaluation clustering: `visualisations/clustering_evaluation.png`",
            "- Interpretation clustering: `reports/cluster_interpretation.md`",
            "- Nuages de mots par cluster: `visualisations/clusters/`",
            "- Explication LIME: `visualisations/lime_explanation.html`",
            "",
            "## 5. Note Methodologique",
            "Les emotions sont des pseudo-labels construits par regles a partir des notes et mots-cles.",
            "Pour annoncer 90% d'accuracy, il faut preciser que la mesure porte sur ces pseudo-labels.",
            "",
        ]
    )

    if model_summary:
        lines.extend(["## 6. Resume Technique", "", model_summary])

    MARKETING_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rapport marketing sauvegarde: {MARKETING_REPORT}")


if __name__ == "__main__":
    generate_report()
