from config import (
    CLUSTERED_FILE,
    EMOTIONS_FILE,
    MARKETING_REPORT,
    MODEL_FILE,
    PREPROCESSED_FILE,
    SAMPLE_FILE,
    TECHNICAL_REPORT,
    TOKENIZER_FILE,
)
from cluster_reviews import run_clustering
from eda import perform_eda
from evaluate_model import evaluate
from generate_report import generate_report
from label_emotions import label_emotions
from predict_examples import predict_examples
from preprocess_data import preprocess
from train_model import train


def ask_yes_no(question, default=False):
    suffix = " [Y/n]: " if default else " [y/N]: "
    answer = input(question + suffix).strip().lower()
    if not answer:
        return default
    return answer in {"y", "yes", "o", "oui", "ah", "iyeh", "1"}


def ensure_file(path, label, builder):
    if path.exists():
        print(f"OK - {label}: {path}")
        return
    print(f"Manquant - {label}. Execution de l'etape necessaire...")
    builder()


def ensure_data_pipeline():
    ensure_file(SAMPLE_FILE, "sample EDA", perform_eda)
    ensure_file(PREPROCESSED_FILE, "donnees pretraitees", preprocess)
    ensure_file(CLUSTERED_FILE, "clusters", run_clustering)
    ensure_file(EMOTIONS_FILE, "labels emotionnels", label_emotions)


def has_model():
    return MODEL_FILE.exists() and TOKENIZER_FILE.exists()


def main():
    print("\n=== Pipeline Projet Data Mining - Sujet 2 ===\n")
    ensure_data_pipeline()

    if has_model():
        print(f"\nModele deja trouve: {MODEL_FILE}")
        retrain = ask_yes_no("Bghiti traini model mn jdid?", default=False)
    else:
        print("\nModele non trouve. L'entrainement est necessaire.")
        retrain = True

    if retrain:
        train()
    else:
        print("On garde le modele existant.")

    if not TECHNICAL_REPORT.exists() or not MARKETING_REPORT.exists():
        generate_report()
    elif ask_yes_no("Bghiti regenerate rapport marketing?", default=False):
        generate_report()

    if ask_yes_no("Bghiti ttesti model b exemples simples?", default=True):
        predict_examples()

    if ask_yes_no("Bghiti evaluation 3la test set reel?", default=False):
        evaluate()

    print("\nPipeline termine.")


if __name__ == "__main__":
    main()
