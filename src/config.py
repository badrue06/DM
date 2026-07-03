from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VIS_DIR = BASE_DIR / "visualisations"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

for directory in [RAW_DIR, PROCESSED_DIR, VIS_DIR, MODEL_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

SAMPLE_FILE = PROCESSED_DIR / "amazon_reviews_sample.csv"
PREPROCESSED_FILE = PROCESSED_DIR / "amazon_reviews_preprocessed.csv"
CLUSTERED_FILE = PROCESSED_DIR / "amazon_reviews_clustered.csv"
EMOTIONS_FILE = PROCESSED_DIR / "amazon_reviews_4emotions.csv"

MODEL_FILE = MODEL_DIR / "modele_lstm_amazon.keras"
TOKENIZER_FILE = MODEL_DIR / "tokenizer.pkl"
TECHNICAL_REPORT = REPORT_DIR / "rapport_technique_modele.md"
MARKETING_REPORT = REPORT_DIR / "rapport_final_marketing.md"
CLUSTERING_METRICS_FILE = REPORT_DIR / "clustering_metrics.json"
ALIGNMENT_METRICS_FILE = REPORT_DIR / "alignment_metrics.json"
TRAINING_CURVES_FILE = VIS_DIR / "lstm_learning_curves.png"
VAL_CONFUSION_MATRIX_FILE = VIS_DIR / "lstm_confusion_matrix_validation.png"
TEST_CONFUSION_MATRIX_FILE = VIS_DIR / "lstm_confusion_matrix_test.png"

MAX_WORDS = 20000
MAX_LEN = 140
RANDOM_STATE = 42

CLASS_NAMES = ["Colere", "Deception", "Attente", "Joie"]
CLASS_NAMES_FR = ["Colère", "Déception", "Attente", "Joie"]
