"""
Interface Streamlit pour l'Analyse de Sentiments des Reviews E-commerce
Projet Data Mining - Classification Complexe
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
from collections import Counter
import re
import spacy
import json
import time
from pathlib import Path
import base64
from datetime import datetime
import io

# Import des modules du projet
from src.config import MODEL_FILE, TOKENIZER_FILE, MAX_LEN, CLASS_NAMES_FR, PROCESSED_DIR, REPORT_DIR, VIS_DIR, RAW_DIR
from src.text_preprocessing import clean_and_lemmatize, normalize_text

# ============================================
# CONFIGURATION DE LA PAGE
# ============================================
st.set_page_config(
    page_title="🌟 Analyseur de Sentiments - Reviews E-commerce",
    page_icon="⭐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# FONCTIONS UTILITAIRES
# ============================================
@st.cache_data
def load_data():
    """Charge les données traitées disponibles"""
    data_files = {
        "emotions": PROCESSED_DIR / "amazon_reviews_4emotions.csv",
        "sample": PROCESSED_DIR / "amazon_reviews_sample.csv",
        "preprocessed": PROCESSED_DIR / "amazon_reviews_preprocessed.csv",
        "clustered": PROCESSED_DIR / "amazon_reviews_clustered.csv"
    }
    
    loaded_data = {}
    for name, path in data_files.items():
        if path.exists():
            try:
                df = pd.read_csv(path)
                loaded_data[name] = df
            except:
                pass
    return loaded_data

@st.cache_data
def load_metrics():
    """Charge les métriques depuis les fichiers JSON"""
    metrics = {}
    
    clustering_file = REPORT_DIR / "clustering_metrics.json"
    if clustering_file.exists():
        try:
            with open(clustering_file, 'r', encoding='utf-8') as f:
                metrics['clustering'] = json.load(f)
        except:
            pass
    
    alignment_file = REPORT_DIR / "alignment_metrics.json"
    if alignment_file.exists():
        try:
            with open(alignment_file, 'r', encoding='utf-8') as f:
                metrics['alignment'] = json.load(f)
        except:
            pass
    
    metadata_file = MODEL_FILE.parent / "metadata.json"
    if metadata_file.exists():
        try:
            with open(metadata_file, 'r', encoding='utf-8') as f:
                metrics['metadata'] = json.load(f)
        except:
            pass
    
    return metrics

@st.cache_data
def load_raw_data():
    """Charge les données raw (jsonl)"""
    raw_files = {
        "train_fr": RAW_DIR / "amazon_train_fr.jsonl",
        "train_en": RAW_DIR / "amazon_train_en.jsonl",
        "test_fr": RAW_DIR / "amazon_test_fr.jsonl",
        "test_en": RAW_DIR / "amazon_test_en.jsonl"
    }
    
    loaded_data = {}
    for name, path in raw_files.items():
        if path.exists():
            try:
                df = pd.read_json(path, lines=True)
                loaded_data[name] = df
            except:
                pass
    return loaded_data

def read_csv_robust(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file, encoding='utf-8', engine='python')
        return df, "utf-8, virgule"
    except:
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding='utf-8', sep=';', engine='python')
            return df, "utf-8, point-virgule"
        except:
            try:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding='latin-1', engine='python')
                return df, "latin-1, virgule"
            except:
                try:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding='latin-1', sep=';', engine='python')
                    return df, "latin-1, point-virgule"
                except:
                    try:
                        uploaded_file.seek(0)
                        df = pd.read_csv(uploaded_file, encoding='utf-8', 
                                       on_bad_lines='skip', engine='python')
                        return df, "utf-8, avec saut de lignes problématiques"
                    except Exception as e:
                        st.error(f"❌ Impossible de lire le fichier CSV. Erreur : {str(e)}")
                        return None, None

@st.cache_resource
def load_models():
    try:
        if not MODEL_FILE.exists():
            st.error(f"❌ Modèle introuvable : {MODEL_FILE}")
            return None, None, None
        
        if not TOKENIZER_FILE.exists():
            st.error(f"❌ Tokenizer introuvable : {TOKENIZER_FILE}")
            return None, None, None
        
        model = tf.keras.models.load_model(MODEL_FILE)
        
        with open(TOKENIZER_FILE, "rb") as f:
            tokenizer = pickle.load(f)
        
        nlp = spacy.load("fr_core_news_sm", disable=["ner", "parser", "tagger"])
        
        return model, tokenizer, nlp
    
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement des modèles : {str(e)}")
        return None, None, None

def predict_sentiment(text, model, tokenizer, nlp, max_len=MAX_LEN):
    try:
        cleaned = clean_and_lemmatize(text, nlp)
        
        if not cleaned:
            cleaned = "avis"
        
        seq = tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(seq, maxlen=max_len, padding='post')
        
        predictions = model.predict(padded, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        emotion = CLASS_NAMES_FR[predicted_class]
        
        emotion_to_stars = {
            "Colère": 1,
            "Déception": 2,
            "Attente": 3,
            "Joie": 5
        }
        stars = emotion_to_stars.get(emotion, 3)
        
        if emotion == "Attente" and confidence > 0.7:
            positive_words = ["bon", "bien", "correct", "satisfaisant", "acceptable"]
            negative_words = ["mauvais", "mal", "insuffisant", "décevant"]
            
            text_lower = text.lower()
            if any(word in text_lower for word in positive_words):
                stars = 4
            elif any(word in text_lower for word in negative_words):
                stars = 2
            else:
                stars = 3
        
        return stars, emotion, confidence, predictions[0], cleaned
    
    except Exception as e:
        st.error(f"❌ Erreur lors de la prédiction : {str(e)}")
        return None, None, None, None, None

def plot_probabilities(probs, title="Probabilités par émotion"):
    fig = go.Figure(data=[
        go.Bar(
            x=CLASS_NAMES_FR,
            y=probs,
            text=[f"{p:.1%}" for p in probs],
            textposition='outside',
            marker_color=['#FF6B6B', '#FFB74D', '#FFD93D', '#6BCB77'],
            marker_line_color='rgb(0,0,0)',
            marker_line_width=1.5
        )
    ])
    
    fig.update_layout(
        title=title,
        xaxis_title="Émotion",
        yaxis_title="Probabilité",
        yaxis_range=[0, 1],
        height=400,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    return fig

def create_star_rating(stars):
    full_stars = "⭐" * stars
    empty_stars = "☆" * (5 - stars)
    return f"{full_stars}{empty_stars}"

def generate_report_from_results(df_results, metrics, title="Rapport d'Analyse"):
    """Génère un rapport HTML à partir des résultats d'analyse"""
    
    # Calculer les statistiques à partir des résultats
    valid_results = df_results[df_results['emotion'] != "Erreur"] if 'emotion' in df_results.columns else df_results
    
    emotion_counts = valid_results['emotion'].value_counts() if 'emotion' in valid_results.columns else pd.Series()
    total = len(valid_results)
    
    stars_col = 'note' if 'note' in valid_results.columns else 'note_predite'
    avg_stars = valid_results[stars_col].mean() if stars_col in valid_results.columns and len(valid_results) > 0 else 0
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>{title}</title>
        <style>
            body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; color: #333; background: #f8f9fa; }}
            .container {{ max-width: 1000px; margin: 0 auto; background: white; padding: 40px; border-radius: 15px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
            h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 15px; }}
            h2 {{ color: #34495e; margin-top: 30px; }}
            .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px; margin-bottom: 30px; }}
            .metric-box {{ display: inline-block; padding: 15px 25px; margin: 10px; background: #f1f3f5; border-radius: 8px; }}
            .metric-value {{ font-size: 28px; font-weight: bold; color: #2c3e50; }}
            .metric-label {{ font-size: 14px; color: #7f8c8d; }}
            table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
            th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
            th {{ background-color: #3498db; color: white; }}
            tr:hover {{ background-color: #f5f5f5; }}
            .footer {{ margin-top: 40px; padding-top: 20px; border-top: 2px solid #eee; text-align: center; color: #7f8c8d; font-size: 12px; }}
            .badge {{ display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 12px; font-weight: bold; }}
            .badge-colere {{ background: #fee; color: #c0392b; }}
            .badge-deception {{ background: #fef3e2; color: #e67e22; }}
            .badge-attente {{ background: #e8f8f5; color: #1abc9c; }}
            .badge-joie {{ background: #e8f5e9; color: #27ae60; }}
            .stars {{ color: #f1c40f; font-size: 20px; }}
    </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1 style="color: white; border: none;">📊 {title}</h1>
                <p style="margin: 0; opacity: 0.9;">Généré le {datetime.now().strftime('%d/%m/%Y à %H:%M')}</p>
                <p style="margin: 5px 0 0 0; opacity: 0.8; font-size: 14px;">{total} avis analysés</p>
            </div>
            
            <h2>📈 Résumé de l'Analyse</h2>
            <div>
                <span class="metric-box"><span class="metric-value">{total}</span><br><span class="metric-label">Total analysés</span></span>
                <span class="metric-box"><span class="metric-value">{avg_stars:.2f} ⭐</span><br><span class="metric-label">Note moyenne</span></span>
    """
    
    # Émotion dominante
    if not emotion_counts.empty:
        dominant = emotion_counts.index[0]
        html += f"""
                <span class="metric-box"><span class="metric-value">{dominant}</span><br><span class="metric-label">Émotion dominante</span></span>
        """
    
    html += """
            </div>
    """
    
    # Distribution des émotions
    if not emotion_counts.empty:
        html += """
            <h2>🎭 Distribution des Émotions</h2>
            <table>
                <thead><tr><th>Émotion</th><th>Nombre</th><th>Pourcentage</th></tr></thead>
                <tbody>
        """
        colors = {"Colère": "badge-colere", "Déception": "badge-deception", "Attente": "badge-attente", "Joie": "badge-joie"}
        for emotion in CLASS_NAMES_FR:
            count = emotion_counts.get(emotion, 0)
            pct = count/total*100 if total > 0 else 0
            badge_class = colors.get(emotion, "")
            html += f"""
                <tr>
                    <td><span class="badge {badge_class}">{emotion}</span></td>
                    <td>{count:,}</td>
                    <td>{pct:.1f}%</td>
                </tr>
            """
        html += """
                </tbody>
            </table>
        """
    
    # Distribution des notes
    if stars_col in valid_results.columns:
        html += """
            <h2>⭐ Distribution des Notes</h2>
            <table>
                <thead><tr><th>Note</th><th>Nombre</th><th>Pourcentage</th></tr></thead>
                <tbody>
        """
        star_counts = valid_results[stars_col].value_counts().sort_index()
        for star, count in star_counts.items():
            pct = count/total*100 if total > 0 else 0
            html += f"""
                <tr>
                    <td><span class="stars">{'⭐' * int(star)}</span></td>
                    <td>{count:,}</td>
                    <td>{pct:.1f}%</td>
                </tr>
            """
        html += """
                </tbody>
            </table>
        """
    
    # Aperçu des résultats
    html += """
            <h2>📋 Aperçu des Résultats</h2>
            <table>
                <thead><tr><th>Texte</th><th>Note</th><th>Émotion</th><th>Confiance</th></tr></thead>
                <tbody>
    """
    
    preview_cols = ['review_body' if 'review_body' in valid_results.columns else 'text' if 'text' in valid_results.columns else 'avis', 
                    stars_col, 'emotion', 'confiance']
    
    for _, row in valid_results.head(20).iterrows():
        text = str(row.get('review_body', row.get('text', row.get('avis', ''))))[:80]
        note = row.get(stars_col, 'N/A')
        emotion = row.get('emotion', 'N/A')
        confiance = row.get('confiance', 0)
        html += f"""
            <tr>
                <td>{text}{'...' if len(str(text)) > 80 else ''}</td>
                <td>{'⭐' * int(note) if isinstance(note, (int, float)) and note > 0 else note}</td>
                <td>{emotion}</td>
                <td>{confiance*100:.1f}%</td>
            </tr>
        """
    
    html += """
                </tbody>
            </table>
            <p style="color: #7f8c8d; font-size: 12px;">Affichage des 20 premiers résultats</p>
    """
    
    # Métriques du modèle (si disponibles)
    metrics_data = load_metrics()
    if 'metadata' in metrics_data:
        meta = metrics_data['metadata']
        html += f"""
            <h2>📊 Performances du Modèle</h2>
            <div>
                <span class="metric-box"><span class="metric-value">{meta.get('validation_accuracy', 0)*100:.1f}%</span><br><span class="metric-label">Précision</span></span>
                <span class="metric-box"><span class="metric-value">{meta.get('validation_macro_f1', 0)*100:.1f}%</span><br><span class="metric-label">F1-Score</span></span>
            </div>
        """
    
    html += f"""
            <div class="footer">
                <p>Rapport généré automatiquement par l'Analyseur de Sentiments</p>
                <p>Projet Data Mining - Classification Complexe des Reviews E-commerce</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    return html

def create_download_html(content, filename, label):
    b64 = base64.b64encode(content.encode()).decode()
    href = f'<a href="data:text/html;base64,{b64}" download="{filename}" style="text-decoration: none; background: #4CAF50; color: white; padding: 10px 20px; border-radius: 5px; display: inline-block;">📥 {label}</a>'
    return href

# ============================================
# CHARGEMENT DES MODÈLES
# ============================================
with st.spinner("🔄 Chargement des modèles..."):
    model, tokenizer, nlp = load_models()

if model is None:
    st.stop()

data_dict = load_data()
metrics = load_metrics()
df_emotions = data_dict.get('emotions')
raw_data = load_raw_data()

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:
    st.markdown("""
        <div style='text-align: center;'>
            <h1 style='font-size: 3em;'>🌟</h1>
            <h3 style='margin-top: -10px;'>Analyseur de Sentiments</h3>
            <p style='color: gray; font-size: 0.9em;'>Reviews E-commerce</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.success("✅ Modèles chargés")
    
    st.markdown("---")
    st.subheader("📊 Informations")
    
    total_params = model.count_params()
    st.metric("Type", "LSTM Bidirectional")
    st.metric("Paramètres", f"{total_params:,}")
    st.metric("Classes", f"{len(CLASS_NAMES_FR)}")
    st.metric("Longueur max", f"{MAX_LEN}")
    
    st.markdown("---")
    st.subheader("🎭 Émotions")
    emoji_map = {"Colère": "😡", "Déception": "😞", "Attente": "🤔", "Joie": "😊"}
    for emotion in CLASS_NAMES_FR:
        st.write(f"{emoji_map.get(emotion, '❓')} **{emotion}**")
    
    st.markdown("---")
    st.caption("🚀 Projet Data Mining - Classification Complexe")

# ============================================
# PAGE PRINCIPALE
# ============================================
st.title("🌟 Analyseur de Sentiments pour Reviews E-commerce")
st.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 20px; border-radius: 10px; color: white; margin-bottom: 20px;'>
        <h4 style='margin: 0;'>📝 Analysez les sentiments des avis clients en temps réel</h4>
        <p style='margin: 5px 0 0 0; opacity: 0.9;'>Modèle LSTM entraîné sur des milliers d'avis Amazon</p>
    </div>
""", unsafe_allow_html=True)

# ============================================
# TABS
# ============================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Prédiction", 
    "📊 Batch Analysis",
    "📈 Statistiques",
    "📊 Analyse des Données"
])

# ============================================
# TAB 1 : PRÉDICTION
# ============================================
with tab1:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("✍️ Saisissez un avis")
        
        user_input = st.text_area(
            "Texte de l'avis :",
            height=150,
            placeholder="Exemple : 'J'ai adoré ce produit, il est parfait et très facile à utiliser !'",
            max_chars=2000,
            key="text_area_prediction"
        )
        
        with st.expander("⚙️ Options"):
            show_clean = st.checkbox("Afficher le texte nettoyé", value=False, key="show_clean_prediction")
            show_probs = st.checkbox("Afficher les probabilités", value=True, key="show_probs_prediction")
        
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            if st.button("🔍 Analyser", type="primary", use_container_width=True, key="btn_analyze_single"):
                if not user_input.strip():
                    st.warning("⚠️ Veuillez saisir un avis")
                else:
                    with st.spinner("🔮 Analyse..."):
                        stars, emotion, confidence, probs, cleaned = predict_sentiment(
                            user_input, model, tokenizer, nlp
                        )
                    
                    if stars is not None:
                        st.session_state.single_result = {
                            'text': user_input,
                            'stars': stars,
                            'emotion': emotion,
                            'confidence': confidence,
                            'probs': probs,
                            'cleaned': cleaned
                        }
                        
                        st.markdown("---")
                        col_res1, col_res2, col_res3 = st.columns([1, 2, 1])
                        with col_res2:
                            st.markdown(f"""
                                <div style='text-align: center; padding: 20px; 
                                          background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                                          border-radius: 15px;'>
                                    <h1 style='font-size: 4em; margin: 0;'>{create_star_rating(stars)}</h1>
                                    <h2 style='color: white;'>{stars} / 5 ⭐</h2>
                                    <p style='color: white; font-size: 1.2em;'>
                                        {emotion} ({confidence:.1%})
                                    </p>
                                </div>
                            """, unsafe_allow_html=True)
                        
                        if show_clean and cleaned:
                            st.info(f"📝 **Nettoyé :** {cleaned}")
                        
                        if show_probs and probs is not None:
                            st.plotly_chart(plot_probabilities(probs), use_container_width=True)
        
        with col_btn2:
            if hasattr(st.session_state, 'single_result'):
                if st.button("📊 Télécharger Rapport", use_container_width=True, key="btn_report_single"):
                    result = st.session_state.single_result
                    df_result = pd.DataFrame([{
                        'review_body': result['text'],
                        'note': result['stars'],
                        'emotion': result['emotion'],
                        'confiance': result['confidence']
                    }])
                    report_html = generate_report_from_results(df_result, metrics, "Rapport d'Analyse - Avis Unique")
                    b64 = base64.b64encode(report_html.encode()).decode()
                    href = f'<a href="data:text/html;base64,{b64}" download="rapport_avis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.html" style="text-decoration: none; background: #4CAF50; color: white; padding: 10px 20px; border-radius: 5px; display: inline-block; width: 100%; text-align: center;">📥 Télécharger le Rapport</a>'
                    st.markdown(href, unsafe_allow_html=True)
            else:
                st.info("💡 Analysez un avis d'abord")
    
    with col2:
        st.subheader("📋 Exemples")
        examples = [
            ("😊 Positif", "Ce produit est absolument fantastique, je le recommande vivement !"),
            ("😡 Négatif", "Pire achat de ma vie, ne l'achetez pas, c'est une arnaque totale."),
            ("🤔 Neutre", "Il est correct, fait le travail mais sans plus."),
            ("😞 Déçu", "La qualité est médiocre et l'article est arrivé cassé."),
            ("😊 Satisfait", "Je suis très heureux de cette commande, le service client est top.")
        ]
        
        for i, (label, text) in enumerate(examples):
            if st.button(label, key=f"ex_single_{i}", use_container_width=True):
                st.session_state.auto_predict_single = text
        
        if hasattr(st.session_state, 'auto_predict_single'):
            text = st.session_state.auto_predict_single
            with st.spinner("🔮 Analyse..."):
                stars, emotion, confidence, probs, cleaned = predict_sentiment(
                    text, model, tokenizer, nlp
                )
            if stars is not None:
                st.session_state.single_result = {
                    'text': text,
                    'stars': stars,
                    'emotion': emotion,
                    'confidence': confidence,
                    'probs': probs,
                    'cleaned': cleaned
                }
                
                st.markdown("---")
                st.markdown(f"""
                    <div style='text-align: center; padding: 15px; background: #f0f2f6; border-radius: 10px;'>
                        <p style='margin: 0;'>📝 "{text[:60]}{'...' if len(text) > 60 else ''}"</p>
                        <h2 style='margin: 5px 0;'>{create_star_rating(stars)}</h2>
                        <p style='margin: 0; color: #666;'>{stars}⭐ • {emotion} ({confidence:.1%})</p>
                    </div>
                """, unsafe_allow_html=True)
            del st.session_state.auto_predict_single

# ============================================
# TAB 2 : BATCH ANALYSIS
# ============================================
with tab2:
    st.subheader("📊 Analyse par lot")
    
    st.markdown("""
        Téléchargez un fichier CSV contenant une colonne avec les avis.
        Colonnes acceptées : `review_body`, `review`, `text`, `comment`, `avis`
    """)
    
    uploaded_file = st.file_uploader("📤 Choisir un fichier CSV", type=['csv'], key="batch_file_uploader")
    
    if uploaded_file is not None:
        with st.spinner("🔄 Lecture..."):
            df, format_info = read_csv_robust(uploaded_file)
        
        if df is not None and len(df) > 0:
            st.success(f"✅ {len(df)} lignes chargées")
            with st.expander("👀 Aperçu"):
                st.dataframe(df.head())
        else:
            st.stop()
        
        text_col = None
        for col in ['review_body', 'review', 'text', 'comment', 'avis', 'review_text']:
            if col in df.columns:
                text_col = col
                break
        
        if text_col is None:
            st.error("❌ Colonne de texte non trouvée")
            text_col = st.selectbox("Sélectionnez la colonne :", df.columns, key="batch_text_col_select")
        
        st.success(f"✅ Colonne : **{text_col}**")
        
        col_batch1, col_batch2 = st.columns(2)
        with col_batch1:
            max_rows = st.number_input("Nombre d'avis (0 = tous)", min_value=0, max_value=len(df), value=min(100, len(df)), key="batch_max_rows")
        with col_batch2:
            show_progress = st.checkbox("Afficher la progression", value=True, key="batch_show_progress")
        
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            if st.button("🚀 Lancer l'analyse", type="primary", use_container_width=True, key="btn_analyze_batch"):
                df_analysis = df.head(max_rows) if max_rows > 0 else df
                total = len(df_analysis)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                predictions, emotions, confidences, cleaned_texts, errors = [], [], [], [], []
                texts_analyzed = []
                
                for i, row in df_analysis.iterrows():
                    text = str(row[text_col])
                    texts_analyzed.append(text)
                    
                    if show_progress:
                        status_text.text(f"🔄 {i+1}/{total}")
                        progress_bar.progress((i+1)/total)
                    
                    try:
                        stars, emotion, confidence, _, cleaned = predict_sentiment(text, model, tokenizer, nlp)
                        if stars is not None:
                            predictions.append(stars)
                            emotions.append(emotion)
                            confidences.append(confidence)
                            cleaned_texts.append(cleaned)
                        else:
                            predictions.append(0)
                            emotions.append("Erreur")
                            confidences.append(0)
                            cleaned_texts.append("")
                            errors.append(i)
                    except:
                        predictions.append(0)
                        emotions.append("Erreur")
                        confidences.append(0)
                        cleaned_texts.append("")
                        errors.append(i)
                
                progress_bar.empty()
                status_text.empty()
                
                df_analysis['note'] = predictions
                df_analysis['emotion'] = emotions
                df_analysis['confiance'] = confidences
                df_analysis['texte_nettoye'] = cleaned_texts
                
                st.session_state.batch_results = df_analysis
                st.session_state.batch_total = total
                st.session_state.batch_text_col = text_col
                
                st.success("✅ Analyse terminée !")
                
                valid_pred = [p for p in predictions if p > 0]
                valid_em = [e for e in emotions if e != "Erreur"]
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total", total)
                col2.metric("Note moyenne", f"{np.mean(valid_pred):.2f}" if valid_pred else "N/A")
                col3.metric("Émotion dominante", Counter(valid_em).most_common(1)[0][0] if valid_em else "N/A")
                col4.metric("Confiance moyenne", f"{np.mean(confidences):.1%}" if valid_pred else "N/A")
                
                if errors:
                    st.warning(f"⚠️ {len(errors)} erreurs")
                
                col_viz1, col_viz2 = st.columns(2)
                with col_viz1:
                    df_filtered = df_analysis[df_analysis['note'] > 0]
                    if not df_filtered.empty:
                        fig = px.histogram(df_filtered, x='note', title="Distribution des notes", color='note', nbins=5)
                        fig.update_layout(showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)
                
                with col_viz2:
                    df_em = df_analysis[df_analysis['emotion'] != "Erreur"]
                    em_counts = df_em['emotion'].value_counts()
                    if not em_counts.empty:
                        fig = px.pie(values=em_counts.values, names=em_counts.index, title="Émotions")
                        st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("📊 Résultats"):
                    st.dataframe(df_analysis)
                
                csv = df_analysis.to_csv(index=False)
                st.download_button(
                    "📥 Télécharger CSV", 
                    data=csv, 
                    file_name=f"predictions_{time.strftime('%Y%m%d_%H%M%S')}.csv", 
                    mime="text/csv",
                    key="btn_download_csv_batch"
                )
        
        with col_btn2:
            if hasattr(st.session_state, 'batch_results'):
                if st.button("📊 Télécharger Rapport", use_container_width=True, key="btn_report_batch"):
                    df_results = st.session_state.batch_results
                    report_html = generate_report_from_results(df_results, metrics, "Rapport d'Analyse - Batch")
                    b64 = base64.b64encode(report_html.encode()).decode()
                    href = f'<a href="data:text/html;base64,{b64}" download="rapport_batch_{datetime.now().strftime("%Y%m%d_%H%M%S")}.html" style="text-decoration: none; background: #4CAF50; color: white; padding: 10px 20px; border-radius: 5px; display: inline-block; width: 100%; text-align: center;">📥 Télécharger le Rapport</a>'
                    st.markdown(href, unsafe_allow_html=True)
            else:
                st.info("💡 Lancez une analyse d'abord")

# ============================================
# TAB 3 : STATISTIQUES
# ============================================
with tab3:
    st.subheader("📊 Statistiques du Modèle")
    
    if df_emotions is not None:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            accuracy = metrics.get('metadata', {}).get('validation_accuracy', 0)
            st.metric("🎯 Précision", f"{accuracy*100:.1f}%")
        
        with col2:
            f1 = metrics.get('metadata', {}).get('validation_macro_f1', 0)
            st.metric("📈 F1-Score", f"{f1*100:.1f}%")
        
        with col3:
            total = len(df_emotions)
            st.metric("📊 Total avis", f"{total:,}")
        
        with col4:
            clusters = metrics.get('clustering', {}).get('final_k', 4)
            st.metric("📦 Clusters", f"{clusters}")
        
        st.subheader("🎭 Distribution des Émotions")
        col1, col2 = st.columns(2)
        
        with col1:
            counts = df_emotions['emotion_name'].value_counts()
            fig = px.pie(values=counts.values, names=counts.index, title="Répartition", color_discrete_sequence=['#FF6B6B', '#FFB74D', '#FFD93D', '#6BCB77'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.dataframe(counts.reset_index().rename(columns={'index': 'Émotion', 'emotion_name': 'Nombre'}), hide_index=True, use_container_width=True)
        
        if 'clustering' in metrics:
            st.subheader("📊 Métriques de Clustering")
            clust = metrics['clustering']
            col1, col2, col3 = st.columns(3)
            col1.metric("Silhouette", f"{clust.get('final_silhouette', 0):.3f}")
            col2.metric("Davies-Bouldin", f"{clust.get('final_davies_bouldin', 0):.3f}")
            col3.metric("Clusters", f"{clust.get('final_k', 4)}")
        
        if 'alignment' in metrics:
            st.subheader("🎯 Alignement Clusters vs Émotions")
            align = metrics['alignment']
            col1, col2 = st.columns(2)
            col1.metric("Pureté", f"{align.get('purity', 0):.3f}")
            col2.metric("ARI", f"{align.get('adjusted_rand_index', 0):.3f}")
        
        cm_file = VIS_DIR / "lstm_confusion_matrix_validation.png"
        if cm_file.exists():
            st.subheader("🧮 Matrice de Confusion")
            st.image(str(cm_file), use_container_width=True)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📊 Générer Rapport Statistiques", type="primary", use_container_width=True, key="btn_report_stats"):
                # Créer une copie du DataFrame avec les bonnes colonnes pour le rapport
                df_report = df_emotions.copy()
                # Renommer les colonnes pour correspondre à la fonction generate_report_from_results
                if 'emotion_name' in df_report.columns:
                    df_report['emotion'] = df_report['emotion_name']
                if 'emotion_label' in df_report.columns:
                    df_report['note'] = df_report['emotion_label'] + 1
                if 'stars' in df_report.columns:
                    df_report['note'] = df_report['stars']
                df_report['confiance'] = 0.85  # Valeur par défaut
                
                report_html = generate_report_from_results(df_report, metrics, "Rapport Statistiques - Données Entraînement")
                b64 = base64.b64encode(report_html.encode()).decode()
                href = f'<a href="data:text/html;base64,{b64}" download="rapport_statistiques_{datetime.now().strftime("%Y%m%d")}.html" style="text-decoration: none; background: #4CAF50; color: white; padding: 10px 20px; border-radius: 5px; display: inline-block; width: 100%; text-align: center;">📥 Télécharger le Rapport</a>'
                st.markdown(href, unsafe_allow_html=True)
    else:
        st.warning("⚠️ Données d'émotions non trouvées. Lancez le pipeline d'entraînement.")

# ============================================
# TAB 4 : ANALYSE DES DONNÉES
# ============================================
with tab4:
    st.subheader("📊 Exploration des Données")
    
    # Créer des sous-tabs pour organiser l'analyse
    sub_tab1, sub_tab2, sub_tab3 = st.tabs([
        "📊 Données Traitées",
        "📁 Données Raw (JSONL)",
        "🔧 Données Prétraitées"
    ])
    
    # ===== SUB TAB 1 : Données Traitées =====
    with sub_tab1:
        st.subheader("📊 Données Traitées")
        
        if data_dict:
            file_options = {
                "emotions": "🎭 Données avec émotions",
                "sample": "📊 Données échantillon",
                "preprocessed": "🔧 Données prétraitées",
                "clustered": "📦 Données clusterisées"
            }
            
            available = {k: file_options[k] for k in data_dict.keys() if k in file_options}
            selected = st.selectbox("Fichier :", options=list(available.keys()), format_func=lambda x: available[x], key="data_file_select")
            df = data_dict[selected]
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Lignes", f"{len(df):,}")
            col2.metric("Colonnes", len(df.columns))
            col3.metric("Manquantes", f"{df.isnull().sum().sum():,}")
            
            with st.expander("👀 Aperçu"):
                st.dataframe(df.head(10))
            
            with st.expander("📋 Structure"):
                info = pd.DataFrame({
                    "Colonne": df.columns,
                    "Type": df.dtypes.astype(str),
                    "Uniques": [df[col].nunique() for col in df.columns],
                    "Manquantes": [df[col].isnull().sum() for col in df.columns]
                })
                st.dataframe(info, hide_index=True, use_container_width=True)
            
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                with st.expander("📊 Statistiques"):
                    st.dataframe(df[numeric_cols].describe(), use_container_width=True)
            
            st.subheader("📈 Visualisations")
            
            if 'stars' in df.columns:
                fig = px.histogram(df, x='stars', title="Distribution des notes", color='stars', nbins=5)
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            if 'emotion_name' in df.columns:
                fig = px.pie(df, names='emotion_name', title="Distribution des émotions")
                st.plotly_chart(fig, use_container_width=True)
            
            if 'cleaned_text' in df.columns:
                df['length'] = df['cleaned_text'].astype(str).str.len()
                fig = px.histogram(df, x='length', title="Longueur des textes", nbins=50)
                st.plotly_chart(fig, use_container_width=True)
            
            with st.expander("☁️ Word Cloud"):
                text_col = None
                for col in ['cleaned_text', 'review_body', 'text', 'avis']:
                    if col in df.columns:
                        text_col = col
                        break
                
                if text_col:
                    texts = df[text_col].head(500).astype(str).tolist()
                    all_text = ' '.join(texts)
                    try:
                        wc = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(all_text)
                        fig, ax = plt.subplots(figsize=(10, 5))
                        ax.imshow(wc, interpolation='bilinear')
                        ax.axis('off')
                        st.pyplot(fig)
                    except:
                        st.warning("Impossible de générer le Word Cloud")
        else:
            st.warning("⚠️ Aucune donnée traitée trouvée. Lancez le pipeline d'entraînement.")
    
    # ===== SUB TAB 2 : Données Raw (JSONL) =====
    with sub_tab2:
        st.subheader("📁 Analyse des Données Raw (JSONL)")
        
        if raw_data:
            raw_file_options = {
                "train_fr": "🇫🇷 Train FR",
                "train_en": "🇬🇧 Train EN",
                "test_fr": "🇫🇷 Test FR",
                "test_en": "🇬🇧 Test EN"
            }
            
            available_raw = {k: raw_file_options[k] for k in raw_data.keys() if k in raw_file_options}
            selected_raw = st.selectbox("Fichier Raw :", options=list(available_raw.keys()), format_func=lambda x: available_raw[x], key="raw_file_select")
            df_raw = raw_data[selected_raw]
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Lignes", f"{len(df_raw):,}")
            col2.metric("Colonnes", len(df_raw.columns))
            col3.metric("Langue", "FR" if "fr" in selected_raw else "EN")
            
            with st.expander("👀 Aperçu des données raw"):
                st.dataframe(df_raw.head(10))
            
            with st.expander("📋 Structure des données raw"):
                info_raw = pd.DataFrame({
                    "Colonne": df_raw.columns,
                    "Type": df_raw.dtypes.astype(str),
                    "Uniques": [df_raw[col].nunique() for col in df_raw.columns],
                    "Manquantes": [df_raw[col].isnull().sum() for col in df_raw.columns]
                })
                st.dataframe(info_raw, hide_index=True, use_container_width=True)
            
            # EDA pour les données raw
            st.subheader("📊 Analyse Exploratoire - Données Raw")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Distribution des labels (notes)
                if 'label' in df_raw.columns:
                    # Les labels sont 0-4, on les convertit en 1-5
                    df_raw['stars'] = df_raw['label'] + 1
                    fig = px.histogram(df_raw, x='stars', title="Distribution des notes (raw)", color='stars', nbins=5)
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Longueur des textes
                if 'text' in df_raw.columns:
                    df_raw['text_length'] = df_raw['text'].astype(str).str.len()
                    fig = px.histogram(df_raw, x='text_length', title="Longueur des textes (raw)", nbins=50)
                    st.plotly_chart(fig, use_container_width=True)
            
            # Statistiques sur les textes
            if 'text' in df_raw.columns:
                st.subheader("📊 Statistiques sur les textes")
                text_stats = pd.DataFrame({
                    "Métrique": ["Moyenne", "Médiane", "Min", "Max"],
                    "Longueur": [
                        df_raw['text'].astype(str).str.len().mean(),
                        df_raw['text'].astype(str).str.len().median(),
                        df_raw['text'].astype(str).str.len().min(),
                        df_raw['text'].astype(str).str.len().max()
                    ]
                })
                text_stats['Longueur'] = text_stats['Longueur'].round(1)
                st.dataframe(text_stats, hide_index=True, use_container_width=True)
            
            # Word Cloud des données raw
            with st.expander("☁️ Word Cloud - Données Raw"):
                if 'text' in df_raw.columns:
                    texts_raw = df_raw['text'].head(500).astype(str).tolist()
                    all_text_raw = ' '.join(texts_raw)
                    try:
                        wc_raw = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(all_text_raw)
                        fig_raw, ax_raw = plt.subplots(figsize=(10, 5))
                        ax_raw.imshow(wc_raw, interpolation='bilinear')
                        ax_raw.axis('off')
                        ax_raw.set_title(f"Word Cloud - {available_raw[selected_raw]}")
                        st.pyplot(fig_raw)
                    except:
                        st.warning("Impossible de générer le Word Cloud")
        else:
            st.warning("⚠️ Aucune donnée raw trouvée dans le dossier `data/raw/`")
            st.info("💡 Les fichiers JSONL doivent être dans `data/raw/` : amazon_train_fr.jsonl, amazon_train_en.jsonl, etc.")
    
    # ===== SUB TAB 3 : Données Prétraitées =====
    with sub_tab3:
        st.subheader("🔧 Analyse des Données Prétraitées")
        
        if data_dict and 'preprocessed' in data_dict:
            df_preprocessed = data_dict['preprocessed']
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Lignes", f"{len(df_preprocessed):,}")
            col2.metric("Colonnes", len(df_preprocessed.columns))
            col3.metric("Manquantes", f"{df_preprocessed.isnull().sum().sum():,}")
            
            with st.expander("👀 Aperçu des données prétraitées"):
                st.dataframe(df_preprocessed.head(10))
            
            with st.expander("📋 Structure des données prétraitées"):
                info_pre = pd.DataFrame({
                    "Colonne": df_preprocessed.columns,
                    "Type": df_preprocessed.dtypes.astype(str),
                    "Uniques": [df_preprocessed[col].nunique() for col in df_preprocessed.columns],
                    "Manquantes": [df_preprocessed[col].isnull().sum() for col in df_preprocessed.columns]
                })
                st.dataframe(info_pre, hide_index=True, use_container_width=True)
            
            # EDA pour les données prétraitées
            st.subheader("📊 Analyse Exploratoire - Données Prétraitées")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Distribution des notes
                if 'stars' in df_preprocessed.columns:
                    fig = px.histogram(df_preprocessed, x='stars', title="Distribution des notes (prétraitées)", color='stars', nbins=5)
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Distribution des langues
                if 'langage' in df_preprocessed.columns:
                    lang_counts = df_preprocessed['langage'].value_counts()
                    fig = px.pie(values=lang_counts.values, names=lang_counts.index, title="Répartition des langues")
                    st.plotly_chart(fig, use_container_width=True)
            
            # Longueur des textes nettoyés
            if 'cleaned_text' in df_preprocessed.columns:
                st.subheader("📏 Statistiques sur les textes nettoyés")
                df_preprocessed['cleaned_length'] = df_preprocessed['cleaned_text'].astype(str).str.len()
                
                col1, col2 = st.columns(2)
                with col1:
                    fig = px.histogram(df_preprocessed, x='cleaned_length', title="Longueur des textes nettoyés", nbins=50)
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    text_stats_clean = pd.DataFrame({
                        "Métrique": ["Moyenne", "Médiane", "Min", "Max"],
                        "Longueur": [
                            df_preprocessed['cleaned_length'].mean(),
                            df_preprocessed['cleaned_length'].median(),
                            df_preprocessed['cleaned_length'].min(),
                            df_preprocessed['cleaned_length'].max()
                        ]
                    })
                    text_stats_clean['Longueur'] = text_stats_clean['Longueur'].round(1)
                    st.dataframe(text_stats_clean, hide_index=True, use_container_width=True)
            
            # Word Cloud des données prétraitées
            with st.expander("☁️ Word Cloud - Données Prétraitées"):
                if 'cleaned_text' in df_preprocessed.columns:
                    texts_clean = df_preprocessed['cleaned_text'].head(500).astype(str).tolist()
                    all_text_clean = ' '.join(texts_clean)
                    try:
                        wc_clean = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(all_text_clean)
                        fig_clean, ax_clean = plt.subplots(figsize=(10, 5))
                        ax_clean.imshow(wc_clean, interpolation='bilinear')
                        ax_clean.axis('off')
                        ax_clean.set_title("Word Cloud - Données Prétraitées")
                        st.pyplot(fig_clean)
                    except:
                        st.warning("Impossible de générer le Word Cloud")
        else:
            st.warning("⚠️ Données prétraitées non trouvées. Lancez le pipeline d'entraînement.")

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 10px;'>
        🚀 Projet Data Mining - Classification Complexe des Reviews E-commerce
        <br>
        <span style='font-size: 0.8em;'>Modèle LSTM • 4 émotions • 1-5 étoiles</span>
    </div>
""", unsafe_allow_html=True)