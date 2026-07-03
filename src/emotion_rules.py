NEGATION_WORDS = {
    "pas",
    "ne",
    "jamais",
    "aucun",
    "aucune",
    "rien",
    "sans",
    "not",
    "no",
    "never",
    "dont",
    "do not",
    "does not",
    "did not",
    "is not",
    "was not",
    "cant",
    "can not",
}

EMOJI_MAP = {
    "Colère": {"😡", "🤬", "👿"},
    "Déception": {"😢", "😞", "👎", "💔"},
    "Attente": {"⏳", "🕒", "📦", "✈️"},
    "Joie": {"😍", "🥰", "👍", "❤️", "⭐"},
}

ANGER_WORDS = {
    "arnaque",
    "catastrophe",
    "colere",
    "escroquerie",
    "fuyez",
    "furieux",
    "honte",
    "horrible",
    "inadmissible",
    "mensonge",
    "pire",
    "rage",
    "remboursement",
    "rembourser",
    "scandale",
    "voleur",
    "vol",
    "angry",
    "awful",
    "fraud",
    "hate",
    "horrible",
    "refund",
    "scam",
    "terrible",
    "thief",
    "unacceptable",
    "worst",
}

DISAPPOINTMENT_WORDS = {
    "abime",
    "bad",
    "bof",
    "broken",
    "casse",
    "cheap",
    "decevoir",
    "decu",
    "defaut",
    "defectueux",
    "disappointed",
    "dommage",
    "erreur",
    "faible",
    "fragile",
    "mal",
    "mauvais",
    "mediocre",
    "nul",
    "pauvre",
    "poor",
    "quality",
    "retour",
    "retourner",
    "useless",
    "wrong",
}

EXPECTATION_WORDS = {
    "acceptable",
    "arrived",
    "attendre",
    "attends",
    "attente",
    "average",
    "correct",
    "delay",
    "delivery",
    "esperer",
    "expected",
    "livraison",
    "long",
    "moyen",
    "normal",
    "ok",
    "passable",
    "recu",
    "retard",
    "shipping",
    "wait",
}

JOY_WORDS = {
    "adore",
    "amazing",
    "bon",
    "content",
    "excellent",
    "fantastique",
    "genial",
    "good",
    "great",
    "heureux",
    "impeccable",
    "love",
    "merci",
    "parfait",
    "perfect",
    "plait",
    "recommande",
    "satisfait",
    "satisfaction",
    "super",
    "top",
    "tres bien",
    "utile",
}

ANGER_EMOJI_WORDS = {
    "angry",
    "anger",
    "rage",
    "face with symbols",
    "pouting",
}

SAD_EMOJI_WORDS = {
    "crying",
    "sad",
    "disappointed",
    "frowning",
    "broken heart",
}

JOY_EMOJI_WORDS = {
    "smile",
    "smiling",
    "heart",
    "love",
    "star",
    "thumbs up",
}


def contains_any(text, words):
    return any(word in text for word in words)


def count_matches(text, words):
    return sum(1 for word in words if word in text)


def count_emojis(text, emotion_name):
    return count_matches(text, EMOJI_MAP[emotion_name])


def has_negation(text):
    return contains_any(text, NEGATION_WORDS)


def positive_is_negated(text):
    if not has_negation(text):
        return False
    return contains_any(text, JOY_WORDS)


def score_emotions(row):
    text = str(row["cleaned_text"]).lower()
    raw_text = str(row.get("review_body", "")).lower()

    anger_score = (
        count_matches(text, ANGER_WORDS) * 2
        + count_matches(text, ANGER_EMOJI_WORDS) * 2
        + count_emojis(raw_text, "Colère") * 2
    )
    disappointment_score = (
        count_matches(text, DISAPPOINTMENT_WORDS)
        + count_matches(text, SAD_EMOJI_WORDS)
        + count_emojis(raw_text, "Déception")
    )
    expectation_score = count_matches(text, EXPECTATION_WORDS) + count_emojis(raw_text, "Attente")
    joy_score = (
        count_matches(text, JOY_WORDS) * 2
        + count_matches(text, JOY_EMOJI_WORDS) * 2
        + count_emojis(raw_text, "Joie") * 2
    )

    negated_positive = positive_is_negated(text)
    if positive_is_negated(text):
        joy_score = 0
        disappointment_score += 1

    return {
        "Colère": anger_score,
        "Déception": disappointment_score,
        "Attente": expectation_score,
        "Joie": joy_score,
        "negation_positive": int(negated_positive),
    }


def assign_emotion(row):
    text = str(row["cleaned_text"]).lower()
    stars = int(row["stars"])
    scores = score_emotions(row)
    anger_score = scores["Colère"]
    disappointment_score = scores["Déception"]
    expectation_score = scores["Attente"]
    joy_score = scores["Joie"]

    # Priorité absolue si beaucoup de mots de colère ou de joie (score >= 4)
    if anger_score >= 4 and stars <= 3:
        return 0, "Colère"

    if joy_score >= 4 and stars >= 3:
        return 3, "Joie"

    # Règles standards
    if anger_score > 0 and stars <= 2:
        return 0, "Colère"

    if joy_score > 0 and stars >= 4:
        return 3, "Joie"

    if disappointment_score > 0 and stars <= 3:
        return 1, "Déception"

    if expectation_score > 0:
        return 2, "Attente"

    if stars <= 2:
        return 1, "Déception"

    if stars == 5 and not has_negation(text) and disappointment_score == 0 and anger_score == 0:
        return 3, "Joie"

    return 2, "Attente"


def explain_emotion_rule(row):
    stars = int(row["stars"])
    scores = score_emotions(row)
    label_id, label_name = assign_emotion(row)
    parts = [f"stars={stars}", f"rule_label={label_name}"]
    parts.extend(
        [
            f"anger_score={scores['Colère']}",
            f"deception_score={scores['Déception']}",
            f"attente_score={scores['Attente']}",
            f"joie_score={scores['Joie']}",
        ]
    )
    if scores["negation_positive"]:
        parts.append("positive_negated=1")
    return " | ".join(parts)
