import pandas as pd
from google_play_scraper import search, app, reviews, Sort

# Configuration
COUNTRY = "us"
LANG = "en"
N_RESULTS = 15
N_REVIEWS = 50


def search_apps(search_term):
    """
    Recherche des applications Google Play à partir d'un mot-clé
    et retourne les résultats sous forme de DataFrame.
    """

    results = search(
        search_term,
        lang=LANG,
        country=COUNTRY,
        n_hits=N_RESULTS
    )

    apps_data = []

    for result in results:
        try:
            details = app(
                result["appId"],
                lang=LANG,
                country=COUNTRY
            )

            apps_data.append({
                "appId": details.get("appId"),
                "title": details.get("title"),
                "developer": details.get("developer"),
                "category": details.get("genre"),
                "score": details.get("score"),
                "ratings": details.get("ratings"),
                "installs": details.get("installs"),
                "free": details.get("free"),
                "price": details.get("price"),
                "description": details.get("summary"),
            })

        except Exception as e:
            print(f"Erreur pour {result['appId']}: {e}")

    return pd.DataFrame(apps_data)


# ── Fonctions ajoutées pour le Sentiment Analysis ──────────────────────────────

def get_reviews(app_id, n=N_REVIEWS):
    """
    Récupère les n derniers avis textuels d'une application.
    Retourne une liste de strings.
    """
    try:
        result, _ = reviews(
            app_id,
            lang=LANG,
            country=COUNTRY,
            sort=Sort.NEWEST,
            count=n
        )
        return [r["content"] for r in result if r.get("content")]
    except Exception as e:
        print(f"Erreur reviews pour {app_id}: {e}")
        return []


def compute_sentiments(texts, classifier):
    """
    Applique un pipeline HuggingFace sur une liste de textes.
    Retourne un DataFrame avec colonnes : text, label, score.
    """
    if not texts:
        return pd.DataFrame(columns=["text", "label", "score"])

    truncated = [t[:512] for t in texts]
    predictions = classifier(truncated)

    rows = []
    for text, pred in zip(texts, predictions):
        rows.append({
            "text":  text,
            "label": pred["label"],
            "score": pred["score"]
        })
    return pd.DataFrame(rows)


def compute_app_sentiment_score(app_id, classifier):
    """
    Calcule le % positif/neutre/négatif pour une application.
    Retourne un dict.
    """
    texts = get_reviews(app_id)
    if not texts:
        return {"appId": app_id, "positive_pct": 0,
                "neutral_pct": 0, "negative_pct": 0, "n_reviews": 0}

    df = compute_sentiments(texts, classifier)
    counts = df["label"].str.lower().value_counts(normalize=True) * 100

    return {
        "appId":        app_id,
        "positive_pct": round(counts.get("positive", 0), 1),
        "neutral_pct":  round(counts.get("neutral",  0), 1),
        "negative_pct": round(counts.get("negative", 0), 1),
        "n_reviews":    len(df)
    }