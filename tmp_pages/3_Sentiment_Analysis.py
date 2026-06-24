import streamlit as st
from utiles import get_reviews, compute_sentiments, compute_app_sentiment_score

st.title("Analyse de Sentiment")

if "df" not in st.session_state:
    st.warning("Faites d'abord une recherche dans la page Results Table.")
    st.stop()

df_apps = st.session_state["df"]

# ── Chargement du modèle HuggingFace (mis en cache) ───────────────────────────
@st.cache_resource(show_spinner="Chargement du modèle HuggingFace...")
def load_classifier():
    from transformers import pipeline
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        truncation=True,
        max_length=512
    )

# ── Section 1 : Score global de toutes les apps ───────────────────────────────
st.subheader("Score de sentiment par application")

if st.button("Lancer l'analyse", type="primary"):
    classifier = load_classifier()
    scores = []
    progress = st.progress(0, text="Analyse en cours...")
    app_ids    = df_apps["appId"].dropna().tolist()
    app_titles = dict(zip(df_apps["appId"], df_apps["title"]))

    for i, app_id in enumerate(app_ids):
        progress.progress((i + 1) / len(app_ids),
                          text=f"Analyse de {app_titles.get(app_id, app_id)}...")
        result = compute_app_sentiment_score(app_id, classifier)
        result["title"] = app_titles.get(app_id, app_id)
        scores.append(result)

    progress.empty()
    st.session_state["df_scores"] = scores
    st.success("Analyse terminée !")

if "df_scores" in st.session_state:
    import pandas as pd

    df_scores = pd.DataFrame(st.session_state["df_scores"])
    st.dataframe(df_scores)

    st.bar_chart(df_scores.set_index("title")[["positive_pct", "neutral_pct", "negative_pct"]])

    # ── Section 2 : Détail d'une application ──────────────────────────────────
    st.subheader("Détail des avis d'une application")

    selected_title = st.selectbox("Choisissez une application",
                                  df_apps["title"].dropna().tolist())
    selected_id = df_apps.loc[df_apps["title"] == selected_title, "appId"].values[0]

    if st.button("Analyser les avis"):
        classifier = load_classifier()
        with st.spinner(f"Récupération des avis de {selected_title}..."):
            texts = get_reviews(selected_id)
            if not texts:
                st.warning("Aucun avis récupéré pour cette application.")
            else:
                df_rev = compute_sentiments(texts, classifier)
                st.session_state["df_reviews"] = df_rev
                st.session_state["reviews_app"] = selected_title

    if "df_reviews" in st.session_state:
        df_rev   = st.session_state["df_reviews"]
        app_name = st.session_state.get("reviews_app", "")

        st.write(f"**{app_name}** — {len(df_rev)} avis analysés")

        counts = df_rev["label"].str.lower().value_counts()
        col1, col2, col3 = st.columns(3)
        col1.metric("Positifs",  int(counts.get("positive", 0)))
        col2.metric("Neutres",   int(counts.get("neutral",  0)))
        col3.metric("Négatifs",  int(counts.get("negative", 0)))

        st.write(df_rev[["text", "label", "score"]])