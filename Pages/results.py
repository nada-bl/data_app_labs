import streamlit as st
from utiles import search_apps

st.title("Recherche d'applications")

query = st.text_input("Entrez un mot-clé")

if st.button("Rechercher") and query:
    df = search_apps(query)

    # Sauvegarde pour la page des visualisations
    st.session_state["df"] = df

    st.dataframe(df)