import streamlit as st

st.title("Mon premier Streamlit")

nom = st.text_input("Votre nom")
age = st.number_input("Votre âge")

if st.button("Valider"):
    st.write(f"Bonjour {nom}, vous avez {age} ans.")

import pandas as pd

df = pd.DataFrame({
    "Nom": [nom, "B", "C"],
    "Valeur": [age, 20, 30]
})

df
col1, col2 = st.columns(2)

with col1:
    st.write("Colonne 1")

with col2:
    st.write("Colonne 2")