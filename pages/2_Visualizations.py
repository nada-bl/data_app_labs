import streamlit as st

st.title("Visualisations")

if "df" in st.session_state:
    df = st.session_state["df"]

    st.bar_chart(df.set_index("title")["score"])

    st.write("Applications gratuites / payantes")
    st.write(df["free"].value_counts())

else:
    st.warning("Faites d'abord une recherche dans la page Results Table.")