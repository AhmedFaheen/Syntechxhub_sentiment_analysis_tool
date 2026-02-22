import streamlit as st
from sentiment_analysis import clean_text, load_model

# Load trained model
model, vectorizer = load_model()

# Page config
st.set_page_config(page_title="Sentiment Analysis Tool", page_icon="💬")

st.title("💬 Sentiment Analysis Web App")
st.write("Enter a review or text below to predict sentiment.")

# User input
user_input = st.text_area("Enter your text here:")

if st.button("Predict Sentiment"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        text_clean = clean_text(user_input)
        vector = vectorizer.transform([text_clean])
        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.success("😊 Positive Sentiment")
        else:
            st.error("😠 Negative Sentiment")
