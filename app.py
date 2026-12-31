"""Small web app for the sentiment model.  Run with:  streamlit run app.py"""
import streamlit as st

from predict import load_model, predict_sentiment

st.title("Sentiment Analysis")
st.write("Write a social post or review. The model says if it is positive, negative or neutral.")

try:
    model = load_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

text = st.text_area("Your text", "The food was delicious and the staff were very helpful!")

if st.button("Check sentiment"):
    try:
        label, probabilities = predict_sentiment(text, model)
    except ValueError as error:
        st.warning(str(error))
    else:
        st.subheader(f"Result: {label.upper()}")
        for name, probability in probabilities.items():
            st.write(f"{name}: {probability:.0%}")
            st.progress(float(probability))
