"""Load the saved model and predict the sentiment of one text."""
import joblib

from preprocess import clean_text


def load_model(path="model.joblib"):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{path} not found. Run sentiment_analysis.ipynb first to create it."
        ) from None


def predict_sentiment(text, model):
    """Return (label, probabilities). Raise ValueError if the text cannot be used."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please write some text first.")

    cleaned = clean_text(text)
    known_words = model.named_steps["tfidf"].transform([cleaned]).nnz
    if known_words == 0:
        raise ValueError("The model does not know these words. Please write a longer sentence in English.")

    probabilities = dict(zip(model.classes_, model.predict_proba([cleaned])[0]))
    label = max(probabilities, key=probabilities.get)
    return label, probabilities
