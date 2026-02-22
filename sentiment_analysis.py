import re
import string
import pickle

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def save_model(model, vectorizer, path="model/sentiment_model.pkl"):
    with open(path, "wb") as f:
        pickle.dump((model, vectorizer), f)


def load_model(path="model/sentiment_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)
