"""Text cleaning used by both the notebook and the web app."""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

# Download the word lists only if they are not on this computer yet.
for package in ("stopwords", "wordnet"):
    try:
        nltk.data.find(f"corpora/{package}")
    except LookupError:
        nltk.download(package, quiet=True)

# These words flip the meaning of a sentence, so we do not remove them.
KEEP = {"no", "not", "nor", "but", "very", "too"}
STOP_WORDS = set(stopwords.words("english")) - KEEP

tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True)
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).replace("\u2019", "'").replace("&amp;", " and ")
    text = re.sub(r"http\S+|@\w+", " ", text)           # remove links and @names
    text = re.sub(r"can't", "can not", text, flags=re.I)
    text = re.sub(r"won't", "will not", text, flags=re.I)
    text = re.sub(r"n't\b", " not", text, flags=re.I)    # didn't -> did not
    words = []
    for token in tokenizer.tokenize(text):
        token = token.lstrip("#")
        if not token.isalpha() or token in STOP_WORDS:
            continue
        token = lemmatizer.lemmatize(token, pos="v")     # delayed -> delay
        words.append(lemmatizer.lemmatize(token))        # flights -> flight
    return " ".join(words)
