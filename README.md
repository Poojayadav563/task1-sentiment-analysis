# Sentiment Analysis of Posts and Reviews

**Author:** Pooja Yadav
**Internship:** Slash Mark, Task 1

This project reads a social post, product review or restaurant review and says if it is **positive**, **negative** or **neutral**.

| Positive | Negative |
|---|---|
| ![Positive result](screenshots/positive.png) | ![Negative result](screenshots/negative.png) |

| Neutral | Invalid input |
|---|---|
| ![Neutral result](screenshots/neutral.png) | ![Error message](screenshots/invalid_input.png) |

## Features

- Cleans text: tokenize, remove stop-words (but keep "not" and "no"), lemmatize
- Turns text into numbers with TF-IDF
- Trains and compares Logistic Regression and Linear SVM
- Shows accuracy, F1 score and a confusion matrix
- Web app that shows the result and the probability of each class
- Clear error messages for empty text, numbers, emojis, links and unknown words
- 14 automatic tests

## How the data flows

`dataset.csv` → clean text (`preprocess.py`) → TF-IDF → model → `model.joblib` → `predict.py` → web app (`app.py`)

## Results (3,278 test texts the model has never seen)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline (always says "negative") | 61.4% | 0.254 |
| Logistic Regression | 76.9% | 0.723 |
| Linear SVM | 79.1% | 0.730 |

The SVM scores slightly higher. The app uses Logistic Regression because it also gives a probability for each class.

Logistic Regression accuracy by source: restaurant reviews 79.9%, product reviews 78.3%, tweets 76.6%.

![Confusion matrix](confusion_matrix.png)

## Setup

**Option 1: Google Colab (nothing to install)**

1. Open `sentiment_analysis.ipynb` in Colab
2. Upload `dataset.csv` in the Files panel
3. Click *Runtime > Run all*

**Option 2: on a computer (Python 3.12 or 3.13)**

```
pip install -r requirements.txt
streamlit run app.py
```

## Testing

```
python -m unittest -v
```

The tests cover normal sentences and edge cases: empty text, only numbers, only emojis, only a link, unknown words, very long text and a missing model file. All 14 tests pass.

## Files

| File | What it is |
|---|---|
| `sentiment_analysis.ipynb` | Main notebook with all steps and results |
| `preprocess.py` | Text cleaning |
| `predict.py` | Input checks and prediction |
| `app.py` | Web app |
| `test_project.py` | Tests |
| `model.joblib` | Saved model |
| `dataset.csv` | Dataset |

## Deployment tips

- The app can be hosted for free on Streamlit Community Cloud: connect this repository and choose `app.py`.
- Use the same scikit-learn version for training and for the app. That is why it is fixed in `requirements.txt`.
- Use the same cleaning code for training and for prediction. Here both use `preprocess.py`.

## Limitations

- Most of the training data is English tweets about airlines, so it makes more mistakes on other topics.
- The review data has no neutral examples, so neutral is learned only from tweets.
- Neutral is the hardest class (F1 0.59). It is often confused with negative.
- It does not understand sarcasm.

## Dataset

`dataset.csv` joins two public datasets (16,640 rows, 16,413 after removing duplicates). Only the text, the label and the source are kept.

- **Tweets:** Twitter US Airline Sentiment by CrowdFlower, from [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment), licence CC BY-NC-SA 4.0
- **Restaurant and product reviews:** Yelp and Amazon parts of [Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences), from the paper "From Group to Individual Labels using Deep Features", Kotzias et al., KDD 2015
