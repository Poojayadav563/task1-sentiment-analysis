"""Tests for the project.  Run with:  python -m unittest -v"""
import unittest

from predict import load_model, predict_sentiment
from preprocess import clean_text


class TestCleaning(unittest.TestCase):
    def test_removes_links_and_names(self):
        self.assertEqual(clean_text("@united great flight http://t.co/abc"), "great flight")

    def test_keeps_not(self):
        self.assertIn("not", clean_text("The food was not good").split())
        self.assertIn("not", clean_text("They didn't help").split())

    def test_removes_stop_words(self):
        self.assertEqual(clean_text("the is a"), "")

    def test_lemmatizes(self):
        self.assertEqual(clean_text("delayed flights"), "delay flight")


class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def label(self, text):
        return predict_sentiment(text, self.model)[0]

    def test_positive(self):
        self.assertEqual(self.label("Thank you, the crew was amazing!"), "positive")

    def test_negative(self):
        self.assertEqual(self.label("Worst airline, my bag is lost and nobody helps"), "negative")

    def test_neutral(self):
        self.assertEqual(self.label("What time does the flight to Boston leave?"), "neutral")

    def test_not_good_is_negative(self):
        self.assertEqual(self.label("The food was not good"), "negative")

    def test_restaurant_and_product_reviews(self):
        self.assertEqual(self.label("The food was delicious"), "positive")
        self.assertEqual(self.label("This phone is bad and the battery died"), "negative")

    def test_probabilities_add_up_to_one(self):
        _, probabilities = predict_sentiment("great flight", self.model)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)

    def test_capital_letters_do_not_matter(self):
        self.assertEqual(self.label("GREAT FLIGHT"), self.label("great flight"))

    def test_very_long_text(self):
        self.assertEqual(self.label("great flight " * 5000), "positive")

    def test_invalid_input_gives_clear_error(self):
        for bad in ["", "   ", None, 123, "12345 !!!", "😀😀", "http://t.co/abc", "xqzv wkjp"]:
            with self.subTest(text=bad), self.assertRaises(ValueError):
                predict_sentiment(bad, self.model)

    def test_missing_model_gives_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            load_model("no_such_file.joblib")


if __name__ == "__main__":
    unittest.main()
