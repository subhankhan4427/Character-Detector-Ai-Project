"""Check the API's 70% display rule without depending on a trained checkpoint."""

import io
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import app


class FixedModel:
    def __init__(self, first_probability: float):
        self.first_probability = first_probability

    def __call__(self, _):
        return torch.tensor([[math.log(self.first_probability), math.log(1 - self.first_probability)]])


class PredictionDisplayTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.image = (Path(__file__).resolve().parents[1] / "samples" / "A.png").read_bytes()

    def predict_with(self, first_probability: float, category: str = "all", labels: list[str] | None = None):
        labels = labels or ["A", "B"]
        with patch.object(app, "model", FixedModel(first_probability)), patch.object(app, "labels", labels):
            return self.client.post(
                "/api/predict", data={"image": (io.BytesIO(self.image), "A.png"), "category": category}
            )

    def test_high_score_shows_only_best(self):
        response = self.predict_with(0.71)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json["predictions"]), 1)
        self.assertEqual(response.json["predictions"][0]["character"], "A")

    def test_low_score_shows_two_choices(self):
        response = self.predict_with(0.60)
        self.assertEqual(response.status_code, 200)
        self.assertEqual([p["character"] for p in response.json["predictions"]], ["A", "B"])

    def test_digit_choice_excludes_letter(self):
        response = self.predict_with(0.80, category="digit", labels=["B", "8"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual([p["character"] for p in response.json["predictions"]], ["8"])


if __name__ == "__main__":
    unittest.main()
