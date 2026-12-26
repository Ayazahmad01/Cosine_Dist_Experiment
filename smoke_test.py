"""Offline smoke test for the existing experiment; does not reproduce the paper."""
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import pandas as pd

import cosineDis


def test_experiment():
    categories = {
        "sports": "baseball team pitch bat innings",
        "graphics": "pixel render vertex image texture",
        "medicine": "doctor health patient clinic diagnosis",
        "politics": "government policy election legislation congress",
    }
    texts, labels = [], []
    for label, words in categories.items():
        for i in range(8):
            texts.append(f"{words} sample topic {i}")
            labels.append(label)

    with tempfile.TemporaryDirectory() as folder, patch.object(
        cosineDis, "load_data", return_value=(texts, labels)
    ):
        original_cwd = Path.cwd()
        try:
            os.chdir(folder)
            cosineDis.main()
            results = pd.read_csv("results_table.csv")
            assert results.Metric.tolist() == [
                "Cosine", "Euclidean", "Manhattan", "Jaccard"
            ]
            for col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
                assert results[col].between(0, 1).all(), f"Invalid {col}"
            assert Path("f1_comparison.png").stat().st_size > 0
        finally:
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_experiment()
    print("PASS: all four metrics, CSV and chart on synthetic data.")
