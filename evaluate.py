"""Benchmark evaluation script for ClauseAnalyzer.

Loads 55 labeled contract clauses from data/benchmark_clauses.json,
evaluates ClauseAnalyzer (DeBERTa-v3 zero-shot NLI on CPU), prints a
classification report (Precision, Recall, Macro F1-Score), and saves a
confusion matrix chart to assets/confusion_matrix.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.analyzer import CANDIDATE_LABELS, ClauseAnalyzer

BENCHMARK_PATH = Path(__file__).parent / "data" / "benchmark_clauses.json"
CONFUSION_MATRIX_PATH = Path(__file__).parent / "assets" / "confusion_matrix.png"

SHORT_LABELS = [
    "Safe\nStandard",
    "Auto-Renewal\nTrap",
    "Data Selling\n/ Tracking",
    "Liability /\nPenalty",
    "Forced\nArbitration",
]


def load_benchmark(path: Path = BENCHMARK_PATH) -> tuple[list[str], list[str]]:
    """Load labeled benchmark clauses from JSON."""
    records = json.loads(path.read_text(encoding="utf-8"))
    texts = [item["text"] for item in records]
    labels = [item["label"] for item in records]
    return texts, labels


def save_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> Path:
    """Compute and save a clearly formatted confusion matrix PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=CANDIDATE_LABELS)

    fig, ax = plt.subplots(figsize=(9.5, 7.5), dpi=180)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=SHORT_LABELS)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")

    ax.set_title(
        "ClauseAnalyzer Zero-Shot Confusion Matrix (n = 55 Clauses)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold", labelpad=10)
    plt.xticks(fontsize=9.5)
    plt.yticks(fontsize=9.5)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    texts, y_true = load_benchmark()
    print(f"Loaded {len(texts)} labeled benchmark clauses across {len(CANDIDATE_LABELS)} classes.")

    analyzer = ClauseAnalyzer(device="cpu")
    analysis = analyzer.analyze_clauses(texts)
    y_pred = [item["label"] for item in analysis["clauses"]]

    print("\n=== Classification Report ===")
    report_str = classification_report(
        y_true,
        y_pred,
        labels=CANDIDATE_LABELS,
        digits=4,
        zero_division=0,
    )
    print(report_str)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CANDIDATE_LABELS,
        average="macro",
        zero_division=0,
    )
    print(
        f"Macro Summary -> Precision: {macro_p:.4f} | Recall: {macro_r:.4f} | Macro F1-Score: {macro_f1:.4f}"
    )

    out_path = save_confusion_matrix(y_true, y_pred)
    print(f"\nSaved confusion matrix to: {out_path}")


if __name__ == "__main__":
    main()
