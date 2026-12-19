"""Zero-shot legal clause classification and contract fairness scoring."""

from __future__ import annotations

import json
import re
from typing import Any

from transformers import pipeline

from src.parser import ContractSource, parse_contract

DEFAULT_MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
SAFE_LABEL = "Safe Standard Clause"

CANDIDATE_LABELS: list[str] = [
    "Safe Standard Clause",
    "Hidden Auto-Renewal or Cancellation Trap",
    "Third-Party Data Selling or Tracking",
    "Unfair Penalty or Liability Waiver",
    "Forced Arbitration",
]

RISKY_LABELS: set[str] = {label for label in CANDIDATE_LABELS if label != SAFE_LABEL}

WARNING_TEMPLATES: dict[str, str] = {
    "Hidden Auto-Renewal or Cancellation Trap": (
        "Watch out: this clause may automatically renew your subscription or make cancellation difficult."
    ),
    "Third-Party Data Selling or Tracking": (
        "Privacy risk: this clause may allow your personal data to be sold, shared, or tracked by third parties."
    ),
    "Unfair Penalty or Liability Waiver": (
        "Legal risk: this clause may impose unfair penalties or waive the company's liability if something goes wrong."
    ),
    "Forced Arbitration": (
        "Rights warning: this clause may force you into private arbitration and waive your right to sue in court or join a class action."
    ),
}


_DATA_NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don't|never|will\s+not|won't|shall\s+not|does\s+not)\b"
    r"[^.?!]{0,60}\b(?:sell|rent|trade|monetize)\b",
    re.IGNORECASE,
)
_DATA_AFFIRMATIVE_SELL_RE = re.compile(
    r"\b(?:may\s+sell|we\s+sell|will\s+sell|license\s+to[^.?!]{0,40}\bsell)\b",
    re.IGNORECASE,
)


def _is_negated_data_selling_promise(clause: str) -> bool:
    """Return True if *clause* explicitly promises NOT to sell user data."""
    has_negation = bool(_DATA_NEGATION_RE.search(clause))
    has_affirmative_sell = bool(_DATA_AFFIRMATIVE_SELL_RE.search(clause))
    return has_negation and not has_affirmative_sell


def generate_warning(label: str) -> str | None:
    """Return a 1-sentence plain-English warning for a risky clause label."""
    if label not in RISKY_LABELS:
        return None
    return WARNING_TEMPLATES.get(
        label,
        f"Caution: this clause was flagged as '{label}' and may limit your rights.",
    )


def calculate_fairness_score(
    analyzed_clauses: list[dict[str, Any]],
    confidence_threshold: float = 0.5,
    penalty_per_clause: int = 15,
) -> int:
    """Calculate an overall Fairness Score out of 100.

    Deducts 15 points (by default) for each high-confidence risky clause,
    clamped to the range [0, 100].
    """
    risky_count = sum(
        1
        for item in analyzed_clauses
        if item.get("label") in RISKY_LABELS
        and float(item.get("confidence", 0.0)) >= confidence_threshold
    )
    return max(0, 100 - risky_count * penalty_per_clause)


class ClauseAnalyzer:
    """Zero-shot NLI classifier for spotting dark patterns and sneaky contract clauses."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        confidence_threshold: float = 0.5,
        device: str | int = "cpu",
        hypothesis_template: str = "This text is about {}.",
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.candidate_labels = list(CANDIDATE_LABELS)
        self.hypothesis_template = hypothesis_template
        self.classifier = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=device,
        )

    def _format_result(self, clause: str, raw_output: dict[str, Any]) -> dict[str, Any]:
        labels: list[str] = raw_output["labels"]
        scores: list[float] = [float(s) for s in raw_output["scores"]]
        score_map = dict(zip(labels, scores))
        top_label = labels[0]
        top_score = scores[0]

        if (
            top_label == "Third-Party Data Selling or Tracking"
            and _is_negated_data_selling_promise(clause)
        ):
            top_label = SAFE_LABEL
            top_score = max(score_map.get(SAFE_LABEL, 0.0), 0.75)

        is_flagged = top_label in RISKY_LABELS and top_score >= self.confidence_threshold
        warning = generate_warning(top_label) if is_flagged else None

        return {
            "clause": clause,
            "label": top_label,
            "confidence": round(top_score, 4),
            "is_flagged": is_flagged,
            "warning": warning,
            "scores": {lbl: round(scr, 4) for lbl, scr in zip(labels, scores)},
        }

    def classify_clause(self, clause: str) -> dict[str, Any]:
        """Classify a single legal clause against the 5 contract risk labels."""
        raw_output = self.classifier(
            clause,
            candidate_labels=self.candidate_labels,
            hypothesis_template=self.hypothesis_template,
            multi_label=False,
        )
        return self._format_result(clause, raw_output)

    def analyze_clauses(self, clauses: list[str]) -> dict[str, Any]:
        """Classify a list of clauses and compute the overall Fairness Score."""
        if not clauses:
            return {
                "fairness_score": 100,
                "total_clauses": 0,
                "flagged_count": 0,
                "clauses": [],
            }

        raw_outputs = self.classifier(
            clauses,
            candidate_labels=self.candidate_labels,
            hypothesis_template=self.hypothesis_template,
            multi_label=False,
        )
        if isinstance(raw_outputs, dict):
            raw_outputs = [raw_outputs]

        results = [
            self._format_result(clause, output)
            for clause, output in zip(clauses, raw_outputs)
        ]
        fairness_score = calculate_fairness_score(
            results, confidence_threshold=self.confidence_threshold
        )

        return {
            "fairness_score": fairness_score,
            "total_clauses": len(results),
            "flagged_count": sum(1 for r in results if r["is_flagged"]),
            "clauses": results,
        }

    def analyze_contract(
        self,
        source: ContractSource,
        min_words: int = 40,
        max_words: int = 300,
    ) -> dict[str, Any]:
        """Parse a PDF or raw contract string and analyze all extracted clauses."""
        clauses = parse_contract(source, min_words=min_words, max_words=max_words)
        return self.analyze_clauses(clauses)


SAMPLE_SHADY_CONTRACT = """
1. Acceptance and Account Eligibility

By creating an account or using the ShadyStream platform, you confirm that you are at least eighteen years of age and legally capable of entering into a binding agreement. You agree to provide accurate contact information and to keep your login credentials confidential so that unauthorized third parties cannot access your account.

2. Automatic Renewal and Cancellation Fee

Your annual subscription will automatically renew at the end of every twelve-month billing period at our then-standard rate unless you cancel by sending a notarized physical letter via certified mail at least sixty days before your renewal date. Any cancellation request submitted online, by email, or by telephone will be deemed invalid, and early termination incurs an immediate administrative penalty of two hundred dollars.

3. Data Monetization and Advertising Partners

By using our mobile application, you grant us a perpetual, worldwide, royalty-free license to collect, aggregate, sell, and transfer your browsing history, precise GPS location, device identifiers, and behavioral profile to third-party data brokers, advertisers, and marketing affiliates for targeted advertising and commercial resale without further notice or compensation to you.

4. Limitation of Liability and Indemnification

Under no circumstances shall ShadyStream Inc. or its officers, employees, or partners be held liable for any direct, indirect, incidental, consequential, or punitive damages arising from data breaches, service outages, billing errors, or unauthorized charges, and our maximum aggregate liability to you shall never exceed one dollar regardless of the cause of action.

5. Mandatory Binding Arbitration and Class Action Waiver

You agree that any and all disputes, claims, or controversies relating to these Terms or our services shall be resolved exclusively through final and binding individual arbitration rather than in a court of law. You expressly waive your constitutional right to a jury trial and agree not to participate in any class action, consolidated proceeding, or representative lawsuit against us.
"""


if __name__ == "__main__":
    analyzer = ClauseAnalyzer()
    report = analyzer.analyze_contract(SAMPLE_SHADY_CONTRACT)
    print(json.dumps(report, indent=2))
