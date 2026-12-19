---
title: Dark Pattern & Sneaky Clause Spotter
emoji: 🔍
colorFrom: red
colorTo: yellow
sdk: streamlit
sdk_version: 1.68.0
app_file: app.py
pinned: false
---

# 🔍 UnSneak — The Dark Pattern & Sneaky Clause Spotter

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B.svg)](https://streamlit.io/)
[![Hugging Face Transformers](https://img.shields.io/badge/Transformers-DeBERTa--v3-FFD21E.svg)](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli)
[![PyMuPDF](https://img.shields.io/badge/PDF%20Parser-PyMuPDF-007ACC.svg)](https://pymupdf.readthedocs.io/)

**UnSneak** is an AI-powered contract analysis tool that inspects Terms & Conditions, privacy policies, and subscription agreements to flag dark patterns, sneaky clauses, and consumer-unfriendly legal language—running **100% on CPU**.

> **Live Demo (Hugging Face Spaces):** Deploy this repository as a Streamlit Space to share a public link here.

---

## ✨ Key Features

- **Dual Input Support**: Paste raw Terms & Conditions text or upload a `.pdf` contract (extracted cleanly with PyMuPDF).
- **Zero-Shot Legal Clause Classification**: Classifies clauses into 5 categories using `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` without GPU fine-tuning.
- **Consumer Fairness Score (0–100)**: Color-coded risk banner (Green ≥ 80, Amber 50–79, Red < 50) with plain-English 1-sentence warnings for every flagged clause.
- **Inline Risk Highlighting**: Renders the full contract with high-confidence risky clauses highlighted in **red** (≥ 70%) and moderate-confidence clauses in **yellow** (50%–69%).
- **Edge-Case Hardened**: Handles empty/corrupt PDFs, 5,000+ word contracts, multi-trap sentences, and non-selling negation clauses (`"We do NOT sell your data..."`).

---

## 🧠 NLP Architecture

1. **Document Ingestion & Clause Segmentation (`src/parser.py`)**
   - Uses **PyMuPDF (`pymupdf` / `fitz`)** to extract text from `.pdf` paths, raw `bytes`, binary streams, or pasted strings.
   - Normalizes line endings, non-breaking spaces, and redundant whitespace while preserving paragraph boundaries.
   - Segments documents into individual legal clauses between **40 and 300 words**, splitting oversized paragraphs at sentence boundaries and filtering short headings.

2. **Zero-Shot NLI Clause Classification (`src/analyzer.py`)**
   - Runs Hugging Face's `zero-shot-classification` pipeline on CPU (`device="cpu"`) with **`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`**.
   - Classifies each clause against 5 labels:
     - `Safe Standard Clause`
     - `Hidden Auto-Renewal or Cancellation Trap`
     - `Third-Party Data Selling or Tracking`
     - `Unfair Penalty or Liability Waiver`
     - `Forced Arbitration`
   - Includes a negation-promise guard so explicit consumer protections (`"We do NOT sell your data..."`) are not falsely flagged.

3. **Interactive Streamlit Dashboard (`app.py`)**
   - Provides one-click testing via **Load Sample Shady Contract**, expandable alert cards for flagged clauses, and full-document HTML risk highlighting.

---

## 📊 How the Fairness Score Is Calculated

The **Consumer Fairness Score** starts at **100** and deducts **15 points** for each high-confidence risky clause detected:

$$\text{Fairness Score} = \max\bigl(0,\; 100 - 15 \times N_{\text{risky}}\bigr)$$

Where $N_{\text{risky}}$ is the number of clauses whose top predicted label is not `Safe Standard Clause` and whose confidence is $\ge 0.50$.

| Score Range | Rating | Color |
| :--- | :--- | :--- |
| **80 – 100** | Fair / Low Risk | 🟢 Green |
| **50 – 79** | Moderate Risk | 🟡 Amber |
| **0 – 49** | High Risk / Shady | 🔴 Red |

---

## 📈 Benchmark Evaluation (`evaluate.py`)

Evaluated on a balanced **55-clause benchmark dataset** (`data/benchmark_clauses.json`, 11 clauses per class) on CPU:

| Metric | Score |
| :--- | :---: |
| **Accuracy** | `0.5818` |
| **Macro Precision** | `0.6106` |
| **Macro Recall** | `0.5818` |
| **Macro F1-Score** | `0.5727` |

![Zero-Shot Confusion Matrix](assets/confusion_matrix.png)

---

## 🚀 Running Locally

### 1. Clone the repository
```bash
git clone https://github.com/Nehal848/UnSneak-.git
cd UnSneak-
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install packages:
```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit app
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser and test with:
- `samples/consumer_friendly_privacy_policy.txt`
- `samples/predatory_subscription_agreement.txt`

### 4. Run Tests & Benchmark Evaluation
```bash
python -m unittest discover -s tests -v
python -m pytest tests/test_edge_cases.py -v
python evaluate.py
```

---

## 📁 Project Structure

```text
├── app.py                                      # Streamlit web UI
├── evaluate.py                                 # 55-clause benchmark evaluation & chart generator
├── requirements.txt                            # Python dependencies
├── README.md                                   # Project documentation & HF Spaces config
├── assets/
│   └── confusion_matrix.png                    # Saved confusion matrix visualization
├── data/
│   └── benchmark_clauses.json                  # 55 labeled contract clauses (5 classes)
├── samples/
│   ├── consumer_friendly_privacy_policy.txt    # Sample fair privacy policy
│   └── predatory_subscription_agreement.txt    # Sample predatory subscription contract
├── src/
│   ├── __init__.py
│   ├── parser.py                               # PyMuPDF text extraction & clause splitter
│   └── analyzer.py                             # DeBERTa zero-shot classifier & Fairness Score
└── tests/
    ├── __init__.py
    ├── sample_tos.txt
    ├── test_parser.py                          # Unit tests for src/parser.py
    └── test_edge_cases.py                      # Pytest suite for edge cases
```

---

## ☁️ Deploying on Hugging Face Spaces

1. Create a new **Space** on Hugging Face and select **Streamlit** as the SDK.
2. Push this repository (`app.py`, `src/`, `samples/`, `requirements.txt`, `README.md`) to the Space's Git remote.
3. The YAML metadata header at the top of `README.md` automatically configures the Space (`sdk: streamlit`, `app_file: app.py`).
