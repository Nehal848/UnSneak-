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

# 🔍 The Dark Pattern & Sneaky Clause Spotter

An AI-powered contract analysis tool that inspects Terms & Conditions, privacy policies, and subscription agreements to flag sneaky clauses, dark patterns, and consumer-unfriendly legal language—running entirely on CPU.

---

## 🧠 NLP Architecture

The analysis pipeline is split into two modular stages:

1. **Document Ingestion & Clause Segmentation (`src/parser.py`)**
   - Uses **PyMuPDF (`pymupdf` / `fitz`)** to extract text from uploaded `.pdf` files, raw `bytes`, binary streams, or pasted plain text.
   - Normalizes line endings, non-breaking spaces, and redundant whitespace while preserving paragraph boundaries.
   - Segments the cleaned document into individual legal clauses between **40 and 300 words** (splitting oversized paragraphs at sentence boundaries or bounded word chunks and filtering out short section headings).

2. **Zero-Shot NLI Clause Classification (`src/analyzer.py`)**
   - Uses Hugging Face's `zero-shot-classification` pipeline powered by **`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`** on CPU (`device="cpu"`), requiring no task-specific GPU fine-tuning.
   - Evaluates each extracted clause against 5 consumer-risk categories:
     - `Safe Standard Clause`
     - `Hidden Auto-Renewal or Cancellation Trap`
     - `Third-Party Data Selling or Tracking`
     - `Unfair Penalty or Liability Waiver`
     - `Forced Arbitration`
   - Generates a **1-sentence plain-English warning** for every flagged risky clause.

3. **Interactive Streamlit Dashboard (`app.py`)**
   - Supports both **pasted Terms & Conditions text** and **`.pdf` file uploads**.
   - Displays a color-coded **Consumer Fairness Score** banner and summary metrics at the top.
   - Lists all detected sneaky clauses in expandable alert cards (`st.expander`).
   - Renders the full contract below with risky clauses highlighted in **red** (high confidence $\ge 70\%$) or **yellow** (moderate confidence $50\%\text{–}69\%$).

---

## 📊 How the Fairness Score Is Calculated

The **Consumer Fairness Score** starts at **100** (completely fair) and deducts **15 points** for each high-confidence risky clause detected:

$$\text{Fairness Score} = \max\bigl(0,\; 100 - 15 \times N_{\text{risky}}\bigr)$$

Where $N_{\text{risky}}$ is the number of clauses whose top predicted label is not `Safe Standard Clause` and whose confidence score meets or exceeds the threshold (`0.50` by default).

| Score Range | Rating | Color |
| :--- | :--- | :--- |
| **80 – 100** | Fair / Low Risk | 🟢 Green |
| **50 – 79** | Moderate Risk | 🟡 Amber |
| **0 – 49** | High Risk / Shady | 🔴 Red |

---

## 🚀 Running Locally

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd "The Dark Pattern & Sneaky Clause Spotter"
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
Then open `http://localhost:8501` in your browser. You can test immediately using the files in `samples/`:
- `samples/consumer_friendly_privacy_policy.txt`
- `samples/predatory_subscription_agreement.txt`

### 4. Run unit tests & CLI smoke test
```bash
python -m unittest discover -s tests -v
python -m src.analyzer
```

---

## 📁 Project Structure

```text
├── app.py                                      # Streamlit web UI
├── requirements.txt                            # Python dependencies
├── README.md                                   # Project documentation & HF Spaces config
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
    └── test_parser.py                          # Unit tests for src/parser.py
```

---

## ☁️ Deploying on Hugging Face Spaces

1. Create a new **Space** on Hugging Face and select **Streamlit** as the SDK.
2. Push this repository (`app.py`, `src/`, `samples/`, `requirements.txt`, `README.md`) to the Space's Git remote.
3. The YAML metadata header at the top of this `README.md` automatically configures the Space (`sdk: streamlit`, `app_file: app.py`).
