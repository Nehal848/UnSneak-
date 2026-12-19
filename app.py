"""Streamlit web application for The Dark Pattern & Sneaky Clause Spotter."""

from __future__ import annotations

import html
import re
from typing import Any

import streamlit as st

from src.analyzer import SAMPLE_SHADY_CONTRACT, ClauseAnalyzer
from src.parser import clean_text, extract_text, split_into_clauses

st.set_page_config(
    page_title="Dark Pattern & Sneaky Clause Spotter",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading AI legal clause analyzer (CPU)...")
def load_analyzer() -> ClauseAnalyzer:
    """Load and cache the DeBERTa zero-shot clause analyzer."""
    return ClauseAnalyzer(device="cpu")


def _score_theme(score: int) -> tuple[str, str, str]:
    """Return (label, hex_color, bg_tint) for a Consumer Fairness Score."""
    if score >= 80:
        return ("Fair / Low Risk", "#16a34a", "#dcfce7")
    if score >= 50:
        return ("Moderate Risk", "#d97706", "#fef3c7")
    return ("High Risk / Shady", "#dc2626", "#fee2e2")


def _render_score_banner(report: dict[str, Any]) -> None:
    """Render the top color-coded Consumer Fairness Score and summary metrics."""
    score = int(report["fairness_score"])
    rating_label, color, bg_tint = _score_theme(score)

    col_score, col_total, col_flagged = st.columns([1.4, 1, 1])

    with col_score:
        st.markdown(
            f"""
            <div style="
                background-color: {bg_tint};
                border: 2px solid {color};
                border-radius: 12px;
                padding: 16px 20px;
            ">
                <div style="font-size: 0.85rem; font-weight: 600; color: #334155; text-transform: uppercase; letter-spacing: 0.04em;">
                    Consumer Fairness Score
                </div>
                <div style="display: flex; align-items: baseline; gap: 12px; margin-top: 4px;">
                    <span style="font-size: 2.5rem; font-weight: 800; color: {color}; line-height: 1.1;">
                        {score} / 100
                    </span>
                    <span style="font-size: 1rem; font-weight: 700; color: {color};">
                        {rating_label}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_total:
        st.metric("Clauses Analyzed", report["total_clauses"])

    with col_flagged:
        st.metric("Sneaky Clauses Flagged", report["flagged_count"])


def _render_flagged_clauses(clauses: list[dict[str, Any]]) -> None:
    """Render expandable alert cards for all detected sneaky clauses."""
    flagged = [item for item in clauses if item.get("is_flagged")]
    st.subheader(f"Detected Sneaky Clauses ({len(flagged)})")

    if not flagged:
        st.success("No high-confidence sneaky clauses or dark patterns were detected.")
        return

    for idx, item in enumerate(flagged, start=1):
        confidence = float(item["confidence"])
        is_high = confidence >= 0.70
        icon = "🚨" if is_high else "⚠️"
        title = f"{icon} #{idx}: {item['label']} ({confidence:.0%} confidence)"

        with st.expander(title, expanded=True):
            warning_text = item.get("warning") or "This clause may restrict your rights."
            if is_high:
                st.error(warning_text)
            else:
                st.warning(warning_text)

            st.markdown("**Clause Text:**")
            st.markdown(f"> {item['clause']}")


def _highlight_contract_html(full_text: str, clauses: list[dict[str, Any]]) -> str:
    """Render the full contract with risky clauses highlighted in red or yellow."""
    normalized_paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n{2,}", full_text)
        if p.strip()
    ]
    escaped_full = html.escape("\n\n".join(normalized_paragraphs))

    for item in clauses:
        if not item.get("is_flagged"):
            continue
        clause_text = item["clause"]
        escaped_clause = html.escape(clause_text)
        confidence = float(item["confidence"])
        label = html.escape(item["label"])

        if confidence >= 0.70:
            bg_color = "#fee2e2"
            border_color = "#dc2626"
            text_color = "#7f1d1d"
            badge_bg = "#dc2626"
        else:
            bg_color = "#fef3c7"
            border_color = "#d97706"
            text_color = "#78350f"
            badge_bg = "#d97706"

        replacement = (
            f'<div style="background-color: {bg_color}; border-left: 4px solid {border_color}; '
            f'color: {text_color}; padding: 10px 14px; border-radius: 6px; margin: 10px 0;">'
            f'<span style="display: inline-block; background-color: {badge_bg}; color: #ffffff; '
            f'font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 999px; '
            f'margin-bottom: 6px;">{label} · {confidence:.0%}</span><br/>'
            f"{escaped_clause}</div>"
        )

        if escaped_clause in escaped_full:
            escaped_full = escaped_full.replace(escaped_clause, replacement, 1)

    paragraphs = [p.strip() for p in escaped_full.split("\n\n") if p.strip()]
    rendered_blocks: list[str] = []
    for block in paragraphs:
        if block.startswith("<div "):
            rendered_blocks.append(block)
        else:
            rendered_blocks.append(f'<p style="margin: 8px 0; line-height: 1.6;">{block}</p>')

    return "\n".join(rendered_blocks)


def _render_full_contract(full_text: str, clauses: list[dict[str, Any]]) -> None:
    """Render the full contract section with color legend and highlighted risky clauses."""
    st.subheader("Full Contract (Risky Clauses Highlighted)")
    st.caption(
        "Highlight key: 🔴 Red = High-confidence risk (≥ 70%)  |  🟡 Yellow = Moderate-confidence risk (50%–69%)"
    )
    contract_html = _highlight_contract_html(full_text, clauses)
    st.markdown(
        f"""
        <div style="
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 18px 22px;
            background-color: #ffffff;
            color: #1e293b;
            font-size: 0.96rem;
            line-height: 1.65;
        ">
            {contract_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.title("🔍 The Dark Pattern & Sneaky Clause Spotter")
    st.write(
        "Paste Terms & Conditions text or upload a `.pdf` contract to detect hidden auto-renewals, "
        "data-selling clauses, unfair liability waivers, and forced arbitration."
    )

    if "contract_text_input" not in st.session_state:
        st.session_state["contract_text_input"] = ""

    tab_paste, tab_pdf = st.tabs(["📝 Paste Terms & Conditions", "📄 Upload PDF"])

    pasted_text = ""
    uploaded_pdf = None

    with tab_paste:
        col_btn, _ = st.columns([1, 3])
        with col_btn:
            if st.button("Load Sample Shady Contract", use_container_width=True):
                st.session_state["contract_text_input"] = SAMPLE_SHADY_CONTRACT.strip()

        pasted_text = st.text_area(
            "Terms & Conditions Text",
            key="contract_text_input",
            height=220,
            placeholder="Paste contract or Terms of Service text here...",
        )

    with tab_pdf:
        uploaded_pdf = st.file_uploader(
            "Upload a contract PDF",
            type=["pdf"],
            help="Text will be extracted automatically using PyMuPDF.",
        )

    analyze_clicked = st.button("Analyze Contract", type="primary")

    if analyze_clicked:
        source: Any = None
        if uploaded_pdf is not None:
            source = uploaded_pdf
        elif pasted_text.strip():
            source = pasted_text.strip()

        if source is None:
            st.warning("Please paste some Terms & Conditions text or upload a `.pdf` file first.")
            return

        with st.spinner("Extracting clauses and running AI analysis..."):
            raw_text = extract_text(source)
            cleaned_text = clean_text(raw_text)
            clauses = split_into_clauses(cleaned_text)

            if not clauses:
                st.warning(
                    "No legal clauses between 40 and 300 words were found. "
                    "Please provide a longer contract or Terms of Service document."
                )
                return

            analyzer = load_analyzer()
            report = analyzer.analyze_clauses(clauses)

        st.session_state["analysis_result"] = {
            "full_text": cleaned_text,
            "report": report,
        }

    if "analysis_result" in st.session_state:
        saved = st.session_state["analysis_result"]
        report = saved["report"]
        full_text = saved["full_text"]

        st.divider()
        _render_score_banner(report)
        st.write("")
        _render_flagged_clauses(report["clauses"])
        st.write("")
        _render_full_contract(full_text, report["clauses"])


if __name__ == "__main__":
    main()
