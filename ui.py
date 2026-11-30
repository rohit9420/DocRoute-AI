import html
import json
import os
import pandas as pd
import plotly.express as px
import pymupdf
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
CONFIDENCE_THRESHOLD = 0.80

st.set_page_config(
    page_title="AI Document Classifier & Router",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom Styling for Header, Pipeline Trace & Metadata Cards ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .header-row {
        display: grid;
        grid-template-columns: 1fr auto 1fr;
        align-items: center;
        gap: 12px;
        margin-bottom: 1.25rem;
        padding-bottom: 0.9rem;
        border-bottom: 1px solid #1E293B;
    }
    .app-title {
        grid-column: 2;
        text-align: center;
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .header-status {
        grid-column: 3;
        justify-self: end;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .pill-green { background: rgba(16, 185, 129, 0.14); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .pill-amber { background: rgba(245, 158, 11, 0.14); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .pill-red   { background: rgba(244, 63, 94, 0.14); color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.35); }
    .pill-blue  { background: rgba(56, 189, 248, 0.14); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.35); }

    .trace-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin: 0.75rem 0 1rem 0;
    }
    .trace-node {
        border-radius: 10px;
        padding: 12px;
        border: 1px solid #1E293B;
        background: #0F172A;
    }
    .trace-node.active-green { border-color: rgba(16, 185, 129, 0.55); background: rgba(16, 185, 129, 0.08); }
    .trace-node.active-amber { border-color: rgba(245, 158, 11, 0.55); background: rgba(245, 158, 11, 0.08); }
    .trace-node.active-red   { border-color: rgba(244, 63, 94, 0.55); background: rgba(244, 63, 94, 0.08); }
    .trace-node.skipped      { opacity: 0.45; border-style: dashed; }

    .trace-step {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .trace-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #F8FAFC;
        margin-bottom: 4px;
    }
    .trace-detail {
        font-size: 0.78rem;
        color: #CBD5E1;
    }

    .field-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 10px;
        margin-top: 0.5rem;
    }
    .field-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 10px 12px;
    }
    .field-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .field-value {
        font-size: 0.95rem;
        font-weight: 600;
        color: #F8FAFC;
        word-break: break-word;
    }
    .field-null {
        font-size: 0.85rem;
        font-style: italic;
        color: #64748B;
    }
    .summary-box {
        background: rgba(56, 189, 248, 0.07);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 8px;
        padding: 10px 14px;
        margin-top: 12px;
        font-size: 0.88rem;
        color: #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Helper Functions ---

def check_backend_health() -> bool:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=2)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def fetch_audit_log() -> pd.DataFrame:
    try:
        resp = requests.get(f"{API_BASE_URL}/audit-log", timeout=5)
        if resp.status_code == 200:
            records = resp.json().get("records", [])
            if records:
                return pd.DataFrame(records)
    except requests.RequestException:
        pass
    return pd.DataFrame()


def render_pdf_page(pdf_bytes: bytes, page_index: int = 0) -> tuple[bytes, int]:
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        total_pages = len(doc)
        safe_idx = min(page_index, max(total_pages - 1, 0))
        pix = doc[safe_idx].get_pixmap(dpi=150)
        return pix.tobytes("png"), total_pages


def render_trace_html(result: dict) -> str:
    conf = float(result.get("lora_confidence", 0.0))
    source = result.get("classification_source", "")
    status = result.get("status", "")
    retries = int(result.get("retries", 0))
    category = result.get("category", "").upper()

    lora_class = "active-green" if conf >= CONFIDENCE_THRESHOLD else "active-amber"
    lora_note = f"{conf * 100:.1f}% (>= 80% gate)" if conf >= CONFIDENCE_THRESHOLD else f"{conf * 100:.1f}% (< 80% gate)"

    used_fallback = source == "groq_fallback"
    fallback_class = "active-amber" if used_fallback else "skipped"
    fallback_note = f"Re-verified → {category}" if used_fallback else "Skipped (high LoRA conf)"

    route_class = "active-green" if status == "routed" else "active-red"
    route_note = f"{status.upper()} | retries: {retries}"

    return f"""
    <div class="trace-grid">
        <div class="trace-node active-green">
            <div class="trace-step">Step 1 • Ingest</div>
            <div class="trace-title">PDF / RapidOCR</div>
            <div class="trace-detail">Text extracted</div>
        </div>
        <div class="trace-node {lora_class}">
            <div class="trace-step">Step 2 • Local ML</div>
            <div class="trace-title">DistilBERT LoRA</div>
            <div class="trace-detail">{html.escape(lora_note)}</div>
        </div>
        <div class="trace-node {fallback_class}">
            <div class="trace-step">Step 3 • Fallback</div>
            <div class="trace-title">Groq LLM Gate</div>
            <div class="trace-detail">{html.escape(fallback_note)}</div>
        </div>
        <div class="trace-node {route_class}">
            <div class="trace-step">Step 4 • Output</div>
            <div class="trace-title">Validate & Route</div>
            <div class="trace-detail">{html.escape(route_note)}</div>
        </div>
    </div>
    """


def render_metadata_cards(extracted_data: dict) -> str:
    if not extracted_data:
        return "<p class='field-null'>No structured metadata extracted for this document.</p>"

    summary = extracted_data.get("summary")
    cards = []
    for key, val in extracted_data.items():
        if key == "summary":
            continue
        label = html.escape(key.replace("_", " ").title())
        if val is None or str(val).strip() == "":
            val_html = "<div class='field-null'>Not present in document (null)</div>"
        else:
            val_html = f"<div class='field-value'>{html.escape(str(val))}</div>"
        cards.append(
            f"<div class='field-card'><div class='field-label'>{label}</div>{val_html}</div>"
        )

    grid_html = f"<div class='field-grid'>{''.join(cards)}</div>"
    if summary:
        grid_html += (
            f"<div class='summary-box'><strong>Summary:</strong> "
            f"{html.escape(str(summary))}</div>"
        )
    return grid_html


# --- Session State Initialization ---
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_pdf_bytes" not in st.session_state:
    st.session_state.last_pdf_bytes = None
if "last_filename" not in st.session_state:
    st.session_state.last_filename = None

# --- Top Header ---
backend_ok = check_backend_health()
status_pill = (
    "<span class='pill pill-green'>● FastAPI Backend Online</span>"
    if backend_ok
    else "<span class='pill pill-red'>● FastAPI Backend Offline</span>"
)

st.markdown(
    f"""
    <div class="header-row">
        <div>
            <p class="app-title">AI Business Document Classifier & Router</p>
            <p class="app-subtitle">Hybrid Pipeline: PyMuPDF + RapidOCR • Fine-Tuned DistilBERT LoRA • LangGraph • Groq Structured Extraction</p>
        </div>
        <div>{status_pill}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not backend_ok:
    st.error(
        f"Cannot reach FastAPI at `{API_BASE_URL}`. Start the backend in a separate terminal with `uvicorn main:app --reload`."
    )

# ==============================================================================
# TOP WORKSPACE: PANEL 1 (Left) + PANELS 2 & 3 (Right)
# ==============================================================================
col_left, col_right = st.columns([0.43, 0.57], gap="large")

# --- PANEL 1: Upload & Inline PDF Preview ---
with col_left:
    with st.container(border=True):
        st.subheader("1. Upload & document preview", divider="gray")
        uploaded_file = st.file_uploader(
            "Drop an Invoice, Purchase Order, Contract, or scanned bill (PDF)",
            type=["pdf"],
            help="Supports both digital PDFs and scanned CamScanner/image PDFs via automatic RapidOCR fallback.",
        )

        if uploaded_file is not None:
            pdf_bytes = uploaded_file.getvalue()
            st.session_state.last_pdf_bytes = pdf_bytes
            st.session_state.last_filename = uploaded_file.name

            run_clicked = st.button(
                "Classify & extract document",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
                disabled=not backend_ok,
            )

            if run_clicked:
                with st.spinner("Running OCR → DistilBERT LoRA → LangGraph → Groq..."):
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/process-pdf",
                            files={"file": (uploaded_file.name, pdf_bytes, "application/pdf")},
                            timeout=120,
                        )
                        if resp.status_code == 200:
                            st.session_state.last_result = resp.json()
                            st.toast("Document processed and logged!", icon=":material/check_circle:")
                        else:
                            detail = resp.json().get("detail", resp.text)
                            st.error(f"Processing failed ({resp.status_code}): {detail}")
                    except requests.RequestException as exc:
                        st.error(f"Request error: {exc}")

        if st.session_state.last_pdf_bytes:
            st.caption(f"Previewing: **{st.session_state.last_filename}**")
            try:
                with pymupdf.open(stream=st.session_state.last_pdf_bytes, filetype="pdf") as doc:
                    page_count = len(doc)
                page_idx = 0
                if page_count > 1:
                    page_num = st.slider("Page", min_value=1, max_value=page_count, value=1)
                    page_idx = page_num - 1
                img_bytes, _ = render_pdf_page(st.session_state.last_pdf_bytes, page_idx)
                st.image(img_bytes, width="stretch")
            except Exception as exc:
                st.warning(f"Could not render PDF preview: {exc}")
        else:
            st.info("Upload a PDF above to preview it side-by-side with the LangGraph routing trace.")

# --- PANEL 2 & PANEL 3 ---
with col_right:
    result = st.session_state.last_result

    # PANEL 2: LangGraph Decision Trace
    with st.container(border=True):
        st.subheader("2. LangGraph decision trace", divider="gray")

        if result:
            cat = result.get("category", "unknown").upper()
            src = result.get("classification_source", "unknown")
            status = result.get("status", "unknown")
            conf = float(result.get("lora_confidence", 0.0))

            cat_pill = f"<span class='pill pill-blue'>Category: {html.escape(cat)}</span>"
            src_pill_cls = "pill-green" if src == "distilbert_lora" else "pill-amber"
            src_pill = f"<span class='pill {src_pill_cls}'>Source: {html.escape(src)}</span>"
            st_pill_cls = "pill-green" if status == "routed" else "pill-red"
            st_pill = f"<span class='pill {st_pill_cls}'>Status: {html.escape(status.upper())}</span>"

            st.markdown(f"{cat_pill}   {src_pill}   {st_pill}", unsafe_allow_html=True)
            st.markdown(render_trace_html(result), unsafe_allow_html=True)

            st.progress(
                min(max(conf, 0.0), 1.0),
                text=f"DistilBERT LoRA confidence: {conf * 100:.2f}% (Auto-route threshold: {int(CONFIDENCE_THRESHOLD * 100)}%)",
            )

            st.caption(f"Routed file path: `{result.get('saved_path', 'N/A')}`")

            if result.get("validation_error"):
                st.warning(f"Validation / Review Note: {result['validation_error']}")
        else:
            st.info("Run a PDF through the pipeline to inspect the live LoRA confidence score, fallback trigger, and routing decision.")

    # PANEL 3: Extracted Metadata Card
    with st.container(border=True):
        st.subheader("3. Extracted metadata", divider="gray")

        if result:
            tab_cards, tab_json = st.tabs(["Structured fields", "Raw Pydantic JSON"])
            with tab_cards:
                st.markdown(
                    render_metadata_cards(result.get("extracted_data", {})),
                    unsafe_allow_html=True,
                )
            with tab_json:
                st.json(result)
                json_str = json.dumps(result, indent=2, ensure_ascii=False)
                st.download_button(
                    "Download JSON result",
                    data=json_str,
                    file_name=f"{result.get('filename', 'result')}.json",
                    mime="application/json",
                    icon=":material/download:",
                )
        else:
            st.info("Extracted Pydantic fields (Invoice #, Vendor, Total Amount, PO #, Parties) will appear here.")

# ==============================================================================
# BOTTOM FULL-WIDTH: PANEL 4 — Live Audit Dashboard
# ==============================================================================
st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

with st.container(border=True):
    hdr_col, btn_col = st.columns([0.85, 0.15], vertical_alignment="center")
    with hdr_col:
        st.subheader("4. Live audit dashboard", divider=False)
    with btn_col:
        if st.button("Refresh log", icon=":material/refresh:", width="stretch"):
            st.rerun()

    st.divider()
    audit_df = fetch_audit_log()

    if audit_df.empty:
        st.info("No documents logged yet. Process your first PDF above to populate live KPIs and charts.")
    else:
        total_docs = len(audit_df)
        lora_count = int((audit_df["classification_source"] == "distilbert_lora").sum())
        fallback_count = int((audit_df["classification_source"] == "groq_fallback").sum())
        review_count = int((audit_df["status"] == "needs_review").sum())

        lora_rate = (lora_count / total_docs) * 100
        fallback_rate = (fallback_count / total_docs) * 100

        # KPI Row
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total processed", total_docs, border=True)
        k2.metric("LoRA auto-routed", f"{lora_rate:.1f}%", delta=f"{lora_count} docs", border=True)
        k3.metric("Groq fallback", f"{fallback_rate:.1f}%", delta=f"{fallback_count} docs", border=True)
        k4.metric("Needs review", review_count, border=True)

        # Charts Row
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            cat_counts = audit_df["category"].value_counts().reset_index()
            cat_counts.columns = ["Category", "Count"]
            fig_cat = px.pie(
                cat_counts,
                names="Category",
                values="Count",
                hole=0.55,
                title="Documents by category",
                color_discrete_sequence=["#38BDF8", "#34D399", "#A78BFA", "#FB7185"],
            )
            fig_cat.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0"),
                margin=dict(t=40, b=10, l=10, r=10),
                height=270,
            )
            st.plotly_chart(fig_cat, width="stretch")

        with c2:
            src_counts = audit_df["classification_source"].value_counts().reset_index()
            src_counts.columns = ["Source", "Count"]
            fig_src = px.bar(
                src_counts,
                x="Source",
                y="Count",
                color="Source",
                title="LoRA vs. Groq fallback routing",
                color_discrete_map={
                    "distilbert_lora": "#34D399",
                    "groq_fallback": "#FBBF24",
                },
            )
            fig_src.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0"),
                showlegend=False,
                margin=dict(t=40, b=10, l=10, r=10),
                height=270,
                yaxis=dict(dtick=1, gridcolor="#1E293B"),
                xaxis=dict(title=""),
            )
            st.plotly_chart(fig_src, width="stretch")

        # Filterable Audit Table
        f1, f2, f3 = st.columns([0.35, 0.30, 0.35])
        with f1:
            selected_cats = st.multiselect(
                "Filter category",
                options=sorted(audit_df["category"].unique().tolist()),
                default=sorted(audit_df["category"].unique().tolist()),
            )
        with f2:
            selected_status = st.multiselect(
                "Filter status",
                options=sorted(audit_df["status"].unique().tolist()),
                default=sorted(audit_df["status"].unique().tolist()),
            )
        with f3:
            search_term = st.text_input(
                "Search filename or JSON",
                placeholder="e.g., NEUROPLUS, INV-2026...",
            )

        filtered_df = audit_df[
            audit_df["category"].isin(selected_cats)
            & audit_df["status"].isin(selected_status)
        ]
        if search_term.strip():
            mask = (
                filtered_df["filename"].astype(str).str.contains(search_term, case=False, na=False)
                | filtered_df["extracted_json"].astype(str).str.contains(search_term, case=False, na=False)
            )
            filtered_df = filtered_df[mask]

        display_cols = [
            "timestamp_utc",
            "filename",
            "category",
            "lora_confidence",
            "classification_source",
            "status",
            "retries",
            "saved_path",
            "extracted_json",
        ]
        existing_cols = [c for c in display_cols if c in filtered_df.columns]
        st.dataframe(
            filtered_df[existing_cols].iloc[::-1],
            width="stretch",
            hide_index=True,
        )

        st.download_button(
            "Export filtered audit log (CSV)",
            data=filtered_df.to_csv(index=False),
            file_name="audit_log_export.csv",
            mime="text/csv",
            icon=":material/download:",
        )