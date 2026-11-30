# AI Business Document Classifier & Router

A cost-optimized, hybrid **Intelligent Document Processing (IDP)** pipeline that ingests digital and scanned business PDFs (**Invoices**, **Orders**, and **Contracts**), classifies them locally using a fine-tuned **DistilBERT LoRA** adapter, escalates only low-confidence edge cases to **Groq LLMs** via **LangGraph**, extracts schema-validated **Pydantic** metadata, and tracks every routing decision in a live **4-panel Streamlit dashboard**.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-4--Panel%20UI-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/DistilBERT-LoRA%20(PEFT)-EE4C2C?logo=pytorch&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)

---

## 1. The Real-World Problem

Finance, procurement, legal, healthcare, and logistics teams process hundreds to thousands of incoming PDFs daily—ranging from clean ERP-generated tax invoices to skewed mobile/CamScanner scans of pharmacy bills, purchase orders, work orders, and multi-page legal agreements.

Organizations face three operational bottlenecks when handling these documents:

1. **Manual Triage & Re-keying:** Operations teams spend hours downloading attachments, figuring out whether a document is a payment demand (Invoice) or a fulfillment request (Purchase Order), renaming files, and manually typing invoice numbers, GSTINs, and totals into downstream ERPs. Manual entry introduces costly errors and delays approval cycles.
2. **Brittle Rule-Based OCR & Templates:** Traditional OCR + fixed-template RPA scripts break immediately when a new vendor changes table layouts, sends a multi-page scan, or mixes formats (e.g., Indian GST Tax Invoices vs. Bills of Supply vs. Cash Memos).
3. **Unsustainable "LLM-for-Everything" API Bills:** Routing every single PDF blindly to a large commercial LLM solves layout variability, but creates high per-document token costs, slower latency, silent hallucinations on missing fields, and zero audit visibility.

---

## 2. How This Solution Works (Hybrid Cost-First Architecture)

Instead of paying LLM API fees for every classification decision, this system uses a **local-first, confidence-gated cascade**:

```text
Incoming PDF (Digital or Scanned CamScanner Image)
        │
        ▼
[1. Dual-Mode Ingestion] ──► PyMuPDF fast text extraction
        │                    (Automatic fallback to memory-capped RapidOCR / ONNX if < 50 chars)
        ▼
[2. Head+Tail Preprocessing] ──► Watermark cleanup + 160 head tokens + 94 tail tokens
        │                        (Preserves both document headers AND bottom totals/signatures)
        ▼
[3. Local ML Classifier] ──► Fine-Tuned DistilBERT + LoRA Adapter (1.09% trainable params, ₹0 API cost)
        │
        ├── Confidence >= 80% ──► Auto-classified locally (Groq Classification Gate SKIPPED)
        │
        └── Confidence < 80%  ──► [Groq LLM Fallback Gate] re-verifies ambiguous/unseen layouts
        │
        ▼
[4. Structured Extraction & Validation] ──► Category-specific Pydantic schemas (strict null on missing fields)
        │                                   + Retry loop on schema validation errors
        ▼
[5. Routing & Audit Trail] ──► Routed to categorized storage (invoices / orders / contracts / needs_review)
                               + Logged to audit_log.csv & rendered live in 4-Panel Dashboard
```

---

## 3. Core AI & Engineering Functionality

### Dual-Mode PDF & Memory-Safe OCR Ingestion (`src/pdf_utils.py`)
* **Fast Digital Path:** Extracts native text immediately via `PyMuPDF` (`fitz`) with sub-second latency.
* **Scanned PDF Fallback:** Automatically triggers **RapidOCR (ONNX Runtime)** when extracted digital text falls below 50 characters (e.g., phone scans, CamScanner bills).
* **Low-RAM Production Guardrails:** Caps rendered images at `1,280 px` on the longest side, limits detection tensors (`Det.limit_side_len = 960`), disables redundant angle-classification passes, bounds ONNX threads, and explicitly clears pixel buffers with garbage collection—preventing `ONNXRuntimeError: bad allocation` crashes on low-memory CPUs and AWS Free Tier instances.

### Fine-Tuned Local DistilBERT LoRA Classifier (`train_lora.py`, `src/classifier.py`, `src/text_utils.py`)
* **Parameter-Efficient Fine-Tuning (PEFT):** Adapts `distilbert-base-uncased` using LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.1` on `q_lin` and `v_lin` attention projections), training only **740,355 parameters (1.09%)** out of 67.7M total parameters. The saved adapter weighs **~3 MB** and runs smoothly on CPU.
* **Head + Tail Token Slicing (Zero Train–Serve Skew):** Standard 256-token truncation cuts off the bottom of multi-line invoices and legal contracts where `Grand Total`, `GSTIN`, and signature blocks live. Both training and inference share `encode_head_tail()` (`160` head tokens + `94` tail tokens), guaranteeing the classifier sees both top headers and bottom footers.
* **Calibrated Confidence with Label Smoothing:** Trained with `CrossEntropyLoss(label_smoothing=0.05)` and linear learning-rate warmup so softmax probabilities stay well-calibrated instead of becoming overconfident on unfamiliar document layouts.
* **Domain-Specific & Hard-Negative Dataset (`build_dataset.py`):** Trained on **1,200 balanced documents (400 per class)** combining:
  * Streamed real-world English invoices, receipts, purchase orders, and work orders from Hugging Face (`AyoubChLin/Company-document-dataset-v2`).
  * Real commercial legal provisions from `coastalcph/lex_glue` (`ledgar`).
  * Indian business document variations (**GST Tax Invoices**, **Bills of Supply**, **Pharmacy Cash Memos** with HSN/MRP/Batch columns, **Utility Bills**, **Work Orders**, **MSAs**, **NDAs**, **AMCs**) plus injected OCR/CamScanner noise.
  * **Cross-class hard negatives:** Invoices quoting a `PO Ref #`, Purchase Orders listing `GST / Estimated Total`, and Contracts referencing monthly invoicing—forcing the model to learn document intent rather than memorizing isolated keywords.

### Model Training & Benchmark Results
Trained on a Google Colab **NVIDIA T4 GPU** (`peft==0.22.0`, 80/20 stratified split: 960 train / 240 validation, 4 epochs):

| Metric | Validation Result |
| :--- | :--- |
| **Train / Validation Split** | 960 / 240 (Stratified across 3 classes) |
| **Trainable Parameters** | 740,355 / 67,696,134 (1.09%) |
| **Validation Accuracy / Macro F1** | 1.0000 / 1.0000 (Val Loss: `0.1712`) |
| **Unseen Hard-Negative Sanity Check** | 4/4 correct (`91.30%` – `95.17%` confidence) |
| **Real-World Scanned Bill Test (`Bill_02_31_Aug.pdf`)** | Improved from `59.48%` (Groq fallback) → **`97.16%`** (LoRA auto-routed, Groq gate skipped) |

> **Engineering Note:** Validation F1 reflects clean separation on the held-out split; messy real-world scans and novel vendor layouts can still drift in production—which is precisely why the **80% confidence gate + Groq fallback** remains enforced at runtime.

### Confidence-Gated Agentic Orchestration (`src/workflow.py`)
* **Stateful LangGraph Pipeline:** Manages end-to-end execution across ingestion, local classification, conditional LLM fallback, structured extraction, Pydantic validation, automated retries, and human-in-the-loop flagging (`needs_review`).
* **Zero-Hallucination Pydantic Extraction:** Enforces strict category-specific schemas (e.g., Invoice/Memo #, Vendor Name, Date, Total Amount, PO #, Contracting Parties, Summary) and explicitly returns `null` when a field does not exist in the source text instead of guessing.
* **Automated Routing & Audit Logging:** Saves processed PDFs into timestamped category directories (`local_storage/invoices/`, `orders/`, `contracts/`, `needs_review/`) and appends complete trace metadata to `audit_log.csv`.

### Interactive 4-Panel Operations Dashboard (`ui.py`)
Built in **Streamlit + Plotly + PyMuPDF** with a custom dark-slate theme:
1. **Panel 1 — Upload & Inline PDF Preview:** Drag-and-drop PDF uploader with multi-page `PyMuPDF` image rendering (supports both digital PDFs and scanned bills without browser `<iframe>` restrictions).
2. **Panel 2 — LangGraph Decision Trace:** Real-time 4-node visual pipeline (`PDF/RapidOCR` → `DistilBERT LoRA` → `Groq LLM Gate` → `Validate & Route`) showing whether the Groq fallback was skipped or triggered, LoRA confidence progress bar, retry count, and routed storage path.
3. **Panel 3 — Extracted Metadata Inspector:** Clean structured field cards (highlighting `null` fields transparently) alongside a Raw Pydantic JSON view with one-click JSON export.
4. **Panel 4 — Live Audit Dashboard:** Real-time operational KPIs (**Total Processed**, **LoRA Auto-Routed %**, **Groq Fallback %**, **Needs Review**), Plotly category breakdown & routing source charts, multi-filter searchable audit log table, and CSV export.

---

## 4. Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **OCR & PDF Processing** | PyMuPDF (`pymupdf`), RapidOCR (`rapidocr`, ONNX Runtime) |
| **Local ML & Fine-Tuning** | PyTorch, Hugging Face `transformers`, `peft` (LoRA), `datasets`, `scikit-learn` |
| **Agentic Orchestration & LLM** | LangGraph, LangChain, Groq API, Pydantic |
| **Backend API** | FastAPI, Uvicorn |
| **Frontend & Visualization** | Streamlit, Plotly, Pandas |

---

## 5. Project Structure

```text
Business_Document_Classifier/
├── .streamlit/
│   └── config.toml                 # Custom dark-slate dashboard theme
├── data/
│   └── train_dataset.csv           # 1,200-sample balanced training corpus
├── local_storage/                  # Auto-routed PDFs by category & needs_review
├── models/
│   └── lora_classifier/            # Fine-tuned DistilBERT LoRA adapter (~3 MB) & metrics.json
├── src/
│   ├── pdf_utils.py                # PyMuPDF extraction + memory-capped RapidOCR fallback
│   ├── text_utils.py               # Watermark cleanup + Head+Tail token encoder
│   ├── classifier.py               # LoRA inference + Groq fallback & structured extractor
│   └── workflow.py                 # LangGraph state machine, validation, routing & audit log
├── build_dataset.py                # Streams HF datasets + generates Indian domain & hard-negative data
├── train_lora.py                   # Stratified LoRA training, evaluation & checkpointing script
├── main.py                         # FastAPI application (/health, /process-pdf, /audit-log)
├── ui.py                           # 4-panel interactive Streamlit dashboard
├── audit_log.csv                   # Persistent processing & routing audit trail
├── requirements.txt                # Project dependencies
└── .env                            # API keys & cache paths (not committed)
```

---

## 6. Local Setup & Running the App

### Prerequisites
* Python 3.11+
* A [Groq API key](https://console.groq.com/)

### 1. Clone & Set Up Virtual Environment
```powershell
git clone <your-repo-url>
cd Business_Document_Classifier
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
HF_HOME=./hf_cache
API_BASE_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000)
```

### 3. (Optional) Rebuild Dataset & Retrain LoRA Adapter
If you want to regenerate the dataset or retrain from scratch:
```powershell
python build_dataset.py
python train_lora.py
```
*(Tip: On low-RAM laptops, train `train_dataset.csv` on Google Colab's free T4 GPU and extract the downloaded `lora_classifier` adapter weights into `models/lora_classifier/`.)*

### 4. Launch Backend & 4-Panel Dashboard
Open two activated `(venv)` terminals:

**Terminal 1 — FastAPI Backend (Port `8000`):**
```powershell
uvicorn main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit UI (Port `8501`):**
```powershell
python -m streamlit run ui.py
```

Open **`http://localhost:8501`** in your browser to upload and inspect PDFs.

---

## 7. API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check used by the Streamlit UI and cloud load balancers. |
| `POST` | `/process-pdf` | Accepts a `multipart/form-data` PDF upload, runs OCR → LoRA → LangGraph → Validation → Routing, and returns structured JSON. |
| `GET` | `/audit-log` | Returns historical processing records from `audit_log.csv` for live dashboard KPIs and charts. |

---

## 8. Roadmap (In Progress)

* **Sprint 2 — End-to-End Cost Optimization Cascade**
  * **SHA-256 Deduplication:** Hash incoming PDF bytes before OCR/ML to eliminate duplicate processing costs.
  * **Tier-1 Local Regex Extraction (`src/fast_extractor.py`):** Extract standard structured fields (Invoice/Memo #, PO #, GSTIN, Date, Net Total) locally in Python first, escalating to Groq only when mandatory fields are missing or for unstructured contracts.
  * **Active Learning Flywheel:** Log every validated `groq_fallback` sample to `data/active_learning_queue.csv` for periodic LoRA retraining so LLM spend continuously distils into the free local model.
  * **Cost-Saved KPIs:** Surface **LLM Calls Saved (%)** and estimated cost savings directly in Panel 4.
* **Phase 5 — Cloud Deployment & MLOps**
  * Replace local file routing with **AWS S3** bucket prefixes + least-privilege **IAM** policies.
  * Containerize FastAPI + Streamlit via **Docker**, automate builds with **GitHub Actions**, and deploy to **AWS EC2**.