import os
import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.concurrency import run_in_threadpool

from src.pdf_utils import extract_text_from_pdf
from src.router import AUDIT_LOG_PATH
from src.workflow import document_workflow

app = FastAPI(
    title="AI Business Document Classifier & Router",
    description="Classifies Invoices, Orders, and Contracts using DistilBERT LoRA + LangGraph + Groq.",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/process-pdf")
async def process_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    raw_text = extract_text_from_pdf(pdf_bytes)

    if not raw_text:
        raise HTTPException(
            status_code=400,
            detail="Could not extract selectable text from this PDF (scanned image PDFs require OCR).",
        )

    initial_state = {
        "filename": file.filename,
        "pdf_bytes": pdf_bytes,
        "raw_text": raw_text,
        "category": "",
        "confidence": 0.0,
        "classification_source": "",
        "extracted_data": {},
        "is_valid": False,
        "validation_error": "",
        "retry_count": 0,
        "status": "pending",
        "saved_path": "",
    }

    result = await run_in_threadpool(document_workflow.invoke, initial_state)

    return {
        "filename": result["filename"],
        "category": result["category"],
        "lora_confidence": result["confidence"],
        "classification_source": result["classification_source"],
        "status": result["status"],
        "retries": result["retry_count"],
        "saved_path": result["saved_path"],
        "extracted_data": result["extracted_data"],
        "validation_error": result["validation_error"] or None,
    }


@app.get("/audit-log")
def get_audit_log():
    if not os.path.exists(AUDIT_LOG_PATH):
        return {"count": 0, "records": []}

    df = pd.read_csv(AUDIT_LOG_PATH).fillna("")
    return {"count": len(df), "records": df.to_dict(orient="records")}