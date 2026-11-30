import json
import os
from datetime import datetime, timezone
import pandas as pd

BASE_STORAGE_DIR = "local_storage"
AUDIT_LOG_PATH = os.path.join(BASE_STORAGE_DIR, "audit_log.csv")


def route_and_log_document(
    filename: str,
    pdf_bytes: bytes,
    category: str,
    confidence: float,
    classification_source: str,
    status: str,
    retry_count: int,
    extracted_data: dict,
    validation_error: str,
) -> str:
    """Save the PDF to the appropriate local folder and append an audit log row."""
    target_folder = category if status == "routed" else "needs_review"
    target_dir = os.path.join(BASE_STORAGE_DIR, target_folder)
    os.makedirs(target_dir, exist_ok=True)

    safe_name = os.path.basename(filename)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    saved_path = os.path.join(target_dir, f"{timestamp}_{safe_name}")

    with open(saved_path, "wb") as f:
        f.write(pdf_bytes)

    log_row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "filename": safe_name,
        "category": category,
        "lora_confidence": confidence,
        "classification_source": classification_source,
        "status": status,
        "retries": retry_count,
        "validation_error": validation_error,
        "saved_path": saved_path,
        "extracted_json": json.dumps(extracted_data, ensure_ascii=False),
    }

    df = pd.DataFrame([log_row])
    file_exists = os.path.exists(AUDIT_LOG_PATH)
    df.to_csv(AUDIT_LOG_PATH, mode="a", header=not file_exists, index=False)

    return saved_path