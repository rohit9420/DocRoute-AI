from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END

from src.classifier import (
    predict_with_lora,
    classify_with_llm_fallback,
    extract_metadata,
)
from src.router import route_and_log_document

CONFIDENCE_THRESHOLD = 0.80
MAX_RETRIES = 2


class DocumentState(TypedDict):
    filename: str
    pdf_bytes: bytes
    raw_text: str
    category: str
    confidence: float
    classification_source: str
    extracted_data: dict
    is_valid: bool
    validation_error: str
    retry_count: int
    status: str
    saved_path: str


# --- Graph Nodes ---

def lora_classify_node(state: DocumentState) -> dict:
    category, confidence = predict_with_lora(state["raw_text"])
    return {
        "category": category,
        "confidence": confidence,
        "classification_source": "distilbert_lora",
    }


def llm_fallback_node(state: DocumentState) -> dict:
    fallback = classify_with_llm_fallback(state["raw_text"])
    category = fallback["category"]
    status = "needs_review" if category == "needs_review" else "pending"
    return {
        "category": category,
        "classification_source": "groq_fallback",
        "extracted_data": {},
        "is_valid": False,
        "retry_count": 0,
        "status": status,
        "validation_error": fallback["reason"] if category == "needs_review" else "",
    }


def extract_data_node(state: DocumentState) -> dict:
    extracted = extract_metadata(
        text=state["raw_text"],
        category=state["category"],
        error_feedback=state.get("validation_error", ""),
    )
    return {"extracted_data": extracted}


def validate_data_node(state: DocumentState) -> dict:
    data = state.get("extracted_data", {})
    category = state["category"]
    missing = []

    if category == "invoices":
        if not data.get("total_amount"):
            missing.append("total_amount")
    elif category == "orders":
        if not data.get("po_number"):
            missing.append("po_number")
    elif category == "contracts":
        if not data.get("agreement_type") and not data.get("parties"):
            missing.append("agreement_type or parties")

    if not missing:
        return {"is_valid": True, "validation_error": "", "status": "routed"}

    next_retry = state.get("retry_count", 0) + 1
    error_msg = f"Missing critical {category} field(s): {', '.join(missing)}"
    return {
        "is_valid": False,
        "validation_error": error_msg,
        "retry_count": next_retry,
        "status": "needs_review" if next_retry >= MAX_RETRIES else "retrying",
    }


def route_and_log_node(state: DocumentState) -> dict:
    final_status = "routed" if state.get("is_valid") else "needs_review"
    saved_path = route_and_log_document(
        filename=state["filename"],
        pdf_bytes=state["pdf_bytes"],
        category=state["category"],
        confidence=state["confidence"],
        classification_source=state["classification_source"],
        status=final_status,
        retry_count=state.get("retry_count", 0),
        extracted_data=state.get("extracted_data", {}),
        validation_error=state.get("validation_error", ""),
    )
    return {"status": final_status, "saved_path": saved_path}


# --- Conditional Edge Routers ---

def route_after_lora(state: DocumentState) -> Literal["extract_data", "llm_fallback"]:
    if state["confidence"] >= CONFIDENCE_THRESHOLD:
        return "extract_data"
    return "llm_fallback"


def route_after_fallback(state: DocumentState) -> Literal["extract_data", "route_and_log"]:
    if state["category"] == "needs_review":
        return "route_and_log"
    return "extract_data"


def route_after_validation(
    state: DocumentState,
) -> Literal["llm_fallback", "extract_data", "route_and_log"]:
    if state["is_valid"]:
        return "route_and_log"
    # If LoRA's prediction failed schema validation, escalate once to Groq to verify the category
    if state["classification_source"] == "distilbert_lora":
        return "llm_fallback"
    if state["retry_count"] >= MAX_RETRIES:
        return "route_and_log"
    return "extract_data"


# --- Compile Graph ---

def build_document_workflow():
    builder = StateGraph(DocumentState)

    builder.add_node("lora_classify", lora_classify_node)
    builder.add_node("llm_fallback", llm_fallback_node)
    builder.add_node("extract_data", extract_data_node)
    builder.add_node("validate_data", validate_data_node)
    builder.add_node("route_and_log", route_and_log_node)

    builder.add_edge(START, "lora_classify")
    builder.add_conditional_edges(
        "lora_classify", route_after_lora, ["extract_data", "llm_fallback"]
    )
    builder.add_conditional_edges(
        "llm_fallback", route_after_fallback, ["extract_data", "route_and_log"]
    )
    builder.add_edge("extract_data", "validate_data")
    builder.add_conditional_edges(
        "validate_data",
        route_after_validation,
        ["llm_fallback", "extract_data", "route_and_log"],
    )
    builder.add_edge("route_and_log", END)

    return builder.compile()


document_workflow = build_document_workflow()