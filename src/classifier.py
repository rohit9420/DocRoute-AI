import os
from typing import Literal, Optional
from dotenv import load_dotenv

# Must run before Hugging Face imports so HF_HOME points to project hf_cache
load_dotenv(override=True)

import torch
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from langchain_groq import ChatGroq
from src.text_utils import clean_document_text, encode_head_tail
from langchain_core.messages import SystemMessage, HumanMessage

BASE_MODEL_NAME = "distilbert-base-uncased"
ADAPTER_DIR = "models/lora_classifier"
LABEL2ID = {"invoices": 0, "orders": 1, "contracts": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- Category-specific Pydantic Schemas ---

class InvoiceData(BaseModel):
    invoice_number: Optional[str] = Field(default=None, description="Invoice ID or number")
    vendor_name: Optional[str] = Field(default=None, description="Issuing vendor or company")
    invoice_date: Optional[str] = Field(default=None, description="Date of invoice")
    due_date: Optional[str] = Field(default=None, description="Payment due date")
    total_amount: Optional[str] = Field(default=None, description="Total amount payable with currency")
    summary: str = Field(description="One-sentence summary of the invoice")


class OrderData(BaseModel):
    po_number: Optional[str] = Field(default=None, description="Purchase Order or Order number")
    vendor_name: Optional[str] = Field(default=None, description="Supplier or vendor name")
    delivery_address: Optional[str] = Field(default=None, description="Shipping or delivery location")
    delivery_date: Optional[str] = Field(default=None, description="Expected delivery date")
    items_summary: Optional[str] = Field(default=None, description="Key items and quantities ordered")
    summary: str = Field(description="One-sentence summary of the order")


class ContractData(BaseModel):
    agreement_type: Optional[str] = Field(default=None, description="Type of contract (e.g., MSA, NDA, Lease)")
    parties: Optional[str] = Field(default=None, description="Names of parties involved")
    effective_date: Optional[str] = Field(default=None, description="Effective or start date")
    term_or_duration: Optional[str] = Field(default=None, description="Contract duration or notice period")
    governing_law: Optional[str] = Field(default=None, description="Jurisdiction or governing law")
    summary: str = Field(description="One-sentence summary of the contract")


class FallbackClassification(BaseModel):
    category: Literal["invoices", "orders", "contracts", "needs_review"] = Field(
        description="Most accurate business document category, or needs_review if none apply."
    )
    reason: str = Field(description="Brief one-sentence justification")


SCHEMA_MAP = {
    "invoices": InvoiceData,
    "orders": OrderData,
    "contracts": ContractData,
}


# --- Model Initialization (loaded once at startup) ---

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
_base_model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
)
lora_model = PeftModel.from_pretrained(_base_model, ADAPTER_DIR).to(device)
lora_model.eval()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    temperature=0.0,
    max_retries=2,
)


# --- Inference Helpers ---

def predict_with_lora(text: str) -> tuple[str, float]:
    """Classify document text using Head+Tail encoding and the fine-tuned DistilBERT LoRA adapter."""
    encoded = encode_head_tail(text, tokenizer)
    inputs = {
        "input_ids": torch.tensor([encoded["input_ids"]], dtype=torch.long, device=device),
        "attention_mask": torch.tensor([encoded["attention_mask"]], dtype=torch.long, device=device),
    }

    with torch.no_grad():
        outputs = lora_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        conf, pred_id = torch.max(probs, dim=-1)

    return ID2LABEL[pred_id.item()], round(conf.item(), 4)


def classify_with_llm_fallback(text: str) -> dict:
    """Fallback classification via Groq when LoRA confidence is below threshold."""
    structured_llm = llm.with_structured_output(FallbackClassification, method="json_schema")
    messages = [
        SystemMessage(
            content=(
                "Classify the business document into one of: 'invoices', 'orders', 'contracts'. "
                "Return 'needs_review' if it does not clearly fit any of these three categories."
            )
        ),
        HumanMessage(content=text[:3000]),
    ]
    result = structured_llm.invoke(messages)
    return result.model_dump()


def extract_metadata(text: str, category: str, error_feedback: str = "") -> dict:
    """Extract structured JSON fields matching the document category via Groq."""
    schema = SCHEMA_MAP[category]
    structured_llm = llm.with_structured_output(schema, method="json_schema")

    system_prompt = (
        f"You are a precise document parser. Extract structured metadata from this {category[:-1]} document. "
        "Do not invent values—leave a field null if it is genuinely not present in the text."
    )
    if error_feedback:
        system_prompt += (
            f"\n\nPrevious extraction failed validation: {error_feedback}. "
            "Re-read the document carefully and fill in any missed fields if present."
        )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=text[:4000]),
    ]
    result = structured_llm.invoke(messages)
    return result.model_dump()