import re

MAX_TOKENS = 256
HEAD_TOKENS = 160


def clean_document_text(text: str) -> str:
    """Normalize noisy whitespace and strip scanner watermarks without losing key fields."""
    if not text:
        return ""
    text = re.sub(r"Scanned with CamScanner", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def encode_head_tail(
    text: str,
    tokenizer,
    max_length: int = MAX_TOKENS,
    head_tokens: int = HEAD_TOKENS,
) -> dict:
    """Encode text preserving both header (first 160 tokens) and footer/totals (last 94 tokens)."""
    cleaned = clean_document_text(text)

    # Guard against huge multi-page PDFs before tokenization
    if len(cleaned) > 12000:
        cleaned = cleaned[:6000] + "\n" + cleaned[-4000:]

    raw_ids = tokenizer.encode(cleaned, add_special_tokens=False)

    budget = max_length - 2  # Reserve slots for [CLS] and [SEP]
    if len(raw_ids) > budget:
        tail_tokens = budget - head_tokens
        raw_ids = raw_ids[:head_tokens] + raw_ids[-tail_tokens:]

    input_ids = [tokenizer.cls_token_id] + raw_ids + [tokenizer.sep_token_id]
    attention_mask = [1] * len(input_ids)
    return {"input_ids": input_ids, "attention_mask": attention_mask}