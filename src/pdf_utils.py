import gc
import pymupdf
from rapidocr import RapidOCR

_ocr_engine = None

MAX_OCR_SIDE_PX = 1280
MAX_OCR_PAGES = 5
MIN_DIGITAL_TEXT_CHARS = 50


def _get_ocr_engine() -> RapidOCR:
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR(
            params={
                "Global.max_side_len": MAX_OCR_SIDE_PX,
                "Det.limit_type": "max",
                "Det.limit_side_len": 960,
                "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            }
        )
    return _ocr_engine


def _render_capped_png(page: pymupdf.Page, max_side: int = MAX_OCR_SIDE_PX) -> bytes:
    """Render a PDF page to PNG while capping its longest side to keep OCR RAM low."""
    rect = page.rect
    longest = max(rect.width, rect.height)
    scale = min(1.5, max_side / longest) if longest > 0 else 1.25
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    try:
        return pix.tobytes("png")
    finally:
        del pix


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text via PyMuPDF first; fall back to memory-capped RapidOCR for scanned PDFs."""
    text_parts: list[str] = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        # 1. Fast path: digital text extraction
        for page in doc:
            page_text = page.get_text("text").strip()
            if page_text:
                text_parts.append(page_text)

        combined = "\n".join(text_parts).strip()
        if len(combined) >= MIN_DIGITAL_TEXT_CHARS:
            return combined

        # 2. Fallback path: memory-safe RapidOCR for scanned / image PDFs
        ocr_engine = _get_ocr_engine()
        ocr_parts: list[str] = []

        for idx, page in enumerate(doc):
            if idx >= MAX_OCR_PAGES:
                break
            img_bytes = _render_capped_png(page)
            ocr_result = ocr_engine(img_bytes, use_cls=False)
            del img_bytes

            txts = getattr(ocr_result, "txts", None)
            if txts:
                ocr_parts.append("\n".join(txts))
            gc.collect()

        return "\n".join(ocr_parts).strip()