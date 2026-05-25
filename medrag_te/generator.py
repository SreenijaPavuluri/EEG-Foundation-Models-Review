"""
Generator module for MedRAG-TE.
Wraps google/flan-t5-small for yes/no/maybe classification on PubMedQA.
CPU-only, loaded once at module import.
"""
import re
import logging
from transformers import T5ForConditionalGeneration, T5Tokenizer

logger = logging.getLogger(__name__)

_model = None
_tokenizer = None


def _load_model():
    global _model, _tokenizer
    if _model is None:
        print("Loading google/flan-t5-small (CPU)...")
        _tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-small")
        _model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-small")
        _model.eval()
        print("Model loaded.")
    return _model, _tokenizer


PROMPT_TEMPLATE = (
    "Based on the following biomedical research context, answer the "
    "question with yes, no, or maybe.\n\n"
    "Context: {context}\n\n"
    "Question: {question}\n\n"
    "Answer (yes/no/maybe):"
)

NORAG_TEMPLATE = (
    "Based on your biomedical knowledge, answer the following question "
    "with yes, no, or maybe.\n\n"
    "Question: {question}\n\n"
    "Answer (yes/no/maybe):"
)

_parse_uncertain_count = 0


def generate_answer(question: str, retrieved_chunks: list = None) -> str:
    """
    Generate yes/no/maybe answer.
    If retrieved_chunks is None or empty, use no-RAG template.
    """
    global _parse_uncertain_count
    model, tokenizer = _load_model()

    if retrieved_chunks:
        context = " ".join(retrieved_chunks)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    else:
        prompt = NORAG_TEMPLATE.format(question=question)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True,
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=5,
        do_sample=False,
    )
    raw = tokenizer.decode(outputs[0], skip_special_tokens=True).strip().lower()

    # Parse output
    first_word = raw.split()[0] if raw.split() else ""
    if first_word in ("yes", "no", "maybe"):
        return first_word
    # Partial match
    for label in ("yes", "no", "maybe"):
        if label in raw:
            return label
    # Uncertain
    _parse_uncertain_count += 1
    logger.warning(f"Uncertain parse: '{raw}' — defaulting to 'maybe'")
    return "maybe"


def get_parse_uncertain_count() -> int:
    return _parse_uncertain_count
