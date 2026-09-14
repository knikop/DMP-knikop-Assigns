import re
import spacy

_nlp = None

def _get_nlp():
    """Lazy-load spaCy so importing this module stays cheap."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "textcat"])
        _nlp.max_length = 2_000_000
    return _nlp


def warm_up():
    """Force the spaCy load at container startup instead of on the first request."""
    _get_nlp()("warm up the pipeline")


def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def lemmatize_batch(texts, batch_size=64, n_process=1):
    nlp = _get_nlp()
    return [
        " ".join(
            tok.lemma_ for tok in doc
            if not tok.is_stop and not tok.is_punct
            and tok.is_alpha and len(tok.lemma_) > 2
        )
        for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process)
    ]


def build_text(generic_text, brand_text=""):
    """Assemble model input. Used identically in training and inference."""
    lemma = lemmatize_batch([clean_text(generic_text)])[0]
    return (lemma + " " + clean_text(brand_text)).strip()


# Column groups
GENERIC_TEXT_COLS = ["Indications", "Pharmacology", "Side Effects",
                     "Precautions & Warnings", "Dosage & Administration"]
BRAND_TEXT_COLS = ["Brand Name", "Company", "Dosage Form", "Strength"]