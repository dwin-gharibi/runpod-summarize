import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import runpod
except Exception:
    runpod = None

try:
    import requests
except Exception:
    requests = None

try:
    import torch
except Exception:
    torch = None

try:
    import transformers
    from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
except Exception:
    transformers = None
    pipeline = None
    AutoTokenizer = None
    AutoModelForSeq2SeqLM = None

try:
    import nltk
    from nltk.tokenize import sent_tokenize as _nltk_sent_tokenize
except Exception:
    nltk = None
    _nltk_sent_tokenize = None

try:
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer as SumyTokenizer
    from sumy.summarizers.text_rank import TextRankSummarizer
    _SUMY_AVAILABLE = True
except Exception:
    PlaintextParser = None
    SumyTokenizer = None
    TextRankSummarizer = None
    _SUMY_AVAILABLE = False




_ALLOWED_MODELS = {
    "facebook/bart-large-cnn",
    "facebook/bart-large-xsum",
    "google/pegasus-xsum",
    "google/pegasus-cnn_dailymail",
    "google/pegasus-large",
    "philschmid/bart-large-cnn-samsum",
    "google/long-t5-tglobal-base",
    "pszemraj/long-t5-tglobal-base-16384-book-summary",
}


_MODEL_MAX_INPUT_TOKENS = {
    "facebook/bart-large-cnn": 1024,
    "facebook/bart-large-xsum": 1024,
    "google/pegasus-xsum": 512,
    "google/pegasus-cnn_dailymail": 1024,
    "google/pegasus-large": 1024,
    "philschmid/bart-large-cnn-samsum": 1024,
    "google/long-t5-tglobal-base": 4096,
    "pszemraj/long-t5-tglobal-base-16384-book-summary": 16384,
}


_DEFAULT_MODEL = os.getenv("SUMMARIZE_MODEL", "facebook/bart-large-cnn")
_VALID_MODES = {"abstractive", "extractive", "bullets", "key_points"}




_SUMMARIZER_CACHE: Dict[Tuple[str, str], Any] = {}
_TOKENIZER_CACHE: Dict[str, Any] = {}


def _resolve_device(device: Optional[str]) -> str:
    if device:
        return device
    if torch is not None:
        try:
            if hasattr(torch, "cuda") and torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


def _device_index(device: str) -> int:
    """Map device string to HF pipeline device int (-1 for cpu)."""
    if isinstance(device, str) and device.startswith("cuda"):
        return 0
    return -1


def get_tokenizer(model_name: str) -> Any:
    if AutoTokenizer is None:
        raise RuntimeError("transformers not available; cannot load tokenizer.")
    tok = _TOKENIZER_CACHE.get(model_name)
    if tok is None:
        tok = AutoTokenizer.from_pretrained(model_name)
        _TOKENIZER_CACHE[model_name] = tok
    return tok


def get_summarizer(model_name: str, device: Optional[str] = None) -> Any:
    """Return a cached HuggingFace summarization pipeline."""
    if pipeline is None:
        raise RuntimeError(
            "transformers.pipeline not available; cannot build summarizer."
        )
    dev = _resolve_device(device)
    key = (model_name, dev)
    pipe = _SUMMARIZER_CACHE.get(key)
    if pipe is None:
        pipe = pipeline(
            "summarization",
            model=model_name,
            tokenizer=model_name,
            device=_device_index(dev),
        )
        _SUMMARIZER_CACHE[key] = pipe
    return pipe




_DEFAULT_CHUNK_SIZE = 900
_DEFAULT_CHUNK_OVERLAP = 50


def _model_default_chunk_size(model_name: str) -> int:
    """Pick a safe chunk size (tokens) below the model's max."""
    cap = _MODEL_MAX_INPUT_TOKENS.get(model_name, 1024)
    if cap >= 4096:
        return max(1024, cap // 2)
    if cap >= 1024:
        return max(256, cap - 124)
    return max(128, cap - 64)


def chunk_text_by_tokens(
    text: str,
    tokenizer: Any,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """Split text into overlapping token windows using the model tokenizer.

    A pure function so tests can pass a stub tokenizer.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    if chunk_size <= 0:
        return [text]
    if chunk_overlap < 0:
        chunk_overlap = 0
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)

    if hasattr(ids, "ids"):
        ids = list(ids.ids)
    elif not isinstance(ids, list):
        ids = list(ids)

    n = len(ids)
    if n <= chunk_size:
        return [text]

    step = max(1, chunk_size - chunk_overlap)
    chunks: List[str] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        window = ids[start:end]
        try:
            piece = tokenizer.decode(window, skip_special_tokens=True)
        except TypeError:
            piece = tokenizer.decode(window)
        if isinstance(piece, str) and piece.strip():
            chunks.append(piece.strip())
        if end >= n:
            break
        start += step
    return chunks


def chunk_text_by_chars(
    text: str, chunk_size: int = 3500, chunk_overlap: int = 200
) -> List[str]:
    """Fallback character-based chunker when no tokenizer is available."""
    if not isinstance(text, str) or not text.strip():
        return []
    if len(text) <= chunk_size:
        return [text]
    step = max(1, chunk_size - chunk_overlap)
    out: List[str] = []
    i = 0
    while i < len(text):
        out.append(text[i : i + chunk_size].strip())
        if i + chunk_size >= len(text):
            break
        i += step
    return [c for c in out if c]




_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\(])")


def split_sentences(text: str) -> List[str]:
    """Split text into sentences with NLTK when available, regex otherwise."""
    if not isinstance(text, str) or not text.strip():
        return []
    if _nltk_sent_tokenize is not None:
        try:
            return [s.strip() for s in _nltk_sent_tokenize(text) if s.strip()]
        except Exception:
            pass
    parts = _SENT_SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p and p.strip()]


_BULLET_LINE_RE = re.compile(r"^[\s ]*[-*•‣◦⁃∙]\s+")


def extract_bullets(text: str, n_bullets: int = 5) -> List[str]:
    """Extract bullet-like lines from text; fall back to sentence split."""
    if not isinstance(text, str) or not text.strip():
        return []
    bullets: List[str] = []
    for line in text.splitlines():
        if _BULLET_LINE_RE.match(line):
            cleaned = _BULLET_LINE_RE.sub("", line).strip()
            if cleaned:
                bullets.append(cleaned)
    if not bullets:
        if " - " in text and text.count(" - ") >= 2:
            parts = [p.strip(" .-") for p in text.split(" - ") if p.strip()]
            bullets = [p for p in parts if p]
    if not bullets:
        bullets = split_sentences(text)
    bullets = [b.rstrip(" .;") + "." if not b.endswith((".", "!", "?")) else b for b in bullets]
    if n_bullets and len(bullets) > n_bullets:
        bullets = bullets[:n_bullets]
    return bullets


_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "in", "on", "at",
    "to", "for", "with", "by", "from", "as", "is", "are", "was", "were", "be",
    "been", "being", "this", "that", "these", "those", "it", "its", "we", "you",
    "they", "he", "she", "i", "me", "my", "our", "your", "their", "his", "her",
    "them", "us", "have", "has", "had", "do", "does", "did", "will", "would",
    "should", "could", "can", "may", "might", "must", "not", "no", "so", "than",
    "such", "also", "more", "most", "some", "any", "all", "each", "every",
    "very", "just", "only", "over", "under", "into", "out", "up", "down",
    "about", "after", "before", "between", "through", "during", "while",
    "because", "since", "until", "what", "which", "who", "whom", "whose",
    "when", "where", "why", "how", "there", "here", "one", "two", "three",
    "many", "much", "other", "same",
}


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-']{1,}")


def extract_topics(text: str, n_topics: int = 6) -> List[str]:
    """Extract simple topic tags: top noun-phrase-like tokens by frequency.

    Heuristic — picks lowercased non-stopword tokens of length >= 4, then
    promotes capitalized variants (proper nouns) found in the source.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    tokens = _WORD_RE.findall(text)
    if not tokens:
        return []
    freq: Dict[str, int] = {}
    casing: Dict[str, str] = {}
    for raw in tokens:
        lw = raw.lower()
        if len(lw) < 4:
            continue
        if lw in _STOPWORDS:
            continue
        freq[lw] = freq.get(lw, 0) + 1
        if lw not in casing:
            casing[lw] = raw
        elif raw[:1].isupper() and casing[lw][:1].islower():
            casing[lw] = raw
    items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    out: List[str] = []
    seen = set()
    for lw, _ in items:
        tag = casing.get(lw, lw)
        if tag in seen:
            continue
        seen.add(tag)
        out.append(tag)
        if len(out) >= n_topics:
            break
    return out




def collect_texts(inp: Dict[str, Any]) -> List[str]:
    """Normalize text/texts into a non-empty list of strings."""
    texts: List[str] = []
    raw_list = inp.get("texts")
    if isinstance(raw_list, list):
        for t in raw_list:
            if isinstance(t, str) and t.strip():
                texts.append(t)
    elif isinstance(raw_list, str) and raw_list.strip():
        texts.append(raw_list)

    single = inp.get("text")
    if isinstance(single, str) and single.strip() and not texts:
        texts.append(single)
    elif isinstance(single, str) and single.strip() and texts:
        texts.insert(0, single)

    url = inp.get("text_url")
    if isinstance(url, str) and url.strip() and requests is not None:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            body = r.text
            if isinstance(body, str) and body.strip():
                texts.append(body)
        except Exception:
            pass

    return texts




def _run_summarizer(
    summarizer: Any,
    text: str,
    min_length: int,
    max_length: int,
    num_beams: int,
    length_penalty: float,
    do_sample: bool,
) -> str:
    """Single forward pass through a HuggingFace summarization pipeline."""
    if not isinstance(text, str) or not text.strip():
        return ""
    kwargs: Dict[str, Any] = {
        "min_length": int(min_length),
        "max_length": int(max_length),
        "do_sample": bool(do_sample),
        "truncation": True,
    }
    if not do_sample:
        kwargs["num_beams"] = int(num_beams)
        kwargs["length_penalty"] = float(length_penalty)
    try:
        out = summarizer(text, **kwargs)
    except TypeError:
        out = summarizer(text)
    if isinstance(out, list) and out:
        first = out[0]
        if isinstance(first, dict):
            return str(first.get("summary_text") or first.get("generated_text") or "").strip()
        if isinstance(first, str):
            return first.strip()
    if isinstance(out, dict):
        return str(out.get("summary_text") or "").strip()
    if isinstance(out, str):
        return out.strip()
    return ""


def summarize_abstractive(
    summarizer: Any,
    tokenizer: Optional[Any],
    text: str,
    model_name: str,
    min_length: int = 30,
    max_length: int = 130,
    num_beams: int = 4,
    length_penalty: float = 2.0,
    do_sample: bool = False,
    chunk_size: Optional[int] = None,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> Tuple[str, bool, int]:
    """Abstractive summary with map-reduce chunking when text exceeds the model cap.

    Returns (summary, chunked, n_chunks).
    """
    if not isinstance(text, str) or not text.strip():
        return "", False, 0

    eff_chunk_size = int(chunk_size) if chunk_size else _model_default_chunk_size(model_name)

    chunks: List[str]
    if tokenizer is not None:
        chunks = chunk_text_by_tokens(text, tokenizer, eff_chunk_size, chunk_overlap)
    else:
        chunks = chunk_text_by_chars(text, eff_chunk_size * 4, chunk_overlap * 4)

    if not chunks:
        return "", False, 0

    if len(chunks) == 1:
        summary = _run_summarizer(
            summarizer,
            chunks[0],
            min_length=min_length,
            max_length=max_length,
            num_beams=num_beams,
            length_penalty=length_penalty,
            do_sample=do_sample,
        )
        return summary, False, 1

    partials: List[str] = []
    for piece in chunks:
        s = _run_summarizer(
            summarizer,
            piece,
            min_length=max(20, min_length // 2),
            max_length=max_length,
            num_beams=num_beams,
            length_penalty=length_penalty,
            do_sample=do_sample,
        )
        if s:
            partials.append(s)

    joined = "\n".join(partials)
    if not joined.strip():
        return "", True, len(chunks)

    if tokenizer is not None:
        try:
            joined_ids = tokenizer.encode(joined, add_special_tokens=False)
            if hasattr(joined_ids, "ids"):
                joined_ids = list(joined_ids.ids)
        except Exception:
            joined_ids = list(range(len(joined.split())))
        if len(joined_ids) > eff_chunk_size:
            reduced, _, _ = summarize_abstractive(
                summarizer,
                tokenizer,
                joined,
                model_name,
                min_length=min_length,
                max_length=max_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                do_sample=do_sample,
                chunk_size=eff_chunk_size,
                chunk_overlap=chunk_overlap,
            )
            return reduced, True, len(chunks)

    final = _run_summarizer(
        summarizer,
        joined,
        min_length=min_length,
        max_length=max_length,
        num_beams=num_beams,
        length_penalty=length_penalty,
        do_sample=do_sample,
    )
    return final, True, len(chunks)




def summarize_extractive(text: str, n_sentences: int = 5) -> List[str]:
    """TextRank extractive fallback. Returns the top-N sentences."""
    if not isinstance(text, str) or not text.strip():
        return []
    if not _SUMY_AVAILABLE:
        return split_sentences(text)[: int(n_sentences)]
    try:
        parser = PlaintextParser.from_string(text, SumyTokenizer("english"))
        summarizer = TextRankSummarizer()
        picked = summarizer(parser.document, int(n_sentences))
        out = [str(s) for s in picked]
        return [s for s in out if s and s.strip()]
    except Exception:
        return split_sentences(text)[: int(n_sentences)]




def summarize_one(
    text: str,
    mode: str,
    model_name: str,
    summarizer: Optional[Any],
    tokenizer: Optional[Any],
    min_length: int,
    max_length: int,
    num_beams: int,
    length_penalty: float,
    do_sample: bool,
    chunk_size: Optional[int],
    chunk_overlap: int,
    n_sentences: int,
    n_bullets: int,
) -> Dict[str, Any]:
    """Run a single document through the selected mode."""
    out: Dict[str, Any] = {
        "model": model_name,
        "mode": mode,
        "chunked": False,
        "n_chunks": 0,
    }

    if mode == "extractive":
        sentences = summarize_extractive(text, n_sentences=n_sentences)
        out["summary"] = " ".join(sentences)
        out["sentences"] = sentences
        out["chunked"] = False
        out["n_chunks"] = 1 if sentences else 0
        return out

    if summarizer is None:
        out["error"] = "summarization pipeline unavailable"
        out["summary"] = ""
        return out

    summary, chunked, n_chunks = summarize_abstractive(
        summarizer,
        tokenizer,
        text,
        model_name=model_name,
        min_length=min_length,
        max_length=max_length,
        num_beams=num_beams,
        length_penalty=length_penalty,
        do_sample=do_sample,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    out["summary"] = summary
    out["chunked"] = chunked
    out["n_chunks"] = n_chunks

    if mode == "abstractive":
        return out

    if mode == "bullets":
        out["bullets"] = extract_bullets(summary, n_bullets=n_bullets)
        return out

    if mode == "key_points":
        bullets = extract_bullets(summary, n_bullets=n_bullets)
        topics = extract_topics(text, n_topics=max(3, n_bullets))
        out["key_points"] = bullets
        out["topics"] = topics
        return out

    out["error"] = f"unknown mode: {mode}"
    return out




def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    texts = collect_texts(inp)
    if not texts:
        return {"error": "Missing 'text' or 'texts' in input."}

    model_name = inp.get("model") or _DEFAULT_MODEL
    if model_name not in _ALLOWED_MODELS:
        return {
            "error": (
                f"Unknown model '{model_name}'. Allowed: {sorted(_ALLOWED_MODELS)}"
            )
        }

    mode = inp.get("mode") or "abstractive"
    if mode not in _VALID_MODES:
        return {
            "error": f"Unknown mode '{mode}'. Valid modes: {sorted(_VALID_MODES)}"
        }

    device = inp.get("device")
    min_length = int(inp.get("min_length", 30))
    max_length = int(inp.get("max_length", 130))
    num_beams = int(inp.get("num_beams", 4))
    length_penalty = float(inp.get("length_penalty", 2.0))
    do_sample = bool(inp.get("do_sample", False))
    chunk_size = inp.get("chunk_size")
    chunk_overlap = int(inp.get("chunk_overlap", _DEFAULT_CHUNK_OVERLAP))
    n_sentences = int(inp.get("n_sentences", 5))
    n_bullets = int(inp.get("n_bullets", 5))

    if min_length < 1:
        min_length = 1
    if max_length < min_length:
        max_length = min_length + 1

    summarizer: Optional[Any] = None
    tokenizer: Optional[Any] = None
    needs_model = mode != "extractive"
    if needs_model:
        try:
            summarizer = get_summarizer(model_name, device=device)
        except Exception as e:
            return {"error": f"failed to load summarizer '{model_name}': {e}"}
        try:
            tokenizer = get_tokenizer(model_name)
        except Exception:
            tokenizer = None

    results: List[Dict[str, Any]] = []
    for i, text in enumerate(texts):
        try:
            r = summarize_one(
                text,
                mode=mode,
                model_name=model_name,
                summarizer=summarizer,
                tokenizer=tokenizer,
                min_length=min_length,
                max_length=max_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                do_sample=do_sample,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                n_sentences=n_sentences,
                n_bullets=n_bullets,
            )
            r["index"] = i
            results.append(r)
        except Exception as e:
            results.append(
                {
                    "index": i,
                    "model": model_name,
                    "mode": mode,
                    "error": str(e),
                    "summary": "",
                    "chunked": False,
                    "n_chunks": 0,
                }
            )

    response: Dict[str, Any] = {
        "results": results,
        "count": len(results),
        "model": model_name,
        "mode": mode,
        "device": _resolve_device(device),
        "min_length": min_length,
        "max_length": max_length,
        "num_beams": num_beams,
        "length_penalty": length_penalty,
        "do_sample": do_sample,
        "chunk_size": chunk_size if chunk_size is not None else _model_default_chunk_size(model_name),
        "chunk_overlap": chunk_overlap,
        "n_sentences": n_sentences,
        "n_bullets": n_bullets,
        "sumy_available": bool(_SUMY_AVAILABLE),
    }
    return response


if __name__ == "__main__":
    if runpod is not None:
        runpod.serverless.start({"handler": handler})
