"""CPU-runnable tests for handler.py.

Mocks `transformers`, `torch`, `sumy`, and `nltk` via sys.modules injection
*before* `handler` is imported. The fake summarizer returns the first N
words of the input as the "summary" and records every call in a global
list so we can check map-reduce sequencing.
"""

import os
import sys
import types
from typing import Any, Dict, List




_PIPELINE_CALLS: List[Dict[str, Any]] = []


def _fake_summary(text: str, n_words: int = 12) -> str:
    """Return the first N words of `text` as the fake summary."""
    if not isinstance(text, str):
        text = str(text)
    words = text.split()
    if not words:
        return ""
    return " ".join(words[:n_words]).strip()


class _FakeSummarizerPipeline:
    """Stand-in for transformers.pipeline('summarization', ...).

    Each call records the input and kwargs in _PIPELINE_CALLS.
    """

    def __init__(self, model: str, tokenizer: str, device: int) -> None:
        self.model = model
        self.tokenizer_name = tokenizer
        self.device = device

    def __call__(self, text: str, **kwargs):
        _PIPELINE_CALLS.append({"text": text, "kwargs": dict(kwargs)})
        n_words = max(4, int(kwargs.get("max_length", 12)) // 4)
        return [{"summary_text": _fake_summary(text, n_words)}]


def _fake_pipeline(task: str, model: str, tokenizer: str, device: int = -1):
    assert task == "summarization", f"unexpected task: {task}"
    return _FakeSummarizerPipeline(model=model, tokenizer=tokenizer, device=device)


class _FakeTokenizer:
    """Whitespace-based tokenizer with a stable encode/decode round-trip."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._vocab: List[str] = []
        self._index: Dict[str, int] = {}

    def _id_for(self, tok: str) -> int:
        if tok not in self._index:
            self._index[tok] = len(self._vocab)
            self._vocab.append(tok)
        return self._index[tok]

    def encode(self, text: str, add_special_tokens: bool = False):
        return [self._id_for(t) for t in str(text).split()]

    def decode(self, ids, skip_special_tokens: bool = True):
        return " ".join(self._vocab[i] for i in ids if 0 <= i < len(self._vocab))


def _fake_autotok_from_pretrained(model_name: str):
    return _FakeTokenizer(model_name)


class _FakeAutoTokenizer:
    @classmethod
    def from_pretrained(cls, model_name: str):
        return _fake_autotok_from_pretrained(model_name)


class _FakeAutoModel:
    @classmethod
    def from_pretrained(cls, model_name: str):
        return object()


transformers_stub = types.ModuleType("transformers")
transformers_stub.pipeline = _fake_pipeline
transformers_stub.AutoTokenizer = _FakeAutoTokenizer
transformers_stub.AutoModelForSeq2SeqLM = _FakeAutoModel
sys.modules["transformers"] = transformers_stub


torch_stub = types.ModuleType("torch")


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False


torch_stub.cuda = _FakeCuda()
sys.modules["torch"] = torch_stub


nltk_stub = types.ModuleType("nltk")
nltk_tok_stub = types.ModuleType("nltk.tokenize")


def _fake_sent_tokenize(text: str):
    """Crude sentence split for tests — split on . ! ?"""
    if not isinstance(text, str):
        return []
    out: List[str] = []
    buf: List[str] = []
    for ch in text:
        buf.append(ch)
        if ch in ".!?":
            sent = "".join(buf).strip()
            if sent:
                out.append(sent)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


nltk_tok_stub.sent_tokenize = _fake_sent_tokenize
nltk_stub.tokenize = nltk_tok_stub
sys.modules["nltk"] = nltk_stub
sys.modules["nltk.tokenize"] = nltk_tok_stub


_SUMY_CALLS: List[Dict[str, Any]] = []


class _FakeDocument:
    def __init__(self, sentences: List[str]) -> None:
        self.sentences = sentences


class _FakeParser:
    def __init__(self, sentences: List[str]) -> None:
        self.document = _FakeDocument(sentences)


class _FakePlaintextParser:
    @classmethod
    def from_string(cls, text: str, tokenizer: Any):
        sents = _fake_sent_tokenize(text)
        return _FakeParser(sents)


class _FakeSumyTokenizer:
    def __init__(self, lang: str) -> None:
        self.lang = lang


class _FakeTextRankSummarizer:
    def __call__(self, document: _FakeDocument, n_sentences: int):
        _SUMY_CALLS.append({"n_sentences": int(n_sentences)})
        sents = list(document.sentences)
        if not sents:
            return []
        if int(n_sentences) >= len(sents):
            return sents
        step = max(1, len(sents) // int(n_sentences))
        picked = [sents[i] for i in range(0, len(sents), step)][: int(n_sentences)]
        return picked


sumy_stub = types.ModuleType("sumy")
sumy_parsers = types.ModuleType("sumy.parsers")
sumy_parsers_pt = types.ModuleType("sumy.parsers.plaintext")
sumy_nlp = types.ModuleType("sumy.nlp")
sumy_nlp_tok = types.ModuleType("sumy.nlp.tokenizers")
sumy_summarizers = types.ModuleType("sumy.summarizers")
sumy_summarizers_tr = types.ModuleType("sumy.summarizers.text_rank")

sumy_parsers_pt.PlaintextParser = _FakePlaintextParser
sumy_nlp_tok.Tokenizer = _FakeSumyTokenizer
sumy_summarizers_tr.TextRankSummarizer = _FakeTextRankSummarizer

sys.modules["sumy"] = sumy_stub
sys.modules["sumy.parsers"] = sumy_parsers
sys.modules["sumy.parsers.plaintext"] = sumy_parsers_pt
sys.modules["sumy.nlp"] = sumy_nlp
sys.modules["sumy.nlp.tokenizers"] = sumy_nlp_tok
sys.modules["sumy.summarizers"] = sumy_summarizers
sys.modules["sumy.summarizers.text_rank"] = sumy_summarizers_tr


requests_stub = types.ModuleType("requests")


def _no_network(*args, **kwargs):
    raise RuntimeError("network disabled in tests")


requests_stub.get = _no_network
sys.modules.setdefault("requests", requests_stub)


runpod_stub = types.ModuleType("runpod")
runpod_stub.serverless = types.SimpleNamespace(start=lambda cfg: None)
sys.modules["runpod"] = runpod_stub




sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handler as h




def _reset_state() -> None:
    _PIPELINE_CALLS.clear()
    _SUMY_CALLS.clear()
    h._SUMMARIZER_CACHE.clear()
    h._TOKENIZER_CACHE.clear()


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)




def test_chunker_with_overlap() -> None:
    """chunk_text_by_tokens splits long text into overlapping windows."""
    tok = _FakeTokenizer("test-model")
    text = " ".join(f"w{i}" for i in range(100))
    chunks = h.chunk_text_by_tokens(text, tok, chunk_size=30, chunk_overlap=5)

    _assert(len(chunks) > 1, f"expected multiple chunks, got {len(chunks)}")
    for c in chunks:
        _assert(
            len(c.split()) <= 30,
            f"chunk longer than chunk_size: {len(c.split())} tokens",
        )
    a_tail = chunks[0].split()[-5:]
    b_head = chunks[1].split()[:5]
    _assert(
        a_tail == b_head,
        f"overlap mismatch: tail={a_tail} head={b_head}",
    )
    _assert("w99" in chunks[-1], f"final token missing from last chunk: {chunks[-1]}")

    short = "alpha beta gamma"
    short_chunks = h.chunk_text_by_tokens(short, tok, chunk_size=30, chunk_overlap=5)
    _assert(short_chunks == [short], f"short text should be one chunk: {short_chunks}")
    print("  [ok] chunker with overlap")


def test_map_reduce_call_sequencing() -> None:
    """For long inputs, expect chunk-summarize calls then a reduce call."""
    _reset_state()
    text = " ".join(f"tok{i}" for i in range(400))
    event = {
        "input": {
            "text": text,
            "model": "facebook/bart-large-cnn",
            "mode": "abstractive",
            "min_length": 5,
            "max_length": 20,
            "chunk_size": 80,
            "chunk_overlap": 10,
        }
    }
    out = h.handler(event)
    res = out["results"][0]
    _assert(out.get("error") is None, f"unexpected handler-level error: {out}")
    _assert(res.get("chunked") is True, f"expected chunked=True, got {res}")
    _assert(res.get("n_chunks", 0) >= 2, f"expected n_chunks>=2, got {res}")
    _assert(
        len(_PIPELINE_CALLS) >= res["n_chunks"] + 1,
        f"expected >= {res['n_chunks'] + 1} pipeline calls, got {len(_PIPELINE_CALLS)}",
    )
    map_inputs = [c["text"] for c in _PIPELINE_CALLS[: res["n_chunks"]]]
    reduce_input = _PIPELINE_CALLS[res["n_chunks"]]["text"]
    _assert(
        len(map_inputs) == res["n_chunks"],
        f"map step call count mismatch: {len(map_inputs)} vs {res['n_chunks']}",
    )
    _assert(
        len(reduce_input.split()) <= len(text.split()),
        "reduce input should not be larger than original",
    )
    _assert(res["summary"], f"empty summary: {res}")
    print("  [ok] map-reduce call sequencing")


def test_bullet_extraction() -> None:
    """extract_bullets handles real bullets, ' - ' separators, and sentence fallback."""
    text = """- First point about apples.
- Second point about bananas.
- Third point about cherries.
"""
    bullets = h.extract_bullets(text, n_bullets=5)
    _assert(len(bullets) == 3, f"expected 3 bullets, got {bullets}")
    _assert("apples" in bullets[0], f"missing 'apples': {bullets[0]}")

    star_text = "* alpha thing\n* beta thing\n* gamma thing"
    sb = h.extract_bullets(star_text, n_bullets=5)
    _assert(len(sb) == 3, f"star bullets failed: {sb}")

    sep = "alpha point - beta point - gamma point - delta point"
    sep_b = h.extract_bullets(sep, n_bullets=5)
    _assert(len(sep_b) >= 3, f"separator-based bullets failed: {sep_b}")

    sents = "This is one. This is two. This is three. This is four."
    fall = h.extract_bullets(sents, n_bullets=3)
    _assert(len(fall) == 3, f"sentence fallback returned {fall}")
    for b in fall:
        _assert(
            b.endswith((".", "!", "?")),
            f"sentence fallback bullet missing terminator: {b!r}",
        )
    print("  [ok] bullet extraction")


def test_key_points_and_topics() -> None:
    """key_points mode returns both key_points list and topic tags."""
    _reset_state()
    text = (
        "Apple announced quarterly earnings Thursday with iPhone revenue exceeding "
        "expectations across Europe and India. Tim Cook said the services business "
        "reached a new high. The iPhone segment grew while Mac revenue dipped slightly. "
        "Investors focused on guidance and on Mac segment margins. Apple confirmed "
        "continued investment in artificial intelligence features integrated into iOS."
    )
    event = {
        "input": {
            "text": text,
            "model": "facebook/bart-large-cnn",
            "mode": "key_points",
            "n_bullets": 4,
            "min_length": 10,
            "max_length": 40,
        }
    }
    out = h.handler(event)
    res = out["results"][0]
    _assert("key_points" in res, f"missing key_points in {res}")
    _assert(isinstance(res["key_points"], list), "key_points should be a list")
    _assert(len(res["key_points"]) >= 1, "expected at least one key_point")
    _assert("topics" in res, f"missing topics in {res}")
    _assert(isinstance(res["topics"], list), "topics should be a list")
    _assert(len(res["topics"]) >= 1, "expected at least one topic tag")
    joined_topics = " ".join(res["topics"]).lower()
    _assert("apple" in joined_topics, f"expected 'apple' in topics: {res['topics']}")
    for sw in ("the", "and", "with"):
        _assert(
            sw not in [t.lower() for t in res["topics"]],
            f"stopword '{sw}' leaked into topics: {res['topics']}",
        )
    print("  [ok] key_points and topic tags")


def test_extractive_textrank_fallback() -> None:
    """Extractive mode calls the (mocked) TextRank summarizer."""
    _reset_state()
    text = (
        "Honeybees are remarkable. Foragers perform a waggle dance. "
        "The dance encodes direction and distance. Karl von Frisch decoded it. "
        "He won the Nobel Prize. The behavior remains widely studied today."
    )
    event = {
        "input": {
            "text": text,
            "mode": "extractive",
            "n_sentences": 3,
        }
    }
    out = h.handler(event)
    res = out["results"][0]
    _assert(res["mode"] == "extractive", f"mode mismatch: {res}")
    _assert("sentences" in res, f"missing sentences list: {res}")
    _assert(
        1 <= len(res["sentences"]) <= 3,
        f"sentence count out of range: {res['sentences']}",
    )
    _assert(res["summary"], f"empty summary: {res}")
    _assert(len(_SUMY_CALLS) == 1, f"expected 1 sumy call, got {_SUMY_CALLS}")
    _assert(
        len(_PIPELINE_CALLS) == 0,
        f"extractive should not call transformers, got {len(_PIPELINE_CALLS)}",
    )
    print("  [ok] extractive TextRank fallback")


def test_mode_selection() -> None:
    """All four modes route to the right code paths."""
    text = (
        "The novel coronavirus pandemic prompted coordination among regulators. "
        "Health agencies in the US, Europe, and Asia evaluated candidates in parallel. "
        "Manufacturing scale-up was a bottleneck. Booster formulations were approved. "
        "Many countries integrated the shots into routine immunization schedules."
    )

    for mode in ("abstractive", "bullets", "key_points", "extractive"):
        _reset_state()
        event = {
            "input": {
                "text": text,
                "mode": mode,
                "model": "facebook/bart-large-cnn",
                "min_length": 10,
                "max_length": 40,
                "n_bullets": 3,
                "n_sentences": 3,
            }
        }
        out = h.handler(event)
        _assert(out.get("error") is None, f"mode {mode}: handler error: {out}")
        res = out["results"][0]
        _assert(res["mode"] == mode, f"mode roundtrip failed: {res}")
        if mode == "abstractive":
            _assert(res.get("summary"), f"abstractive: empty summary {res}")
            _assert("bullets" not in res, f"abstractive should not have bullets: {res}")
        elif mode == "bullets":
            _assert("bullets" in res, f"bullets mode missing bullets: {res}")
            _assert(isinstance(res["bullets"], list), "bullets should be list")
        elif mode == "key_points":
            _assert("key_points" in res, f"key_points missing: {res}")
            _assert("topics" in res, f"topics missing: {res}")
        elif mode == "extractive":
            _assert("sentences" in res, f"extractive missing sentences: {res}")
            _assert(
                len(_PIPELINE_CALLS) == 0,
                f"extractive must not call pipeline, got {len(_PIPELINE_CALLS)}",
            )

    bad = h.handler({"input": {"text": "x", "mode": "nonexistent"}})
    _assert("error" in bad, f"expected error for bad mode, got {bad}")
    print("  [ok] mode selection")


def test_invalid_model_rejected() -> None:
    out = h.handler({"input": {"text": "x", "model": "not-a-real-model"}})
    _assert("error" in out, f"expected error for invalid model, got {out}")
    print("  [ok] invalid model rejected")


def test_batch_inputs() -> None:
    _reset_state()
    out = h.handler(
        {
            "input": {
                "texts": ["doc one is short.", "doc two is also short.", "doc three."],
                "mode": "extractive",
                "n_sentences": 1,
            }
        }
    )
    _assert(out["count"] == 3, f"expected 3 results, got {out['count']}")
    for r in out["results"]:
        _assert(r["mode"] == "extractive", "batch item wrong mode")
        _assert("summary" in r, "batch item missing summary")
    print("  [ok] batch inputs")


def test_missing_text_returns_error() -> None:
    out = h.handler({"input": {}})
    _assert("error" in out, f"expected error for missing input, got {out}")
    print("  [ok] missing text rejected")




def main() -> int:
    tests = [
        test_chunker_with_overlap,
        test_map_reduce_call_sequencing,
        test_bullet_extraction,
        test_key_points_and_topics,
        test_extractive_textrank_fallback,
        test_mode_selection,
        test_invalid_model_rejected,
        test_batch_inputs,
        test_missing_text_returns_error,
    ]
    print(f"Running {len(tests)} test(s) for runpod-summarize...")
    for t in tests:
        print(f"- {t.__name__}")
        t()
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
