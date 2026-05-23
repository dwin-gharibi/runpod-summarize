# runpod-summarize

Serverless GPU long-text summarization on RunPod. Wraps a curated set of
HuggingFace seq2seq models behind a single `handler.py`, with chunked
map-reduce for long inputs and a CPU-only extractive fallback.

## Features

- Abstractive summarization via BART, Pegasus, and Long-T5 models
- Chunked map-reduce for inputs that exceed a model's context window
- Extractive (TextRank) fallback that runs CPU-only
- `bullets` mode that returns the summary as a bullet list
- `key_points` mode that adds topic tags via a noun-phrase frequency heuristic
- Multi-document batch input with per-item error capture
- Cached pipeline + tokenizer keyed by `(model, device)` so cold starts only
  hit HuggingFace once per worker
- Drop-in compatible with the standard RunPod serverless event shape

## Supported models

| Model id | Use case | Native max input |
|---|---|---|
| `facebook/bart-large-cnn` (default) | News / general articles | ~1024 tokens |
| `facebook/bart-large-xsum` | Single-sentence summaries | ~1024 tokens |
| `google/pegasus-xsum` | Extreme summarization | ~512 tokens |
| `google/pegasus-cnn_dailymail` | News-style summaries | ~1024 tokens |
| `google/pegasus-large` | General abstractive | ~1024 tokens |
| `philschmid/bart-large-cnn-samsum` | Chat / dialog | ~1024 tokens |
| `google/long-t5-tglobal-base` | Long context | ~4096 tokens |
| `pszemraj/long-t5-tglobal-base-16384-book-summary` | Very long (books) | ~16384 tokens |

Pick the model in the request body (`"model": "..."`) or set it as the
default via the `SUMMARIZE_MODEL` env var on the endpoint.

## Modes

- `abstractive` (default): run the model directly. If the input exceeds
  the model's context window, the handler chunks the text by tokens with
  overlap, summarizes each chunk, joins the partials, and summarizes the
  join (recursing if still too long).
- `extractive`: pick top-N sentences via TextRank (`sumy`). Runs on CPU.
  Falls back to "first N sentences" if `sumy` is unavailable.
- `bullets`: run the abstractive model and post-process the output into a
  bullet list (splitting on real bullet characters, ` - ` separators, or
  sentence boundaries).
- `key_points`: like `bullets` but also returns `topics` — a list of
  frequent non-stopword tokens (proper-noun-preferring) extracted from
  the **source** (not the summary).

## Chunking

Map-reduce kicks in when the input's tokenized length exceeds the
model's effective chunk size. Defaults:

- `chunk_size`: model-aware (e.g. ~900 for BART, ~388 for Pegasus-XSum,
  ~2048 for Long-T5)
- `chunk_overlap`: 50 tokens

Override either via the request body. The chunker uses the **model's own
tokenizer** to compute windows, so the partials are guaranteed to fit
through the model in a single forward pass.

## Input schema

```jsonc
{
  "input": {
    "text": "string",            // single doc
    "texts": ["string", ...],    // OR a batch
    "text_url": "https://...",   // OR fetch the body via HTTP GET

    "model": "facebook/bart-large-cnn",
    "mode":  "abstractive",      // abstractive | extractive | bullets | key_points

    "min_length":     30,
    "max_length":     130,
    "num_beams":      4,
    "length_penalty": 2.0,
    "do_sample":      false,

    "chunk_size":     null,      // tokens; null = model-aware default
    "chunk_overlap":  50,        // tokens

    "n_sentences":    5,         // extractive
    "n_bullets":      5,         // bullets / key_points

    "device":         null       // "cuda" | "cpu" | null = auto
  }
}
```

## Output schema

```jsonc
{
  "results": [
    {
      "index": 0,
      "model": "facebook/bart-large-cnn",
      "mode":  "abstractive",
      "summary": "...",
      "bullets":    ["...", "..."],   // only in bullets mode
      "key_points": ["...", "..."],   // only in key_points mode
      "topics":     ["...", "..."],   // only in key_points mode
      "sentences":  ["...", "..."],   // only in extractive mode
      "chunked": false,
      "n_chunks": 1
    }
  ],
  "count": 1,
  "model": "facebook/bart-large-cnn",
  "mode":  "abstractive",
  "device": "cuda",
  "min_length": 30,
  "max_length": 130,
  "num_beams": 4,
  "length_penalty": 2.0,
  "do_sample": false,
  "chunk_size": 900,
  "chunk_overlap": 50,
  "n_sentences": 5,
  "n_bullets": 5,
  "sumy_available": true
}
```

## Example payloads

### 1. Short news article (default BART CNN)

```json
{
  "input": {
    "text": "The European Space Agency ...",
    "mode": "abstractive"
  }
}
```

### 2. Long article with chunked map-reduce

```json
{
  "input": {
    "text": "<very long article ...>",
    "mode": "abstractive",
    "model": "facebook/bart-large-cnn",
    "chunk_size": 800,
    "chunk_overlap": 64,
    "min_length": 80,
    "max_length": 220
  }
}
```

### 3. Bullets

```json
{
  "input": {
    "text": "<article ...>",
    "mode": "bullets",
    "n_bullets": 5
  }
}
```

### 4. Key points + topic tags

```json
{
  "input": {
    "text": "<article ...>",
    "mode": "key_points",
    "n_bullets": 4
  }
}
```

### 5. Extractive (CPU)

```json
{
  "input": {
    "text": "<article ...>",
    "mode": "extractive",
    "n_sentences": 4
  }
}
```

### 6. Dialog / chat summary

```json
{
  "input": {
    "text": "Alice: ...\nBob: ...",
    "mode": "abstractive",
    "model": "philschmid/bart-large-cnn-samsum",
    "min_length": 15,
    "max_length": 60
  }
}
```

### 7. Long-context book summarization (Long-T5)

```json
{
  "input": {
    "text": "<book chapter ...>",
    "mode": "abstractive",
    "model": "pszemraj/long-t5-tglobal-base-16384-book-summary",
    "min_length": 200,
    "max_length": 600
  }
}
```

### 8. Batch of documents

```json
{
  "input": {
    "texts": [
      "Document one ...",
      "Document two ...",
      "Document three ..."
    ],
    "mode": "abstractive",
    "min_length": 15,
    "max_length": 50
  }
}
```

## Deployment

```bash
# Build
docker build -t runpod-summarize .

# Push to a registry, then create a RunPod Serverless endpoint
# pointing at the image. Pick a GPU template with >= 16 GB VRAM for
# BART/Pegasus; >= 24 GB for Long-T5 with big batches.
```

The handler is in `handler.py` and starts via `runpod.serverless.start`
when run as `__main__`.

## Performance notes

- BART-large-cnn and Pegasus-XSum run comfortably on a single 16 GB GPU
  in fp32. Beam search (`num_beams=4`) is the slow knob — drop to 1 for
  ~3-4x speedup at some quality cost.
- Long-T5 16k-book-summary needs more VRAM and is significantly slower
  per token. Use it only when the input genuinely exceeds 4k tokens and
  context matters.
- Map-reduce chunking adds (n_chunks + 1) forward passes — keep
  `chunk_overlap` modest (40-80) to avoid excessive redundant work.
- The TextRank extractive fallback runs in milliseconds on CPU and is
  the right choice for very long inputs when you only need a few
  highlight sentences and not a true abstractive summary.

## Local testing

```bash
python3 test_handler.py
```

The test suite mocks `transformers`, `torch`, `sumy`, and `nltk` via
`sys.modules` injection, so it runs without a GPU and without those
dependencies installed.
