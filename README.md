# ML-Powered LLM Gateway

An OpenAI-compatible gateway that sits in front of Groq and Gemini. Clients call one streaming
endpoint (`POST /v1/chat/completions`); the gateway decides where each request goes, answers
repeats from a semantic cache, survives provider failures, and exposes Prometheus metrics.

```
request -> guardrails -> semantic cache --hit--> replay stored answer
                              | miss
                              v
                  ML complexity router (simple / complex)
                              v
        weighted key balancer -> provider (circuit breaker, automatic fallback)
                              v
         stream to client; finished answers feed the cache, the metrics and the cost ledger
```

## What it does

| Feature | How | Status |
|---|---|---|
| Unified streaming API | FastAPI + `httpx.AsyncClient`, SSE, malformed chunks skipped, mid-stream disconnects handled | Done |
| Weighted load balancing | Smooth weighted round-robin across API keys | Done |
| Guardrails | Regex PII redaction (email, phone, secrets) and prompt-injection filter | Done |
| Circuit breaker + fallback | Redis-backed, single half-open probe; falls back on timeout, 429 and 5xx only | Done |
| Semantic cache | Local embeddings, cosine similarity, Redis; threshold chosen by measurement | Done |
| ML router | TF-IDF + logistic regression; unsure prompts go to the strong model | Done |
| Metrics and cost | Prometheus `/metrics`, estimated cost, Postgres ledger (fails open) | Done |
| Virtual-key auth, Redis rate limiter | Built and unit-tested | **Not connected to the endpoint** |

## Measured results

All numbers were measured on one Windows laptop (Redis in WSL).

**Semantic cache threshold** (12 paraphrase pairs and 12 look-alike pairs that need a different
answer, `bge-small-en-v1.5`). A wrong cache hit silently returns the wrong answer, so the bar was
picked to avoid those, not to maximise hits. This table comes from an earlier run on exactly the
pairs now stored in `scripts/evals.py`; Windows Smart App Control blocked the embedding library
on my last attempt to re-run that script, so the committed script has not reproduced it yet:

| Bar | Paraphrases found | Wrong hits |
|---|---|---|
| 0.88 | 12 / 12 | 4 / 12 |
| 0.90 | 9 / 12 | 3 / 12 |
| 0.92 | 8 / 12 | 2 / 12 |
| **0.95 (chosen)** | 7 / 12 | **0 / 12** |

**Router** (`python -m scripts.evals`, run today; 20 held-out prompts not in the training data): 10/10 complex
prompts reached the strong model and 0 reached the cheap one. It is conservative: 6/10 simple
prompts went to the cheap model. Cross-validated accuracy on the 60 training prompts is 0.90.

**Gateway overhead** (`python -m scripts.benchmark`; mock provider, so this excludes network and
model time; cache off in this run): one request at a time p50 9.9 ms, p95 13.2 ms, p99 17.7 ms;
20 concurrent requests, 128 requests/s.

Embedding one sentence takes about 13 ms on the same machine, so a cache hit cost about 20 ms
end to end when measured earlier.

## Run it

```
python -m venv .venv && .venv\Scripts\pip install -r requirements.txt
copy .env.example .env          # then put real keys in .env (never commit it)
python -m app.router.train_router
.venv\Scripts\uvicorn app.main:app
```

With Docker (starts Redis and Postgres too):

```
copy .env.example .env
docker compose up --build
```

## Tests

`python -m pytest` runs the whole suite. Tests that need a real Redis skip themselves when
Redis is not running. External services are replaced with fakes or `httpx.MockTransport`.

## Design decisions

- **First chunk before the response starts.** The gateway waits for the provider's first chunk
  before sending headers, so a failed provider becomes a real 429/502/504 and not a broken 200.
- **Fail open vs fail closed.** The rate limiter, cache and ledger fail open (Redis or Postgres
  down must not stop answers); auth fails closed (it cannot be skipped safely).
- **Only finished answers are cached or billed.** Broken streams and disconnects are dropped.
- **Cache stores redacted prompts only**, and only single-message chats are cached.
- **Metric labels have a few fixed values** (provider, tier, outcome) to keep cardinality bounded.

## Known limitations

- Auth and the rate limiter are not wired into the endpoint, so the gateway has no per-user
  identity yet. The cache is shared by everyone and must be partitioned per key once auth is on.
- `stream: false` is rejected; only streaming is supported.
- Gemini has been exercised against mocks only, never a live key.
- Prices in `app/telemetry/cost.py` are unverified placeholders and token counts are estimated
  (about 4 characters per token), so dollar figures are rough.
- The ledger SQL has been tested against fakes, not a real Postgres. The Dockerfile and compose
  file have not been built or run.
- The router was trained on 60 hand-written prompts: a baseline, not a production classifier.
- `/metrics` has no authentication; compose binds the gateway to `127.0.0.1` for that reason.
- Cache lookups scan every stored vector (fine for thousands of entries; use a vector index beyond).
