# 🚦 AI Gateway: routing, fallback, semantic cache and budgets

An OpenAI-compatible LLM gateway with a trained router, fallback, semantic cache and per-team budgets.

[![ci](https://github.com/MAJIIDMN/ai-gateway-routing-caching/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/ai-gateway-routing-caching/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Reproduce](#reproduce-the-results) · [Serve it](#serve-it) · [Configuration](#configuration) · [Data](#data) · [Limitations](#limitations)

Built on [gatewaykit](https://github.com/MAJIIDMN/gatewaykit) `v0.1.3`, installed as a tagged
dependency. This repo holds only the project's own parts: the routing data, judge labels, replay
traffic, router training and threshold choice, the cost-quality curve and the configs.

![Router cost-quality curve: quality vs cost, both relative to always-strong, for a router trained on judge labels and one trained on difficulty labels, with always-cheap, always-strong, the oracle and the deployed threshold marked](docs/images/cost_quality.svg)

## Why

A team that calls LLMs pays strong-model prices for questions a cheap model answers just as well,
calls the same question many times, and loses requests when one provider fails. A gateway in front
of the providers can route each request to the cheapest model likely to answer it, reuse answers
it already has, fall back when a provider is down, and stop a team at its budget.

The hard part is evidence. This project measures each of those claims on 5,000 replayed requests
built from public benchmark questions the router never trained on, with gold answers to grade
every response.

> [!IMPORTANT]
> No API key or local LLM was available for this build. The providers are offline fakes that
> answer correctly with a fixed chance per difficulty label (see [Data](#data)). Quality below
> is a **proxy**: the share of answers equal to the gold answer. The numbers show how routing,
> caching and fallback behave; they are not the quality of any real model. Real OpenAI, Anthropic
> and Ollama upstreams are wired in `configs/real.yaml` and tested against mocks; their numbers
> are TBD.

## Results

All numbers come from `make eval`, `make curve`, `make chaos`, `make limits` and `make loadtest`
after a full rebuild from scratch (`make data` onwards). Replay: 5,000 requests over 648 held-out
questions (55% of requests hard), 1,530 paraphrased, three tenants, 988 s of simulated traffic.

| Strategy | Cost | Quality proxy (vs always-strong) | Gateway overhead p95, in process | Cache hits |
|---|---|---|---|---|
| Always strong model | $0.9634 (100%) | 95.1% (100%) | 0.08 ms | – |
| Always cheap model | $0.0625 (6.5%) | 56.1% (59.1%) | 0.09 ms | – |
| Router | $0.8030 (83.4%) | 91.8% (96.6%) | 0.88 ms | – |
| Router + semantic cache | $0.1953 (20.3%) | 92.6% (97.4%) | 2.54 ms | 3,846 (76.9%), 5 false |

Upstream latency is not in the table: the fakes answer instantly, so real model latency is TBD.
The router sends 79.4% of upstream calls to the strong model.

| Scenario (router + cache) | Availability | Fallbacks | Quality proxy |
|---|---|---|---|
| Normal | 100.0% | 0 | 92.6% |
| Cheap provider down | 100.0% | 194 | 88.6% |
| Strong provider down | 100.0% | 960 | 82.9% |

| Other metric | Result | Command |
|---|---|---|
| Cache false hits among semantic hits | 1.0% at 0.80, 0.5% at 0.85, 0.3% at 0.90, 0.0% at 0.95 and 0.98 | `make eval` |
| Gateway overhead p95 over HTTP | 2.08 and 2.03 ms one request at a time; 28.7 and 32.8 ms with 10 in flight (two runs) | `make loadtest` |
| Limits on the same traffic | 394 requests rejected with 402 (team-c budget $0.02), 1,151 with 429 (team-b at 60 req/min) | `make limits` |
| Router on its validation split | keeps 97.2% of always-strong quality while sending 80.0% to strong; at the default cut-off 0.5 it sends nothing to strong (70.2% accuracy) | `make router`, `make threshold` |

What the numbers say:

- **The cache does most of the saving.** Zipf-shaped traffic repeats popular questions, and the
  cache answers 76.9% of requests for free. At threshold 0.9, 5 of its 1,445 semantic hits were
  served from a different question (a false hit counts even when the answer letter happens to
  match).
- **The router saves 16.6% at 96.6% of strong quality.** It is trained on noisy labels (below),
  so to keep 97% of quality it still sends about four in five requests to the strong model. An
  oracle that routes on the difficulty label itself costs 62.5% for 91.6% of quality; the cheap
  model is weak even on easy questions here (83.7% vs 95.4%), which caps what routing can save.
- **A router trained on the difficulty labels** traces nearly the same curve: label noise, not the
  label choice, is the limit.
- The overhead at 10 in flight is mostly queueing on one uvicorn worker on a shared 2-vCPU VPS,
  and it moves between runs on that machine.

The curve table is in `runs/curve/curve.md` after `make curve`; the plot above is that run.

## How it works

```mermaid
flowchart LR
    subgraph offline [Offline, this repo]
        D[MMLU + GSM8K slice] --> Q[questions + difficulty + split]
        Q -->|router split| L[cheap vs strong answers, exact-match judge]
        L --> T[train classifier router + pick threshold]
        Q -->|replay split| R[replay traffic]
    end
    subgraph gateway [Gateway, gatewaykit]
        C[Client] --> A[auth, limits, budget]
        A --> K{exact + semantic cache}
        K -->|miss| RT[classifier router]
        RT --> RS[retry + breaker + fallback]
        RS --> P[cheap / strong / backup]
        P --> U[cost + usage log]
    end
    T --> RT
    R -->|gatewaykit replay| C
```

| Step | What happens | Where |
|---|---|---|
| Data | 1,600 MMLU questions from 16 subjects and 800 GSM8K problems, each with a gold answer and an easy/hard label | `aigateway fetch`, `aigateway questions` |
| Split | a salted hash sends 40% of questions to `replay` and 60% to `router`; replay questions never train the router | `aigateway.data.assign_split` |
| Judge labels | each router-split question goes to the cheap and the strong model; an exact-match judge grades both; `needs_strong` = cheap wrong and strong right | `aigateway label` |
| Router | gatewaykit's logistic-regression classifier on hashed text features, trained on `needs_strong` | `make router` |
| Threshold | quantile thresholds on the router's held-out split, scored with the recorded grades; the lowest strong share that keeps 97% of quality wins | `make threshold` |
| Traffic | Zipf popularity, 30% paraphrased wrappers, three tenants, Poisson arrivals | `aigateway traffic` |
| Evaluation | `gatewaykit replay` and `chaos` run the real gateway code on a simulated clock | `make eval`, `make chaos` |

The project also registers one stage in gatewaykit: the `oracle_label` router, which routes on the
label in the request's metadata. It exists only as the upper bound on the curve.

## Quick start

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), make, and SSH access to the private
gatewaykit repo (`uv sync` installs it from `git@github.com:MAJIIDMN/gatewaykit.git`).

```bash
git clone git@github.com:MAJIIDMN/ai-gateway-routing-caching.git
cd ai-gateway-routing-caching
make setup
make test
```

```text
38 passed in 2.60s
```

Run the whole pipeline on the 64 committed sample questions, offline, in a few seconds:

```bash
make eval-smoke
```

```text
| config | answered | limited (402/429) | cost | cost vs first | quality proxy | cache hits | sent to strong | overhead p95 ms |
|---|---|---|---|---|---|---|---|---|
| strong_only | 400/400 | 0 | $0.041598 | +0.0% | 91.0% | 0 (0 false) | 100.0% | 0.06 |
| smoke | 400/400 | 0 | $0.005296 | -87.3% | 58.2% | 303 (0 false) | 46.4% | 1.21 |
```

That is a smoke test of the mechanics on 39 training questions, not a result.

## Reproduce the results

`make data` downloads about 1 MB from the Hugging Face datasets-server; everything after it is
offline. The full sequence took 5 minutes on a 2-vCPU VPS and peaks near 120 MB of memory.

```bash
make data        # 2,400 questions -> data/processed/questions.jsonl
make label       # judge labels for the router split -> data/processed/routing.jsonl
make router      # classifier router -> runs/router/classifier.json
make threshold   # validation curve; prints the threshold used in configs/router*.yaml
make traffic     # 5,000 replay requests -> data/processed/traffic.jsonl
make eval        # the four strategies + cache-threshold sweep -> runs/replay/report.md
make curve       # cost-quality curve -> runs/curve/ and docs/images/cost_quality.svg
make chaos       # cheap down, strong down -> runs/chaos/
make limits      # budgets and rate limits on the same traffic -> runs/limits/
make loadtest    # HTTP overhead on 127.0.0.1:18433 -> runs/loadtest/
```

Every step is seeded, so a rebuild prints the same tables; only `make loadtest` depends on the
machine. If `make threshold` prints a different threshold than the one in `configs/router.yaml`
and `configs/router_cache.yaml`, copy it there before `make eval`.

## Serve it

```bash
make serve PORT=18080
```

`make serve` uses `configs/base.yaml`, which routes with simple rules and needs no trained model.
After `make router`, serve the trained router and the cache with
`make serve CONFIG=configs/router_cache.yaml`. In a second terminal:

```bash
curl -s -i http://127.0.0.1:18080/v1/chat/completions \
  -H 'Authorization: Bearer demo-key-team-a' \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Which ocean lies between Africa and Australia?\n\nA. Atlantic\nB. Indian\nC. Arctic\nD. Pacific\n\nAnswer with the letter of the correct option."}],"metadata":{"expected":"B","difficulty":"easy"}}'
```

```text
HTTP/1.1 200 OK
x-gatewaykit-model: small
x-gatewaykit-provider: cheap
x-gatewaykit-cache: miss
x-gatewaykit-fallback: false
x-gatewaykit-cost-usd: 0.00000585

{"id":"chatcmpl-971d7b4e46bd41b6","object":"chat.completion","created":1797928912,"model":"small","choices":[{"index":0,"message":{"role":"assistant","content":"B"},"finish_reason":"stop"}],"usage":{"prompt_tokens":35,"completion_tokens":1,"total_tokens":36}}
```

`metadata.expected` and `metadata.difficulty` only matter to the fake providers. Add
`"stream": true` for server-sent events in the OpenAI chunk format. A tenant reads its own spend
with `GET /v1/usage`:

```bash
curl -s http://127.0.0.1:18080/v1/usage -H 'Authorization: Bearer demo-key-team-a'
```

```text
{"object":"usage","tenant":"team-a","requests":1,"errors":0,"prompt_tokens":35,"completion_tokens":1,"cost_usd":5.85e-6,"cache_hits":0,"by_model":{"small":{"requests":1,"cost_usd":5.85e-6}},"budget_usd":null,"spent_usd":5.85e-6}
```

| Endpoint | Returns |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat completion, JSON or SSE; `auto` routes, `small` and `large` pick a model |
| `GET /v1/usage` | the caller's requests, tokens, cost, cache hits and budget |
| `GET /v1/models` | the router alias and configured models |
| `GET /metrics` | Prometheus text: requests, cost, tokens, fallbacks, latency, breaker state |
| `GET /healthz` | status and each provider's breaker state |

Every request is written to `runs/gateway/usage.sqlite` (model, upstream model, tokens, cost,
latency, cache result, fallback, status). Errors follow the OpenAI error object: 401 for a bad
key, 402 (`insufficient_quota`, code `budget_exceeded`) when a budget is spent, 429 with
`Retry-After` over a rate limit, 503 when every provider in the chain failed.

## Configuration

| File | Purpose |
|---|---|
| `configs/base.yaml` | fake cheap/strong/backup providers with their solve rates, fallback chains, rules router, cache, three demo keys, sqlite usage log |
| `configs/strong_only.yaml`, `cheap_only.yaml` | baselines: one model, no cache |
| `configs/router.yaml`, `router_cache.yaml` | the trained classifier router at threshold 0.3237, without and with the cache |
| `configs/limits_demo.yaml` | tight budget and rate limit for `make limits` |
| `configs/real.yaml` | Ollama (`llama3.2:3b`) as the cheap tier, OpenAI `gpt-4o` as strong, Anthropic as its fallback |
| `configs/pricing.yaml` | illustrative prices for the fake models (USD per million tokens) |
| `configs/pricing_real.yaml` | empty on purpose: copy prices from the vendors' pages; until then real requests are logged as unpriced |

To run against real upstreams, copy `.env.example` to `.env`, fill in `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY` and the two gateway keys, export them, start Ollama, then:

```bash
make serve CONFIG=configs/real.yaml
```

Ollama goes through its OpenAI-compatible endpoint (`http://localhost:11434/v1`), so it uses
gatewaykit's `openai_compat` provider. `tests/test_real_providers.py` checks both wire formats,
streaming and the Ollama-to-OpenAI fallback against mocked upstreams. Swapping a stage is a YAML
change: every `impl:` names a registered implementation (`make stages` lists them), and
`configs/base.yaml` loads this project's stages through `plugins: [aigateway.stages]`.

## Data

| Dataset | Rows | License |
|---|---|---|
| [MMLU](https://huggingface.co/datasets/cais/mmlu) (`cais/mmlu`), test split | first 100 rows of 16 subjects | MIT |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (`openai/gsm8k`), test split | first 800 rows | MIT |
| `data/sample/questions.jsonl` | 64 self-written questions in the same format, for tests and CI | MIT |

The difficulty label is a documented rule, not a measurement: MMLU by subject tier (social science
and geography easy; math, logic and college science hard), GSM8K by the number of calculator steps
in the reference solution (4 or more is hard). The fake providers answer correctly with these
chances:

| Provider | Model | Easy | Hard | Price in/out per M tokens |
|---|---|---|---|---|
| cheap | `cheap-mini` | 85% | 35% | $0.15 / $0.60 |
| strong | `strong-pro` | 95% | 85% | $2.50 / $10.00 |
| backup | `backup-medium` | 80% | 55% | $0.60 / $2.40 |

The same prompt always gets the same answer from the same provider; a paraphrase is a new draw.
Field reference, split and download details: [data/README.md](data/README.md).

## Repository layout

```text
configs/          gateway configs (base, baselines, router, real, limits, loadtest, smoke) and pricing
data/             README with sources and licenses; sample/ with the committed 64 questions
docs/images/      cost_quality.svg, written by make curve
src/aigateway/    data.py, prompts.py, labeling.py, thresholds.py, traffic.py, curve.py,
                  stages.py (oracle_label router), cli.py (the aigateway command)
tests/            unit and integration tests, offline
```

## Contributing

```bash
make lint
make format
make hooks
```

Questions and bug reports go to the repository's GitHub issues; a pull request needs `make lint test`
green and a test next to the existing ones in `tests/`.

`make hooks` installs the pre-commit hooks. CI loads a read-only deploy key for gatewaykit, then
runs `make lint`, `make test` and `make eval-smoke` on every push. A fix that belongs in every
gateway goes to gatewaykit with its own tag, and this repo bumps the pin; this build added
`gatewaykit loadtest` and router training options (v0.1.1) and a faster sqlite usage log (v0.1.2).

## Limitations

- Quality is a proxy from fake providers. The router learns from labels whose noise comes from the
  fakes' random draws per prompt; a real model's errors are more consistent per question, which
  should make judge labels easier to learn. Real-model numbers are TBD.
- The prompts are exam questions, not chat traffic. The router picks up topic and length cues
  (math vs geography); it has not seen open-ended requests.
- The judge is exact match, which works because both datasets have gold answers. Open-ended
  traffic needs an LLM judge; `aigateway.labeling.judge` is where it goes.
- The hashing embedder in the semantic cache is lexical. It catches the paraphrase wrappers used
  here but would miss rewordings with different words.
- Popular questions dominate the quality proxy, since Zipf traffic repeats them many times.
- The guideline's stack names Redis or Qdrant for the cache and Postgres for the log. This build
  uses gatewaykit's in-memory vector store and a SQLite log, so rate limits, the exact cache and
  the semantic cache are per process. gatewaykit ships `redis` and `postgres` extras for both;
  they are not wired or measured here.
- `configs/base.yaml` holds plaintext demo gateway keys (`demo-key-team-*`) for the offline demo;
  `configs/real.yaml` reads every key from the environment.
- Not built (stretch items): a LiteLLM or Envoy AI Gateway comparison, PII masking turned on
  (gatewaykit has a `regex` redactor), a per-team cost dashboard, Locust load tests.

## Roadmap

- [x] Gateway with three backends, cost logging and fallback (gatewaykit)
- [x] Routing data graded by a judge, trained router, semantic cache
- [x] Budgets and rate limits, end-to-end replay, chaos test, load test, cost-quality curve
- [ ] Real-model run with OpenAI and Ollama (needs keys and a machine that fits a local model)
- [ ] Per-team cost dashboard from the usage log
- [ ] LiteLLM proxy comparison on the same traffic

## License

Code: MIT, see [LICENSE](LICENSE). MMLU and GSM8K are MIT licensed by their authors and are
downloaded, not redistributed; the committed sample questions are original. References: Hendrycks
et al., "Measuring Massive Multitask Language Understanding" (ICLR 2021); Cobbe et al., "Training
Verifiers to Solve Math Word Problems" (2021); Ong et al., "RouteLLM" (2024); Chen et al.,
"FrugalGPT" (2023).
