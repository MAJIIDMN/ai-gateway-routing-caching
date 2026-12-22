# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync
ROUTING ?= data/processed/routing.jsonl
TRAFFIC ?= data/processed/traffic.jsonl
STRATEGIES := -c configs/strong_only.yaml -c configs/cheap_only.yaml -c configs/router.yaml -c configs/router_cache.yaml
TRAIN_OPTS ?= --epochs 1000 --learning-rate 1.0 --l2 0.01
ROUTER_OPTS ?= --label-field needs_strong --positive true $(TRAIN_OPTS)
PORT ?= 18080
CONFIG ?= configs/base.yaml

.PHONY: setup hooks test lint format serve stages clean data label router threshold traffic eval limits eval-smoke curve chaos loadtest

setup:            ## project + gatewaykit (pinned tag) + dev tools
	uv sync --frozen

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests scripts

format:
	$(RUN) ruff check --fix src tests scripts
	$(RUN) ruff format src tests scripts

serve:            ## OpenAI-compatible API on 127.0.0.1:$(PORT)
	$(RUN) gatewaykit serve -c $(CONFIG) --port $(PORT)

stages:
	$(RUN) gatewaykit stages

clean:            ## remove run outputs and processed data
	rm -rf runs data/processed

data:             ## fetch the MMLU + GSM8K slice (network) and normalize it
	$(RUN) aigateway fetch
	$(RUN) aigateway questions

label:            ## grade cheap vs strong answers on the router split -> data/processed/routing.jsonl
	$(RUN) aigateway label --out $(ROUTING)

router:           ## train the classifier router on the judge labels, score it on held-out groups
	$(RUN) gatewaykit router train $(ROUTING) $(ROUTER_OPTS)
	$(RUN) gatewaykit router eval $(ROUTING)

threshold:        ## validation cost-quality curve of the router and the threshold for 97% quality
	$(RUN) aigateway threshold --routing $(ROUTING)

traffic:          ## replay traffic from the replay-split questions -> data/processed/traffic.jsonl
	$(RUN) aigateway traffic --out $(TRAFFIC)

eval:             ## replay TRAFFIC: always-strong, always-cheap, router, router + cache; cache-threshold sweep
	$(RUN) gatewaykit replay $(TRAFFIC) $(STRATEGIES) --thresholds 0.8,0.85,0.9,0.95,0.98

limits:           ## replay TRAFFIC with tight budgets and rate limits vs none -> runs/limits/
	$(RUN) gatewaykit replay $(TRAFFIC) -c configs/strong_only.yaml -c configs/limits_demo.yaml --thresholds "" --out-dir runs/limits

eval-smoke:       ## offline pipeline on the committed 64-question sample (CI): label, train, replay
	$(RUN) aigateway label --questions data/sample/questions.jsonl --out runs/smoke/routing.jsonl
	$(RUN) gatewaykit router train runs/smoke/routing.jsonl $(ROUTER_OPTS) --out runs/smoke/classifier.json
	$(RUN) aigateway traffic --questions data/sample/questions.jsonl --out runs/smoke/traffic.jsonl -n 400
	$(RUN) gatewaykit replay runs/smoke/traffic.jsonl -c configs/strong_only.yaml -c configs/smoke.yaml --out-dir runs/smoke/replay

curve:            ## router cost-quality curve on TRAFFIC (judge-label and difficulty-label routers) + SVG
	$(RUN) gatewaykit router train $(ROUTING) --label-field difficulty --positive hard $(TRAIN_OPTS) --out runs/router/difficulty.json
	$(RUN) aigateway curve --traffic $(TRAFFIC) --routing $(ROUTING) --router "judge labels=runs/router/classifier.json" --router "difficulty labels=runs/router/difficulty.json"

chaos:            ## replay TRAFFIC through router + cache with the cheap, then the strong provider down
	$(RUN) gatewaykit chaos $(TRAFFIC) -c configs/router_cache.yaml --down cheap --out-dir runs/chaos/cheap
	$(RUN) gatewaykit chaos $(TRAFFIC) -c configs/router_cache.yaml --down strong --out-dir runs/chaos/strong

loadtest:         ## HTTP overhead p95: zero-latency fakes on 127.0.0.1:18433, 500 requests at 1 and 10 in flight
	rm -f runs/loadtest/usage.sqlite
	timeout 300 $(RUN) gatewaykit loadtest -c configs/loadtest.yaml --port 18433 -n 500 --concurrency 1 --out runs/loadtest/c1.json
	timeout 300 $(RUN) gatewaykit loadtest -c configs/loadtest.yaml --port 18433 -n 500 --concurrency 10 --out runs/loadtest/c10.json
