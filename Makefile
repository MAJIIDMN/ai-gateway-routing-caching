# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync
ROUTING ?= data/processed/routing.jsonl
ROUTER_OPTS ?= --label-field needs_strong --positive true --epochs 1000 --learning-rate 1.0 --l2 0.01
PORT ?= 18080

.PHONY: setup hooks test lint format serve stages clean data label router threshold traffic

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
	$(RUN) gatewaykit serve -c configs/base.yaml --port $(PORT)

stages:
	$(RUN) gatewaykit stages

clean:            ## remove run outputs and processed data
	rm -rf runs data/processed

data:             ## fetch the MMLU + GSM8K slice (network) and normalize it
	$(RUN) aigateway fetch
	$(RUN) aigateway questions

label:            ## grade cheap vs strong answers on the router split -> data/processed/routing.jsonl
	$(RUN) aigateway label

router:           ## train the classifier router on the judge labels, score it on held-out groups
	$(RUN) gatewaykit router train $(ROUTING) $(ROUTER_OPTS)
	$(RUN) gatewaykit router eval $(ROUTING)

threshold:        ## validation cost-quality curve of the router and the threshold for 97% quality
	$(RUN) aigateway threshold --routing $(ROUTING)

traffic:          ## replay traffic from the replay-split questions -> data/processed/traffic.jsonl
	$(RUN) aigateway traffic
