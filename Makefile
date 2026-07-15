PYTHON ?= python3

.PHONY: reproduce train benchmark replay test

reproduce:
	PYTHON=$(PYTHON) ./scripts/reproduce.sh

train:
	$(PYTHON) -m src.train
	$(PYTHON) -m src.export_header

benchmark:
	$(PYTHON) -m src.benchmark

replay:
	$(PYTHON) -m src.replay_gameplay --sessions 5

test:
	$(PYTHON) -m unittest discover -s tests -v
