.PHONY: run run-save run-local test docker-test
IMAGE ?= yubi-bond-engine

# one command: build the container and run end-to-end on the sample market (prints table + benchmark)
run:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE)

# same, but keep outputs/*.json on the host (runs as your uid so the mount is writable)
run-save:
	docker build -t $(IMAGE) . && docker run --rm --user $$(id -u):$$(id -g) -v $(PWD)/outputs:/app/outputs $(IMAGE)

run-local:
	PYTHONPATH=src python3 -m bondpricer

test:
	PYTHONPATH=src python3 -m pytest

docker-test:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE) python -m pytest
