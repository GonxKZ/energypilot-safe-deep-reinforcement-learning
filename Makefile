# The targets of the project. The CI runs these same ones, so what passes here passes there.

SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

RUN := uv run --no-sync
AUDIT := uv run --locked --only-group security

# Programs that uv.lock does not have, by the digest of their image. They only read.
ACTIONLINT := rhysd/actionlint:1.7.12@sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667
GITLEAKS := ghcr.io/gitleaks/gitleaks:v8.30.1@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f
HADOLINT := hadolint/hadolint:v2.17.0@sha256:fcfb13bca1f605f3eb57d6afe57feb3451d1d4cbdfee1d3bdeeb3e7275b0f569
SEMGREP := semgrep/semgrep:1.190.0@sha256:7addb2e70ff1a67e571b3b5ace219c6148b3cb0ba533008a6e1cf5d6ef164402
TRIVY := aquasec/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36

# The same path inside and outside, and the folder of git apart, so that they also work in a worktree.
GIT := $(shell git rev-parse --path-format=absolute --git-common-dir)
BOX := docker run --rm --memory 3g --volume "$(CURDIR):$(CURDIR):ro" --volume "$(GIT):$(GIT):ro" --workdir "$(CURDIR)"
OFFLINE := $(BOX) --network none
# Trivy tells its maker how it is used, unless it is told not to. The network brings it the list of known faults.
SCAN := $(BOX) --env TRIVY_DISABLE_TELEMETRY=true --env TRIVY_SKIP_VERSION_CHECK=true $(TRIVY)

.PHONY: help
help: ## Tell what there is
	@awk -F ':.*## ' '/^[a-z-]+:.*## / { printf "%-14s%s\n", $$1, $$2 }' $(MAKEFILE_LIST)

.PHONY: setup
setup: ## Install the project, its tools and PyTorch for the processor
	uv sync --locked --extra cpu --group dev

.PHONY: check
check: lint types test ## What has to pass before a push: lint, types and test

.PHONY: format
format: ## Write the code as Ruff wants it
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

.PHONY: lint
lint: ## Lock file, rules and format
	uv lock --check
	$(RUN) ruff check .
	$(RUN) ruff format --check .

.PHONY: types
types: ## Pyright in its strict mode
	$(RUN) pyright

.PHONY: test
test: ## Every test that needs no data, no Docker and no graphics card
	$(RUN) pytest

.PHONY: search
search: ## New examples for the properties, and many more than usual. The CI looks for them every week
	$(RUN) pytest -m "hypothesis and not slow and not integration and not gpu" --hypothesis-profile search

.PHONY: integration
integration: ## The tests that install the package somewhere else, build the image or read downloaded data
	$(RUN) pytest -m integration

.PHONY: image
image: ## Build the image, run the demo in it without network and look for known faults that somebody has already fixed
	docker build --tag energypilot .
	docker run --rm --network none --memory 1g energypilot
	mkdir -p build
	docker save --output build/image.tar energypilot
	$(SCAN) image --quiet --scanners vuln,secret --ignore-unfixed --exit-code 1 --input build/image.tar
	rm build/image.tar

.PHONY: security
security: secrets code advisories licences workflows ## Everything below

.PHONY: secrets
secrets: ## Keys and passwords in the whole history
	$(OFFLINE) $(GITLEAKS) git --no-banner --redact .

.PHONY: code
code: ## Dangerous code: Bandit, the rules of .semgrep with their examples, and those of Semgrep for Python
	$(AUDIT) bandit --quiet --recursive src
	$(OFFLINE) $(SEMGREP) semgrep scan --metrics off --test --config .semgrep/rules.yaml .semgrep/rules.py
	$(BOX) $(SEMGREP) semgrep scan --metrics off --error --config .semgrep/rules.yaml --config p/python src

.PHONY: advisories
advisories: ## Known faults of the dependencies, and unsafe configuration
	mkdir -p build
# PyPI does not know the versions that end in +cpu, so pip-audit is asked for the same PyTorch without the suffix.
	uv export --locked --quiet --all-groups --extra cpu --no-emit-project --no-hashes | sed 's/+cpu//' > build/requirements.txt
	$(AUDIT) pip-audit --strict --no-deps --disable-pip --requirement build/requirements.txt
	$(SCAN) fs --quiet --scanners vuln,misconfig --include-dev-deps --skip-dirs .venv --exit-code 1 .

.PHONY: licences
licences: ## Licences that nobody has read, among what `make setup` installs
	$(SCAN) --config .github/trivy.yaml rootfs --quiet --scanners license --exit-code 1 .venv

.PHONY: workflows
workflows: ## Mistakes and wide permissions in the workflows and the Dockerfile
	$(OFFLINE) $(ACTIONLINT) -color
	$(AUDIT) zizmor --offline .github
	$(OFFLINE) $(HADOLINT) hadolint Dockerfile
