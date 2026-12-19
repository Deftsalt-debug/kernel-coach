# Kernel Coach. `make` lists the targets.
UV ?= uv
JOBS ?= 3
RUN := $(UV) run --locked
CUDA_IMAGE := kcoach-gpgpusim:c3eeb6d

.DEFAULT_GOAL := help
.PHONY: help setup docker-check sim ptxas lens metal validate report test lint typecheck wheel check-report verify all

help: ## list the targets
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## install the locked Python and dashboard dependencies
	$(UV) sync --locked
	npm ci

docker-check:
	@$(RUN) python -c "from kcoach.backends.sim import ensure_image; ensure_image()"

ptxas: docker-check ## recompile every .cu with nvcc and record register use
	mkdir -p build/nvcc
	docker run --rm --network none --platform linux/amd64 -v "$(CURDIR):/work:ro" \
	  -v "$(CURDIR)/build/nvcc:/out" -w /work --entrypoint bash $(CUDA_IMAGE) scripts/nvcc_build.sh /out "$(JOBS)"
	$(RUN) python -c "from kcoach.backends import ptxas; ptxas.collect()"

sim: ptxas ## simulate every version in GPGPU-Sim (needs Docker; about 30 minutes)
	$(RUN) kcoach run all --backend sim --jobs $(JOBS)

lens: ## run Warp Lens on every version (about 30 minutes)
	$(RUN) kcoach run all --backend lens --jobs $(JOBS)

metal: ## time the Metal ports; close other apps first
	$(RUN) kcoach run all --backend metal

validate: ## compare Warp Lens with GPGPU-Sim
	$(RUN) kcoach validate

report: ## rebuild the dashboard and the tables in the docs
	$(RUN) kcoach report

test: ## run the .cu files on the CPU shim, then pytest
	$(MAKE) -j"$(JOBS)" -C tests/cpp run
	$(RUN) pytest -n "$(JOBS)"

lint: ## check style
	$(RUN) ruff check .
	$(RUN) ruff format --check .

typecheck: ## typecheck Python and dashboard code
	$(RUN) mypy
	npm run typecheck

wheel: ## build a source archive and verify its wheel in a new venv
	$(RUN) python scripts/check_wheel.py

check-report: ## verify all rendered files without changing them
	$(RUN) kcoach report --check

verify: lint typecheck check-report test wheel ## CPU, package and browser checks
	npm run lint
	npm test

# In this order on purpose: timings are taken when nothing else is running.
all: ## everything, from scratch
	$(MAKE) setup
	$(MAKE) sim
	$(MAKE) lens
	$(MAKE) metal
	$(MAKE) report
	$(MAKE) verify
