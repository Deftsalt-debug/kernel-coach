# Kernel Coach. `make` lists the targets.
UV ?= uv
JOBS ?= 4
RUN := $(UV) run --locked
CUDA_IMAGE := kcoach-gpgpusim:c3eeb6d

.DEFAULT_GOAL := help
.PHONY: help setup docker-check sim ptxas lens metal validate report test lint all

help: ## list the targets
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## install the pinned Python environment and check the tools
	@command -v $(UV) >/dev/null || { echo "uv is missing. Install it with: brew install uv"; exit 1; }
	@command -v xcrun >/dev/null || { echo "The Xcode command line tools are missing. Run: xcode-select --install"; exit 1; }
	$(UV) sync --locked
	@$(RUN) python -c "from kcoach.backends.sim import require_docker; require_docker(); print('Docker is ready.')" \
	  || echo "Setup is done except for Docker, which only 'make sim' needs."

docker-check:
	@$(RUN) python -c "from kcoach.backends.sim import ensure_image; ensure_image()"

ptxas: docker-check ## recompile every .cu with nvcc and record register use
	docker run --rm --platform linux/amd64 -v "$(CURDIR)":/work -w /work --entrypoint bash $(CUDA_IMAGE) scripts/nvcc_build.sh build/nvcc $(JOBS)
	$(RUN) python -c "from kcoach.backends import ptxas; ptxas.collect()"

sim: ptxas ## simulate every version in GPGPU-Sim (needs Docker; about 45 minutes)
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
	$(MAKE) -C tests/cpp run
	$(RUN) pytest -n auto

lint: ## check style
	$(RUN) ruff check .
	$(RUN) ruff format --check .

# In this order on purpose: timings are taken when nothing else is running.
all: ## everything, from scratch
	$(MAKE) setup
	$(MAKE) sim
	$(MAKE) lens
	$(MAKE) metal
	$(MAKE) report
	$(MAKE) test
