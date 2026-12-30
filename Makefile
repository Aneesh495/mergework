PY = .venv/bin/python
export OPENBLAS_NUM_THREADS = 1
export VECLIB_MAXIMUM_THREADS = 1
export OMP_NUM_THREADS = 1
export PYTHONHASHSEED = 0

.PHONY: bootstrap demo test native acceptance verify release
bootstrap:
	uv --system-certs --no-cache venv --python 3.14.2 --no-python-downloads --allow-existing .venv
	uv --system-certs --no-cache pip sync --require-hashes --python $(PY) requirements.lock
	uv --system-certs --no-cache pip install --no-build-isolation --no-deps --python $(PY) -e .

demo:
	mkdir -p .local
	$(PY) -m mergework demo .local/demo

test:
	$(PY) -m unittest discover tests -v

native:
	cargo build --manifest-path native/Cargo.toml --locked --release

acceptance: native
	$(PY) -m tools.acceptance .local/evidence

verify:
	$(PY) -m tools.verify .local/evidence

release:
	$(PY) -m tools.release
