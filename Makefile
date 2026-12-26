PYTHON ?= third_party/FlashMimic/.venv/bin/python

.PHONY: bake build test test-fwd test-adj bench clean

bake:
	$(PYTHON) baker/bake_g1.py

build:
	python3 g1cuda/build.py --force

test-fwd:
	$(PYTHON) tests/test_forward_parity.py

test-adj:
	$(PYTHON) tests/test_adjoint_grad.py

test: test-fwd test-adj

bench:
	$(PYTHON) bench/bench_compare.py

clean:
	rm -f build/*.so
