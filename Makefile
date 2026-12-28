PYTHON ?= python3
BONES_PT ?=
TIER1_TABLES ?=
SEED ?= 0

.PHONY: build test train-v3 train-10m train-15m clean

build:
	$(PYTHON) g1cuda/build.py --force
	$(PYTHON) g1cuda/build.py --task-lib --force
	$(PYTHON) g1cuda/build_capsule_sc.py

test:
	PYTHONPATH=$(CURDIR) $(PYTHON) -m pytest -q tests/

train-v3:
	PYTHON=$(PYTHON) BONES_PT=$(BONES_PT) TIER1_TABLES=$(TIER1_TABLES) SEED=$(SEED) bash configs/run_mimicduo_v3_champ.sh

train-10m:
	PYTHON=$(PYTHON) BONES_PT=$(BONES_PT) SEED=$(SEED) bash configs/train_mimicduo_pelvis_fast10m.sh

train-15m:
	PYTHON=$(PYTHON) BONES_PT=$(BONES_PT) SEED=$(SEED) bash configs/train_mimicduo_pelvis_15m.sh

clean:
	rm -f build/*.so
