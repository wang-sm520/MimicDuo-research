PYTHON ?= python3
BONES_PT ?=
MMAP_DIR ?=
TIER1_TABLES ?=
INIT_CKPT ?= runs/s2r_r4_stage1/ckpt/ckpt_030000.pt
OUT_DIR ?=
SEED ?= 0
DEVICE ?= cuda:0
BUDGET ?= 86

.PHONY: build test train-s2r-stage1 train-s2r-stage2 train-s2r-r4 train-v31 train-v31-da train-v3 train-10m train-15m clean

build:
	$(PYTHON) g1cuda/build.py --force
	$(PYTHON) g1cuda/build.py --task-lib --force
	$(PYTHON) g1cuda/build_capsule_sc.py

test:
	PYTHONPATH=$(CURDIR) $(PYTHON) -m pytest -q tests/

train-s2r-stage1:
	PYTHON=$(PYTHON) DEVICE=$(DEVICE) MMAP_DIR=$(MMAP_DIR) BONES_PT=$(BONES_PT) TIER1_TABLES=$(TIER1_TABLES) SEED=$(SEED) bash scripts/train_s2r_stage1.sh

train-s2r-stage2:
	PYTHON=$(PYTHON) DEVICE=$(DEVICE) INIT_CKPT=$(INIT_CKPT) MMAP_DIR=$(MMAP_DIR) BONES_PT=$(BONES_PT) TIER1_TABLES=$(TIER1_TABLES) SEED=1 bash scripts/train_s2r_stage2_polish.sh

train-s2r-r4:
	PYTHON=$(PYTHON) DEVICE=$(DEVICE) MMAP_DIR=$(MMAP_DIR) BONES_PT=$(BONES_PT) TIER1_TABLES=$(TIER1_TABLES) bash scripts/train_s2r_full.sh

train-v31:
	PYTHON=$(PYTHON) MMAP_DIR=$(MMAP_DIR) BONES_PT=$(BONES_PT) TIER1_TABLES=$(TIER1_TABLES) SEED=$(SEED) bash configs/run_mimicduo_v31_champ.sh

train-v31-da:
	PYTHON=$(PYTHON) BUDGET=$(BUDGET) MMAP_DIR=$(MMAP_DIR) BONES_PT=$(BONES_PT) TIER1_TABLES=$(TIER1_TABLES) SEED=$(SEED) bash configs/run_mimicduo_v31_da_sprint.sh

train-v3:
	PYTHON=$(PYTHON) BONES_PT=$(BONES_PT) TIER1_TABLES=$(TIER1_TABLES) SEED=$(SEED) bash configs/run_mimicduo_v3_champ.sh

train-10m:
	PYTHON=$(PYTHON) BONES_PT=$(BONES_PT) SEED=$(SEED) bash configs/train_mimicduo_pelvis_fast10m.sh

train-15m:
	PYTHON=$(PYTHON) BONES_PT=$(BONES_PT) SEED=$(SEED) bash configs/train_mimicduo_pelvis_15m.sh

clean:
	rm -f build/*.so
