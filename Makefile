# Data-efficiency speedrun pipeline.
# Real runs:  make pool score arms sweep report
# Offline demo (no GPU, no download):  make demo

PY ?= python3
CONFIG ?= configs/pilot.yaml
SEEDS ?= 0 1 2
TRAIN_TOKENS ?= 200000000
POOL_TOKENS ?= 800000000
TARGET ?=

.PHONY: help test pool reference score arms sweep figures report demo clean-runs clean-all

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	 awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'

test:       ## run the invariant test suite
	$(PY) -m pytest tests/ -q

pool:       ## stage 1: download + tokenize once, build val split and doc pool
	$(PY) -m scripts.build_pool --source fineweb --pool-tokens $(POOL_TOKENS)

reference:  ## train the small reference model used for perplexity pruning
	$(PY) -m scripts.train_reference

score:      ## stage 2: compute every selection signal over the pool
	$(PY) -m scripts.score_pool --signals all

arms:       ## stage 3: materialise every arm at an equal token budget
	$(PY) -m scripts.build_arm --all --train-tokens $(TRAIN_TOKENS)

sweep:      ## stage 4: train every arm x seed (resume-safe)
	$(PY) -m scripts.run_sweep --config $(CONFIG) --seeds $(SEEDS) $(if $(TARGET),--target-loss $(TARGET),)

figures:    ## stage 5: the noise floor and the three headline figures
	$(PY) -m analysis.noise_floor
	$(PY) -m analysis.figures --all

report:     ## write RESULTS.md
	$(PY) -m analysis.report

demo:       ## full pipeline offline on synthetic data (~10 min, CPU only)
	$(PY) -m scripts.build_pool --source synthetic --synthetic-docs 30000 \
	    --pool-tokens 8000000 --val-tokens 200000 --force
	$(PY) -m scripts.train_reference --tokens 400000 --n-layer 2 --n-head 2 \
	    --n-embd 64 --seq-len 64 --vocab-size 256 --device cpu
	$(PY) -m scripts.score_pool --signals all --synthetic-edu \
	    --offline-embeddings --device cpu
	$(PY) -m scripts.build_arm --all --train-tokens 600000
	$(PY) -m scripts.run_sweep --config configs/demo_synth.yaml --seeds 0 1 2 \
	    --baseline-seeds 0 1 2 3 4 --target-loss 4.90
	$(PY) -m analysis.noise_floor --arms A0_baseline A2_edu_top25 A3_ppl_high \
	    --target 4.90
	$(PY) -m analysis.figures --all
	$(PY) -m analysis.report

clean-runs: ## delete training runs and the ledger, keep the pool
	rm -rf runs analysis/figures RESULTS.md

clean-all:  ## delete everything derived, including the pool and the val pin
	rm -rf data runs analysis/figures RESULTS.md configs/val_pin.txt

# --- real-corpus pipeline (PyPI package descriptions) ----------------------
corpus:     ## fetch 40k real PyPI package descriptions (~45 min)
	$(PY) -m scripts.fetch_corpus --n-docs 40000 --workers 48

tokenizer:  ## train an 8k byte-level BPE on the corpus
	$(PY) -m scripts.train_tokenizer --vocab-size 8192

real: corpus tokenizer  ## full real-data run: pool, signals, arms, sweep, report
	$(PY) -m scripts.build_pool --source jsonl --pool-tokens 20000000 \
	    --val-tokens 700000 --max-doc-chars 50000 --holdout-every 30 --force
	$(PY) -m scripts.train_reference --tokens 2000000 --n-layer 2 --n-head 4 \
	    --n-embd 128 --seq-len 256 --vocab-size 8192 --device cpu
	@echo "NOW: annotate corpus/edu_task.jsonl (see scripts/annotate_edu.py),"
	@echo "     save scores to corpus/edu_labels.json, then: make real-continue"
	$(PY) -m scripts.annotate_edu emit --sample 300

real-continue: ## after annotating: fit classifier, score, build arms, sweep
	$(PY) -m scripts.annotate_edu fit
	$(PY) -m scripts.score_pool --signals edu --edu-local corpus/edu_clf.joblib
	$(PY) -m scripts.score_pool --signals ppl dedup semdedup --embeddings lsa
	$(PY) -m scripts.build_arm --all --train-tokens 600000 --skip-missing
	$(PY) -m scripts.run_sweep --config configs/pypi_cpu.yaml --workers 2
	$(PY) -m scripts.eval_slices --run-dir runs
	$(PY) -m analysis.figures --all --target-loss 5.5
	$(PY) -m analysis.report --target-loss 5.5
