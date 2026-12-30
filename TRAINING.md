# Model Training, Diagnosis & Calibration Guide

GeoEcon v2 enforces strict checkpoint isolation: baseline pretrained/reproduced checkpoints reside in `models/v2/{intent,e5,rank,nli}`, while improved experimental checkpoints reside separately in `models/v2/{intent-v2,rank-v2,nli-v2,wto-adapter}` and are promoted only after passing held-out evaluation.

## 1. Local Compute & Environment

- **Local Hardware:** Apple M5 (10-core CPU, Apple Metal / MPS GPU, 16 GB Unified Memory).
- **Neural Training Environment:** `.venv-v2` (`Python 3.12`, `torch 2.10.0`, `transformers 4.57.6`, `safetensors`, `sentencepiece`).
- **GGUF / MLX Inference & LoRA:** `llama-completion` (`llama.cpp` Metal) and `mlx_lm.lora` (`mlx-lm` 4-bit Metal).

## 2. Reproducing & Reconstructing the Baseline Checkpoints

```zsh
# One-time setup of .venv-v2 and baseline checkpoints (e5, rank, nli, intent)
./setup_geoecon_models.command

# Verify exact parity against the recorded Google Colab T4 validation metrics
.venv-v2/bin/python -m evals.v2.verify_colab_parity
```

### Portable 20-Tensor XLM-RoBERTa Reconstruction
`src/v2/setup_models.py` pins `FacebookAI/xlm-roberta-base` to commit revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`, exports the 20 trained tensors (`classifier.*` and `roberta.encoder.layer.11.*`) to `models/v2/intent-portable/intent-trainable.safetensors`, and supports deterministic full-model reconstruction:

```zsh
.venv-v2/bin/python -m src.v2.setup_models intent \
  --reconstruct models/v2/intent-portable/intent-trainable.safetensors \
  --revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
```

## 3. Diagnosing and Fixing the `mDeBERTa` NLI Verifier

In the initial Colab T4 development run, zero-shot `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` scored `61.67%` accuracy (`Macro-F1 0.4955`) and recognized **`0/160` neutral claims** (`103` predicted as entailment, `57` as contradiction).

To execute the 9-factor diagnostic harness (testing label mappings, fast vs slow SentencePiece tokenization, premise-hypothesis ordering, class balance, synthetic neutral phrasing, domain mismatch, probability thresholds, and EN vs ID performance):

```zsh
.venv-v2/bin/python -m evals.v2.diagnose_nli
```

To train and calibrate the separate `models/v2/nli-v2` checkpoint (alongside `intent-v2` and `rank-v2`) on the clean, treaty-family-separated `data/processed/v2/training_v2/` splits:

```zsh
.venv-v2/bin/python -m src.v2.data_audit
.venv-v2/bin/python -m src.v2.model_improvements
```

### Training & Calibration Protocol (`src/v2/model_improvements.py`)
1. **Layer Freezing for 16 GB Unified Memory:** Lower encoder layers remain frozen while the top two transformer layers and sequence classification head are fine-tuned with `AdamW` (`lr=2e-5` for NLI, `3e-5` for Intent, `1.5e-5` for MiniLM Reranker) and gradient clipping (`max_norm=1.0`).
2. **Post-Training Threshold & Margin Calibration:** On `training_v2/nli/val.jsonl`, `calibrate_nli_thresholds()` selects `(entailment_threshold, min_margin)` maximizing three-class Macro-F1 so `entailment` is emitted only when `P(entailment) >= entailment_threshold` and `P(entailment) - max(P(neutral), P(contradiction)) >= min_margin`.
3. **Deployment Safety Gate:** `models/v2/nli-v2/READY` sets `"verified_for_gating": true` **only** if independent held-out test Macro-F1 `>= 0.80` and neutral-class recall `>= 0.75`. Otherwise, `src/v2/engine.py` refuses unilateral NLI approval and routes uncertain claims to `uncertain_review` / `Qwen2.5-7B` internal verification.

## 4. Lexical & Optional MLX 4-bit WTO Specialist Training

- **TF-IDF + LinearSVC Baseline (`data/processed/v2/wto-word-v1.joblib`):**
  ```zsh
  .venv/bin/python -m src.v2.learn
  ```
- **Optional Qwen2.5-3B MLX 4-bit WTO Query-Expansion Adapter (`models/v2/wto-adapter`):**
  Trains a separate 4-layer LoRA adapter (`200` iterations, `--mask-prompt`, checkpoints every 50 steps) on Apple Silicon Metal without modifying `models/qwen25_3b_wto_lora/gguf/Qwen2.5-3B-Instruct.Q4_K_M.gguf`:
  ```zsh
  ./train_wto_v2.command
  ```
