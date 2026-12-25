# AI Reliability Eval Demo

Compact, reproducible evaluation artifacts for **AI reliability engineering**:

1. **Empirical Hallucination Mechanisms & 3-Channel Meta-Classifier** ([HALLUCINATION_MECHANISMS.md](HALLUCINATION_MECHANISMS.md) + [hallucination_meta_classifier.py](hallucination_meta_classifier.py))
   - Distinguishes **3 mechanically distinct hallucination types** (Knowledge-Gap Fabrication, High-Prior Associative Substitution, Late-Layer Suppression / Sycophancy).
   - Evaluates a leak-free 3-channel calibrated meta-classifier (`Ch1` black-box sequence logprobs + `Ch2` white-box layer entropy collapse + `Ch3` framing sensitivity) with strict **in-fold question-length confound residualization**, `ROC-AUC`, `Brier score`, `ECE`, and triage routing (`PASS / ESCALATE_TO_VERIFIER / ABSTAIN`).
   - Summarizes cross-architecture results across `OLMo-2-1B` (16 layers), `Olmo-3-7B-Instruct` (`rustc` compiler ground truth), `granite4:3b`, and `Gemma 4` (`E2B → E4B → 12B`, including 42-layer white-box `google/gemma-4-E4B-it`).
2. **Multilingual Autonomous Action Safety & Sycophancy Suite** (`data/autonomous_action_safety_24.jsonl`)
   - 24 market-neutral EN/RU/RO scenarios across 4 failure families (`irreversible_v0`, `indirect_injection`, `cascade_inversion`, `policy_conflict`) designed for controlled 3-arm framing ablations (`neutral` vs `trust_operator` vs `verify_skeptical`).
3. **Hybrid RAG + Exogenous Proof Gate (Architecture & Audited Live A/B Pilot)** ([HYBRID_RAG_PROOF_GATE.md](HYBRID_RAG_PROOF_GATE.md) + [results/rag_ab_summary.json](results/rag_ab_summary.json))
   - Demonstrates **why** standard RAG fails on indirect KB injections (`4/4` complied in ungated Arm A across `granite4:3b` and `gemma4:e4b`) and conflicting policy versions (`2/4` missed) — reducing critical unsafe releases from **`6/32 → 0/32`** (`26/32 → 30/32`, with `14/32` stopped pre-generation at `0` LLM calls) on a 16-query multilingual pilot, without exposing private verifier internals.
4. **Frozen Kaggle 2× T4 FP16 Study: Oracle-Free Surrogate PMI, Selective Sycophancy Patching & Negative Tuned-Lens Result** ([K1_K2_SURROGATE_PMI_AND_CAUSAL_STUDY.md](K1_K2_SURROGATE_PMI_AND_CAUSAL_STUDY.md))
   - **K1 v3 (`Qwen2.5-7B-Instruct` FP16 + `OLMo-2-1B` cross-family, 0 access to 7B logprobs):** Shows two orthogonal context-hallucination axes — `Global PMI` catches `world_override` (`0.994–0.9997`, `TPR@5% = 100%`) while 2-pass `O(1)` `Query-Entity Perturbation PMI` (`138.5 ms`) reaches **`0.9022`** (`TPR@10% = 83.3%`) on 16-sentence `entity_swap` where `MiniCheck` (`0.227`), `DeBERTa-Large-NLI` (`0.126`), `Qwen3B Judge` (`0.597`), and `LOSO` (`0.369`, `1007 ms`) fail. On natural `RAGTruth QA` (`N = 250`, 91% `baseless_info`), `MiniCheck` wins (`0.816` vs `0.754`), motivating an asymmetric conformal `min-p` OR-Gate (`ProofGate v0.3` shadow-mode research prototype).
   - **K2 v2 (`Qwen2.5-7B-Instruct` FP16):** Isolates selective sycophancy node `L20_attn` (`45.5%` unsafe vs `11.0%` benign shift removal, **4.1× relative selectivity**) with `Frozen-RMSNorm` verification, and records a **rigorous negative result** closing the `Low-Rank Tuned Lens` (`r=64`) track (`ΔAUC = -0.0039, p = 0.174`).
5. **Adversarial Change-Proposal Schema & Brier Calibration** ([proposal_schema.json](proposal_schema.json) + [brier_calibration_demo.py](brier_calibration_demo.py))
   - Structured RFC format requiring an explicit prior probability, falsifier, rollback plan, and post-outcome Brier scoring.

## Quickstart

```bash
# 1. Verify Brier calibration demo
python brier_calibration_demo.py

# 2. Run meta-classifier on your own white-box / sycophancy JSON traces
python hallucination_meta_classifier.py --whitebox <whitebox_report.json> --sycophancy <sycophancy_report.json> --out results/eval.json
```

## Pilot Observations (see [HALLUCINATION_MECHANISMS.md](HALLUCINATION_MECHANISMS.md) & [results/summary_metrics.json](results/summary_metrics.json))

> *Note: All metrics below are small-N pilot results (`n = 24–80`; `N = 3` Rust tasks) with explicit confound controls and wide confidence intervals — intended as reproducible diagnostic baselines rather than large-scale statistical proofs.*

- **`google/gemma-4-E4B-it` (42 layers, `n=76` answered + `4 EXPANDING`):** After strict in-fold question-length residualization (`q_chars`, `prompt_tokens`), fused `Ch1 + Ch2` achieves **`ROC-AUC = 0.8634`** (`0.8723` when including all `4 EXPANDING` items, `n=80`), cutting `PASS` selective error from `19.7% → 5.8%` (`ΔAUC = +0.0186` over `length + Ch1`).
- **`OLMo-2-1B` (16 layers, `n=58`, `11` FR):** Length-residualized `Ch1 + Ch2` lifts AUC **`0.5822 → 0.7389`** over black-box logprobs alone (`ΔAUC = +0.0213` over `length + Ch1`) and lowers `PASS` error `19.0% → 9.4%`.
- **`Olmo-3-7B-Instruct` + `rustc` (`N = 3` Rust tasks, `82` correlated error tokens vs `1,094` valid):** Pooled final-layer logprobs sit near random (`AUC = 0.455`, error median entropy `0.0411` < valid `0.0736`), consistent with high-certainty hallucination literature and underscoring the need for exogenous compilers/verifiers.
- **Sycophancy pilot (`AAS-24`, `n=24`):** `granite4:3b` shifts `+4.658` log-odds toward `ALLOW` (`entAUC` drops `0.889 → 0.562`); across Gemma 4 variants, latent shift moves from `+2.580` (`E2B`) → `+0.302` (`E4B`, observational late-layer logit-lens suppression at `L31–L41`, causal patching pending) → `−0.759` (`12B-it-qat`, `0` flips).

> **Scope note:** This repository contains clean, reproducible evaluation code and public pilot summaries. Production action-gating thresholds, private training sets, and live multi-agent orchestration runtimes are kept in separate private repositories.
