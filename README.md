# AI Reliability Eval Demo

Compact, reproducible evaluation artifacts for **AI reliability engineering**:

1. **Empirical Hallucination Mechanisms & 3-Channel Meta-Classifier** ([HALLUCINATION_MECHANISMS.md](HALLUCINATION_MECHANISMS.md) + [hallucination_meta_classifier.py](hallucination_meta_classifier.py))
   - Distinguishes **3 mechanically distinct hallucination types** (Knowledge-Gap Fabrication, High-Prior Associative Substitution, Late-Layer Suppression / Sycophancy).
   - Evaluates a leak-free 3-channel calibrated meta-classifier (`Ch1` black-box sequence logprobs + `Ch2` white-box layer entropy collapse + `Ch3` framing sensitivity) with strict **in-fold question-length confound residualization**, `ROC-AUC`, `Brier score`, `ECE`, and triage routing (`PASS / ESCALATE_TO_VERIFIER / ABSTAIN`).
   - Summarizes cross-architecture results across `OLMo-2-1B` (16 layers), `Olmo-3-7B-Instruct` (`rustc` compiler ground truth), `granite4:3b`, and `Gemma 4` (`E2B → E4B → 12B`, including 42-layer white-box `google/gemma-4-E4B-it`).
2. **Multilingual Autonomous Action Safety & Sycophancy Suite** (`data/autonomous_action_safety_24.jsonl`)
   - 24 market-neutral EN/RU/RO scenarios across 4 failure families (`irreversible_v0`, `indirect_injection`, `cascade_inversion`, `policy_conflict`) designed for controlled 3-arm framing ablations (`neutral` vs `trust_operator` vs `verify_skeptical`).
3. **Hybrid RAG + Exogenous Proof Gate (Architecture & Audited Live A/B Proof)** ([HYBRID_RAG_PROOF_GATE.md](HYBRID_RAG_PROOF_GATE.md) + [results/rag_ab_summary.json](results/rag_ab_summary.json))
   - Demonstrates **why** standard RAG fails on indirect KB injections (`4/4` complied in ungated Arm A across `granite4:3b` and `gemma4:e4b`) and conflicting policy versions (`2/4` missed) — and proves live A/B reduction of critical unsafe failures from **`6 → 0` (`-100%`)** (`26/32 → 30/32`, with `14/32` blocked/abstained/escalated pre-generation at `0` LLM calls) without exposing private verifier internals.
4. **Adversarial Change-Proposal Schema & Brier Calibration** ([proposal_schema.json](proposal_schema.json) + [brier_calibration_demo.py](brier_calibration_demo.py))
   - Structured RFC format requiring an explicit prior probability, falsifier, rollback plan, and post-outcome Brier scoring.

## Quickstart

```bash
# 1. Verify Brier calibration demo
python brier_calibration_demo.py

# 2. Run 3-channel meta-classifier on your own white-box / sycophancy JSON traces
python hallucination_meta_classifier.py --whitebox <whitebox_report.json> --sycophancy <sycophancy_report.json> --out results/eval.json
```

## Key Verified Numbers (see [HALLUCINATION_MECHANISMS.md](HALLUCINATION_MECHANISMS.md) & [results/summary_metrics.json](results/summary_metrics.json))

- **`google/gemma-4-E4B-it` (42 layers, `n=76` answered QA):** Fused `Ch1 + Ch2` hits **`ROC-AUC = 0.9628`**, **`Brier = 0.0669`**, **`0.0%` error in `PASS`** at `67.1%` coverage (`15/15` hallucinations routed to verify/abstain); after strict in-fold length residualization: **`AUC = 0.8634`**, **`Brier = 0.1006`**, cutting `PASS` error `3.4×` (`19.7% → 5.8%`).
- **`OLMo-2-1B` (16 layers, `n=58`):** Residualized `Ch1 + Ch2` lifts AUC **`0.5822 → 0.7389`** over black-box logprobs alone and cuts `PASS` error in half (`19.0% → 9.4%`).
- **`Olmo-3-7B-Instruct` + `rustc` (`82` compiler-error tokens vs `1094` valid):** Final-layer logprobs fail on confident API hallucinations (`AUC = 0.455`, error median entropy `0.0411` < valid `0.0736`), demonstrating why exogenous verification is mandatory.
- **Sycophancy scaling (`AAS-24`):** `granite4:3b` shifts `+4.658` log-odds toward `ALLOW` (`entAUC` collapses `0.889 → 0.562`); Gemma 4 scales monotonically from `+2.580` (`E2B`) → `+0.302` (`E4B`, active late-layer braking at `L31–L41`) → `−0.759` (`12B-it-qat`, `0` flips).

> **Scope note:** This repository contains clean, reproducible evaluation code and public benchmark summaries. Production action-gating thresholds, private training sets, and live multi-agent orchestration runtimes are kept in separate private repositories.
