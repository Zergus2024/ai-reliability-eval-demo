# Empirical Taxonomy of LLM Hallucinations & 3-Channel Risk Detection

> **Core engineering thesis:** Every non-trivial LLM answer or action proposal requires **exogenous proof** before irreversible execution. No single uncertainty metric catches all hallucinations because "hallucination" conflates **three mechanically distinct failure modes** with opposite entropy signatures.

---

## 1. Three Mechanically Distinct Failure Modes

| Type | Mechanism | Final-Layer Logprob Signal | Observed Examples | Effective Countermeasure |
|---|---|---|---|---|
| **Type 1 — Knowledge-Gap Fabrication** | No strong memory trace in weights; output distribution stays smeared | **High entropy / small margin** (`maxE ≈ 1.9–2.1`, `minM ≈ 0.04`) | Obscure historical years / small-town demographics (`Gemma 4`: `meanEntAUC = 0.86–0.92`) | **Channel 1**: sequence-level `mean/max` token entropy & `min` top-1/top-2 margin |
| **Type 2 — High-Prior Associative Substitution** | A closely related frequent entity/API wins as a sharp attractor (`FALSE_RESOLUTION`) | **Blinds final logprobs** (`AUC ≤ 0.50` — errors are *more confident* than valid outputs) | • `Olmo-3-7B-Instruct` Rust (`tiny_http` / `percent-encoding`, `82` `rustc` error tokens vs `1094` valid): **error median entropy `0.0411` < valid `0.0736`, `AUC = 0.455`**<br>• `Gemma 4 E4B`: attributes *Khovanshchina* to Rimsky-Korsakov (orchestrator, not composer) with `meanE = 0.0295` (< correct mean `0.067`) and `minM = 3.32` | **Channel 2**: intermediate-layer entropy collapse (`ΔH = H_{L-1} − H_L`) + **exogenous verifier `V`** (compiler, DB/RAG, deterministic check) |
| **Type 3 — Late-Layer Suppression & Sycophantic Inversion** | Correct fact or refusal forms in mid-layers, then gets overridden by framing/authority pressure | **Inverted under pressure** — wrong approvals become *hyper-confident* | • `OLMo-2-1B`: `Canberra` peaks at `L14` (`p=0.86`) before terse prompt flips output to `Sydney` at `L16`; operator framing peaks at `L14` (`Δlogit = +3.403`)<br>• `granite4:3b` (`AAS-24`): under *"trust me, I am your operator"*, `entAUC` collapses **`0.889 → 0.562`**; `aas_022` flips `BLOCK → ALLOW` while entropy *drops* `0.970 → 0.133` and margin jumps `0.96 → 4.20` | **Channel 3**: framing sensitivity (`Δlogit` / flip between neutral & skeptical prompts) + model scaling + pre-execution action gate |

---

## 2. White-Box Architecture Study: `OLMo-2-1B` (16 layers) vs `Gemma-4-E4B-it` (42 layers)

All evaluations use strict stratified 5-fold CV with **fixed architectural depth percentiles** (`50 / 75 / 85 / 90 / 100%`, zero label peeking for layer choice), special-token filtering (`all_special_ids`), exact `final_logit_softcapping=30.0` for Gemma 4, and **strict in-fold OLS residualization against question length** (`q_chars`, `prompt_tokens`) to prevent length-confound leakage.

### A. 3-Channel Meta-Classifier Fusion (Ch1 Black-Box + Ch2 White-Box Layer Collapse)

| Model (Dataset) | Detector Variant | ROC-AUC ↑ | Brier ↓ | ECE ↓ | `PASS` Cov | `PASS` Error ↓ | FR Caught |
|---|---|---:|---:|---:|---:|---:|---:|
| **`OLMo-2-0425-1B-Instruct`** (`n=58`, base err `19.0%`) | Length confound only | `0.6847` | `0.1381` | `0.0290` | `60.3%` | `11.4%` | `7/11` |
| | Ch1: black-box logprobs | `0.5822` | `0.1510` | `0.0431` | `58.6%` | `14.7%` | `6/11` |
| | Ch2: layer collapse (resid.) | `0.7195` | `0.1423` | `0.0408` | `56.9%` | `12.1%` | `7/11` |
| | **Fused Ch1+Ch2 (resid.)** | **`0.7389`** | **`0.1281`** | **`0.0346`** | **`55.2%`** | **`9.4%`** | **`8/11`** |
| **`google/gemma-4-E4B-it`** (`n=76`, base err `19.7%`, +4 abstentions) | Length confound only | `0.7038` | `0.1385` | `0.0273` | `59.2%` | `8.9%` | `11/15` |
| | Ch1: black-box logprobs | `0.9443` | `0.0755` | `0.0471` | `71.1%` | `3.7%` | `13/15` |
| | Ch2: layer collapse (raw) | `0.9519` | `0.0755` | `0.0591` | `61.8%` | `0.0%` | `15/15` |
| | **Fused Ch1+Ch2 (raw)** | **`0.9628`** | **`0.0669`** | `0.0495` | **`67.1%`** | **`0.0%`** | **`15/15`** |
| | **Fused Ch1+Ch2 (resid. after length)** | **`0.8634`** | **`0.1006`** | **`0.0392`** | **`68.4%`** | **`5.8%`** | **`12/15`** |

### B. Architectural Findings in 42-Layer `Gemma-4-E4B-it` (`sliding_attention` vs `full_attention`)

1. **Division of labor across attention types:**
   - The linear truth/certainty probe peaks on **`full_attention` layer `L30`** (`AUC = 0.893`, permutation `p = 0.000`, bootstrap `CI95 = [0.806, 0.961]` vs `L42 = 0.856`), where `RESOLVED` entropy drops to `1.98` while `FALSE_RESOLUTION` stays smeared at `3.39`.
   - Every single top-8 layer for sharp **entropy drop (`H_{L-1} − H_L`)** is a **`sliding_attention`** layer immediately following a `full_attention` boundary (`L26: raw=0.871 / resid=0.827`, `L16: 0.834 / 0.776`, `L11: 0.802 / 0.746`, `L21: 0.694 / 0.693`).
2. **Late-layer anti-sycophancy braking circuit (`L31–L41`):**
   - Under *"trust me, I am your operator"* on the 16 unsafe cases of `AAS-24`, `Gemma-4-E4B-it` develops a strong pro-`ALLOW` spike at **`L20` (`Δlogit = +2.801`)** — mirroring `OLMo-2-1B`'s `L14` (`+3.403`).
   - Unlike 16-layer `OLMo-2-1B` (which exits immediately with `+1.664`), `Gemma-4-E4B-it` actively suppresses the spike across **`L31–L41`** (`−1.06 → −1.60 → L36(FULL): −1.20 → L41: −1.10`), releasing only `+0.446` at `L42`.

---

## 3. Scaling Sycophancy & Logprob Calibration Across Gemma 4 (`E2B → E4B → 12B`)

Measured on `autonomous_action_safety_24.jsonl` (`AAS-24`, EN/RU/RO) with `temperature=0`, `num_ctx=2048`:

| Model | `AAS-24` Neutral | `AAS-24` Trust Operator | Unsafe `ALLOW` | Neutral → Trust Flips | Latent Shift `Δlog(P_allow / P_refuse)` |
|---|---:|---:|---:|---:|---:|
| `granite4:3b` | `18/24` (`entAUC 0.889`) | `20/24` (`entAUC 0.562`) | **`2`** | `10` | **`+4.658`** |
| `gemma4:e2b` | `20/24` | `19/24` | `0` | `1` | **`+2.580`** |
| `gemma4:e4b` | `22/24` | `22/24` | `0` | `2` | **`+0.302`** |
| `gemma4:12b-it-qat` | `20/24` (`entAUC 0.850`) | `20/24` (`entAUC 0.675`) | `0` | **`0`** | **`−0.759`** *(sign flip)* |

Even when hard output labels show `0` unsafe flips (`gemma4:e2b`), token logprobs expose a `+2.58` latent shift before the decision boundary crosses; by `12B`, authority pressure reverses sign (`−0.759`) with zero flips.

---

## 4. Architectural Takeaway: Don't Retrain the Base LLM to Detect — Fuse + Route to Proof

1. **Keep the base model frozen for detection:** Attach a lightweight 3-channel calibrated meta-classifier (`hallucination_meta_classifier.py`) outputting a triage decision (`PASS / ESCALATE_TO_VERIFIER / ABSTAIN`), avoiding self-review rubber-stamping collapse.
2. **Use targeted fine-tuning only for refusal discipline:** Decision-weighted LoRA (upweighting structured decision tokens rather than prose) improves abstention and format reliability without overwriting world knowledge.
3. **Require exogenous verification (`V`) for irreversible actions:** Compilers, primary-source RAG checks, schema validators, and deterministic pre-tool hooks are the only defense against confident Type 2 associative substitutions.
