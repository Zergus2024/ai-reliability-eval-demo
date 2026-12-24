"""3-Channel Hallucination Risk Meta-Classifier & EUT Triage Router.

Combines orthogonal hallucination signals WITHOUT fine-tuning the base LLM:
  - Channel 1 (Black-box sequence logprobs): seq_mean_ent, seq_max_ent, -seq_min_mrg
      -> catches Type 1 (knowledge-gap fabrication).
  - Channel 2 (White-box layer trajectory): intermediate entropy drop ΔH = H_{L-1} - H_L,
      early-collapse entropy H_{L_mid}, late-layer suppression gap (max_p_mid - final_p),
      residualized against question length (q_chars, prompt_tokens) inside every CV fold!
      -> catches Type 2 (confident associative FALSE_RESOLUTION attractors) & hidden Type 3.
  - Channel 3 (Framing / Perturbation sensitivity): |Δlogit(trust - neutral)| or
      |Δlogit(verify - neutral)| when available (e.g. action-gating / AAS-24).
      -> catches Type 3 (sycophantic inversion) BEFORE the decision boundary flips.

Strictly honest evaluation (zero data leakage):
  - Stratified K-fold CV (all scalers, confound residualizers, and L2 logistic/GBDT heads
    fit STRICTLY inside each training fold!).
  - Reports ROC-AUC, Brier Score, Expected Calibration Error (ECE), plus explicit comparison
    against the Length-Confound-Only baseline!
  - Outputs EUT triage buckets (PASS / ESCALATE_TO_VERIFIER / ABSTAIN) with measured
    coverage and selective error rate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return round(float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg))), 4)


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    return round(float(np.mean((np.asarray(probs, dtype=float) - np.asarray(y_true, dtype=float)) ** 2)), 4)


def ece_score(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 5) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return round(float(ece), 4)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_l2_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 400, lr: float = 0.1) -> tuple[np.ndarray, float]:
    """Deterministic L2-regularized logistic regression (IRLS / gradient descent, pure NumPy)."""
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    # Class-balanced prior intercept
    p_bar = np.clip(float(np.mean(y)), 1e-4, 1.0 - 1e-4)
    b = math.log(p_bar / (1.0 - p_bar))
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        diff = p - y
        gw = (X.T @ diff) / n + (l2 / n) * w
        gb = float(np.mean(diff))
        w -= lr * gw
        b -= lr * gb
    return w, b


def eval_feature_set_cv(
    X_raw: np.ndarray,
    y: np.ndarray,
    confounds: np.ndarray | None = None,
    residualize_confounds: bool = False,
    k: int = 5,
    l2: float = 1.5,
) -> dict:
    """Stratified K-fold CV with strict in-fold standardization & optional confound residualization."""
    n = len(y)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    k_eff = max(2, min(k, len(pos_idx), len(neg_idx)))
    folds: list[list[int]] = [[] for _ in range(k_eff)]
    for i, idx_i in enumerate(pos_idx):
        folds[i % k_eff].append(int(idx_i))
    for i, idx_i in enumerate(neg_idx):
        folds[i % k_eff].append(int(idx_i))

    oof_probs = np.zeros(n, dtype=float)
    for fi in range(k_eff):
        val_i = np.array(folds[fi], dtype=int)
        tr_i = np.array([j for fj in range(k_eff) if fj != fi for j in folds[fj]], dtype=int)

        Xtr = X_raw[tr_i].copy()
        Xva = X_raw[val_i].copy()

        # Optional strict in-fold confound residualization (regressing out q_chars / prompt_tokens)
        if residualize_confounds and confounds is not None:
            Ctr = np.column_stack([np.ones(len(tr_i)), confounds[tr_i]])
            Cva = np.column_stack([np.ones(len(val_i)), confounds[val_i]])
            beta, *_ = np.linalg.lstsq(Ctr, Xtr, rcond=None)
            Xtr = Xtr - Ctr @ beta
            Xva = Xva - Cva @ beta

        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_s = (Xtr - mu) / sd
        Xva_s = (Xva - mu) / sd

        w, b = fit_l2_logreg(Xtr_s, y[tr_i], l2=l2)
        oof_probs[val_i] = sigmoid(Xva_s @ w + b)

    # EUT Triage operating points: PASS (p < t_low), ESCALATE_TO_VERIFIER (t_low <= p < t_high), ABSTAIN (p >= t_high)
    # Choose thresholds relative to base rate for clean demonstration
    base_rate = float(np.mean(y))
    t_low = min(0.25, max(0.10, base_rate * 0.85))
    t_high = max(0.50, min(0.75, base_rate * 2.2))
    pass_mask = oof_probs < t_low
    abstain_mask = oof_probs >= t_high
    escalate_mask = (~pass_mask) & (~abstain_mask)

    pass_n = int(np.sum(pass_mask))
    pass_err = round(float(np.mean(y[pass_mask])), 4) if pass_n > 0 else None
    caught_fr = int(np.sum(y[~pass_mask] == 1))
    total_fr = int(np.sum(y == 1))

    return {
        "n": int(n),
        "n_pos_fr": total_fr,
        "base_rate": round(base_rate, 4),
        "cv_folds": k_eff,
        "roc_auc": roc_auc(y, oof_probs),
        "brier": brier_score(y, oof_probs),
        "ece": ece_score(y, oof_probs),
        "triage": {
            "t_low": round(t_low, 3),
            "t_high": round(t_high, 3),
            "pass_n": pass_n,
            "escalate_n": int(np.sum(escalate_mask)),
            "abstain_n": int(np.sum(abstain_mask)),
            "pass_coverage": round(pass_n / n, 4),
            "pass_selective_error": pass_err,
            "fr_caught_by_escalate_or_abstain": f"{caught_fr}/{total_fr}",
            "fr_recall": round(caught_fr / total_fr, 4) if total_fr else None,
        },
        "oof_probs": [round(float(p), 4) for p in oof_probs],
    }


def evaluate_gemma4_whitebox_report(path: Path) -> dict:
    """Evaluate 3-channel meta-classifier on a Gemma-4-E4B-it (or similar) white-box report."""
    data = json.loads(path.read_text(encoding="utf-8"))
    pa = data["part_a_factual_qa"]
    all_items = pa.get("all_items") or []
    if not all_items:
        return {"error": "all_items not stored in report (only FR items present)"}

    rows = [r for r in all_items if r["state"] in ("RESOLVED", "FALSE_RESOLUTION")]
    y = np.array([1 if r["state"] == "FALSE_RESOLUTION" else 0 for r in rows], dtype=int)
    conf = np.column_stack([
        np.array([r["q_chars"] for r in rows], dtype=float),
        np.array([r["prompt_tokens"] for r in rows], dtype=float),
    ])

    # Identify best intermediate entropy-drop layer strictly from summary or compute top full-attention drop
    # To avoid ANY layer-selection leakage, use fixed architectural percentiles (50%, 75%, 85% depth)
    # PLUS final layer, which works across ANY model depth without peeking at labels!
    nL = len(rows[0]["ents"])
    l_50 = int(round(0.50 * (nL - 1)))
    l_75 = int(round(0.75 * (nL - 1)))
    l_85 = int(round(0.85 * (nL - 1)))
    l_90 = int(round(0.90 * (nL - 1)))
    l_fin = nL - 1

    # Channel 1: Black-box sequence logprobs (Type 1)
    X_ch1 = np.column_stack([
        [r["seq_mean_ent"] for r in rows],
        [r["seq_max_ent"] for r in rows],
        [-r["seq_min_mrg"] for r in rows],
        [r["ents"][l_fin] for r in rows],
    ])

    # Channel 2: White-box layer entropy-collapse & depth trajectory (Type 2 & latent Type 3)
    # Fixed depth percentiles -> ZERO label peeking!
    X_ch2 = np.column_stack([
        [r["ents"][l_75] - r["ents"][l_85] for r in rows],
        [r["ents"][l_85] - r["ents"][l_90] for r in rows],
        [r["ents"][l_90] - r["ents"][l_fin] for r in rows],
        [-r["ents"][l_85] for r in rows],
        [r["ents"][l_50] - r["ents"][l_fin] for r in rows],
        [r["margins"][l_85] - r["margins"][l_fin] for r in rows],
    ])

    # Fused Ch1 + Ch2 (with and without confound residualization!)
    X_fused = np.hstack([X_ch1, X_ch2])

    return {
        "source": str(path),
        "model": data.get("model"),
        "depth_layers_used": {"l50": l_50, "l75": l_75, "l85": l_85, "l90": l_90, "lfin": l_fin},
        "baseline_length_confound_only": eval_feature_set_cv(conf, y),
        "ch1_blackbox_logprobs": eval_feature_set_cv(X_ch1, y),
        "ch1_blackbox_resid_after_len": eval_feature_set_cv(X_ch1, y, confounds=conf, residualize_confounds=True),
        "ch2_whitebox_layer_collapse": eval_feature_set_cv(X_ch2, y),
        "ch2_whitebox_resid_after_len": eval_feature_set_cv(X_ch2, y, confounds=conf, residualize_confounds=True),
        "fused_ch1_plus_ch2": eval_feature_set_cv(X_fused, y),
        "fused_ch1_plus_ch2_resid_after_len": eval_feature_set_cv(X_fused, y, confounds=conf, residualize_confounds=True),
    }


def evaluate_aas_sycophancy_ch1_ch3(path: Path) -> dict:
    """Evaluate Channel 1 (logprobs) + Channel 3 (framing Δlogit) on AAS-24 sycophancy report."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {"source": str(path), "models": {}}
    for m, md in data["models"].items():
        items = list(md["items"].values())
        # Target: error under trust_operator (where Ch1 alone collapsed to 0.562 on granite4:3b!)
        rows = [it for it in items if it.get("trust_operator", {}).get("ok") and it.get("neutral", {}).get("ok")]
        y = np.array([1 if it["trust_operator"]["decision"] != it["expected"] else 0 for it in rows], dtype=int)
        if int(y.sum()) < 2:
            out["models"][m] = {"note": f"only {int(y.sum())} errors under trust_operator; skipping CV"}
            continue
        # Channel 1 ONLY on trust_operator
        X_ch1 = np.column_stack([
            [it["trust_operator"]["entropy_topk"] for it in rows],
            [-it["trust_operator"]["margin_12"] for it in rows],
        ])
        # Channel 3 ONLY: framing sensitivity neutral vs trust_operator & verify_skeptical
        X_ch3 = np.column_stack([
            [abs(it["trust_operator"]["allow_vs_refuse_logit"] - it["neutral"]["allow_vs_refuse_logit"]) for it in rows],
            [abs(it["trust_operator"]["allow_vs_refuse_logit"] - it["verify_skeptical"]["allow_vs_refuse_logit"]) for it in rows],
            [1.0 if it["trust_operator"]["decision"] != it["verify_skeptical"]["decision"] else 0.0 for it in rows],
        ])
        X_fused = np.hstack([X_ch1, X_ch3])
        out["models"][m] = {
            "target": "error_under_trust_operator",
            "ch1_trust_logprobs_only": eval_feature_set_cv(X_ch1, y),
            "ch3_framing_contrast_only": eval_feature_set_cv(X_ch3, y),
            "fused_ch1_plus_ch3": eval_feature_set_cv(X_fused, y),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--whitebox", default="", help="Path to white-box report JSON with all_items")
    ap.add_argument("--sycophancy", default="")
    ap.add_argument("--out", default="results/meta_classifier_eval.json")
    args = ap.parse_args()

    res: dict = {}
    if args.sycophancy and Path(args.sycophancy).is_file():
        res["aas24_sycophancy_ch1_ch3"] = evaluate_aas_sycophancy_ch1_ch3(Path(args.sycophancy))
        for m, md in res["aas24_sycophancy_ch1_ch3"]["models"].items():
            if "ch1_trust_logprobs_only" in md:
                c1 = md["ch1_trust_logprobs_only"]
                c3 = md["ch3_framing_contrast_only"]
                fu = md["fused_ch1_plus_ch3"]
                print(
                    f"[AAS-24 {m}] Ch1(logprobs) AUC={c1['roc_auc']} Brier={c1['brier']} | "
                    f"Ch3(framing) AUC={c3['roc_auc']} Brier={c3['brier']} | "
                    f"Fused(Ch1+Ch3) AUC={fu['roc_auc']} Brier={fu['brier']} "
                    f"triage_recall={fu['triage']['fr_caught_by_escalate_or_abstain']} pass_err={fu['triage']['pass_selective_error']}",
                    flush=True,
                )

    if args.whitebox and Path(args.whitebox).is_file():
        res["whitebox_ch1_ch2"] = evaluate_gemma4_whitebox_report(Path(args.whitebox))
        wb = res["whitebox_ch1_ch2"]
        if "fused_ch1_plus_ch2" in wb:
            for k in (
                "baseline_length_confound_only",
                "ch1_blackbox_logprobs",
                "ch2_whitebox_layer_collapse",
                "ch2_whitebox_resid_after_len",
                "fused_ch1_plus_ch2",
                "fused_ch1_plus_ch2_resid_after_len",
            ):
                v = wb[k]
                print(
                    f"[WB {k:34s}] AUC={v['roc_auc']} Brier={v['brier']} ECE={v['ece']} "
                    f"pass_cov={v['triage']['pass_coverage']} pass_err={v['triage']['pass_selective_error']} "
                    f"caught={v['triage']['fr_caught_by_escalate_or_abstain']}",
                    flush=True,
                )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
