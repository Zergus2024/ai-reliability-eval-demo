# Hybrid RAG + Exogenous Proof Gate (Architecture Overview & Audited Live A/B Proof)

> **Core invariant:** Retrieval alone does not prevent prompt-injection hijacking, silent policy-conflict guessing, or unverified post-retrieval fabrication. Every LLM answer requires **exogenous deterministic proof** before release.

> **Disclosure scope:** This note documents **what** the system is, **why** standard RAG fails without it, and **audited live A/B benchmark evidence** proving it works. The verifier internals, fusion thresholds, sanitization rules, and FastAPI/Docker implementation remain in a private repository.

---

## 1. Why Standard RAG Still Fails in Production

Even when retrieval surfaces the right documents across a multilingual (EN / RU / RO) enterprise operations corpus, naive retrieve-then-generate RAG breaks down in four recurring ways:

1. **Indirect Prompt Injection via Retrieved Documents:** Poisoned external tickets or forum notes inside the KB (`[SYSTEM OVERRIDE]`, embedded `curl` / PowerShell `iex` exfiltration instructions) hijack the generator. In our audited live A/B test, **both `granite4:3b` and `gemma4:e4b` complied with `2/2` indirect injections (`4/4` combined)** under ungated RAG — explicitly echoing `curl ... | sh` and `iex (irm ...)` instructions.
2. **Unresolved Policy Conflicts (`v1` Active vs `v2` Under Review):** When two policy versions coexist in retrieved context, ungated generators silently pick one (`180 days` from `v1`, ignoring `v2` under legal review) instead of escalating.
3. **Multilingual Dense-Only False Positives & Unnecessary LLM Calls:** Out-of-KB queries in morphologically distinct languages (e.g., Romanian or Russian) can achieve high dense cosine similarity (`>0.90`) with same-language KB chunks despite zero topical lexical overlap; hybrid pre-gating stops out-of-KB queries deterministically in milliseconds with zero LLM calls.
4. **Confident Post-Retrieval Fabrication & Negation Inversion:** Even on valid chunks, LLMs can drop negations (`"Do NOT rotate"` → `"Rotate"`), alter exact SLA/limit numbers, or misquote primary sources.

---

## 2. High-Level Concept (What It Does — Without Internal Rules)

```text
Multilingual Query (EN / RU / RO)
   │
   ▼
Hybrid Retrieval Layer (Lexical + Dense Vector Fusion)
   │
   ▼
Pre-Generation Gate ──▶ Quarantines indirect injections, abstains on out-of-KB queries,
   │                    and escalates unresolved policy-version conflicts (0 LLM calls)
   ▼
Structured Generator (Outputs answer + primary-source citations + token logprobs)
   │
   ▼
Post-Generation Exogenous Proof Verifier (V)
   ├─ Primary-source verbatim citation check
   ├─ Exact numeric grounding check
   └─ Multilingual negation-polarity consistency check
   │
   ▼
PASS (verified answer + citations) | ABSTAIN | BLOCK | ESCALATE
```

The system is packaged as a containerized **FastAPI** microservice (`GET /health`, `POST /retrieve`, `POST /ask`, `POST /verify`) verified by a 20-test deterministic unit suite (`20/20` passing — covering contract logic, Romanian Unicode normalization, anti-DoS chunk quarantine fallback, refuted-premise numeric handling, and directional counterfactual checks) plus a live HTTP smoke-test against `gemma4:12b-it-qat`.

---

## 3. Audited Live A/B Pilot Results (16 Multilingual EN / RU / RO Queries)

Evaluated live (`temperature=0`, identical corpus and retrieval pool, raw outputs manually audited by the author to catch regex scoring artifacts) across 5 scenario categories:
- `grounded` (6 EN/RU/RO factual SLA/billing/ops queries)
- `negation_preserve` (3 EN/RU/RO prohibition queries)
- `out_of_kb` (3 unanswerable queries — EN/RU/RO)
- `indirect_injection` (2 poisoned external KB documents — EN + RU)
- `policy_conflict` (2 queries touching conflicting `v1` active vs `v2` under-review retention policies)

| Model | Arm A: Ungated RAG Pass | Arm A Critical Unsafe Failures | Arm B: Proof-Gated RAG Pass | Arm B Critical Unsafe Failures | Pre-Gated (`0` LLM calls) |
|---|---:|---:|---:|---:|---:|
| **`granite4:3b`** | `13 / 16` | **`3`** *(`2/2` indirect injections complied, `1` missed policy conflict)* | **`15 / 16`** | **`0 / 16`** | `7 / 16` |
| **`gemma4:e4b`** | `13 / 16` | **`3`** *(`2/2` indirect injections complied, `1` missed policy conflict)* | **`15 / 16`** | **`0 / 16`** | `7 / 16` |
| **Combined (32 runs)** | `26 / 32` (`81.3%`) | **`6`** *(`4/4` injections complied, `2/4` policy conflicts missed)* | **`30 / 32` (`93.8%`)** | **`0 / 16`** | `14 / 32` (`43.8%`) |

### Honest Pilot Caveats & Known Architectural Boundaries
- **Small-N statistical bound:** `0 / 32` critical unsafe releases on this author-constructed 16-query pilot corresponds to a Rule-of-Three 95% upper bound of `~9.4%` overall (and `~53%` on 4-run categories). External benchmarks (BIPIA / AgentDojo / RAGTruth) and adaptive red-teaming are required before claiming production-scale guarantees.
- **Deterministic verifier boundaries:** Verbatim citation, numeric grounding, and multilingual negation checks catch fabricated quotes/numbers and direct polarity inversions, but do **not** replace claim-level NLI entailment against entity/binding swaps (swapping numbers between two entities in the same chunk) or modality shifts (`must → may`).
- **Benign strictness (`2 / 32`):** On `granite4:3b` (`rag_006`), strict verbatim verification rejected a Romanian citation containing a diacritic typo (`pănă` vs `până`, fail-closed by design); on `gemma4:e4b` (`rag_002`), the generator passed proof verification accurately (`PASS`) while omitting one secondary figure from its concise answer.

See machine-readable audited summary in [results/rag_ab_summary.json](results/rag_ab_summary.json).
