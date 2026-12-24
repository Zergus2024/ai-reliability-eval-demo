# ai-reliability-eval-demo

Minimal public contracts and synthetic calibration example for AI reliability workflows:

- [`proposal_schema.json`](proposal_schema.json) — JSON Schema for blind cross-model adversarial RFC review (`prior_probability` is kept out of reviewer prompts to prevent anchoring; deterministic `falsifier` and `rollback_plan` are required).
- [`brier_calibration_demo.py`](brier_calibration_demo.py) — stdlib-only synthetic Brier score summary (`python brier_calibration_demo.py`).

## Related work

- [GroundGate](https://github.com/Zergus2024/GroundGate) — public action-control interface and black-box red-team benchmark.
- [orchestration-board](https://github.com/Zergus2024/orchestration-board) — lightweight MCP/HTTP coordination board.
- Andrescov, I. (2026). *Layered Self-Regulation of Artificial Intelligence Systems*, SSRN DOI [`10.2139/ssrn.6144150`](https://doi.org/10.2139/ssrn.6144150) (cited in *Telematics and Informatics*, Vol. 108, 2026).

*Production gates, thresholds, calibration corpora, and live orchestration runners are intentionally kept private.*

## License

MIT.
