# AGENTS.md — AI Assistant Entrypoint

[CLE 消融实验与 AI 写作指南](SCI_Ablation_CLE/README.md) · [中文总结](SCI_Ablation_CLE/EPIC-MobileNet消融实验总结.md) · [源码核验](SCI_Ablation_CLE/source_audit.csv)

历史三种子双头、五种子复核和事后追加单头请分开引用。

All AI coding and academic-writing agents (Claude Code, Codex, Cursor, Windsurf, Copilot, Antigravity) working on this repository should first read:

1. **[CLAUDE.md](CLAUDE.md)** — Critical rules distinguishing the **MobileNetV3-Large Baseline**, the **Adopted Optimal EPIC-MobileNet Architecture**, and **Rejected/Ablation Control Modules**, plus protocol rigor notes.
2. **[docs/01_Method_Innovation_Analysis_Claude.md](docs/01_Method_Innovation_Analysis_Claude.md)** — Complete innovation analysis anchored on the optimal method relative to baseline for SCI paper writing.
3. **[docs/02_Mathematical_Formulation_for_Paper.md](docs/02_Mathematical_Formulation_for_Paper.md)** — Unified mathematical notation, equations (1)–(18), complexity breakdown, and exact code line mappings.
4. **[docs/03_Code_Map_and_Intermediate_Explorations.md](docs/03_Code_Map_and_Intermediate_Explorations.md)** — File-by-file and class-by-class taxonomy (`[BASELINE]`, `[CORE-V1]`, `[CORE-V2 / OPTIMAL]`, `[REJECTED / ABLATION CONTROL]`).
5. **[docs/04_Experimental_Data_Dictionary.md](docs/04_Experimental_Data_Dictionary.md)** — Complete mapping from `experiment_data/` CSV/JSON/NPZ artifacts to SCI paper tables and statistical tests.
