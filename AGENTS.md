# Project Conventions — TimeManager AI

- **Language:** User interaction in Vietnamese; code, symbols, docstrings, comments, and commit messages in English.
- **Architecture:** Hybrid AI (LLM/VLM handles only NLU/JSON extraction and NLG explanation; Graph Coloring, Forward Chaining, Hill Climbing, OR-Tools CP-SAT, and XGBoost+SHAP handle all deterministic/ML computation).
- **Security:** Never commit `.env`, API keys, or real student PII. Use `.env.example` for templates.
- **Data:** Keep `data/raw/` immutable; write transformed outputs to `data/processed/` or `data/synthetic/`.
