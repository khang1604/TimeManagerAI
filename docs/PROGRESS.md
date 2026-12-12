# Tiến độ Dự án — TimeManager AI (Nhóm 2)

## Đã hoàn thành (Toàn bộ Core Pipeline & Offline Verification)
- **Tài liệu & Cấu hình:** `docs/DE_CUONG_CHI_TIET.md`, `pyproject.toml`, `requirements.txt`, `requirements-colab.txt`, `.venv` (Python 3.13.15).
- **Perception (`src/perception/`):** `schemas.py` (Pydantic v2), `text_parser.py` (`Qwen/Qwen3-4B-Instruct-2507` + offline fallback), `vision_parser.py` (Adapter `OcrQwenAdapter` mặc định + `VlmQwenAdapter` tùy chọn RQ6).
- **Dữ liệu (`scripts/`):** `generate_dataset.py`, `preprocess_data.py` sinh `3.000` mẫu tuần (20 features, 3 nhãn `0/1/2`, Group Split 140/30/30 SV), `21.000` mẫu ngày, `50` instance CP-SAT (`SC_01.json`–`SC_50.json`), `33` kịch bản suy diễn (`TC01`–`TC08` + 25 mở rộng).
- **Graph & Knowledge (`src/graph/`, `src/knowledge/`):** `conflict_graph.py`, `greedy_coloring.py` (natural & degree_desc), `semantic_network.py`, `knowledge_base.py`, `forward_chaining.py`, `rules.json` (pass `TC01`–`TC08`).
- **Optimization (`src/optimization/`):** `greedy.py`, `hill_climbing.py`, `cp_sat_solver.py` (OR-Tools CP-SAT).
- **Machine Learning (`src/machine_learning/`):** `features.py` (20 features), `naive_bayes.py` (tự cài đặt NumPy), `kmeans.py` (tự cài đặt NumPy), `xgboost_model.py`, `train.py`, `explain.py` (Feature Importance + SHAP `TreeExplainer`).
- **Database, Agent & UI:** `src/database/repository.py` (SQLite), `src/agent/controller.py`, `app.py` (Streamlit MVP), `notebooks/colab_t4_demo.ipynb`.
- **Benchmarks (`experiments/`):** `graph_benchmark.py`, `solver_benchmark.py`, `ml_benchmark.py`, `ablation_study.py`.

## Bước tiếp theo
1. Mở `notebooks/colab_t4_demo.ipynb` trên Google Colab (GPU T4) để chạy thực nghiệm GPU với `Qwen/Qwen3-4B-Instruct-2507` và `vision_parser` trên bộ ảnh bảng phân ca (`data/benchmarks/multimodal_cases/`).
2. Thu thập ảnh bảng phân ca thực tế/giả lập vào `data/benchmarks/multimodal_cases/` để hoàn thiện benchmark RQ6.
