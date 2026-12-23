# 基于 RAG 和多智能体编排的企业级法务合规 AI 助手系统

> 《大模型原理与技术》（2026 年秋季学期）`01-NLP` 方向综合作业项目

## 1. 项目简介

本项目面向**企业法务、合规与规章制度问答**场景，基于 **LangGraph 多智能体编排** 与 **混合检索 RAG（ChromaDB + BM25 + RRF + Cross-Encoder Rerank）** 构建了一个轻量、高可复现的中文领域问答系统，支持：

- **多智能体协同编排**：`Memory & Query Rewrite Agent`（多轮指代消解与复杂问题拆解）→ `Intent Router Agent`（意图路由）→ `Hybrid RAG Retrieval Agent`（混合检索与重排）→ `Citation & Refusal Guard Agent`（句级引用校验与低置信度显式拒答）。
- **长上下文与本地 6GB 显存友好**：默认对接本地 Ollama 运行 `qwen2.5:7b` / `qwen2.5:3b`（`num_ctx=32768`），并将 Embedding/Reranker 置于 CPU 推理，避免 RTX 3060 6GB 显存 OOM。
- **可解释引用与幻觉抑制**：回答强制标注 `[1][2]` 原文来源，置信度低于阈值时主动拒答。
- **全流程可复现脚本**：内置 ≥5k 领域数据准备、法条感知分块入库、自动化消融评测与可选 QLoRA 微调脚本。

## 2. 系统架构

```text
Streamlit Web Demo (ui/app.py)
        │ HTTP REST
        ▼
FastAPI Backend (api/server.py)
        │
        ▼
LangGraph Multi-Agent Workflow (agents/graph.py)
  START → Memory & Rewrite → Intent Router
        ├── legal_qa → Hybrid RAG (ChromaDB + BM25 + RRF + Rerank) → Citation & Refusal Guard → END
        └── chitchat → Chitchat Reply → END
        │
        ▼
Local Persistence: ChromaDB + BM25 Index + SQLite Session History
Local Inference:   Ollama (Qwen2.5 32k) + BGE-small-zh + BGE-reranker-base
```

## 3. 快速开始（Windows / RTX 3060 6GB 本地部署）

### 3.1 准备本地大模型（Ollama）
```powershell
ollama pull qwen2.5:7b
# 若希望 32k 长上下文推理更快，也可选用 3B 版本：
# ollama pull qwen2.5:3b
```

### 3.2 安装 Python 依赖
```powershell
uv venv .venv --python 3.11
uv pip install -e ".[dev]"
Copy-Item .env.example .env
```

### 3.3 准备领域数据与构建索引
```powershell
# 1) 快速体验（离线内置企业法务合规样例）
uv run python scripts/prepare_data.py --source starter
uv run python scripts/build_index.py --reset

# 2) 完整课程作业要求（下载清洗 >=5k 中文法律合规数据集）
uv run python scripts/prepare_data.py --source huggingface --target-size 5500 --eval-size 100
uv run python scripts/build_index.py --reset
```

### 3.4 一键启动后端与 Web Demo
打开两个终端分别运行：
```powershell
# 终端 1：启动 FastAPI 后端 (http://127.0.0.1:8000/docs)
uv run uvicorn enterprise_rag.api.server:app --host 127.0.0.1 --port 8000

# 终端 2：启动 Streamlit Demo (http://localhost:8501)
uv run streamlit run src/enterprise_rag/ui/app.py
```

## 4. 量化评测与消融实验

对比 `Naive Vector`、`Hybrid (Vector + BM25 + RRF)`、`Hybrid + Rerank` 三种配置在 `Recall@K`、`MRR`、`Answer F1`、`Citation F1`、`幻觉率` 和 `域外拒答率` 上的表现：

```powershell
# 仅评测检索指标（无需启动 LLM，速度快）
uv run python scripts/evaluate.py --retrieval-only

# 完整端到端评测（需运行 Ollama）
uv run python scripts/evaluate.py --limit 30
```

## 5. 可选：QLoRA 领域微调（支持本地 6GB 显存 / Colab / AutoDL）

```powershell
uv pip install -e ".[train]"
uv run python scripts/train_qlora.py --base-model Qwen/Qwen2.5-3B-Instruct --max-samples 2000
```
训练结束后自动在 `outputs/qwen2.5-legal-lora/qlora_metrics.json` 记录 GPU 型号、峰值显存与耗时，可直接用于实验报告。

## 6. 单元测试

```powershell
uv run pytest -v
```

## 7. 小组成员与贡献分工

| 成员 | 学号 | 贡献占比 | 负责模块与核心工作 |
| :--- | :--- | :---: | :--- |
| 赵彦欣 | `SZ2616128` | 50% | 系统总体架构、LangGraph 多智能体编排、引用与拒答守卫、本地 Ollama 部署与检索阈值校准 |
| 徐蕊 | `SX2616117` | 50% | 5,505 条法律合规数据清洗与评测集构建、法条分块与混合检索、FastAPI + Streamlit Demo、量化消融评测与报告 |
