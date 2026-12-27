# ResumePlusAI

ResumePlus 的 AI 服务（Python 3.12+ / FastAPI / Uvicorn / `uv`），提供流式对话、历史管理及结构化简历编辑建议。

## 环境配置

在 `ResumePlusAI` 目录创建本地 `.env`（可由 `Copy-Item .env.example .env` 生成）：

- **数据库**：`DB_HOST`、`DB_PORT`、`DB_NAME`、`DB_USERNAME`、`DB_PASSWORD`（与 Java 共用同一 MySQL 8.0 库，仅读写五张 AI 表，不自动建表；本机 `asyncmy 2061` 可配 `DB_SERVER_PUBLIC_KEY`）。
- **内部鉴权**：`AI_INTERNAL_SERVICE_TOKEN`（与 Java 后端一致，仅允许 Java 调用）。
- **模型密钥**：按需配置 `DEEPSEEK_API_KEY`、`QWEN_API_KEY`、`GLM_API_KEY`；模型与单价见 [model_pricing.yaml](src/resumeplusai/config/model_pricing.yaml)。

## 快速启动

先启动 MySQL、Redis 和 [Java 后端](../ResumePlus/README.md)，再执行：

```powershell
uv sync --locked
uv run uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

- 健康检查：`GET http://127.0.0.1:8000/health` · 接口文档：`http://127.0.0.1:8000/docs`
- 生产运行去掉 `--reload`，保持**单 Worker**。

## 常用指令

```powershell
# 默认回归测试（不产生模型费用）
uv run --locked pytest -q

# 数据库集成测试（需本机 MySQL 8.0 mysqld 在 PATH 中）
$env:AI_TEST_MYSQL = "1"
try { uv run --locked pytest -q } finally { Remove-Item Env:AI_TEST_MYSQL }

# 真实供应商联调测试（按供应商计费）
$env:AI_TEST_LIVE = "1"
try { uv run --locked pytest tests/test_live_resume.py } finally { Remove-Item Env:AI_TEST_LIVE }
```

## 文档导航

- [系统架构](docs/系统架构.md)：流式对话、模型与工具循环、简历编辑契约、持久化与故障定位。
- [后续规划](docs/后续规划.md)：待开发功能与验收条件。
