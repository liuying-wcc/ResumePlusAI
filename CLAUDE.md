# AI 服务开发约定

遵循工作区根目录的 `../CLAUDE.md`，本文件只补充 AI 服务专项约定。

项目使用 Python 3.12+、FastAPI、Uvicorn、OpenAI Python SDK 与 `uv`。

## 开发

- 与 Java 后端共用同一 MySQL 库，本服务仅读写五张 AI 表，不自动建表；表结构迁移统一由 `ResumePlus` 后端管理。
- 生产与本地运行保持单 Worker，且仅允许 Java 后端通过 `AI_INTERNAL_SERVICE_TOKEN` 访问内部接口。
- 涉及 Java 与 Python 的内部协议、SSE 事件或结构化简历编辑契约变更时，需与 `ResumePlus` 同步更新并一起验证。
- 工具与业务模块导入时不得访问网络或数据库；工具回执不得包含凭证或未脱敏敏感数据。

## 测试

- 默认回归测试使用 `uv run --locked pytest -q`（不访问真实收费模型）。
- 仅在明确需要验证真实模型或数据库集成时，才启用 `AI_TEST_MYSQL=1` 或 `AI_TEST_LIVE=1`。
