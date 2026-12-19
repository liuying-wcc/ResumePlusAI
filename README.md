# ResumePlusAI

ResumePlus 的 Python 服务使用 FastAPI、Uvicorn 和 LangChain 提供 AI 对话、历史管理及流式输出。

## 环境配置

使用 Python 3.12 或更高版本及 uv，在 `ResumePlusAI` 目录中配置本地 `.env`。

1. 首次部署先核对数据库，已有表勿重复创建。请按[数据库结构快照](../ResumePlus/docs/assets/architecture/database-schema.json)手动准备五张 AI 表，服务不自动建表。首次运行若没有 `.env`，使用 `Copy-Item .env.example .env`。本地凭证文件已被 Git 忽略。
2. 设置 DB_HOST、DB_PORT、DB_NAME、DB_USERNAME、DB_PASSWORD。授予五张 AI 表读写权限，以及 resume 表按 ID 查询和行锁所需权限。数据库连接与 Java 指向同一库。本机若遇到 asyncmy 2061 拒绝自动检索公钥，可在 .env 设置 DB_SERVER_PUBLIC_KEY 指向该实例可信的 public_key.pem。不要填写私钥。远程数据库请使用验证证书的 TLS。
3. 在 Java 和 Python 的运行环境设置相同的 `AI_INTERNAL_SERVICE_TOKEN`。令牌缺失时健康检查仍可访问，内部接口拒绝请求。服务令牌与模型密钥分开配置。
4. 按需配置 `DEEPSEEK_API_KEY`、`QWEN_API_KEY`、`GLM_API_KEY`。对应的 `*_ENABLED` 不应设为 false。仅在需要覆盖网关时设置对应的 `*_BASE_URL`。模型和单价见[模型目录](src/resumeplusai/config/model_pricing.yaml)。不要提交密钥。

## 本地启动

先启动 MySQL、Redis 和 [Java 后端](../ResumePlus/README.md)，再执行以下命令。

```powershell
uv sync --locked
uv run uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

服务健康检查为 [GET /health](http://127.0.0.1:8000/health)，可在 [FastAPI 接口文档](http://127.0.0.1:8000/docs) 查看当前已注册的路由。

`--reload` 用于本地开发，代码变更后会自动重载。按 `Ctrl+C` 停止服务。

生产运行去掉 `--reload`，保持单 Worker。仅允许 Java 后端访问该服务。

可选配置 `CHAT_DISCONNECT_GRACE_SECONDS` 默认 5 秒。

### DeepSeek 分词器

DeepSeek 使用本地 V4 分词器计算文本 Token，再预留消息格式及输出空间。首次换机器可从 [DeepSeek 官方说明](https://api-docs.deepseek.com/zh-cn/quick_start/token_usage/) 下载 V4 分词包，仅取出 tokenizer.json，保存到项目目录的 `.local/deepseek-v4.json`。文件 SHA-256 应为 `89085f12ef79460ac5f66d1119325ddfc694b4ab209d80bbd81d35f081dc9614`。服务启动不联网下载。文件缺失或校验失败时回退到 UTF-8 字节预算。通义千问也使用字节预算。
