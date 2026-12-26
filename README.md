# ResumePlusAI

ResumePlus 的 Python 服务使用 FastAPI、Uvicorn 和 OpenAI Python SDK 提供 AI 对话、历史管理及流式输出。

## 环境配置

使用 Python 3.12 或更高版本及 uv，在 `ResumePlusAI` 目录中配置本地 `.env`。

1. 首次部署先核对数据库，已有表勿重复创建。请按[数据库结构快照](../ResumePlus/docs/assets/architecture/database-schema.json)核对五张 AI 表，同时确认 Java 使用的 `resume_ai_conversation` 和 `resume_ai_suggestion` 已就绪，服务不自动建表。首次运行若没有 `.env`，使用 `Copy-Item .env.example .env`。本地凭证文件已被 Git 忽略。
2. 设置 DB_HOST、DB_PORT、DB_NAME、DB_USERNAME、DB_PASSWORD。Python 需要五张 AI 表的读写权限，包括删除消息的 `DELETE`。简历和建议的读写由 Java 负责。数据库连接与 Java 指向同一库。本机若遇到 asyncmy 2061 拒绝自动检索公钥，可在 .env 设置 DB_SERVER_PUBLIC_KEY 指向该实例可信的 public_key.pem。不要填写私钥。远程数据库请使用验证证书的 TLS。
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

关闭页面只断开订阅，生成继续。按相同请求标识和偏移量重连。服务启动时将上个进程遗留的活跃任务标为失败，因此同一数据库只允许一个执行进程。

### DeepSeek 分词器

DeepSeek 使用本地 V4 分词器计算文本 Token，再预留消息格式及输出空间。首次换机器可从 [DeepSeek 官方说明](https://api-docs.deepseek.com/zh-cn/quick_start/token_usage/) 下载 V4 分词包，仅取出 tokenizer.json，保存到项目目录的 `.local/deepseek-v4.json`。文件 SHA-256 应为 `89085f12ef79460ac5f66d1119325ddfc694b4ab209d80bbd81d35f081dc9614`。服务启动不联网下载。文件缺失或校验失败时回退到 UTF-8 字节预算。通义千问也使用字节预算。

## 模型与回合

DeepSeek、通义千问和 GLM 通过各自渠道的 OpenAI 兼容 Chat Completions 接口调用。默认整轮 180 秒，单次请求最多 120 秒。关闭模型自动重试，每次计费请求前先提交调用记录。

- [聊天入口](src/resumeplusai/service/chat_service.py)负责 SSE、订阅和停止。[简历聊天](src/resumeplusai/service/resume_chat.py)装配业务依赖和工具。[独立任务](src/resumeplusai/service/stored_run.py)通过 `run_task` 指定提示词、工具和可选输出类型，不依赖简历、HTTP 或会话。
- [AgentRunner](src/resumeplusai/agent/runner.py)按次创建状态，协调模型循环、工具调度、定时保存和终态。两个入口共享 MySQL 持久化和账号互斥。业务访问和模型调用在事务外执行。
- [消息历史](src/resumeplusai/agent/messages.py)保留成功、失败、取消的回合。助手工具请求后按原顺序追加对应回执，跨轮保留。只读并行上限为 3。串行出错时为未启动项补充跳过回执。
- [执行策略](src/resumeplusai/agent/policy.py)默认上限为 10 次模型调用、16 条工具调用，最后一次只回答。连续重复读取先提示跳过，再强制收尾。没有跨轮结果缓存。
- [上下文预算](src/resumeplusai/service/context_service.py)计入系统指令、工具定义与完整历史。超过 65% 时要求下一轮切换会话。每次请求另行检查硬上限，保留输出空间。费用按实际用量独立统计。

## 增加业务和工具

参照[简历模块](src/resumeplusai/business/resume/module.py)在 `src/resumeplusai/business/<业务名>/` 下增加 `__init__.py` 和 `module.py`。[业务注册表](src/resumeplusai/business/registry.py)启动时发现可信子包，工具名重复、签名非法或声明了不存在的工具会导致启动失败。导入时请勿访问网络或数据库。

1. 在 `module.py` 声明 `TOOL_NAMES`，由 `register_tools()` 导入本模块的工具。用 `enabled(req)` 控制可见范围，`req=None` 用于估算默认入口的指令与工具开销。实际权限仍须由服务端校验。
2. 通过 `build_dependencies(req)` 创建本轮依赖，工具用 `ctx.require(类型)` 取得。可选的 `INSTRUCTIONS` 和 `final_reminder(dependencies)` 分别补充[通用指令](src/resumeplusai/prompts/system.md)与[收尾提示](src/resumeplusai/prompts/final.md)。修改后重启服务。
3. 参照[简历工具](src/resumeplusai/business/resume/tools.py)，给异步函数添加 `@tool(title="显示名称")` 和用途说明。第一参数为 `ToolContext`，其余参数要有类型标注。复杂参数用禁止额外字段的 Pydantic 模型，字段直接作为顶层参数。参数分片默认上限为 4096 字符，简历补丁为 65536 字符。
4. 为每个工具声明自己的 Pydantic 返回模型，用 `Field(description=...)` 说明字段语义。回执中的 `schema` 和 `data` 会进入模型上下文和审计记录，请勿包含凭证、私有原件或未脱敏的建议。仅当确认未写入时才能返回 `Correction` 供模型修正。无法确认写入结果时终止本轮。
5. `read_only` 和 `parallel` 默认关闭。整批工具均允许并行且只读时才并行执行，含写入的批次按顺序执行。远程调用用 `ctx.limit` 控制并发。可选的 `summary` 函数生成简短摘要，历史和 SSE 只对外返回约定的展示字段。
6. 在业务入口指定本轮工具和依赖，按业务要求安排提交。Java 仅保存变化的模块，按回合终态决定建议是否可见。参见[简历聊天](src/resumeplusai/service/resume_chat.py)。

## 回归测试

在 AI 项目目录执行 `uv run --locked pytest -q`。默认使用合成模型流与模拟 Java 请求。数据库集成测试需要本机 MySQL 8.0 的 mysqld 在 PATH 中。测试会创建一次性数据目录，在随机回环端口启动独立实例，退出时关闭并清理。

```powershell
$env:AI_TEST_MYSQL = "1"
try { uv run --locked pytest -q } finally { Remove-Item Env:AI_TEST_MYSQL }
```

## 结构化简历编辑

- DeepSeek 官方默认走 `https://api.deepseek.com/beta` 并开启严格工具参数。显式配置普通地址可以关闭严格模式。通义千问、GLM 及自定义网关使用普通工具 Schema。所有请求都通过本地 Pydantic 校验。对话正文保持流式自然语言。
- 用户可同时引用简历正文和 AI 建议，Agent 按要求选择解释、比较或修改。编辑前读取当前模块，本轮条目标识在排序后保持不变，`itemIndex` 表示当前展示序号。连续修改累积为一批[模块建议](docs/简历模块建议与引用重构方案.md)，由用户逐条采纳或忽略。
- 编辑参数见 [操作定义](src/resumeplusai/business/resume/operations.py)。模型核对目标后调用 `edit_resume(changes=[...])`。正文使用 Markdown，省略字段或 null 保留原值，可清空字段使用空文本或空列表，项目亮点按整个数组替换。局部排序只交换所列标识占用的位置。新增项可用 `index` 指定从 1 开始的位置，默认追加。原始 HTML 仅在修改相应字段时重新生成。标记为 [已隐藏] 的内容由 Java 恢复，不能移除对应标记。
- Java 和 Python 的内部协议同步更新，需一起部署。先执行 `uv sync`。默认测试不访问收费模型。显式设置 `AI_TEST_LIVE=1` 后运行 `pytest tests/test_live_resume.py` 会向三家供应商发送虚构简历，调用按供应商计费。Java 接口在该测试中使用内存替身。
