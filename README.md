# ResumePlusAI

ResumePlus 的 Python 服务使用 FastAPI、Uvicorn 和 OpenAI Python SDK 提供 AI 对话、历史管理及流式输出。

## 环境配置

使用 Python 3.12 或更高版本及 uv，在 `ResumePlusAI` 目录中配置本地 `.env`。

1. 首次部署先核对数据库，已有表勿重复创建。请按[数据库结构快照](../ResumePlus/docs/assets/architecture/database-schema.json)核对五张 AI 表，另按后端版本管理要求确认 resume_version 和 resume.ai_version_seq 已就绪，服务不自动建表。首次运行若没有 `.env`，使用 `Copy-Item .env.example .env`。本地凭证文件已被 Git 忽略。
2. 设置 DB_HOST、DB_PORT、DB_NAME、DB_USERNAME、DB_PASSWORD。授予五张 AI 表读写权限及 resume_version 的查询、插入和清理权限，以及 resume 表按 ID 查询和行锁及更新 ai_version_seq 所需权限。数据库连接与 Java 指向同一库。本机若遇到 asyncmy 2061 拒绝自动检索公钥，可在 .env 设置 DB_SERVER_PUBLIC_KEY 指向该实例可信的 public_key.pem。不要填写私钥。远程数据库请使用验证证书的 TLS。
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

## 模型与回合

DeepSeek、通义千问和 GLM 通过各自渠道的 OpenAI 兼容 Chat Completions 接口调用。模型配置、启用开关和网关沿用原环境变量。自动重试关闭，每次调用前先提交数据库记录。回合最多请求模型 10 次、执行 16 条逻辑工具记录，第 10 次只允许回答。模型可以提前回答。非纠错时重复读取或预算用尽时提前收尾。默认整轮 180 秒，单次请求最多 120 秒。

HTTP 路由按资源分组，接口类型在 schema，Service 管理短事务，Mapper 按表执行 SQL。执行与工具决策见 [Agent](src/resumeplusai/agent/executor.py)，渠道接入见 [客户端](src/resumeplusai/llm/client.py)，回合事务见 [回合服务](src/resumeplusai/service/run_service.py)。

## 系统提示与工具

[系统提示词](src/resumeplusai/agent/system.md)以 Markdown 分层维护。每个进程启动时加载一次，修改后重启服务。收尾时追加简短指令并停止发送工具定义。

在 [handlers](src/resumeplusai/agent/tools/handlers) 下新建普通 Python 模块，使用 `from ..registry import tool` 和 `from ..context import ToolContext`。参照 [简历工具](src/resumeplusai/agent/tools/handlers/resume.py) 编写带 `@tool(title="显示名称")` 的异步函数。启动时自动导入该包下不以 "_" 开头的直接子模块，重复名称、缺失文档和非法签名会导致启动失败。只放可信代码，不要在导入时执行网络或数据库操作。请保留 Python 文档字符串。

- 函数名默认作为协议名，首参标注为 `ToolContext`，由系统注入。Docstring 简述用途、关键前提和结果。复杂工具将唯一业务参数标注为禁止额外字段的 Pydantic 输入模型，注册器直接以其字段生成顶层参数，无需额外的 `args` 包装。参数说明、类型约束与组合校验见 [schemas.py](src/resumeplusai/resume/schemas.py) 和 [operations.py](src/resumeplusai/resume/operations.py)。普通函数也支持直接声明多个带类型的参数。
- 模型可按需读取，也可以直接调用 `edit_resume(changes=[...])`。首次操作自动初始化工作副本。每项按 operation 对应的类型填写参数。例子为 `{"operation":"update_project","target":"project_1","data":{"description":"**职责** 开发接口"}}`。读取结果提供本轮稳定引用，正文为 Markdown。连续编辑累积到同一个候选版本。修改成功后模型只接收结果摘要，用户自行决定是否应用候选。
- 工具须声明 Pydantic 返回模型，允许附加 `| Correction`。每个字段用 `Field(description=...)` 说明业务含义。模型收到的工具消息包含 `schema`（本次实际返回的字段说明）和 `data`（字段值）。内容会进入审计与模型上下文，不能包含凭证、原始私有文档或完整候选。只有确定无写入的可修正拒绝才返回 `Correction`。
- `parallel` 和 `cacheable` 默认关闭。前者允许并行执行，含非并行工具的批次按请求顺序执行，后者允许在当前回合复用同参数结果。跨字段规则用 Pydantic 的 `model_validator` 校验。远程读取需先获取 `ctx.limit` 再计时，参考 `snapshot`。工具参数分片上限默认 4096 字符，简历补丁为 65536 字符。
- 新工具无需编辑注册表或执行器。注册不会自动赋予新的业务权限，调用服务时仍应使用可信上下文和服务端权限校验。

可关联的非法参数、缺少目标材料和明确未写入的可纠正错误以工具结果回填。模型自行决定补读、修改、澄清或回答，不单独限制纠错次数。纠错明细计入工具预算，禁止重复执行结果不确定的远程操作。正文用 Markdown，省略字段或 null 保留原值，允许清空的字段使用空文本或空列表清空。项目亮点按整个数组替换。

## 回归测试

在 AI 项目目录执行 `uv run --locked pytest -q`。默认使用合成模型流与模拟 Java 请求。数据库集成测试需要本机 MySQL 8.0 的 mysqld 在 PATH 中，以及同级后端仓库的结构快照。测试会创建一次性数据目录，在随机回环端口启动独立实例，退出时关闭并清理。

```powershell
$env:AI_TEST_MYSQL = "1"
try { uv run --locked pytest -q } finally { Remove-Item Env:AI_TEST_MYSQL }
```

## 结构化简历编辑

- DeepSeek 官方默认走 `https://api.deepseek.com/beta` 并开启严格工具参数。显式配置普通地址可以关闭严格模式。通义千问、GLM 及自定义网关使用普通工具 Schema。所有请求都通过本地 Pydantic 校验。对话正文保持流式自然语言。
- Python 只在当轮缓存脱敏快照，返回结构化数据。工作、教育、项目、技能分别用 work、edu、project、skill，条目后缀从 1 开始。自定义模块用 custom_1 等。引用在本轮排序后保持不变，itemIndex 表示当前展示序号。
- 编辑参数见 [操作定义](src/resumeplusai/resume/operations.py)。局部排序只交换所列标识占用的位置。新增项可用 `index` 指定从 1 开始的位置，默认追加。原始 HTML 仅在修改相应字段时重新生成。标记为 [已隐藏] 的内容由 Java 恢复，不能移除对应标记。
- Java 和 Python 的内部协议同步更新，需一起部署。先执行 `uv sync`。默认测试不访问收费模型。显式设置 `AI_TEST_LIVE=1` 后运行 `pytest tests/test_live_resume.py` 会向三家供应商发送虚构简历，调用按供应商计费。Java 接口在该测试中使用内存替身。
