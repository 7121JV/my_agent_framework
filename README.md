# My Agent Framework

> 基于 LangGraph + LlamaIndex 的模块化智能体框架，支持多 LLM 提供商、RAG 知识检索与插件式工具扩展。

[![CI](https://github.com/your-username/my_agent_framework/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/my_agent_framework/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 功能展示

<table>
  <tr>
    <td align="center"><b>登录认证</b></td>
    <td align="center"><b>工具调用</b></td>
  </tr>
  <tr>
    <td><img src="png/登录.png" alt="登录页面" width="480"/></td>
    <td><img src="png/工具调用.png" alt="工具调用" width="480"/></td>
  </tr>
  <tr>
    <td align="center"><b>RAG 知识检索</b></td>
    <td align="center"><b>架构总览</b></td>
  </tr>
  <tr>
    <td><img src="png/rag.png" alt="RAG知识检索" width="480"/></td>
    <td><img src="png/架构.png" alt="架构总览" width="480"/></td>
  </tr>
</table>

## 架构设计

```mermaid
graph TD
    User[用户] --> CLI[CLI 交互式终端]
    User --> API[FastAPI HTTP 服务]
    User --> Web[Web 前端界面]

    CLI --> Graph[LangGraph 状态图]
    API --> Graph

    subgraph LangGraph 状态图
        START([START]) --> Agent[Agent Node<br/>LLM 推理 + 工具决策]
        Agent -->|需要工具| Router{should_continue}
        Agent -->|直接回复| END([END])
        Router -->|tools| Tools[Tool Node<br/>并行执行工具]
        Tools --> Agent
        Router -->|end| END
    end

    subgraph 工具层
        Tools --> Calculator[计算器]
        Tools --> WebSearch[网页搜索]
        Tools --> CodeExec[代码执行]
        Tools --> Knowledge[RAG 知识库]
        Tools --> Plugins[插件工具]
    end

    subgraph 基础设施
        Agent --> LLMFactory[LLM 工厂<br/>OpenAI / 硅基流动 / Ollama / DeepSeek / Claude / Gemini]
        Knowledge --> LlamaIndex[LlamaIndex<br/>向量索引 + 检索]
        Graph --> Memory[MemorySaver<br/>多轮会话记忆]
        API --> Auth[JWT 认证<br/>bcrypt 密码哈希]
    end
```

## 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| Agent 核心 | **LangGraph** | ReAct 架构状态图，支持条件路由与工具循环 |
| 知识检索 | **LlamaIndex** | 文档分块、向量索引、语义检索 |
| LLM 接入 | **LangChain + ChatOpenAI** | 统一抽象层，屏蔽底层 API 差异 |
| 配置管理 | **pydantic-settings** | 类型安全、.env 文件加载、依赖注入 |
| HTTP 服务 | **FastAPI + Uvicorn** | 异步 RESTful API，SSE 流式输出，JWT 认证 |
| 认证安全 | **python-jose + passlib** | JWT Token 认证，bcrypt 密码哈希，速率限制 |
| 本地模型 | **Ollama** | 支持本地运行 Qwen、Llama、DeepSeek 等 |

## 功能特性

- **多 LLM 提供商**：OpenAI / 硅基流动(SiliconFlow) / DeepSeek / Anthropic Claude / Google Gemini / Azure OpenAI / 本地 Ollama，通过 `.env` 一键切换
- **ReAct 推理循环**：LangGraph 状态图实现"思考 → 行动 → 观察"多步推理
- **RAG 知识库**：LlamaIndex 构建向量索引，支持文件系统或 PostgreSQL 向量存储
- **插件式工具**：`plugins/` 目录自动发现 + 加载，新增工具只需创建目录并实现接口
- **SSE 流式输出**：实时显示 Agent 推理过程和工具调用结果
- **JWT 认证**：用户登录、Token 管理、速率限制防暴力破解
- **多轮会话记忆**：MemorySaver Checkpointer，通过 thread_id 隔离不同会话
- **CLI + Web 双模式**：命令行交互测试 + Web 前端界面
- **结构化输出**：Pydantic 模型定义输出格式，后解析模式 + JSON 回退兜底
- **LangSmith 可观测性**：一键启用调用链路追踪，支持按项目/环境/标签过滤
- **Docker 一键部署**：多阶段构建 + docker-compose 编排（App + Ollama）

## 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone https://github.com/your-username/my_agent_framework.git
cd my_agent_framework

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 LLM

```bash
# 复制配置模板
cp .env.example .env
```

编辑 `.env`，选择一种 LLM 方案：

<details>
<summary><b>方案 A：本地 Ollama（无需 API Key）</b></summary>

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_FORCE_LOCAL=true
LLM_MODEL=qwen3.5:9b
```

需要先安装 [Ollama](https://ollama.ai) 并拉取模型：`ollama pull qwen3.5:9b`
</details>

<details>
<summary><b>方案 B：硅基流动（国内推荐）</b></summary>

```env
SILICONFLOW_API_KEY=sk-your-api-key
LLM_MODEL=Qwen2.5-32B-Instruct
```
</details>

<details>
<summary><b>方案 C：OpenAI</b></summary>

```env
OPENAI_API_KEY=sk-your-api-key
LLM_MODEL=gpt-4o-mini
```
</details>

### 3. 配置认证

在 `.env` 中设置管理员密码和 JWT 密钥：

```env
SUPER_ADMIN_PASSWORD=your-secure-password
AUTH_JWT_SECRET_KEY=your-random-secret-at-least-32-chars
```

> 生成随机密钥：`python -c "import secrets; print(secrets.token_hex(32))"`

### 4. 运行

**Web 服务模式（推荐）：**

```bash
python api.py
```

启动后访问：http://localhost:8000，使用配置的管理员账号登录。

**CLI 模式（交互式对话）：**

```bash
python main.py
```

**CLI 模式（单次提问）：**

```bash
python main.py "帮我计算 (123 + 456) * 789"
```

### 5. 构建知识库（可选）

将文档放入 `data/documents/` 目录，然后执行：

```bash
python -m tools.knowledge.index_builder
```

### Docker 部署（推荐生产环境）

```bash
# 复制配置并填写
cp .env.example .env
# 编辑 .env 选择 LLM 方案...

# 一键启动（App + Ollama）
docker compose up --build

# 后台运行
docker compose up -d

# 查看日志
docker compose logs -f app

# 停止
docker compose down
```

> 如果使用云 API（OpenAI/硅基流动等），可移除 `docker-compose.yml` 中的 `ollama` 服务。

## API 文档

启动开发环境后，访问 http://localhost:8000/docs 查看 Swagger 文档。

### 认证

所有 `/chat` 和 `/chat/stream` 端点需要 JWT Bearer Token。

```bash
# 登录获取 Token
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=admin&password=your-password"

# 使用 Token 访问受保护端点
curl -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your-token>" \
  -d '{"message": "你好"}'
```

### POST /chat/stream

SSE 流式对话端点。

**请求体：**

```json
{
  "message": "帮我查询今天的天气",
  "thread_id": "session-abc123"
}
```

**SSE 事件格式：**

```
data: {"type": "start", "thread_id": "...", "message": "..."}
data: {"type": "agent", "content": "让我想想..."}
data: {"type": "tool", "tool_name": "web_search", "tool_input": {...}, "tool_output": "..."}
data: {"type": "end", "thread_id": "..."}
```

### GET /health

健康检查端点（无需认证）。

### GET /tools

列出可用工具（无需认证）。

## 项目结构

```
my_agent_framework/
├── api.py                  # Web 服务入口（推荐启动方式）
├── main.py                 # CLI 交互式入口
├── config/
│   ├── settings.py         # pydantic-settings 统一配置管理
│   └── langsmith.py        # LangSmith 可观测性配置
├── core/
│   ├── state.py            # LangGraph 图状态定义 (AgentState)
│   ├── nodes.py            # 图节点函数 (agent / should_continue / tool_node)
│   ├── schemas.py          # Pydantic 结构化输出模型
│   ├── structured.py       # 结构化输出解析节点 + JSON 回退
│   └── graph.py            # LangGraph 状态图构建与编译
├── tools/
│   ├── base.py             # 工具抽象基类 (AgentBaseTool)
│   ├── __init__.py         # 工具注册中心（惰性注册模式）
│   ├── custom/
│   │   ├── calculator.py   # 数学表达式计算器（AST 安全解析）
│   │   ├── web_search.py   # 网页搜索工具
│   │   └── code_executor.py# Python 代码安全执行
│   └── knowledge/
│       ├── index_builder.py# LlamaIndex 向量索引构建与持久化
│       └── query_tool.py   # RAG 知识库查询工具
├── plugins/                # 插件目录（自动发现加载）
│   └── weather/            # 天气插件示例
├── static/
│   └── index.html          # Web 前端界面
├── png/                    # README 截图素材
├── utils/
│   ├── llm_factory.py      # LLM 实例工厂（多提供商路由）
│   └── logger.py           # 日志配置（控制台 + 滚动文件）
├── tests/                  # pytest 单元测试（80+ 用例）
├── .github/workflows/      # GitHub Actions CI（lint + test）
├── Dockerfile              # 多阶段 Docker 构建
├── docker-compose.yml      # Docker Compose 编排（App + Ollama）
├── pyproject.toml          # 项目元数据 + ruff 配置
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── LICENSE                 # MIT 许可证
└── README.md
```

## 扩展指南

### 新增自定义工具

1. 在 `tools/custom/` 下创建新文件，继承 `AgentBaseTool`：

```python
from tools.base import AgentBaseTool

class MyNewTool(AgentBaseTool):
    name: str = "my_tool"
    description: str = "工具的功能描述，LLM 根据此描述决定何时调用"

    def _run(self, query: str) -> str:
        return f"处理结果: {query}"
```

2. 在 `tools/__init__.py` 的 `register_tools()` 中注册：

```python
from tools.custom.my_tool import MyNewTool
AVAILABLE_TOOLS.append(MyNewTool())
```

### 新增插件

在 `plugins/` 下创建新目录，实现 `tool.py` 和 `plugin.json`，框架会自动发现并加载。

### 切换 LLM 提供商

修改 `.env` 中的 `LLM_MODEL` 即可，框架根据模型名前缀和 API Key 配置自动路由：

| 模型名前缀 | 提供商 | 需要配置 |
|-----------|--------|---------|
| `gpt-`, `o1-`, `o3-` | OpenAI | `OPENAI_API_KEY` |
| `qwen`, `yi`, `llama`, `internlm` | 硅基流动 | `SILICONFLOW_API_KEY` |
| `deepseek` | DeepSeek | `DEEPSEEK_API_KEY` |
| `claude`, `anthropic` | Anthropic | `ANTHROPIC_API_KEY` |
| `gemini`, `google` | Google | `GOOGLE_API_KEY` |
| `azure` | Azure OpenAI | `AZURE_OPENAI_API_KEY` |
| `ollama` 或 `OLLAMA_FORCE_LOCAL=true` | 本地 Ollama | 无需 API Key |

> 优先级：`OLLAMA_FORCE_LOCAL=true` > 已配置 API Key 的云服务 > 模型名前缀匹配

## 开发

```bash
# 代码检查
ruff check .

# 自动格式化
ruff format .

# 运行全部测试
pytest tests/ -v

# 运行单个测试文件
pytest tests/test_llm_factory.py -v

# 查看测试覆盖率
pytest tests/ --cov=config --cov=core --cov=tools --cov=utils --cov-report=term-missing

# 安装开发依赖
pip install -e ".[dev]"
```

## License

MIT
