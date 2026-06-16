# 🏦 金融制度问答系统 (FinRAG)

> 基于 RAG（检索增强生成）的金融监管制度知识问答系统，支持文档上传、智能检索、流式对话，帮助用户快速查询和理解金融监管政策。

---

## ✨ 核心特性

- **智能文档解析** — 支持 DOCX 格式的金融制度文件上传，自动解析并分块存储
- **混合检索引擎** — 向量检索（FAISS）+ 关键词检索（BM25）+ RRF 融合排序，召回更精准
- **Reranker 重排序** — 可选接入 BGE-Reranker 模型，进一步优化检索结果
- **流式对话** — 支持 SSE 流式输出，对话体验流畅
- **标签体系** — 自动为文档/分块生成语义标签，支持按标签筛选检索
- **Docker 部署** — 提供完整的 Docker 容器化方案，一键部署
- **评测框架** — 内置 RAG 评测工具，支持自动化回归测试

---

## 🏗️ 技术架构

```
┌──────────────────────────────────────────────┐
│                  前端 (Static HTML)            │
└──────────────────┬───────────────────────────┘
                   │ REST / SSE
┌──────────────────▼───────────────────────────┐
│              FastAPI 服务层                     │
│  ┌──────────┐ ┌──────────┐ ┌──────────────┐  │
│  │ Chat API │ │ Doc API  │ │   Tag API    │  │
│  └────┬─────┘ └────┬─────┘ └──────┬───────┘  │
│       │             │              │          │
│  ┌────▼─────────────▼──────────────▼───────┐  │
│  │           RAG Engine                    │  │
│  │  ┌──────────┐  ┌───────┐  ┌─────────┐  │  │
│  │  │ 向量检索  │  │ BM25  │  │ Reranker│  │  │
│  │  │ (FAISS)  │  │ 索引  │  │ 重排序  │  │  │
│  │  └──────────┘  └───────┘  └─────────┘  │  │
│  └─────────────────────────────────────────┘  │
└──────────────────┬───────────────────────────┘
                   │
┌──────────────────▼───────────────────────────┐
│              数据层                            │
│  ┌──────────┐  ┌──────────┐  ┌────────────┐  │
│  │PostgreSQL│  │  FAISS   │  │ BM25 Index │  │
│  │ (元数据) │  │ (向量)   │  │  (关键词)  │  │
│  └──────────┘  └──────────┘  └────────────┘  │
└──────────────────────────────────────────────┘
```

### 技术栈

| 类别 | 技术 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| LLM / Embedding | 阿里云 DashScope（通义千问） |
| 向量数据库 | FAISS |
| 关系数据库 | PostgreSQL + SQLAlchemy (async) |
| 关键词检索 | BM25 (rank-bm25) + jieba 分词 |
| 重排序 | BGE-Reranker-Base |
| 文档解析 | 阿里云 DocMind API |
| 容器化 | Docker + docker-compose |

---

## 📁 项目结构

```
fin_rag_project_new/
├── app/                          # 应用主目录
│   ├── api/                      # API 路由层
│   │   ├── chat.py               # 对话接口 /api/chat
│   │   ├── documents.py          # 文档管理接口 /api/documents
│   │   └── tags.py               # 标签接口 /api/tags
│   ├── core/                     # 核心检索引擎
│   │   ├── rag_engine.py         # RAG 检索引擎（向量+BM25+RRF）
│   │   ├── rag_instance.py       # RAG 实例初始化
│   │   ├── llm_client.py         # LLM 客户端
│   │   └── bm25_index.py         # BM25 索引管理
│   ├── services/                 # 业务服务层
│   │   ├── chat_service.py       # 对话服务
│   │   ├── document_service.py   # 文档处理服务
│   │   ├── document_splitter.py  # 文档分块
│   │   ├── docmind_processor.py  # DocMind 文档解析
│   │   ├── reranker_service.py   # 重排序服务
│   │   └── tag_service.py        # 标签服务
│   ├── models/                   # 数据模型
│   │   ├── orm.py                # SQLAlchemy ORM
│   │   └── schemas.py            # Pydantic 模型
│   ├── repository/               # 数据访问层
│   │   └── vector_store.py       # 向量存储（FAISS + PostgreSQL ID映射）
│   ├── utils/                    # 工具模块
│   │   └── logger.py             # 日志配置（loguru）
│   ├── static/                   # 静态前端页面
│   │   └── index.html
│   ├── config.py                 # 配置管理
│   ├── database.py               # 数据库连接
│   └── main.py                   # 应用入口
├── data/                         # 数据目录
│   ├── uploads/                  # 上传的文档文件
│   ├── faiss_index.faiss         # FAISS 向量索引
│   └── bm25_index.pkl            # BM25 索引文件
├── tests/                        # 测试 & 评测
│   ├── evaluate_rag.py           # RAG 评测脚本
│   ├── test_api.py               # API 测试
│   └── fixtures/                 # 测试数据
├── logs/                         # 日志文件
├── .env                          # 环境变量配置
├── Dockerfile                    # Docker 构建文件
├── docker-compose.yml            # Docker Compose 配置
└── requirements.txt              # Python 依赖
```

---

## 🚀 快速开始

### 前置要求

- Python 3.11+
- PostgreSQL 14+（需安装 pgvector 扩展）
- 阿里云 DashScope API Key

### 1. 配置环境变量

编辑 `.env` 文件，填入你的配置：

```env
# 服务配置
HOST=0.0.0.0
PORT=8000
DEBUG=false

# 阿里云 DashScope
DASHSCOPE_API_KEY=your_api_key_here
LLM_MODEL=qwen-plus
EMBEDDING_MODEL=text-embedding-v2
VECTOR_DIM=1536

# 数据库
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/finrag

# RAG 参数
CHUNK_SIZE=500
TOP_K=10
BM25_RRF_K=60
MIN_RRF_SCORE=0.01

# Reranker（可选）
ENABLE_RERANKER=false
RERANKER_MODEL_PATH=./app/local_models/bge-reranker-base
```

### 2. 安装依赖

```bash
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### 3. 初始化数据库

确保 PostgreSQL 已创建对应数据库。应用启动时会自动建表，无需手动执行 SQL。

### 4. 启动服务

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

访问以下地址：
- **前端页面**：http://localhost:8000
- **API 文档**：http://localhost:8000/docs（Swagger）
- **健康检查**：http://localhost:8000/api/chat/status

---

## 🐳 Docker 部署

```bash
# 构建镜像
docker build -t finrag .

# 使用 docker-compose 一键启动（含 PostgreSQL）
docker-compose up -d
```

Docker Compose 将同时启动应用服务和 PostgreSQL 数据库，端口映射：
- 应用：`8000`
- 数据库：`5432`

---

## 📡 API 接口

### 对话接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/chat/ask` | 提问（非流式，返回完整答案） |
| POST | `/api/chat/ask/stream` | 提问（SSE 流式输出） |
| GET | `/api/chat/status` | 服务健康检查 |

**请求示例：**

```json
POST /api/chat/ask
{
    "question": "上海银保监局对保险专业中介机构有哪些合规管理要求？",
    "top_k": 10
}
```

**响应示例：**

```json
{
    "answer": "根据《上海保险专业中介机构合规管理暂行办法》...",
    "sources": [
        {
            "document_name": "上海银保监局关于印发《上海保险专业中介机构合规管理暂行办法》的通知.docx",
            "content": "...相关条款内容...",
            "score": 0.89
        }
    ],
    "processing_time": 2.35
}
```

### 文档管理

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/documents/upload` | 上传文档（DOCX） |
| GET | `/api/documents` | 文档列表（支持分页） |
| GET | `/api/documents/{id}` | 文档详情 |
| DELETE | `/api/documents/{id}` | 删除文档及关联数据 |

**上传文档：**

```bash
curl -X POST "http://localhost:8000/api/documents/upload?source=上海监管局&category=银行类" \
  -F "file=@通知文件.docx"
```

**查询文档列表：**

```bash
curl "http://localhost:8000/api/documents?page=1&page_size=20"
```

### 标签接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/tags` | 获取所有标签列表 |
| GET | `/api/tags/search` | 语义搜索标签 |

---

## 📊 RAG 评测

项目内置评测框架，基于 RAGAS 指标评估检索和生成质量：

```bash
# 运行评测
python tests/evaluate_rag.py
```

评测指标：

| 指标 | 说明 |
|------|------|
| Context Precision | 检索结果的精确度，检索到的内容中有多少是相关的 |
| Context Recall | 检索结果的召回率，相关内容有多少被检索到 |
| Faithfulness | 生成答案对检索内容的忠实度 |
| Answer Relevancy | 生成答案与问题的相关性 |

---

## 🔧 日常维护

### 重建 BM25 索引

当文档数据发生变化时，可通过 API 触发索引重建：

```bash
curl -X POST "http://localhost:8000/api/documents/rebuild-index"
```

### 查看日志

所有运行日志存储在 `logs/` 目录下，按日滚动：

```
logs/
├── app_2026-06-15.log
├── app_2026-06-14.log
└── ...
```

日志级别可通过 `.env` 中的 `DEBUG` 控制，设为 `true` 可输出更详细的调试信息。

---

## 📝 License

MIT License
