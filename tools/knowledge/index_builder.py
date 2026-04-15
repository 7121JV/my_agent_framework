"""
LlamaIndex 索引构建与持久化

设计要点：
  - build_or_load_index() 同时处理「首次构建」和「加载已有索引」两种情况
  - 优先从 persist_dir 加载，避免每次启动重新构建
  - 索引构建完毕后自动持久化到磁盘
  - _configure_embed_model() 在构建/加载前注入 Embedding 模型到 LlamaIndex 全局 Settings

用法（命令行）：
    python -m tools.knowledge.index_builder

用法（代码内调用）：
    from tools.knowledge.index_builder import build_or_load_index
    index = build_or_load_index()
"""
from __future__ import annotations

from pathlib import Path

from llama_index.core import (
    Settings as LlamaSettings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter

# PostgreSQL 向量存储
from llama_index.vector_stores.postgres import PGVectorStore

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def _configure_embed_model() -> None:
    """
    根据 settings.embed_provider 将 Embedding 模型注入 LlamaIndex 全局 Settings。

    必须在构建或加载索引前调用，否则 LlamaIndex 会默认使用 OpenAI API，
    导致在纯本地/Ollama 环境下失败。

    支持：
      - "ollama"：使用本地 Ollama 中的 Embedding 模型（无需 API Key）
      - "openai"：使用 OpenAI 兼容 API（含硅基流动）
    """
    provider = settings.embed_provider
    model = settings.embed_model

    if provider == "ollama":
        from llama_index.embeddings.ollama import OllamaEmbedding  # noqa: PLC0415
        LlamaSettings.embed_model = OllamaEmbedding(
            model_name=model,
            base_url=settings.ollama_base_url,
        )
        logger.info("Embedding 模型: Ollama / %s @ %s", model, settings.ollama_base_url)

        # 同时配置LLM为本地Ollama，避免加载索引时依赖OpenAI
        try:
            from llama_index.llms.ollama import Ollama
            LlamaSettings.llm = Ollama(
                model=settings.llm_model,
                base_url=settings.ollama_base_url,
            )
            logger.info("LLM 模型: Ollama / %s @ %s", settings.llm_model, settings.ollama_base_url)
        except ImportError:
            # 旧版本LlamaIndex可能没有llama_index.llms模块
            logger.warning("无法配置本地LLM，将使用默认设置")

    elif provider == "openai":
        from llama_index.embeddings.openai import OpenAIEmbedding  # noqa: PLC0415
        # 兼容硅基流动等 OpenAI 兼容接口：优先使用 siliconflow key，fallback 到 openai key
        api_key = settings.siliconflow_api_key or settings.openai_api_key
        api_base = (
            settings.siliconflow_api_base
            if settings.siliconflow_api_key
            else settings.openai_api_base
        )
        LlamaSettings.embed_model = OpenAIEmbedding(
            model_name=model,
            api_key=api_key,
            api_base=api_base,
        )
        logger.info("Embedding 模型: OpenAI 兼容 / %s @ %s", model, api_base)

    else:
        raise ValueError(
            f"不支持的 embed_provider: {provider!r}，可选值为 'ollama' 或 'openai'"
        )


def build_or_load_index(
    docs_dir: Path | None = None,
    persist_dir: Path | None = None,
    force_rebuild: bool = False,
    use_postgres: bool = False,
) -> VectorStoreIndex:
    """
    构建或加载向量索引。

    优先级：
      1. force_rebuild=True  → 强制重新构建
      2. persist_dir 存在且非空 → 从磁盘加载
      3. 以上均不满足 → 构建新索引并持久化

    Args:
        docs_dir:      文档目录，默认使用 settings.knowledge_data_dir
        persist_dir:    索引持久化目录，默认使用 settings.persist_dir
        force_rebuild:  True 时忽略已有索引，强制重建（适用于文档更新后）
        use_postgres:   True 时使用 PostgreSQL 作为向量存储

    Returns:
        VectorStoreIndex 实例
    """
    docs_dir = docs_dir or settings.knowledge_data_dir
    persist_dir = persist_dir or settings.persist_dir

    # 注入 Embedding 模型到 LlamaIndex 全局 Settings（必须在加载/构建前调用）
    _configure_embed_model()

    # 目录不存在时自动创建
    docs_dir.mkdir(parents=True, exist_ok=True)
    persist_dir.mkdir(parents=True, exist_ok=True)

    # 使用 PostgreSQL 作为向量存储
    if use_postgres:
        logger.info("使用 PostgreSQL 作为向量存储")
        
        # 构建 PostgreSQL 向量存储连接字符串
        connection_string = f"postgresql://{settings.vector_user}:{settings.vector_password}@{settings.vector_host}:{settings.vector_port}/{settings.vector_database}"
        
        # 创建 PGVectorStore 实例
        vector_store = PGVectorStore(
            connection_string=connection_string,
            table_name=settings.vector_table_name,
            embed_dim=1024,  # bge-m3 模型的嵌入维度
            hnsw_ef_construction=128,
            hnsw_m=16,
        )
        
        # 构建或加载索引
        if force_rebuild:
            logger.info("force_rebuild=True，忽略已有索引，强制重建")
        else:
            # 尝试从 PostgreSQL 加载索引
            try:
                storage_context = StorageContext.from_defaults(vector_store=vector_store)
                index = load_index_from_storage(storage_context)
                logger.info("从 PostgreSQL 加载索引成功")
                return index
            except Exception as e:
                logger.warning("从 PostgreSQL 加载索引失败，将重新构建: %s", e)
        
        # 检查文档目录是否为空
        if not any(docs_dir.iterdir()):
            logger.warning("知识库目录为空: %s，跳过索引构建", docs_dir)
            # 创建一个空的索引，避免后续调用失败
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            index = VectorStoreIndex([], storage_context=storage_context)
            logger.info("已创建空索引")
            return index
        
        # 构建新索引
        documents = SimpleDirectoryReader(str(docs_dir), recursive=True).load_data()
        logger.info("加载文档数: %d", len(documents))

        splitter = SentenceSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            transformations=[splitter],
            show_progress=True,
        )
        
        logger.info("索引已存储到 PostgreSQL")
        return index
    else:
        # 传统的文件系统存储
        # 条件 1：强制重建
        if force_rebuild:
            logger.info("force_rebuild=True，忽略已有索引，强制重建")
        # 条件 2：加载已有索引
        elif persist_dir.exists() and any(persist_dir.iterdir()):
            logger.info("从缓存加载索引: %s", persist_dir)
            storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
            return load_index_from_storage(storage_context)

        # 条件 3：构建新索引
        logger.info("开始构建索引，文档目录: %s", docs_dir)
        
        # 检查文档目录是否为空
        if not any(docs_dir.iterdir()):
            logger.warning("知识库目录为空: %s，跳过索引构建", docs_dir)
            # 创建一个空的索引，避免后续调用失败
            index = VectorStoreIndex([])
            index.storage_context.persist(persist_dir=str(persist_dir))
            logger.info("已创建空索引占位")
            return index
        
        documents = SimpleDirectoryReader(str(docs_dir), recursive=True).load_data()
        logger.info("加载文档数: %d", len(documents))

        splitter = SentenceSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        index = VectorStoreIndex.from_documents(
            documents,
            transformations=[splitter],
            show_progress=True,
        )

        # 持久化
        index.storage_context.persist(persist_dir=str(persist_dir))
        logger.info("索引已持久化至: %s", persist_dir)

        return index


if __name__ == "__main__":
    index = build_or_load_index(force_rebuild=True)
    print(f"索引构建完成！共 {len(index.docstore.docs)} 个节点。")
