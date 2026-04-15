"""
知识库查询工具

使用 LangChain BaseTool 直接实现，避免依赖 LlamaIndex 的 QueryEngineTool。
"""
from __future__ import annotations

from functools import lru_cache

from langchain_core.tools import BaseTool, ToolException

from config.settings import settings
from tools.knowledge.index_builder import build_or_load_index
from utils.logger import get_logger

logger = get_logger(__name__)


class KnowledgeBaseTool(BaseTool):
    """
    知识库查询工具
    """
    name: str = "InternalKnowledgeBase"
    description: str = (
        "用于查询公司内部私有知识库。\n"
        "适用场景：规章制度、产品文档、操作手册、FAQ 等专有知识。\n"
        "不适用场景：实时数据、互联网公开信息、数学计算。\n"
        "输入应为清晰、具体的自然语言问题，例如：\n"
        "  '员工年假政策是什么？'\n"
        "  '如何申请报销？'"
    )
    
    def _get_index(self):
        """
        获取索引实例
        """
        return build_or_load_index(use_postgres=False)
    
    def _run(self, query: str) -> str:
        """
        执行知识库查询
        """
        try:
            index = self._get_index()
            
            # 检查索引是否为空
            if len(index.docstore.docs) == 0:
                return "知识库为空，无法回答问题"
            
            # 确保 Embedding 模型已配置
            from llama_index.core import Settings as LlamaSettings
            if not hasattr(LlamaSettings, 'embed_model') or LlamaSettings.embed_model is None:
                from tools.knowledge.index_builder import _configure_embed_model
                _configure_embed_model()
            
            # 使用 VectorStoreQuery 统一查询接口
            from llama_index.core.vector_stores.types import VectorStoreQuery
            
            query_embedding = LlamaSettings.embed_model.get_query_embedding(query)
            logger.debug("执行相似度搜索，查询词: %s, 向量长度: %d", query, len(query_embedding))
            
            store_query = VectorStoreQuery(
                query_embedding=query_embedding,
                similarity_top_k=settings.retrieval_top_k,
            )
            result = index.vector_store.query(store_query)
            
            # 从结果中获取节点（优先使用 nodes，fallback 到 ids + docstore）
            nodes = getattr(result, 'nodes', None)
            if not nodes and hasattr(result, 'ids') and result.ids:
                logger.debug("nodes 为空，从 docstore 根据 ids 获取节点")
                nodes = []
                for node_id in result.ids:
                    try:
                        node = index.docstore.get_node(node_id)
                        if node:
                            nodes.append(node)
                    except Exception as e:
                        logger.debug("获取节点失败: %s", e)
            
            logger.debug("搜索结果数量: %d", len(nodes) if nodes else 0)
            
            if not nodes:
                return "知识库中没有找到相关信息"
            
            # 构建响应
            response = "根据知识库查询结果：\n\n"
            for i, node in enumerate(nodes, 1):
                response += f"{i}. {node.text}\n\n"
            
            return response
        except Exception as e:
            logger.error("知识库查询失败: %s", e)
            raise ToolException(f"知识库查询失败: {e}")


@lru_cache(maxsize=1)
def _build_knowledge_tool() -> KnowledgeBaseTool | None:
    """
    构建并缓存知识库工具（进程内单例）。
    如果知识库目录为空或不存在，返回 None。
    """
    logger.info("初始化知识库工具（首次调用）")
    
    # 检查文档目录是否存在且非空
    from pathlib import Path
    docs_dir = Path(settings.knowledge_data_dir)
    if not docs_dir.exists() or not any(docs_dir.iterdir()):
        logger.warning("知识库目录为空或不存在: %s，跳过知识库工具注册", docs_dir)
        return None
    
    try:
        # 尝试构建索引（默认使用文件系统存储）
        index = build_or_load_index(use_postgres=False)
        
        # 检查索引是否为空
        if hasattr(index, 'docstore') and hasattr(index.docstore, 'docs'):
            if len(index.docstore.docs) == 0:
                logger.warning("知识库索引为空，跳过知识库工具注册")
                return None
        
        return KnowledgeBaseTool()
    except Exception as e:
        logger.error("构建知识库工具失败: %s，跳过知识库工具注册", e)
        return None


def get_knowledge_base_tool() -> BaseTool | None:
    """
    返回适配 LangChain / LangGraph 的知识库工具。
    如果知识库目录为空，返回 None。
    """
    tool = _build_knowledge_tool()
    if tool is None:
        logger.warning("知识库工具未注册（目录为空）")
        return None
    logger.debug("知识库工具已就绪: %s", tool.name)
    return tool


# 向后兼容别名（旧代码使用 get_knowledge_query_tool 的地方无需修改）
get_knowledge_query_tool = get_knowledge_base_tool
