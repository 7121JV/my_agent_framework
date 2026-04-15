"""
插件系统

设计要点：
  - 动态加载插件
  - 标准化插件接口
  - 插件发现和注册机制
  - 插件配置管理
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Dict, List, Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from utils.logger import get_logger

logger = get_logger(__name__)


class PluginMetadata(BaseModel):
    """插件元数据"""
    name: str
    description: str
    version: str
    author: str
    tools: List[str]


class PluginManager:
    """插件管理器"""
    
    def __init__(self):
        self.plugins: Dict[str, dict] = {}
        self.tools: Dict[str, BaseTool] = {}
        self.plugin_dirs: List[Path] = []
    
    def add_plugin_dir(self, plugin_dir: Path) -> None:
        """
        添加插件目录
        """
        if plugin_dir.exists() and plugin_dir.is_dir():
            self.plugin_dirs.append(plugin_dir)
            logger.info("添加插件目录: %s", plugin_dir)
    
    def discover_plugins(self) -> List[str]:
        """
        发现插件
        """
        discovered_plugins = []
        
        for plugin_dir in self.plugin_dirs:
            for item in plugin_dir.iterdir():
                if item.is_dir() and (item / "__init__.py").exists():
                    plugin_name = item.name
                    if plugin_name not in self.plugins:
                        discovered_plugins.append(plugin_name)
        
        return discovered_plugins
    
    def load_plugin(self, plugin_name: str) -> bool:
        """
        加载插件
        """
        try:
            # 尝试从插件目录加载
            for plugin_dir in self.plugin_dirs:
                plugin_path = plugin_dir / plugin_name
                if plugin_path.exists() and plugin_path.is_dir():
                    # 导入插件模块
                    module_name = f"plugins.{plugin_name}"
                    module = importlib.import_module(module_name)
                    
                    # 检查插件是否有必要的属性
                    if hasattr(module, "get_metadata") and hasattr(module, "get_tools"):
                        metadata = module.get_metadata()
                        tools = module.get_tools()
                        
                        # 注册插件
                        self.plugins[plugin_name] = {
                            "metadata": metadata,
                            "tools": tools
                        }
                        
                        # 注册工具
                        for tool in tools:
                            if tool.name not in self.tools:
                                self.tools[tool.name] = tool
                                logger.info("注册工具: %s", tool.name)
                        
                        logger.info("加载插件成功: %s", plugin_name)
                        return True
        except Exception as e:
            logger.error("加载插件失败: %s - %s", plugin_name, e)
        
        return False
    
    def load_all_plugins(self) -> int:
        """
        加载所有发现的插件
        """
        plugins = self.discover_plugins()
        loaded_count = 0
        
        for plugin in plugins:
            if self.load_plugin(plugin):
                loaded_count += 1
        
        logger.info("共加载 %d 个插件", loaded_count)
        return loaded_count
    
    def get_all_tools(self) -> List[BaseTool]:
        """
        获取所有注册的工具
        """
        return list(self.tools.values())
    
    def get_plugin(self, plugin_name: str) -> Optional[dict]:
        """
        获取插件信息
        """
        return self.plugins.get(plugin_name)
    
    def get_plugins(self) -> Dict[str, dict]:
        """
        获取所有插件信息
        """
        return self.plugins


# 全局插件管理器实例
plugin_manager = PluginManager()


# 初始化插件系统
def init_plugins():
    """
    初始化插件系统
    """
    # 添加默认插件目录
    plugin_dir = Path(__file__).parent
    plugin_manager.add_plugin_dir(plugin_dir)
    
    # 加载所有插件
    plugin_manager.load_all_plugins()


# 导出插件管理器
def get_plugin_manager() -> PluginManager:
    """
    获取插件管理器实例
    """
    return plugin_manager
