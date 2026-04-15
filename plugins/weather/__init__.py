"""
天气查询插件
"""
from __future__ import annotations

from langchain_core.tools import BaseTool, ToolException

from plugins import PluginMetadata


class WeatherTool(BaseTool):
    """
    天气查询工具
    """
    name: str = "WeatherQuery"
    description: str = (
        "用于查询指定城市的天气信息。\n"
        "输入应为城市名称，例如：\n"
        "  '北京'\n"
        "  '上海'"
    )
    
    def _run(self, city: str) -> str:
        """
        执行天气查询
        """
        try:
            # 这里是模拟实现，实际应该调用天气API
            # 例如：OpenWeatherMap API
            weather_data = {
                "北京": "晴，20-28℃，微风",
                "上海": "多云，18-25℃，东南风3级",
                "广州": "阴，25-32℃，南风2级",
                "深圳": "阵雨，24-30℃，西南风3级",
            }
            
            if city in weather_data:
                return f"{city}的天气：{weather_data[city]}"
            else:
                return f"暂不支持查询{city}的天气信息"
        except Exception as e:
            raise ToolException(f"天气查询失败: {e}")


def get_metadata() -> PluginMetadata:
    """
    获取插件元数据
    """
    return PluginMetadata(
        name="weather",
        description="天气查询插件",
        version="1.0.0",
        author="Agent Framework",
        tools=["WeatherQuery"]
    )

def get_tools() -> list:
    """
    获取插件提供的工具
    """
    return [WeatherTool()]
