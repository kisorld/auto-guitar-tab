"""乐谱编排器抽象基类（预留钢琴谱、简谱等插件扩展接口）。"""
from __future__ import annotations

from abc import ABC, abstractmethod


class BaseArranger(ABC):
    """统一编排接口：接收标准 Score JSON，输出目标乐器编排数据。"""

    @abstractmethod
    def arrange(self, score: dict) -> dict:
        raise NotImplementedError
