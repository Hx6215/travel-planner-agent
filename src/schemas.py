"""
统一数据结构定义（Schemas）。

设计目的：
为前端同学（Web UI）、额外功能同学（RAG / 多智能体评审 / 导出）以及测试同学
提供稳定的契约接口，避免多人 Git 协作时字段不一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ToolCallRecord:
    """单次工具调用的可观测记录（供前端展示调用链、供评测统计工具调用率）。"""

    step: int
    tool_name: str
    arguments: Dict[str, Any]
    status: str  # "success" | "error" | "fallback"
    result_summary: str
    raw_result: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    latency_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SafetyEvent:
    """安全与防幻觉护栏触发记录。"""

    stage: str  # "input" | "tool" | "output"
    event_type: str  # "prompt_injection" | "unsafe_request" | "out_of_scope" | "tool_fallback" | "leakage_guard" | "disclaimer"
    action: str  # "blocked" | "warned" | "annotated"
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentMetadata:
    """本次对话请求的运行元信息（供性能分析与实验对比）。"""

    prompt_version: str
    model: str
    total_steps: int = 0
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    mock_mode: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentResponse:
    """智能体对外统一返回对象。"""

    reply: str
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    safety_events: List[SafetyEvent] = field(default_factory=list)
    metadata: Optional[AgentMetadata] = None
    blocked: bool = False
    needs_clarification: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)  # 预留给加分项模块挂载额外结构化数据（如地图点位、评审得分等）

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reply": self.reply,
            "tool_calls": [t.to_dict() for t in self.tool_calls],
            "safety_events": [s.to_dict() for s in self.safety_events],
            "metadata": self.metadata.to_dict() if self.metadata else {},
            "blocked": self.blocked,
            "needs_clarification": self.needs_clarification,
            "extra": self.extra,
        }
