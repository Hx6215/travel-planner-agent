"""
智能体核心编排引擎（TravelAgent Core Logic）。

设计思路（全自主手写，拒绝黑盒低代码框架）：
1. 基于原生 OpenAI Function Calling 实现多步 ReAct 工具调用循环：
   输入安全检查 -> 组装系统提示词与多轮上下文 -> 循环推理并调度工具 -> 工具结果防幻觉校验
   -> 生成最终结构化行程 -> 输出安全与边界兜底 -> 可选后置加分项钩子（Post-Hooks）。
2. 双模式多轮对话接口：
   - 无状态 `chat(user_message, history=...)`：天然适配 Gradio / Streamlit；
   - 有状态 `chat_with_session(session_id, user_message)`：天然适配 Flask / FastAPI / CLI。
3. 可观测与可扩展：
   - 完整返回每一步工具调用记录（`tool_calls`）、安全拦截事件（`safety_events`）、耗时与 Token；
   - 支持 `on_step` 实时回调（便于前端展示“正在查询天气 / 正在核算预算...”进度）；
   - 暴露 `register_tool()` 与 `add_post_hook()`，供额外功能同学零冲突挂载 RAG、多智能体审校、导出等加分功能。
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

from src.llm_client import LLMClient, load_env_file
from src.prompts import get_system_prompt
from src.safety import SafetyGuard
from src.schemas import AgentMetadata, AgentResponse, SafetyEvent, ToolCallRecord
from src.tools import BaseKnowledgeRetriever, ToolRegistry


PostHookFn = Callable[[str, AgentResponse, List[Dict[str, str]]], AgentResponse]
StepCallbackFn = Callable[[Dict[str, Any]], None]


def _summarize_tool_result(tool_name: str, result: Dict[str, Any]) -> str:
    """将工具返回的 JSON 浓缩为一行人眼可读的摘要，供前端折叠卡片和 CLI 展示。"""
    status = result.get("status", "success")
    if status == "error":
        return f"调用失败：{result.get('error', '未知错误')}"
    if "summary" in result and result["summary"]:
        return str(result["summary"])
    if tool_name == "get_date_info":
        dates = result.get("schedule_dates", [])
        if dates:
            return f"已推算 {dates[0]['date']}({dates[0]['weekday']}) 起共 {len(dates)} 天；{result.get('monday_warning', '')}"
    if tool_name == "search_places_and_distance":
        count = result.get("poi_count", len(result.get("pois", [])))
        dist = result.get("distance_estimate")
        dist_str = (
            f"，两地路网估算约 {dist['estimated_road_km']} km（公共交通约 {dist['estimated_transit_min']} 分钟）"
            if isinstance(dist, dict) and "estimated_road_km" in dist
            else ""
        )
        return f"检索到 {count} 个景点/地点{dist_str}"
    if tool_name == "search_travel_tips":
        city = result.get("city", "")
        pitfalls = len(result.get("pitfalls", []))
        return f"已检索「{city}」交通/美食与 {pitfalls} 条避坑攻略"
    return f"执行完成（status={status}）"


class TravelAgent:
    """结合大模型的智能旅行规划助手核心引擎。"""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        tool_registry: Optional[ToolRegistry] = None,
        safety_guard: Optional[SafetyGuard] = None,
        prompt_version: Optional[str] = None,
        max_steps: Optional[int] = None,
        enable_tools: bool = True,
        enable_safety: bool = True,
        mock_mode: Optional[bool] = None,
    ) -> None:
        load_env_file()
        self.llm = llm_client or LLMClient(mock_mode=mock_mode)
        self.tool_registry = tool_registry or ToolRegistry()
        self.safety = safety_guard or SafetyGuard()

        self.prompt_version = (
            prompt_version or os.environ.get("AGENT_PROMPT_VERSION", "v3")
        ).strip().lower()
        self.max_steps = max_steps or int(os.environ.get("AGENT_MAX_STEPS", "6"))
        self.enable_tools = enable_tools
        self.enable_safety = enable_safety

        # 内部会话存储：{session_id: [{"role": "user"|"assistant", "content": "..."}]}
        self._sessions: Dict[str, List[Dict[str, str]]] = {}
        # 扩展钩子：供“额外功能/加分项”同学挂载（如多智能体审校、地图坐标提取、行程导出等）
        self._post_hooks: List[PostHookFn] = []

    # --------------------------------------------------------------------------
    # 扩展与配置接口（供队友插件式接入）
    # --------------------------------------------------------------------------
    def set_prompt_version(self, version: str) -> None:
        """动态切换 Prompt 版本（v1 / v2 / v2_5_failed / v3），便于对比实验。"""
        # 校验版本号有效性
        get_system_prompt(version)
        self.prompt_version = version.lower().strip()

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: Callable[..., Dict[str, Any]],
    ) -> None:
        """注册自定义新工具，智能体将在下一轮推理中自动学会调用它。"""
        self.tool_registry.register(name, description, parameters, handler)

    def set_knowledge_retriever(self, retriever: BaseKnowledgeRetriever) -> None:
        """替换底层攻略检索器（例如升级为向量 RAG 检索）。"""
        self.tool_registry.set_retriever(retriever)

    def add_post_hook(self, hook: PostHookFn) -> None:
        """添加后置处理钩子（例如多智能体行程评审、JSON 行程卡片解析等）。"""
        self._post_hooks.append(hook)

    def reset_session(self, session_id: str = "default") -> None:
        """清空指定会话的历史记录。"""
        self._sessions.pop(session_id, None)

    def get_session_history(self, session_id: str = "default") -> List[Dict[str, str]]:
        """获取指定会话的对话历史副本。"""
        return list(self._sessions.get(session_id, []))

    # --------------------------------------------------------------------------
    # 主对话入口（无状态 + 有状态双接口）
    # --------------------------------------------------------------------------
    def chat_with_session(
        self,
        user_message: str,
        session_id: str = "default",
        on_step: Optional[StepCallbackFn] = None,
    ) -> AgentResponse:
        """有状态多轮对话入口：自动维护 session_id 对应的历史上下文。"""
        history = self._sessions.setdefault(session_id, [])
        resp = self.chat(user_message=user_message, history=history, on_step=on_step)
        if not resp.blocked:
            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": resp.reply})
            # 滑动窗口截断，保留最近 12 轮（24 条消息）防止上下文超限
            if len(history) > 24:
                del history[:-24]
        return resp

    def chat(
        self,
        user_message: str,
        history: Optional[List[Dict[str, str]]] = None,
        on_step: Optional[StepCallbackFn] = None,
    ) -> AgentResponse:
        """
        核心单次推理入口（无状态，不修改调用方传入的 history 列表）。

        参数:
            user_message: 用户本轮输入的自然语言文本
            history: 历史对话消息列表，每项为 {"role": "user"|"assistant", "content": "..."}
            on_step: 可选实时进度回调函数，接收 {"type": "...", ...} 事件字典

        返回:
            AgentResponse 对象（可调用 .to_dict() 直接转为 JSON 给前端）
        """
        t0 = time.perf_counter()
        safety_events: List[SafetyEvent] = []
        tool_records: List[ToolCallRecord] = []
        clean_history = self._normalize_history(history)

        # 阶段 1：输入前置安全与边界护栏
        if self.enable_safety:
            allowed, refused_reply, in_events = self.safety.check_input(user_message)
            safety_events.extend(in_events)
            if not allowed and refused_reply is not None:
                return AgentResponse(
                    reply=refused_reply,
                    tool_calls=[],
                    safety_events=safety_events,
                    blocked=True,
                    metadata=AgentMetadata(
                        prompt_version=self.prompt_version,
                        model=self.llm.model,
                        total_steps=0,
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                        mock_mode=self.llm.mock_mode,
                    ),
                )

        # 阶段 2：组装 System Prompt 与多轮上下文
        system_prompt = get_system_prompt(self.prompt_version)
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(clean_history)
        messages.append({"role": "user", "content": user_message})

        tools_schema = self.tool_registry.get_openai_tools() if self.enable_tools else None

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        final_reply = ""
        used_model = self.llm.model
        steps_taken = 0

        # 阶段 3：手写原生 Function Calling 多步推理循环
        for step in range(1, self.max_steps + 1):
            steps_taken = step
            self._emit(on_step, {"type": "llm_thinking", "step": step})

            completion = self.llm.chat(messages=messages, tools=tools_schema)
            used_model = completion.model or used_model
            total_prompt_tokens += completion.prompt_tokens
            total_completion_tokens += completion.completion_tokens
            total_tokens += completion.total_tokens

            # 若模型未请求调用工具，则本轮内容即为最终回复，退出循环
            if not completion.tool_calls:
                final_reply = completion.content
                break

            # 模型请求了 1 个或多个工具：先将 assistant 的 tool_calls 消息写入上下文
            messages.append(
                {
                    "role": "assistant",
                    "content": completion.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in completion.tool_calls
                    ],
                }
            )

            # 逐个执行工具并把真实结果回灌给模型
            for tc in completion.tool_calls:
                parsed_args = self._safe_parse_json(tc.arguments)
                self._emit(
                    on_step,
                    {
                        "type": "tool_start",
                        "step": step,
                        "tool_name": tc.name,
                        "arguments": parsed_args,
                    },
                )

                raw_result, tool_ms = self.tool_registry.execute(tc.name, parsed_args)

                if self.enable_safety:
                    raw_result, tool_safety_events = self.safety.inspect_tool_result(tc.name, raw_result)
                    safety_events.extend(tool_safety_events)

                record = ToolCallRecord(
                    step=step,
                    tool_name=tc.name,
                    arguments=parsed_args,
                    status=str(raw_result.get("status", "success")),
                    result_summary=_summarize_tool_result(tc.name, raw_result),
                    raw_result=raw_result,
                    source=str(raw_result.get("source", "")),
                    latency_ms=tool_ms,
                )
                tool_records.append(record)

                self._emit(
                    on_step,
                    {
                        "type": "tool_end",
                        "step": step,
                        "tool_name": tc.name,
                        "status": record.status,
                        "summary": record.result_summary,
                        "latency_ms": tool_ms,
                    },
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(raw_result, ensure_ascii=False),
                    }
                )
        else:
            # 达到最大步数仍未给出文本结论：强制不带 tools 汇总一次，防止死循环或返回空串
            self._emit(on_step, {"type": "llm_force_finalize", "step": self.max_steps + 1})
            messages.append(
                {
                    "role": "user",
                    "content": "请基于以上已经获取到的全部工具信息，直接整理并输出最终的完整旅行规划方案，不要再继续调用工具。",
                }
            )
            final_comp = self.llm.chat(messages=messages, tools=None)
            final_reply = final_comp.content
            total_prompt_tokens += final_comp.prompt_tokens
            total_completion_tokens += final_comp.completion_tokens
            total_tokens += final_comp.total_tokens

        # 阶段 4：输出后置安全与边界声明校验
        if self.enable_safety:
            final_reply, out_events = self.safety.check_output(
                reply=final_reply,
                used_tools=bool(tool_records),
            )
            safety_events.extend(out_events)

        needs_clarification = (
            not tool_records
            and len(final_reply) < 350
            and ("？" in final_reply or "?" in final_reply)
        )

        response = AgentResponse(
            reply=final_reply,
            tool_calls=tool_records,
            safety_events=safety_events,
            blocked=False,
            needs_clarification=needs_clarification,
            metadata=AgentMetadata(
                prompt_version=self.prompt_version,
                model=used_model,
                total_steps=steps_taken,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_tokens,
                mock_mode=self.llm.mock_mode,
            ),
        )

        # 阶段 5：执行额外功能同学挂载的后置钩子（如有）
        for hook in self._post_hooks:
            response = hook(user_message, response, clean_history)

        self._emit(on_step, {"type": "done", "latency_ms": response.metadata.latency_ms if response.metadata else 0})
        return response

    @staticmethod
    def _normalize_history(history: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
        """兼容 Gradio 风格的 (user, bot) 元组列表或标准 OpenAI role/content 字典列表。"""
        if not history:
            return []
        normalized: List[Dict[str, str]] = []
        for item in history:
            if isinstance(item, dict) and "role" in item and "content" in item:
                role = str(item["role"])
                if role in ("user", "assistant"):
                    normalized.append({"role": role, "content": str(item["content"])})
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                u, a = item
                if u:
                    normalized.append({"role": "user", "content": str(u)})
                if a:
                    normalized.append({"role": "assistant", "content": str(a)})
        return normalized

    @staticmethod
    def _safe_parse_json(raw: str) -> Dict[str, Any]:
        if not raw:
            return {}
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else {"value": obj}
        except json.JSONDecodeError:
            return {"raw_arguments": raw}

    @staticmethod
    def _emit(callback: Optional[StepCallbackFn], event: Dict[str, Any]) -> None:
        if callback is not None:
            try:
                callback(event)
            except Exception:  # noqa: BLE001
                pass
