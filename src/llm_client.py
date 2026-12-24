"""
大模型调用封装模块（LLM Client）。

设计考虑：
1. 全面兼容 OpenAI 协议接口（DeepSeek / 通义千问 / 智谱 GLM / Kimi / OpenAI / 本地 Ollama），
   只需在 .env 中修改 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL 即可零代码切换平台。
2. 严禁硬编码 API Key：统一通过环境变量或本地 .env 文件读取（.env 已加入 .gitignore）。
3. 统一返回标准化结果（文本内容、工具调用请求、Token 统计与耗时），便于上层 Agent 编排和性能评测。
4. 内置可选的 LLM_MOCK_MODE（默认关闭），仅用于在无 Key 环境下自动化验证多步工具调用与安全护栏流程。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_env_file(env_path: Optional[str] = None) -> None:
    """
    加载项目根目录下的 .env 文件到环境变量（不覆盖已存在的系统环境变量）。
    优先使用 python-dotenv；若环境未安装则回退至轻量级内置解析器，保证开箱即用。
    """
    target = Path(env_path) if env_path else Path(__file__).resolve().parent.parent / ".env"
    if not target.exists():
        return

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=target, override=False)
        return
    except ImportError:
        pass

    # 内置 .env 兜底解析
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass
class LLMToolCall:
    """标准化后的大模型工具调用请求。"""

    id: str
    name: str
    arguments: str  # JSON 字符串


@dataclass
class LLMCompletion:
    """单次大模型调用的标准化返回对象。"""

    content: str = ""
    tool_calls: List[LLMToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    model: str = ""
    mock_mode: bool = False


class LLMConfigError(RuntimeError):
    """大模型 API 配置缺失或无效时抛出的友好异常。"""


class LLMClient:
    """
    统一大模型客户端封装。
    支持 Function Calling（tools 参数）、失败重试及可观测统计。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
        max_retries: int = 2,
        mock_mode: Optional[bool] = None,
    ) -> None:
        load_env_file()

        self.api_key = (api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")).strip()
        self.base_url = (
            base_url if base_url is not None else os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
        ).strip()
        self.model = (
            model if model is not None else os.environ.get("LLM_MODEL", "deepseek-chat")
        ).strip()
        self.temperature = (
            temperature if temperature is not None else float(os.environ.get("LLM_TEMPERATURE", "0.3"))
        )
        self.timeout = timeout if timeout is not None else float(os.environ.get("LLM_TIMEOUT", "60"))
        self.max_retries = max_retries

        if mock_mode is None:
            self.mock_mode = os.environ.get("LLM_MOCK_MODE", "false").lower() in ("1", "true", "yes")
        else:
            self.mock_mode = mock_mode

        self._client = None

    def _ensure_client(self) -> Any:
        """延迟初始化 OpenAI 客户端，确保在 Mock 测试或未配置 Key 时给出清晰报错。"""
        if self._client is not None:
            return self._client

        if not self.api_key or self.api_key == "your_api_key_here":
            raise LLMConfigError(
                "未检测到有效的 LLM_API_KEY！请复制 .env.example 为 .env 并填入真实 API Key，"
                "或在终端设置环境变量（Windows PowerShell: $env:LLM_API_KEY='你的Key'）。"
            )

        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise LLMConfigError(
                "未安装 openai 依赖库，请先运行：pip install -r requirements.txt"
            ) from exc

        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )
        return self._client

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: Optional[float] = None,
    ) -> LLMCompletion:
        """
        执行一次对话补全请求，自动处理工具调用返回与简单网络重试。
        """
        if self.mock_mode:
            return self._mock_chat(messages=messages, tools=tools)

        client = self._ensure_client()
        temp = self.temperature if temperature is None else temperature

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temp,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                resp = client.chat.completions.create(**kwargs)
                latency_ms = int((time.perf_counter() - start) * 1000)

                choice = resp.choices[0]
                msg = choice.message
                parsed_calls: List[LLMToolCall] = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        parsed_calls.append(
                            LLMToolCall(
                                id=tc.id,
                                name=tc.function.name,
                                arguments=tc.function.arguments or "{}",
                            )
                        )

                usage = getattr(resp, "usage", None)
                return LLMCompletion(
                    content=(msg.content or "").strip(),
                    tool_calls=parsed_calls,
                    finish_reason=choice.finish_reason or "stop",
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    total_tokens=getattr(usage, "total_tokens", 0) or 0,
                    latency_ms=latency_ms,
                    model=getattr(resp, "model", self.model) or self.model,
                    mock_mode=False,
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                # 部分旧模型不支持 tools 参数时，自动降级为纯文本对话一次
                if tools and "tool" in str(exc).lower() and attempt == 0:
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    continue
                if attempt < self.max_retries:
                    time.sleep(0.8 * (attempt + 1))

        raise RuntimeError(f"调用大模型接口失败（已重试 {self.max_retries} 次）：{last_err}") from last_err

    def _mock_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMCompletion:
        """
        本地模拟模式（仅用于无 API Key 时的单元测试与联调演示）。
        模拟真实的“需求识别 -> 调用天气/地点/预算工具 -> 汇总生成行程”多步 Function Calling 过程。
        """
        start = time.perf_counter()
        user_messages = [m.get("content", "") for m in messages if m.get("role") == "user"]
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        latest_user = user_messages[-1] if user_messages else ""
        full_user_text = " ".join(user_messages)

        known_cities = [
            "成都", "杭州", "西安", "北京", "上海", "重庆",
            "厦门", "苏州", "南京", "长沙", "青岛", "三亚", "哈尔滨", "大理", "广州",
        ]
        city = next((c for c in known_cities if c in full_user_text), "")

        days_match = re.search(r"(\d+)\s*[天日]", full_user_text)
        days = int(days_match.group(1)) if days_match else 0

        budget_match = re.search(r"(?:预算|大概|共|花)?\s*(\d{3,6})\s*(?:元|块|rmb|RMB)?", full_user_text)
        budget = int(budget_match.group(1)) if budget_match else 0

        # 槽位不足时先追问（模拟多轮澄清能力）
        if not city or (days == 0 and budget == 0 and len(user_messages) == 1):
            reply = (
                "为了帮你定制更贴合实际的出行方案，还需要确认几个关键信息：\n"
                "1. **目的地与天数**：你计划去哪座城市、玩几天（以及大致出发日期）？\n"
                "2. **预算范围**：本次旅行的总预算或人均预算大约是多少元？\n"
                "3. **同行人与偏好**：几人同行？更偏爱自然风光、历史人文、地道美食还是轻松休闲？\n"
                "\n（当前运行于本地 Mock 联调模式，配置 `.env` 中的 `LLM_API_KEY` 后将启用真实大模型推理。）"
            )
            return LLMCompletion(
                content=reply,
                latency_ms=int((time.perf_counter() - start) * 1000) + 5,
                model="mock-travel-llm",
                mock_mode=True,
            )

        days = days or 3
        budget = budget or 2000

        # 第一步：尚未调用工具时，模拟模型发起并行工具调用
        if tools and not tool_messages:
            calls = [
                LLMToolCall(
                    id="mock_call_date",
                    name="get_date_info",
                    arguments=json.dumps({"start_date": "tomorrow", "days": days}, ensure_ascii=False),
                ),
                LLMToolCall(
                    id="mock_call_weather",
                    name="get_weather",
                    arguments=json.dumps({"city": city, "days": days}, ensure_ascii=False),
                ),
                LLMToolCall(
                    id="mock_call_poi",
                    name="search_places_and_distance",
                    arguments=json.dumps({"city": city, "preference": latest_user}, ensure_ascii=False),
                ),
                LLMToolCall(
                    id="mock_call_budget",
                    name="calculate_budget",
                    arguments=json.dumps(
                        {
                            "total_budget": budget,
                            "days": days,
                            "travelers": 1,
                            "transport_cost": min(int(budget * 0.25), 600),
                            "accommodation_per_night": min(int(budget * 0.35 / max(days - 1, 1)), 350),
                            "food_per_day": 120,
                            "ticket_total": 150,
                            "misc_cost": 100,
                        },
                        ensure_ascii=False,
                    ),
                ),
            ]
            return LLMCompletion(
                content="",
                tool_calls=calls,
                finish_reason="tool_calls",
                latency_ms=int((time.perf_counter() - start) * 1000) + 10,
                model="mock-travel-llm",
                mock_mode=True,
            )

        # 第二步：读取工具真实返回结果，拼装结构化行程回复
        parsed_tools: Dict[str, Any] = {}
        for tm in tool_messages:
            try:
                parsed_tools[tm.get("name", "unknown")] = json.loads(tm.get("content", "{}"))
            except json.JSONDecodeError:
                parsed_tools[tm.get("name", "unknown")] = {}

        weather_data = parsed_tools.get("get_weather", {})
        poi_data = parsed_tools.get("search_places_and_distance", {})
        budget_data = parsed_tools.get("calculate_budget", {})
        date_data = parsed_tools.get("get_date_info", {})

        pois = poi_data.get("pois", [])
        poi_names = [p["name"] for p in pois[: max(days * 2, 4)]]
        weather_note = weather_data.get("summary", "未获取到实时天气，请出发前查看当地气象预报。")
        weather_source = weather_data.get("source", "工具返回")
        budget_summary = budget_data.get("summary", f"参考预算 {budget} 元")
        dates_list = date_data.get("schedule_dates", [])

        day_lines = []
        for idx in range(days):
            d_label = (
                f"{dates_list[idx]['date']}（{dates_list[idx]['weekday']}）"
                if idx < len(dates_list)
                else f"第 {idx + 1} 天"
            )
            spot_a = poi_names[(idx * 2) % len(poi_names)] if poi_names else f"{city}核心景点A"
            spot_b = poi_names[(idx * 2 + 1) % len(poi_names)] if len(poi_names) > 1 else f"{city}特色街区B"
            day_lines.append(
                f"### Day {idx + 1}：{d_label}\n"
                f"- **上午**：游览 {spot_a}\n"
                f"- **下午**：前往 {spot_b}，顺路体验当地特色美食\n"
                f"- **雨天/备选方案**：若遇降雨可优先调整至室内博物馆或商业街区"
            )

        reply = (
            f"## {city} {days}日智能出行规划（预算 ¥{budget}）\n\n"
            f"### 1. 天气与出行提示（数据来源：{weather_source}）\n"
            f"- {weather_note}\n\n"
            f"### 2. 每日行程安排\n" + "\n\n".join(day_lines) + "\n\n"
            f"### 3. 预算核验（由 `calculate_budget` 工具精确计算）\n"
            f"- {budget_summary}\n\n"
            f"> **[本地 Mock 联调提示]** 以上回复由模拟模式基于真实工具返回值组装，用于验证流程与接口对接；"
            f"填入 `.env` 中的真实 `LLM_API_KEY` 后即可启用大模型深度个性化规划。"
        )
        return LLMCompletion(
            content=reply,
            finish_reason="stop",
            latency_ms=int((time.perf_counter() - start) * 1000) + 15,
            model="mock-travel-llm",
            mock_mode=True,
        )
