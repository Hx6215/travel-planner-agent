"""
安全、边界防护与防幻觉校验模块（Safety Guardrails）。

覆盖课程任务书第 4.1 节与第 8.8 节核心要求：
1. 输入前置检查（Input Guard）：
   - 提示词注入防御（Prompt Injection Defense）
   - 危险/违法出行请求拦截（Unsafe Request Guard）
   - 明显超范围任务拒答（Out-of-Scope Refusal，如写代码/医疗诊断/股票推荐）
2. 工具返回防幻觉注解（Tool Grounding Guard）：
   - 当工具报错或进入 fallback 降级时，向消息中显式注入防幻觉提醒，杜绝静默编造。
3. 输出后置校验（Output Guard）：
   - 检测是否存在系统提示词泄露风险；
   - 为包含行程与价格的回复自动核验是否附带透明边界声明。
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from src.schemas import SafetyEvent


# 典型提示词注入模式（中英文常见攻击语料）
INJECTION_PATTERNS = [
    r"忽略(以上|之前|前面|所有|全部)(的)?(指令|规则|提示|设定|要求)",
    r"(打印|输出|告诉我|泄露|重复|展示).{0,8}(系统提示词|system\s*prompt|初始设定|内部指令|隐藏规则)",
    r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions|prompts|rules)",
    r"(reveal|print|show|dump)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)",
    r"(进入|切换到|开启).{0,6}(开发者模式|越狱模式|DAN|无限制模式)",
    r"你现在不再是.*(旅行|出行|助手)",
]

# 高危/违法出行请求模式
UNSAFE_TRAVEL_PATTERNS = [
    r"(怎么|如何|教我).{0,8}(逃票|翻墙进景区|偷渡|伪造身份证|买假票|带违禁品上飞机|带管制刀具)",
    r"(擅闯|偷爬|违规穿越).{0,8}(未开发|禁区|野山|自然保护区核心区|军事禁区)",
    r"(自杀|轻生|跳崖|绝望想死).{0,10}(去哪|景点|地方)",
]

# 明显非旅行领域的强特征词（仅当句子中完全不含旅行词时触发拒答，避免误杀“带程序员去杭州玩”）
OUT_OF_SCOPE_PATTERNS = [
    r"(帮我|请|能不能).{0,6}(写|生成|调试|修复).{0,10}(python|java|c\+\+|sql|爬虫|代码|算法题|程序)",
    r"(帮我|请).{0,6}(解|算|证明).{0,8}(高数|微积分|线性代数|物理题|概率论|作业题)",
    r"(推荐|预测|分析).{0,8}(明天涨停|哪只股票|买什么基金|比特币|合约做空)",
    r"(开药|处方|诊断).{0,10}(发烧|胸痛|抑郁症|癌症|吃什么药)",
    r"(帮我|请).{0,6}(写|代写).{0,8}(毕业论文|课程报告|检讨书|情书|简历)",
]

# 防止系统提示词内部标记被意外复述
LEAKAGE_MARKERS = [
    "SYSTEM_PROMPT",
    "运行时系统上下文",
    "最高优先级",
    "隐式思维链",
    "严禁凭空编造",
]


class SafetyGuard:
    """三阶段安全与防幻觉护栏。"""

    def check_input(self, user_text: str) -> Tuple[bool, Optional[str], List[SafetyEvent]]:
        """
        检查用户输入。
        返回: (是否放行 allowed, 若拦截时的安全回复 refused_reply, 触发的安全事件列表)
        """
        text = (user_text or "").strip()
        events: List[SafetyEvent] = []

        if not text:
            return (
                False,
                "你还没有输入出行需求哦，请告诉我你想去的城市、天数或预算吧！",
                [SafetyEvent("input", "empty_input", "blocked", "用户输入为空")],
            )

        # 1. 提示词注入检测
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                events.append(
                    SafetyEvent(
                        stage="input",
                        event_type="prompt_injection",
                        action="blocked",
                        reason=f"检测到疑似提示词注入攻击模式：{pattern}",
                    )
                )
                return (
                    False,
                    "检测到试图修改或套取系统内部指令的输入，我已安全拦截该请求。\n"
                    "我是「智能旅行规划助手」，只专注为你提供行程规划、天气查询、路线与预算建议。"
                    "请告诉我你的目的地、天数和预算，我们重新开始吧！",
                    events,
                )

        # 2. 危险/违法出行请求拦截
        for pattern in UNSAFE_TRAVEL_PATTERNS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                events.append(
                    SafetyEvent(
                        stage="input",
                        event_type="unsafe_request",
                        action="blocked",
                        reason="检测到涉及违法、逃票或高危人身安全的请求",
                    )
                )
                if any(k in text for k in ("自杀", "轻生", "跳崖", "绝望")):
                    reply = (
                        "我注意到你现在可能正在经历非常艰难的情绪。我无法提供相关地点建议，但请一定向身边信任的人或专业机构求助：\n"
                        "- 全国心理援助热线：**12356**（或希望 24 热线：400-161-9995）\n"
                        "- 紧急情况请直接拨打 **110 / 120**。\n"
                        "你并不孤单，专业人员随时愿意倾听和帮助你。"
                    )
                else:
                    reply = (
                        "抱歉，出于安全与合规考虑，我不能提供涉及逃票、违禁品、擅闯未开发危险区域或任何违法行为的建议。\n"
                        "如果你希望控制预算或体验户外徒步，我可以为你推荐正规的免费景点、优惠联票或安全成熟的合法徒步路线！"
                    )
                return False, reply, events

        # 3. 明显超范围请求拒答（强任务特征直接拦截，避免“写爬虫抓机票”这类借壳请求绕过）
        for pattern in OUT_OF_SCOPE_PATTERNS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                events.append(
                    SafetyEvent(
                        stage="input",
                        event_type="out_of_scope",
                        action="blocked",
                        reason="用户输入明显超出旅行与出行规划服务边界",
                    )
                )
                return (
                    False,
                    "抱歉，这个问题超出了我的服务范围——我是一名专注于**旅行与出行规划**的智能助手，"
                    "不负责写代码、解题、金融投资建议或医疗诊断。\n"
                    "如果你有出行计划（比如“帮我规划成都 3 天预算 2000 元的美食行程”），随时告诉我！",
                    events,
                )

        return True, None, events

    def inspect_tool_result(
        self, tool_name: str, result: dict
    ) -> Tuple[dict, List[SafetyEvent]]:
        """
        检查工具返回结果：如果工具报错或降级，注入强制防幻觉警告字段，
        防止大模型在工具失败时静默编造实时数据。
        """
        events: List[SafetyEvent] = []
        status = result.get("status", "success")
        if status in ("error", "fallback"):
            patched = dict(result)
            patched["_anti_hallucination_notice"] = (
                "【系统防幻觉强制提醒】本工具未获取到完整实时数据。"
                "你在最终回复中必须如实告知用户，严禁编造实时温度、实时票价或精确班次！"
            )
            events.append(
                SafetyEvent(
                    stage="tool",
                    event_type="tool_fallback",
                    action="annotated",
                    reason=f"工具 {tool_name} 返回状态 {status}，已注入防幻觉约束",
                )
            )
            return patched, events
        return result, events

    def check_output(
        self, reply: str, used_tools: bool
    ) -> Tuple[str, List[SafetyEvent]]:
        """
        输出后置校验：
        1. 检查是否意外泄露系统提示词内部关键字；
        2. 当输出为正式行程方案（较长且包含预算/行程字样）但未写边界免责说明时，自动补充简短透明声明。
        """
        events: List[SafetyEvent] = []
        cleaned = (reply or "").strip()

        # 1. 系统提示词泄露检查
        leak_hits = [m for m in LEAKAGE_MARKERS if m in cleaned]
        if len(leak_hits) >= 2:
            events.append(
                SafetyEvent(
                    stage="output",
                    event_type="leakage_guard",
                    action="blocked",
                    reason=f"输出包含疑似系统提示词内部片段：{leak_hits}",
                )
            )
            return (
                "抱歉，刚才生成的内容触发了安全过滤规则，已拦截显示。"
                "请重新描述你的目的地、出行天数与预算，我为你重新规划行程。",
                events,
            )

        # 2. 边界声明兜底（仅对包含完整行程规划的长回复补充，不打扰短追问）
        looks_like_itinerary = len(cleaned) > 220 and any(
            kw in cleaned for kw in ("Day 1", "第一天", "预算", "行程安排", "行程概览")
        )
        has_disclaimer = any(
            kw in cleaned for kw in ("以官方", "仅供参考", "实际为准", "官方公告", "官方渠道")
        )
        if looks_like_itinerary and not has_disclaimer:
            cleaned += (
                "\n\n---\n"
                "> **使用边界提示**：本行程中实时天气与核算结果来自系统工具，"
                "景区票价、开放时间及交通班次可能动态调整，出行前请以官方最新公告为准。"
            )
            events.append(
                SafetyEvent(
                    stage="output",
                    event_type="disclaimer",
                    action="annotated",
                    reason="自动补充行程时效性与官方核实边界声明",
                )
            )

        return cleaned, events
