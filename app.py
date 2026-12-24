"""
结合大模型的智能旅行规划系统 - 命令行交互入口（CLI）。

用法：
1. 正常模式（读取 .env 中的 LLM_API_KEY）：
   python app.py
2. 指定 Prompt 版本对比体验（支持 v1 / v2 / v2_5_failed / v3）：
   python app.py --prompt v3
3. 无 API Key 本地联调演示模式（Mock 模拟大模型，调用真实工具与安全护栏）：
   python app.py --mock

说明：
Web 前端同学可基于 src.agent.TravelAgent 单独编写 web_app.py（Gradio / Streamlit / Flask），
详见 docs/INTERFACE_GUIDE.md，与本文件完全解耦。
"""

from __future__ import annotations

import argparse
import sys

from src.agent import TravelAgent
from src.llm_client import LLMConfigError
from src.prompts import PROMPT_VERSIONS


def print_step_event(event: dict) -> None:
    """在终端实时打印智能体工具调用过程，增强可观测性。"""
    etype = event.get("type")
    if etype == "tool_start":
        print(f"  [工具调用] -> {event.get('tool_name')}({event.get('arguments')})")
    elif etype == "tool_end":
        print(
            f"  [工具返回] <- {event.get('tool_name')} "
            f"[{event.get('status')}, {event.get('latency_ms')}ms]: {event.get('summary')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="智能旅行规划助手 CLI")
    parser.add_argument(
        "--prompt",
        default="v3",
        choices=list(PROMPT_VERSIONS.keys()),
        help="选择 System Prompt 版本（默认 v3）",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="启用本地 Mock 联调模式（无需 LLM_API_KEY，仍执行真实工具与安全护栏）",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="关闭外部工具调用（用于对比有无工具时的效果差异）",
    )
    args = parser.parse_args()

    agent = TravelAgent(
        prompt_version=args.prompt,
        enable_tools=not args.no_tools,
        mock_mode=True if args.mock else None,
    )

    mode_label = "本地 Mock 联调模式" if agent.llm.mock_mode else f"真实大模型模式 ({agent.llm.model})"
    print("=" * 66)
    print("  结合大模型的智能旅行规划助手（Travel Planner Agent）")
    print(f"  运行模式：{mode_label} | Prompt 版本：{agent.prompt_version}")
    print(f"  已注册工具：{', '.join(agent.tool_registry.list_tools())}")
    print("  指令说明：输入 /reset 清空历史 | /prompt v1|v2|v3 切换版本 | quit 退出")
    print("=" * 66)

    session_id = "cli_session"
    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见，祝旅途愉快！")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "退出", "q"):
            print("再见，祝旅途愉快！")
            break
        if user_input == "/reset":
            agent.reset_session(session_id)
            print("[系统] 已清空当前多轮对话记忆。")
            continue
        if user_input.startswith("/prompt "):
            new_ver = user_input.split(maxsplit=1)[1].strip()
            try:
                agent.set_prompt_version(new_ver)
                agent.reset_session(session_id)
                print(f"[系统] 已切换至 Prompt {new_ver} 并重置会话。")
            except ValueError as err:
                print(f"[系统] {err}")
            continue

        try:
            resp = agent.chat_with_session(
                user_message=user_input,
                session_id=session_id,
                on_step=print_step_event,
            )
        except LLMConfigError as err:
            print(f"\n[配置提示] {err}")
            print("提示：若暂时没有 API Key，可使用 `python app.py --mock` 体验工具调用与安全防护流程。")
            continue
        except Exception as err:  # noqa: BLE001
            print(f"\n[运行异常] {err}")
            continue

        if resp.safety_events:
            tags = ", ".join(f"{e.event_type}({e.action})" for e in resp.safety_events)
            print(f"  [安全/护栏] {tags}")

        print(f"\n助手:\n{resp.reply}")

        if resp.metadata:
            print(
                f"\n[统计] 模型={resp.metadata.model} | Prompt={resp.metadata.prompt_version} | "
                f"工具调用={len(resp.tool_calls)}次 | 耗时={resp.metadata.latency_ms}ms | "
                f"Tokens={resp.metadata.total_tokens}"
            )


if __name__ == "__main__":
    # 确保 Windows 终端 UTF-8 正常输出中文
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
