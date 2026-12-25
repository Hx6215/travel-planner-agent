"""
结合大模型的智能旅行规划系统 - Web 前端后端服务（Flask）。

功能：
1. 提供 REST 接口 + SSE 实时流，供 static/ 目录下的单页前端（HTML/CSS/JS）调用；
2. 完全复用 src.agent.TravelAgent 核心引擎（与 CLI app.py 共享同一套逻辑）；
3. 支持 `--mock` 无 Key 本地演示、`--prompt` 切换 Prompt 版本、`--port` 指定端口。

启动方式：
    python web_app.py                 # 需配置 .env 中的 LLM_API_KEY
    python web_app.py --mock          # 无 Key 本地 Mock 联调演示（真实工具 + 安全护栏）
    python web_app.py --prompt v3 --port 8000

接口一览：
    GET  /                    -> 前端页面（static/index.html）
    GET  /api/config          -> 当前模式 / 模型 / Prompt 版本 / 已注册工具
    POST /api/chat            -> 一次性 JSON 对话（供 API 测试同学 / 移动端使用）
    POST /api/chat/stream     -> SSE 流式对话（前端实时展示工具调用轨迹）
    POST /api/set_prompt      -> 切换 Prompt 版本并重置会话
    POST /api/reset           -> 清空当前会话历史
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
from typing import Any, Dict, Generator

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

from src.agent import TravelAgent
from src.llm_client import LLMConfigError
from src.prompts import PROMPT_VERSIONS

# 统一的会话 ID：前端整个页面共享一个多轮对话历史（切换版本/清空时重置）
WEB_SESSION_ID = "web_session"

app = Flask(__name__, static_folder="static", static_url_path="/static")

# 全局单例智能体（无状态 chat 天然线程安全；有状态会话仅维护一份 web_session 历史）
agent = TravelAgent()

# 前端迭代频繁，禁用页面与静态资源缓存，避免演示时出现旧版界面
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def _disable_cache(response: Response) -> Response:
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


def _sse(payload: Dict[str, Any]) -> str:
    """将事件字典封装为 SSE 数据帧（JSON 序列化时会转义换行，保证单行传输）。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------------------
# 页面与静态资源
# ---------------------------------------------------------------------------
@app.get("/")
def index() -> Response:
    return send_from_directory(app.static_folder, "index.html")


# ---------------------------------------------------------------------------
# 配置查询接口
# ---------------------------------------------------------------------------
@app.get("/api/config")
def api_config() -> Response:
    return jsonify(
        {
            "prompt_versions": list(PROMPT_VERSIONS.keys()),
            "current_prompt": agent.prompt_version,
            "tools": agent.tool_registry.list_tools(),
            "model": agent.llm.model,
            "mock_mode": agent.llm.mock_mode,
        }
    )


@app.post("/api/reset")
def api_reset() -> Response:
    agent.reset_session(WEB_SESSION_ID)
    return jsonify({"ok": True})


@app.post("/api/set_prompt")
def api_set_prompt() -> Response:
    data = request.get_json(force=True, silent=True) or {}
    version = str(data.get("prompt_version", "v3")).strip()
    try:
        agent.set_prompt_version(version)
    except ValueError as err:
        return jsonify({"ok": False, "error": str(err)}), 400
    agent.reset_session(WEB_SESSION_ID)
    return jsonify({"ok": True, "prompt_version": agent.prompt_version})


# ---------------------------------------------------------------------------
# 一次性 JSON 对话（无流式，供 API 测试同学 / 第三方调用）
# ---------------------------------------------------------------------------
@app.post("/api/chat")
def api_chat() -> Response:
    data = request.get_json(force=True, silent=True) or {}
    message = str(data.get("message", "")).strip()
    if not message:
        return jsonify({"ok": False, "error": "message 不能为空"}), 400

    prompt_version = data.get("prompt_version")
    if prompt_version and prompt_version != agent.prompt_version:
        try:
            agent.set_prompt_version(str(prompt_version))
        except ValueError:
            pass

    try:
        resp = agent.chat_with_session(user_message=message, session_id=WEB_SESSION_ID)
    except LLMConfigError as err:
        return jsonify({"ok": False, "config_error": str(err)}), 400
    except Exception as err:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(err)}), 500

    payload = resp.to_dict()
    payload["ok"] = True
    return jsonify(payload)


# ---------------------------------------------------------------------------
# SSE 流式对话（前端实时渲染"正在调用工具..."进度）
# ---------------------------------------------------------------------------
@app.post("/api/chat/stream")
def api_chat_stream() -> Response:
    data = request.get_json(force=True, silent=True) or {}
    message = str(data.get("message", "")).strip()
    prompt_version = data.get("prompt_version")

    if prompt_version and prompt_version != agent.prompt_version:
        try:
            agent.set_prompt_version(str(prompt_version))
            agent.reset_session(WEB_SESSION_ID)
        except ValueError:
            pass

    def generate() -> Generator[str, None, None]:
        if not message:
            yield _sse({"type": "error", "message": "消息不能为空。"})
            return

        event_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        holder: Dict[str, Any] = {}

        def on_step(event: Dict[str, Any]) -> None:
            event_queue.put(event)

        def worker() -> None:
            try:
                holder["resp"] = agent.chat_with_session(
                    user_message=message,
                    session_id=WEB_SESSION_ID,
                    on_step=on_step,
                )
            except LLMConfigError as err:
                holder["config_error"] = str(err)
            except Exception as err:  # noqa: BLE001
                holder["error"] = str(err)
            finally:
                event_queue.put({"type": "__done__"})

        threading.Thread(target=worker, daemon=True).start()

        while True:
            try:
                event = event_queue.get(timeout=120)
            except queue.Empty:
                yield _sse({"type": "error", "message": "请求超时，请稍后重试。"})
                return

            etype = event.get("type")
            if etype == "__done__":
                if "config_error" in holder:
                    yield _sse({"type": "config_error", "message": holder["config_error"]})
                elif "error" in holder:
                    yield _sse({"type": "error", "message": holder["error"]})
                else:
                    resp = holder["resp"]
                    yield _sse({"type": "result", "data": resp.to_dict()})
                return

            yield _sse(event)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="智能旅行规划助手 Web 服务")
    parser.add_argument(
        "--prompt",
        default="v3",
        choices=list(PROMPT_VERSIONS.keys()),
        help="选择 System Prompt 版本（默认 v3）",
    )
    parser.add_argument("--mock", action="store_true", help="启用本地 Mock 联调模式（无需 LLM_API_KEY）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    parser.add_argument("--no-tools", action="store_true", help="关闭外部工具调用")
    args = parser.parse_args()

    global agent
    agent = TravelAgent(
        prompt_version=args.prompt,
        enable_tools=not args.no_tools,
        mock_mode=True if args.mock else None,
    )

    mode_label = "本地 Mock 联调模式" if agent.llm.mock_mode else f"真实大模型模式 ({agent.llm.model})"
    print("=" * 66)
    print("  结合大模型的智能旅行规划助手（Web 前端）")
    print(f"  运行模式：{mode_label} | Prompt 版本：{agent.prompt_version}")
    print(f"  已注册工具：{', '.join(agent.tool_registry.list_tools())}")
    print(f"  访问地址：http://{args.host}:{args.port}")
    print("=" * 66)

    # threaded=True 保证 SSE 长连接与后台推理线程互不阻塞
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
