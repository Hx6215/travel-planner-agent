# 团队模块对接与扩展指南（Interface Guide）

本文档面向本组 **Web 前端同学**、**额外功能（加分项）同学** 和 **API 调用与测试同学**，说明如何在不改动核心引擎的前提下通过 Git 并行协作、零冲突对接。

---

## 一、给 Web 前端同学：极简调用接口（支持 Gradio / Streamlit / Flask）

核心入口为 `src/agent.py` 中的 `TravelAgent` 类。无论前端选择哪种技术栈，都只需调用 `agent.chat(...)`（无状态）或 `agent.chat_with_session(...)`（有状态）。

### 1. 返回值结构（`resp.to_dict()`）

```json
{
  "reply": "## 成都 3日智能出行规划...",
  "tool_calls": [
    {
      "step": 1,
      "tool_name": "get_weather",
      "arguments": {"city": "成都", "days": 3},
      "status": "success",
      "result_summary": "成都未来3天实时预报已获取...",
      "source": "Open-Meteo 实时气象接口（免费免 Key）",
      "latency_ms": 420
    }
  ],
  "safety_events": [
    {"stage": "output", "event_type": "disclaimer", "action": "annotated", "reason": "..."}
  ],
  "metadata": {
    "prompt_version": "v3",
    "model": "deepseek-chat",
    "total_steps": 2,
    "latency_ms": 3120,
    "total_tokens": 1450,
    "mock_mode": false
  },
  "blocked": false,
  "needs_clarification": false,
  "extra": {}
}
```

> **前端展示加分建议**：将 `resp.tool_calls` 渲染为可折叠的「智能体工具调用轨迹」卡片（展示调用了天气/地图/预算工具与数据来源），现场 Demo 非常出彩！

### 2. 三种主流前端框架接入模板

#### 方案 A：Gradio（最省时，15 行代码即可运行）
```python
import gradio as gr
from src.agent import TravelAgent

agent = TravelAgent(prompt_version="v3")

def respond(message, history):
    resp = agent.chat(user_message=message, history=history)
    # 可选：把工具调用过程拼在折叠详情里展示
    if resp.tool_calls:
        trace = "\n".join(
            f"- `{t.tool_name}` ({t.source}): {t.result_summary}" for t in resp.tool_calls
        )
        return f"<details><summary>🔍 查看本次调用的 {len(resp.tool_calls)} 个工具</summary>\n\n{trace}\n</details>\n\n{resp.reply}"
    return resp.reply

gr.ChatInterface(fn=respond, title="结合大模型的智能旅行规划助手").launch()
```

#### 方案 B：Streamlit（适合做侧边栏参数控制 + 工具进度实时刷新）
```python
import streamlit as st
from src.agent import TravelAgent

if "agent" not in st.session_state:
    st.session_state.agent = TravelAgent(prompt_version="v3")
if "messages" not in st.session_state:
    st.session_state.messages = []

user_msg = st.chat_input("输入你的旅行想法，例如：成都3天预算2000元...")
if user_msg:
    with st.status("智能体思考与调用工具中...") as status:
        def on_step(ev):
            if ev["type"] == "tool_start":
                status.write(f"正在调用 `{ev['tool_name']}` ...")
        resp = st.session_state.agent.chat(user_msg, history=st.session_state.messages, on_step=on_step)
        status.update(label="规划完成", state="complete")
    st.session_state.messages.append({"role": "user", "content": user_msg})
    st.session_state.messages.append({"role": "assistant", "content": resp.reply})
```

#### 方案 C：Flask / FastAPI（前后端分离）
```python
from flask import Flask, request, jsonify
from src.agent import TravelAgent

app = Flask(__name__)
agent = TravelAgent(prompt_version="v3")

@app.post("/api/chat")
def api_chat():
    data = request.get_json(force=True)
    resp = agent.chat_with_session(
        user_message=data.get("message", ""),
        session_id=data.get("session_id", "default"),
    )
    return jsonify(resp.to_dict())
```

---

## 二、给额外功能（加分项）同学：3 个零冲突高分扩展位

我们在 `TravelAgent` 和 `ToolRegistry` 里专门预留了 3 个扩展接口，你只需在 `src/` 下新建自己的独立文件（如 `src/rag.py`、`src/reviewer.py`、`src/exporter.py`），**无需修改 `agent.py` 主干代码**即可完成集成：

### 扩展位 1：升级旅游攻略知识库为向量检索 RAG（对应任务书 4.2 加分项）
继承 `src/tools.py` 中的 `BaseKnowledgeRetriever`：
```python
from src.tools import BaseKnowledgeRetriever

class VectorRAGRetriever(BaseKnowledgeRetriever):
    def retrieve(self, city: str, query: str = "", top_k: int = 5) -> dict:
        # 接入 Embedding + FAISS / Chroma 检索真实旅游攻略文档
        return {"status": "success", "city": city, "source": "FAISS 向量攻略库", "tips": [...]}

agent.set_knowledge_retriever(VectorRAGRetriever())
```

### 扩展位 2：插件式注册更多实用工具（如汇率换算、火车/航班查询、天气穿衣推荐）
```python
agent.register_tool(
    name="convert_currency",
    description="将外币金额换算为人民币，适合境外游预算规划",
    parameters={
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "currency": {"type": "string", "description": "如 JPY / USD / THB"},
        },
        "required": ["amount", "currency"],
    },
    handler=my_currency_handler,
)
```

### 扩展位 3：挂载后置钩子实现“多智能体审校（Reviewer Agent）”或“行程导出”
```python
def itinerary_reviewer_hook(user_msg, response, history):
    # 例如调用第二个 Critic LLM 对行程合理性打分，或提取景点坐标放到 response.extra 供前端画地图
    response.extra["poi_coords"] = [...]
    return response

agent.add_post_hook(itinerary_reviewer_hook)
```

---

## 三、给 API 调用与测试同学：模型切换与批量评测

1. **切换任意大模型 API**：复制 `.env.example` 为 `.env`，修改 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`（内置了 DeepSeek / 通义千问 / 智谱 / Kimi / Ollama 配置参考）。
2. **严禁泄露 Key**：`.env` 已在 `.gitignore` 中被忽略，提交代码前务必运行 `git status` 确认无 `.env` 和硬编码 Key。
3. **运行批量测评**：
   - 将 `tests/questions_sample.json`（目前已内置 12 道典型题）扩充到 **30 题以上**；
   - 运行 `python tests/eval_prompt_versions.py --versions v1 v2 v3`，自动输出 V1/V2/V3 对比表格与逐题 JSON 日志，直接支撑报告第 7 节（测试与评估）与第 8.5 节（Prompt 迭代）。
