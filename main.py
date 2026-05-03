import asyncio
import importlib
import json
import logging
import os
import re
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from openai import OpenAI
from pydantic import BaseModel, Field

import db
from tools.base import ToolRuntime
from tools.registry import get_tool, list_tools, tool_names, tool_prompt_text


BASE_DIR = Path("/home/coconut/fastapi-orchestrator")
LOG_FILE = BASE_DIR / "orchestrator.log"
ADMIN_INDEX = BASE_DIR / "admin" / "index.html"

load_dotenv(BASE_DIR / ".env")

APIMART_API_KEY = os.getenv("APIMART_API_KEY", "")
APIMART_BASE_URL = os.getenv("APIMART_BASE_URL", "https://api.apimart.ai/v1")
PLANNER_MODEL = os.getenv("PLANNER_MODEL", "gpt-5.5")

FEISHU_APP_ID = os.getenv("FEISHU_APP_ID", "")
FEISHU_APP_SECRET = os.getenv("FEISHU_APP_SECRET", "")

app = FastAPI(
    title="Hermes Orchestrator",
    description="v1.4 管理后台 + SQLite + 一键链路追踪 + 强清洗",
    version="0.8",
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.on_event("startup")
async def startup_event():
    db.init_db()
    db.log_event("startup", "Hermes Orchestrator v1.4 started")


HERMES_BIN = "/home/coconut/.hermes/hermes-agent/venv/bin/hermes"
HERMES_CWD = "/home/coconut/.hermes/hermes-agent"
hermes_lock = asyncio.Lock()

client = OpenAI(
    base_url=APIMART_BASE_URL,
    api_key=APIMART_API_KEY,
)

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


class ChatRequest(BaseModel):
    message: str = Field(..., description="用户输入消息")
    timeout: int = Field(240, description="任务执行超时时间，单位秒")
    source: str = Field("api", description="请求来源 api/admin/feishu")


class ReplayRequest(BaseModel):
    message: str = Field(..., description="要重新执行的消息")
    timeout: int = Field(240, description="任务执行超时时间，单位秒")


class SettingUpdateRequest(BaseModel):
    key: str = Field(..., description="配置项 key")
    value: str = Field(..., description="配置项 value")


def load_tool_plugins():
    tools_dir = BASE_DIR / "tools"

    for file in tools_dir.glob("*.py"):
        if file.name in {"__init__.py", "base.py", "registry.py"}:
            continue

        importlib.import_module(f"tools.{file.stem}")


load_tool_plugins()


def read_log_tail(lines: int = 120):
    if not LOG_FILE.exists():
        return []

    with LOG_FILE.open("r", encoding="utf-8", errors="ignore") as f:
        return list(deque(f, maxlen=lines))


def extract_json_arrays(text: str):
    arrays = []
    start = None
    depth = 0
    in_string = False
    escape = False

    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue

        if ch == "\\":
            escape = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == "[":
            if depth == 0:
                start = i
            depth += 1

        elif ch == "]":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    arrays.append(text[start:i + 1])
                    start = None

    return arrays


def safe_json_loads(text: str):
    text = (text or "").strip()

    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    for candidate in extract_json_arrays(text):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            continue

    return []


def extract_completion_content(completion: Any) -> str:
    if hasattr(completion, "choices"):
        return completion.choices[0].message.content or ""

    if not isinstance(completion, str):
        return str(completion)

    text = completion.strip()

    if "data:" not in text:
        return text

    chunks = []

    for line in text.splitlines():
        line = line.strip()

        if not line.startswith("data:"):
            continue

        payload = line[len("data:"):].strip()

        if payload == "[DONE]":
            continue

        try:
            obj = json.loads(payload)
        except Exception:
            continue

        for choice in obj.get("choices", []):
            delta = choice.get("delta") or {}
            message = choice.get("message") or {}

            if isinstance(delta, dict) and delta.get("content"):
                chunks.append(delta["content"])

            if isinstance(message, dict) and message.get("content"):
                chunks.append(message["content"])

    return "".join(chunks).strip() if chunks else text


def rule_plan(message: str):
    msg = message.lower()

    if (
        "打开" in msg
        or "访问" in msg
        or "网页" in msg
        or "http" in msg
        or "www." in msg
    ) and (
        "总结" in msg
        or "概括" in msg
        or "分析" in msg
    ):
        return [
            {"tool": "browser", "action": message},
            {"tool": "chat", "action": "总结刚才打开的网页内容，输出清晰的中文摘要。"},
        ]

    if (
        "打开" in msg
        or "访问" in msg
        or "网页" in msg
        or "http" in msg
        or "www." in msg
    ):
        return [{"tool": "browser", "action": message}]

    return [{"tool": "chat", "action": message}]


def ai_plan(message: str):
    if not APIMART_API_KEY:
        db.log_event("planner_fallback", "Missing APIMART_API_KEY", "WARNING")
        return rule_plan(message)

    system_prompt = f"""
你是 FastAPI Orchestrator 的 Planner Agent。

你的任务：
把用户请求拆成可执行步骤。

当前已注册工具：
{tool_prompt_text()}

你必须只返回 JSON 数组，不要 Markdown，不要解释，不要多余文字。

每个步骤格式：
[
  {{"tool":"browser","action":"打开 https://www.baidu.com"}},
  {{"tool":"chat","action":"总结刚才网页内容"}}
]

规则：
- tool 必须是已注册工具名之一。
- action 必须是自然语言动作。
- 如果用户要求打开网页并总结，必须拆成 browser + chat。
- 如果只是普通聊天，只用 chat。
- 不要返回 index、delta、role、content 这类流式字段。
"""

    try:
        completion = client.chat.completions.create(
            model=PLANNER_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message},
            ],
            temperature=0,
        )

        content = extract_completion_content(completion)
        raw_steps = safe_json_loads(content)

        fixed_steps = []
        registered_tools = set(tool_names())

        for step in raw_steps:
            if not isinstance(step, dict):
                continue

            tool = step.get("tool")
            action = step.get("action")

            if not isinstance(tool, str) or not isinstance(action, str):
                continue

            if tool not in registered_tools:
                continue

            fixed_steps.append({"tool": tool, "action": action})

        if not fixed_steps:
            db.log_event("planner_fallback", "Planner returned invalid steps", "WARNING", {"raw": content})
            return rule_plan(message)

        return fixed_steps

    except Exception as e:
        db.log_event("planner_error", str(e), "ERROR")
        logging.exception(f"AI planner failed: {e}")
        return rule_plan(message)


def clean_hermes_output(output: str) -> str:
    """
    强清洗 Hermes 输出：
    - 去掉 ANSI
    - 去掉 Hermes 启动画面
    - 去掉 box drawing UI
    - 去掉工具列表 / Skill 列表 / Session / Reasoning
    - 只保留真正内容
    """
    if not output:
        return ""

    text = output.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)

    if "Initializing agent..." in text:
        text = text.split("Initializing agent...", 1)[-1]

    cut_markers = [
        "┌─ Reasoning",
        "Resume this session with:",
        "Session:",
        "Duration:",
        "Messages:",
    ]

    for marker in cut_markers:
        if marker in text:
            text = text.split(marker, 1)[0]

    cleaned_lines = []
    skip_until_content = False

    for line in text.splitlines():
        s = line.strip()

        if not s:
            continue

        lower = s.lower()

        # 去掉 Hermes UI 边框和面板
        if any(ch in s for ch in ["╭", "╰", "│", "┊", "┌", "└", "─", "━"]):
            continue

        # 去掉启动/工具/技能/模型信息
        ui_keywords = [
            "hermes agent",
            "available tools",
            "available skills",
            "browser:",
            "browser-cdp:",
            "clarify:",
            "code_execution:",
            "cronjob:",
            "delegation:",
            "discord:",
            "discord_admin:",
            "minimax",
            "nous research",
            "toolsets",
            "skills",
            "/help for commands",
            "/home/coconut/.hermes",
            "query:",
            "initializing agent",
            "preparing browser",
            "preparing browser_navigate",
            "preparing browser_vision",
            "browser_navigate",
            "browser_vision",
        ]

        if any(k in lower for k in ui_keywords):
            continue

        # 去掉英文自我推理
        reasoning_phrases = [
            "i should",
            "let me",
            "the user wants",
            "is asking me",
            "wants me",
            "asking me",
            "now i'll",
            "i can see",
            "based on the provided",
            "based on the previous",
            "i need to",
            "this is a simple task",
            "i will",
            "i'll",
        ]

        if any(p in lower for p in reasoning_phrases):
            continue

        # 去掉明显无内容的状态行
        if lower.startswith(("query:", "session:", "duration:", "messages:")):
            continue

        cleaned_lines.append(s)

    result = "\n".join(cleaned_lines).strip()

    if result:
        return result

    return "Hermes 已执行，但本次输出主要是终端 UI 信息，未提取到有效内容。"


async def run_hermes(action: str, timeout: int):
    proc = await asyncio.create_subprocess_exec(
        HERMES_BIN,
        "chat",
        "-q",
        action,
        cwd=HERMES_CWD,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        raise HTTPException(status_code=504, detail="Hermes timeout")

    out = stdout.decode("utf-8", errors="ignore").strip()
    err = stderr.decode("utf-8", errors="ignore").strip()

    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=err or out)

    return out


async def run_orchestrator(message: str, timeout: int = 240, source: str = "api"):
    task_id = uuid.uuid4().hex[:12]
    start_time = time.time()

    db.create_task(task_id=task_id, source=source, message=message)

    trace_seq = 0

    def trace(
        actor: str,
        action: str,
        input_data: dict | None = None,
        output_data: dict | None = None,
        status: str = "success",
        duration_seconds: float = 0,
    ):
        nonlocal trace_seq
        trace_seq += 1

        # trace 输出也做保护，避免塞入超大 UI
        safe_output = output_data or {}

        if isinstance(safe_output, dict):
            safe_output = dict(safe_output)
            for key in ["cleaned_result", "result", "response"]:
                if key in safe_output and isinstance(safe_output[key], str):
                    safe_output[key] = clean_hermes_output(safe_output[key])

        db.add_trace(
            task_id=task_id,
            seq=trace_seq,
            actor=actor,
            action=action,
            input_data=input_data or {},
            output_data=safe_output,
            status=status,
            duration_seconds=duration_seconds,
        )

    trace(
        actor="user",
        action="submit_message",
        input_data={
            "message": message,
            "source": source,
            "timeout": timeout,
        },
        output_data={},
        status="received",
    )

    steps = []
    context = ""
    debug = []

    try:
        planner_start = time.time()
        steps = ai_plan(message)

        trace(
            actor=f"planner:{PLANNER_MODEL}",
            action="planning_finished",
            input_data={
                "message": message,
                "registered_tools": list_tools(),
            },
            output_data={
                "steps": steps,
            },
            status="success",
            duration_seconds=round(time.time() - planner_start, 2),
        )

        runtime = ToolRuntime(
            timeout=timeout,
            run_hermes=run_hermes,
            clean_hermes_output=clean_hermes_output,
            trace=trace,
        )

        async with hermes_lock:
            for idx, step in enumerate(steps, start=1):
                tool = step.get("tool", "chat")
                action = step.get("action", message)

                logging.info(f"TASK={task_id} TOOL={tool} ACTION={action}")

                plugin = get_tool(tool)

                trace(
                    actor="dispatcher",
                    action="select_tool",
                    input_data={
                        "step_index": idx,
                        "requested_tool": tool,
                        "requested_action": action,
                    },
                    output_data={
                        "plugin_found": bool(plugin),
                    },
                    status="success" if plugin else "fallback",
                )

                if not plugin:
                    plugin = get_tool("chat")
                    action = f"用户请求了未注册工具 {tool}，请直接回答或解释：{action}"

                plugin_start = time.time()

                trace(
                    actor=f"plugin:{tool}",
                    action="execute_started",
                    input_data={
                        "step_index": idx,
                        "action": action,
                        "context_length": len(context or ""),
                    },
                    output_data={},
                    status="started",
                )

                result = await plugin.execute(
                    action=action,
                    context=context,
                    runtime=runtime,
                )

                cleaned = clean_hermes_output(result)

                trace(
                    actor=f"plugin:{tool}",
                    action="execute_finished",
                    input_data={
                        "step_index": idx,
                        "action": action,
                    },
                    output_data={
                        "result": cleaned,
                    },
                    status="success",
                    duration_seconds=round(time.time() - plugin_start, 2),
                )

                db.add_task_step(
                    task_id=task_id,
                    step_index=idx,
                    tool=tool,
                    action=action,
                    result=cleaned,
                )

                debug.append(
                    {
                        "step": idx,
                        "tool": tool,
                        "action": action,
                        "result": cleaned,
                    }
                )

                context = cleaned

        duration = round(time.time() - start_time, 2)

        trace(
            actor="orchestrator",
            action="task_finished",
            input_data={"task_id": task_id},
            output_data={
                "response": context,
                "duration_seconds": duration,
            },
            status="success",
            duration_seconds=duration,
        )

        db.finish_task(
            task_id=task_id,
            response=context,
            success=True,
            error="",
            duration_seconds=duration,
        )

        db.log_event("task_finished", f"TASK={task_id} success", "INFO", {"duration": duration})

        return {
            "ok": True,
            "task_id": task_id,
            "steps": steps,
            "response": context,
            "debug": debug,
        }

    except Exception as e:
        duration = round(time.time() - start_time, 2)

        db.finish_task(
            task_id=task_id,
            response=context,
            success=False,
            error=str(e),
            duration_seconds=duration,
        )

        db.log_event("task_failed", str(e), "ERROR", {"task_id": task_id})
        logging.exception(f"TASK={task_id} FAILED: {e}")

        raise


@app.get("/admin", summary="管理后台")
async def admin_page():
    if not ADMIN_INDEX.exists():
        raise HTTPException(status_code=404, detail="admin/index.html not found")

    return FileResponse(str(ADMIN_INDEX))


@app.get("/health", summary="健康检查")
async def health():
    return {
        "status": "ok",
        "hermes": HERMES_BIN,
        "planner_model": PLANNER_MODEL,
        "planner_base_url": APIMART_BASE_URL,
        "planner_key_loaded": bool(APIMART_API_KEY),
        "registered_tools": list_tools(),
        "feishu_configured": bool(FEISHU_APP_ID and FEISHU_APP_SECRET),
        "db": str(db.DB_FILE),
    }


@app.get("/api/status", summary="管理后台状态")
async def api_status():
    tools = list_tools()

    return {
        "status": "ok",
        "now": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hermes": HERMES_BIN,
        "planner_model": PLANNER_MODEL,
        "planner_base_url": APIMART_BASE_URL,
        "planner_key_loaded": bool(APIMART_API_KEY),
        "registered_tools_count": len(tools),
        "registered_tools": tools,
        "tasks_count": db.count_tasks(),
        "feishu_configured": bool(FEISHU_APP_ID and FEISHU_APP_SECRET),
        "database": str(db.DB_FILE),
    }


@app.get("/tools", summary="查看已注册工具")
async def tools():
    return {"tools": list_tools()}


@app.get("/api/tools", summary="管理后台工具列表")
async def api_tools():
    return {"tools": list_tools()}


@app.get("/api/tasks", summary="最近任务")
async def api_tasks(limit: int = Query(50, ge=1, le=300)):
    return {"tasks": db.list_tasks(limit)}


@app.get("/api/tasks/{task_id}", summary="任务详情")
async def api_task_detail(task_id: str):
    task = db.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="task not found")

    return task


@app.get("/api/tasks/{task_id}/traces", summary="任务完整链路")
async def api_task_traces(task_id: str):
    task = db.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="task not found")

    return {
        "task_id": task_id,
        "traces": task.get("traces", []),
    }


@app.get("/api/traces", summary="最近链路追踪")
async def api_traces(limit: int = Query(200, ge=1, le=1000)):
    return {"traces": db.list_recent_traces(limit)}


@app.get("/api/events", summary="系统事件")
async def api_events(limit: int = Query(100, ge=1, le=500)):
    return {"events": db.list_events(limit)}


@app.get("/api/logs", summary="最近日志")
async def api_logs(lines: int = Query(120, ge=1, le=1000)):
    return {"logs": read_log_tail(lines)}


@app.get("/api/settings", summary="系统配置")
async def api_settings():
    return {"settings": db.list_settings()}


@app.post("/api/settings", summary="更新配置")
async def api_update_setting(req: SettingUpdateRequest):
    db.set_setting(req.key, req.value)
    db.log_event("setting_updated", f"{req.key} updated", "INFO")
    return {"ok": True, "key": req.key}


@app.post("/chat", summary="提交任务")
async def chat(req: ChatRequest):
    return await run_orchestrator(
        message=req.message,
        timeout=req.timeout,
        source=req.source,
    )


@app.post("/chat_full", summary="提交任务并返回完整链路")
async def chat_full(req: ChatRequest):
    result = await run_orchestrator(
        message=req.message,
        timeout=req.timeout,
        source=req.source,
    )

    task_id = result["task_id"]
    task_detail = db.get_task(task_id) or {}

    return {
        "ok": True,
        "task_id": task_id,
        "steps": result.get("steps", []),
        "response": result.get("response", ""),
        "debug": result.get("debug", []),
        "traces": task_detail.get("traces", []),
    }


@app.post("/api/replay", summary="后台重跑任务")
async def api_replay(req: ReplayRequest):
    result = await run_orchestrator(
        message=req.message,
        timeout=req.timeout,
        source="admin_replay",
    )

    task_id = result["task_id"]
    task_detail = db.get_task(task_id) or {}

    return {
        "ok": True,
        "task_id": task_id,
        "steps": result.get("steps", []),
        "response": result.get("response", ""),
        "debug": result.get("debug", []),
        "traces": task_detail.get("traces", []),
    }
