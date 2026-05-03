import time

from tools.base import ToolPlugin, ToolRuntime, emit_trace
from tools.registry import register_tool


@register_tool
class BrowserTool(ToolPlugin):
    name = "browser"
    description = "使用 Hermes 浏览器能力打开网页、访问 URL、查看页面、读取网页内容。"

    async def execute(self, action: str, context: str, runtime: ToolRuntime) -> str:
        hermes_action = f"""
请使用浏览器工具完成下面任务。

任务：
{action}

要求：
- 必须实际打开网页或访问目标。
- 如果是中文网站名，请推断常见网址。
- 页面打开后，读取页面主要内容。
- 最终只输出网页内容摘要。
- 不要输出你的思考过程。
- 不要输出 Hermes 面板、工具列表、Session 信息。
"""

        emit_trace(
            runtime,
            actor="hermes",
            action="browser_command_prepared",
            input_data={
                "tool_action": action,
                "context_length": len(context or ""),
            },
            output_data={
                "hermes_action": hermes_action.strip(),
            },
            status="prepared",
            duration_seconds=0,
        )

        start = time.time()
        raw = await runtime.run_hermes(hermes_action, runtime.timeout)
        cleaned = runtime.clean_hermes_output(raw)

        emit_trace(
            runtime,
            actor="hermes",
            action="browser_command_finished",
            input_data={
                "tool_action": action,
                "raw_output_length": len(raw),
            },
            output_data={
                "cleaned_result": cleaned,
            },
            status="success",
            duration_seconds=round(time.time() - start, 2),
        )

        return cleaned


@register_tool
class ChatTool(ToolPlugin):
    name = "chat"
    description = "普通对话、总结、解释、整理前面步骤结果。"

    async def execute(self, action: str, context: str, runtime: ToolRuntime) -> str:
        if context:
            hermes_action = f"""
基于前面步骤结果继续完成任务。

前面步骤结果：
{context}

当前任务：
{action}

要求：
- 直接输出最终答案。
- 不要输出你的思考过程。
- 不要说“我将要”。
- 不要输出 Hermes 面板、工具列表、Session 信息。
"""
        else:
            hermes_action = f"""
{action}

要求：
- 直接输出最终答案。
- 不要输出你的思考过程。
- 不要输出 Hermes 面板、工具列表、Session 信息。
"""

        emit_trace(
            runtime,
            actor="hermes",
            action="chat_command_prepared",
            input_data={
                "tool_action": action,
                "context_length": len(context or ""),
            },
            output_data={
                "hermes_action": hermes_action.strip(),
            },
            status="prepared",
            duration_seconds=0,
        )

        start = time.time()
        raw = await runtime.run_hermes(hermes_action, runtime.timeout)
        cleaned = runtime.clean_hermes_output(raw)

        emit_trace(
            runtime,
            actor="hermes",
            action="chat_command_finished",
            input_data={
                "tool_action": action,
                "raw_output_length": len(raw),
            },
            output_data={
                "cleaned_result": cleaned,
            },
            status="success",
            duration_seconds=round(time.time() - start, 2),
        )

        return cleaned
