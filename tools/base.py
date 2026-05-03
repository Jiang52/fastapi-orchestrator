from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional


@dataclass
class ToolRuntime:
    timeout: int
    run_hermes: Callable[[str, int], Awaitable[str]]
    clean_hermes_output: Callable[[str], str]
    trace: Optional[Callable[..., None]] = None


class ToolPlugin:
    name: str = ""
    description: str = ""

    async def execute(self, action: str, context: str, runtime: ToolRuntime) -> str:
        raise NotImplementedError


def emit_trace(runtime: ToolRuntime, **kwargs: Any):
    if runtime.trace:
        runtime.trace(**kwargs)
