TOOL_REGISTRY = {}


def register_tool(plugin_cls):
    plugin = plugin_cls()

    if not plugin.name:
        raise ValueError(f"Tool plugin {plugin_cls.__name__} missing name")

    TOOL_REGISTRY[plugin.name] = plugin
    return plugin_cls


def get_tool(name: str):
    return TOOL_REGISTRY.get(name)


def list_tools():
    return [
        {
            "name": name,
            "description": plugin.description,
        }
        for name, plugin in TOOL_REGISTRY.items()
    ]


def tool_names():
    return list(TOOL_REGISTRY.keys())


def tool_prompt_text():
    lines = []
    for name, plugin in TOOL_REGISTRY.items():
        lines.append(f"- {name}: {plugin.description}")
    return "\n".join(lines)
