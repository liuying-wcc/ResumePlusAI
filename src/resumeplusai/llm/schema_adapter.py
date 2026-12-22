from .capabilities import strict_tools
from .protocol import ToolSchema


def adapt(schema, strict):
    if not isinstance(schema, dict):
        return schema
    result = {}
    for key, value in schema.items():
        if key in {"title", "discriminator", "default"}:
            continue
        if key in {"properties", "$defs"}:
            result[key] = {name: adapt(child, strict) for name, child in value.items()}
        elif key in ("oneOf", "anyOf"):
            # 操作类型互斥。兼容仅支持 anyOf 的服务。
            result["anyOf"] = [adapt(item, strict) for item in value]
        elif key == "const":
            result["enum"] = [value]
        elif strict and key in ("minItems", "minimum", "maximum"):
            continue
        else:
            result[key] = adapt(value, strict)
    if strict and result.get("type") == "object":
        result.update(required=list(result["properties"]), additionalProperties=False)
    return result


def adapt_tools(config, tools):
    strict = strict_tools(config)
    adapted = []
    for tool in tools:
        outbound = ToolSchema.model_validate(tool)
        fn = outbound.function
        fn.parameters = adapt(fn.parameters, strict)
        fn.strict = True if strict else None
        adapted.append(outbound.model_dump(exclude_none=True))
    return adapted
