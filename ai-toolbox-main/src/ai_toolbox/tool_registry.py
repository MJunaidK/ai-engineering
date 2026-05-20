from __future__ import annotations

"""A minimal, extensible registry for external developer tools.

Design goals:
- Lean: single small module, easy API (register, list, get schema, call).
- Extensible: supports decorator or programmatic registration.
- Useful for LLM tool schemas: can emit a JSON-schema-like parameters object.

The registry will try to auto-register functions found in `ai_toolbox.tool_utils`
if that module is importable.
"""

from dataclasses import dataclass
import inspect
import typing as t

# These allow the registry to preserve the function’s type signature when wrapping it with a decorator.
P = t.ParamSpec("P") # A ParamSpec is a special type variable that captures the parameter types of a callable. It allows us to define a decorator that can wrap any function while preserving its original parameter types.
R = t.TypeVar("R") # A TypeVar is a type variable that can be used to represent any type. In this case, R represents the return type of the callable being registered.


@dataclass # The @dataclass decorator is used to automatically generate special methods for the ToolDescriptor class, such as __init__, __repr__, and __eq__. This makes it easier to create instances of ToolDescriptor and provides a readable string representation of the instances.
class ToolDescriptor: # This class is a simple data container that holds information about a registered tool, including its name, the function that implements the tool, a description, and a parameters schema.
    name: str
    func: t.Callable
    description: str
    params_schema: dict


# The following functions are internal helpers for the ToolRegistry class. They are not intended to be used directly by external code, but they encapsulate logic for mapping Python types to JSON schema types and for building a parameters schema from a Python callable's signature.
def _pytype_to_json_type(py: type) -> str:
    """Map a Python builtin type to a JSON-schema style type name.

    The function returns a best-effort mapping used when generating a
    parameters schema for registered tools. Unknown types default to
    "string" for safety.
    """
    mapping = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }
    
    return mapping.get(py, "string")

# The ToolRegistry class provides a way to register tools (functions) with associated metadata and to generate schemas that can be used by LLMs to understand how to call these tools. It supports both decorator-based registration and programmatic registration, allowing for flexibility in how tools are added to the registry. The registry also provides methods to list registered tools, retrieve tool descriptors, generate schemas for individual tools, and call tools by name with arguments.
def _build_params_schema(func: t.Callable) -> dict:
    """Build a simple JSON-like parameters schema from a Python callable.

    The generated schema contains property names, simple types and
    default values when available. Var positional/keyword parameters are
    ignored for schema simplicity.

    Args:
        func: Callable to inspect.

    Returns:
        A dict representing a JSON-schema-like object with `properties`
        and optionally `required` keys.
    """
    sig = inspect.signature(func)
    props: dict[str, dict] = {}
    required: list[str] = []
    for name, p in sig.parameters.items():
        # Skip VAR_POSITIONAL and VAR_KEYWORD for schema simplicity
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        ann = (
            p.annotation 
            if p.annotation is not inspect._empty
            else str
        )# If the parameter has a type annotation, use it; otherwise, default to str for safety. This ensures that every parameter has an associated type when generating the schema.example def greet(name: str, age: int):  p.annotation for name → str, p.annotation for age → int

        json_type = _pytype_to_json_type(
            ann if isinstance(ann, type) else str
        )# Convert the Python type annotation to a JSON schema type. If the annotation is not a type (e.g., it could be a string or a more complex annotation), we default to "string" for safety. This allows the schema generation to proceed even if the type annotations are not strictly types.
        prop: dict = {"type": json_type}
        if p.default is inspect._empty:
            required.append(name)
        else:
            # expose default for convenience
            prop["default"] = p.default
        props[name] = prop

    schema = {
        "type": "object",
        "properties": props,
    }
    if required:
        schema["required"] = required
    return schema

# The default_registry is a module-level instance of ToolRegistry that can be used for convenience. This allows users to register tools without needing to create their own instance of ToolRegistry, while still providing the option for isolation if needed (e.g., in tests).
class ToolRegistry:
    """An instance-based registry for tools.

    Use an instance when you want isolation (e.g. tests). A module-level
    `default_registry` is provided for convenience/backward-compat.
    """

    def __init__(self) -> None:
        self._registry: dict[str, ToolDescriptor] = {}

# A default registry instance for convenience. This allows users to register tools without needing to create their own instance of ToolRegistry, while still providing the option for isolation if needed (e.g., in tests).
    def register_tool(
        self,
        name: str | None = None,
        description: str | None = None,
        params_schema: dict | None = None,
    ):
        """Decorator / programmatic registration bound to this registry instance."""
        # The register_tool method is designed to be used as a decorator for functions that you want to register as tools. It takes optional parameters for the tool's name, description, and parameters schema. If these are not provided, it will attempt to infer them from the function's name and docstring, and by generating a parameters schema based on the function's signature.
        # t.callable[P, R] indicates that the decorator can wrap any callable that takes parameters of types P and returns a type R. The decorator function itself returns a callable that has the same signature as the original function, allowing for seamless wrapping without losing type information.
        def decorator(
            func: t.Callable[P, R],
        ) -> t.Callable[P, R]:
            tool_name = name or func.__name__
            desc = description or (func.__doc__ or "").strip()
            schema = params_schema or _build_params_schema(func)
            self._registry[tool_name] = ToolDescriptor(
                name=tool_name,
                func=func,
                description=desc,
                params_schema=schema,
            )
            return func

        return decorator

    def list_tools(self) -> list[str]:
        return list(self._registry.keys())

    def get_tool(self, name: str) -> ToolDescriptor | None:
        return self._registry.get(name)

    def generate_tool_schema(self, name: str) -> dict | None:
        td = self.get_tool(name)
        if not td:
            return None
        return {
            "type": "function",
            "function": {
                "name": td.name,
                "description": td.description,
                "parameters": td.params_schema,
            },
        }

    def generate_all_tool_schemas(self) -> list[dict]:
        schemas: list[dict] = []
        for name in self.list_tools():
            s = self.generate_tool_schema(name)
            if s is not None:
                schemas.append(s)
        return schemas

    def call_tool(self, name: str, /, **kwargs):
        td = self.get_tool(name)
        if not td:
            raise KeyError(f"tool not found: {name}")
        return td.func(**kwargs)
