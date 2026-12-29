"""Strict JSON Schema Draft 2020-12 argument validation (FR-02)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator


@dataclass(frozen=True, slots=True)
class SchemaValidationResult:
    """Outcome of validating outbound tool arguments against a pinned JSON Schema."""

    valid: bool
    errors: tuple[str, ...] = ()


def _with_strict_objects(schema: Any) -> Any:
    """Return a copy of schema with additionalProperties=False on object schemas by default."""
    if isinstance(schema, list):
        return [_with_strict_objects(item) for item in schema]
    if not isinstance(schema, Mapping):
        return schema

    copied: dict[str, Any] = {}
    for key, val in schema.items():
        if key in ("properties", "patternProperties", "$defs", "definitions") and isinstance(
            val, Mapping
        ):
            copied[key] = {k: _with_strict_objects(v) for k, v in val.items()}
        elif key in ("items", "additionalProperties", "not") and isinstance(val, Mapping):
            copied[key] = _with_strict_objects(val)
        elif key in ("allOf", "anyOf", "oneOf", "prefixItems") and isinstance(val, list):
            copied[key] = [_with_strict_objects(item) for item in val]
        else:
            copied[key] = val

    is_object_schema = copied.get("type") == "object" or "properties" in copied
    if is_object_schema and "additionalProperties" not in copied:
        copied["additionalProperties"] = False
    return copied


def validate_tool_arguments(
    arguments: Mapping[str, Any],
    input_schema: Mapping[str, Any],
    *,
    reject_extra_properties: bool = True,
) -> SchemaValidationResult:
    """Validate tool arguments strictly (Draft 2020-12, no silent type coercion)."""
    effective_schema = (
        _with_strict_objects(input_schema) if reject_extra_properties else dict(input_schema)
    )
    validator = Draft202012Validator(effective_schema)
    raw_errors = sorted(validator.iter_errors(dict(arguments)), key=lambda err: list(err.path))
    if not raw_errors:
        return SchemaValidationResult(valid=True, errors=())
    messages = tuple(
        f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}" for err in raw_errors
    )
    return SchemaValidationResult(valid=False, errors=messages)
