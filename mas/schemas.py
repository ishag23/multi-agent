"""JSON schemas for structured outputs between agents.
Kept to the portable subset (types, required, additionalProperties:false, enum): the API's
structured-output mode does not honour min/max keywords, so numeric/length limits are
enforced in code (see orchestrator.validate_plan) rather than trusted to the schema."""

_STR = {"type": "string"}
_STRS = {"type": "array", "items": _STR}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "complexity": {"type": "string", "enum": ["simple", "moderate", "complex"]},
        "subtasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": _STR,
                    "objective": _STR,
                    "search_hints": _STRS,
                    "output_format": _STR,
                    "boundaries": _STR,
                },
                "required": ["id", "objective", "search_hints", "output_format", "boundaries"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["complexity", "subtasks"],
    "additionalProperties": False,
}

FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": _STR,
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": _STR,
                    "source_ids": _STRS,
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["text", "source_ids", "confidence"],
                "additionalProperties": False,
            },
        },
        "gaps": _STRS,
    },
    "required": ["summary", "claims", "gaps"],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "revise"]},
        "issues": _STRS,
    },
    "required": ["verdict", "issues"],
    "additionalProperties": False,
}
