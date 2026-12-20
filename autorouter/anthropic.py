"""Public Anthropic wire protocol. Only stateless Messages operations are routed."""

from dataclasses import dataclass

VERSIONS = ("2023-06-01", "2026-10-21")
CREATE = "/v1/messages"
COUNT = "/v1/messages/count_tokens"
PATHS = (CREATE, COUNT)


def error_body(status):
    kind = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        408: "timeout_error",
        413: "request_too_large",
        415: "invalid_request_error",
        422: "invalid_request_error",
        429: "rate_limit_error",
        503: "overloaded_error",
        504: "timeout_error",
        529: "overloaded_error",
    }.get(status, "api_error")
    return {
        "type": "error",
        "error": {
            "type": kind,
            "message": "Request rejected" if status < 500 else "Request failed",
        },
    }


def _tokens(value):
    return type(value) is int and 0 <= value < 2**63


def _message(obj):
    return (
        isinstance(obj, dict)
        and obj.get("type") == "message"
        and obj.get("role") == "assistant"
        and isinstance(obj.get("content"), list)
        and isinstance(obj.get("usage"), dict)
        and obj.get("error") is None
    )


def validate_response(obj, *, count):
    if not isinstance(obj, dict) or obj.get("error") is not None:
        raise ValueError("Invalid response")
    if count:
        if not _tokens(obj.get("input_tokens")) or obj["input_tokens"] == 0:
            raise ValueError("Invalid token count")
        return {"input_tokens": obj["input_tokens"]}
    if not _message(obj):
        raise ValueError("Invalid message")
    return obj


def token_usage(usage):
    return {
        "prompt_tokens": usage.get("input_tokens"),
        "completion_tokens": usage.get("output_tokens"),
    }


@dataclass
class StreamState:
    """Track only per-stream framing and cumulative counters, never block content."""

    started: bool = False
    open_block: int | None = None
    next_block: int = 0
    final_delta: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None

    def accept(self, name, obj):
        if not isinstance(obj, dict) or obj.get("error") is not None:
            raise ValueError("Invalid stream data")
        event = obj.get("type")
        if name and name != event:
            raise ValueError("Mismatched event name")
        if event == "ping":
            return event
        if not self.started:
            message = obj.get("message")
            if event != "message_start" or not _message(message):
                raise ValueError("Missing message_start")
            self.started = True
            usage = message["usage"]
        elif event == "content_block_start":
            index = obj.get("index")
            if (
                self.final_delta
                or self.open_block is not None
                or not _tokens(index)
                or index != self.next_block
                or not isinstance(obj.get("content_block"), dict)
            ):
                raise ValueError("Invalid block start")
            self.open_block = index
            self.next_block += 1
            return event
        elif event in ("content_block_delta", "content_block_stop"):
            index = obj.get("index")
            if not _tokens(index) or index != self.open_block:
                raise ValueError("Invalid block index")
            if event == "content_block_stop":
                self.open_block = None
            elif not isinstance(obj.get("delta"), dict):
                raise ValueError("Invalid block delta")
            return event
        elif event == "message_delta" and self.open_block is None:
            if not isinstance(obj.get("delta"), dict):
                raise ValueError("Missing message delta")
            self.final_delta = True
            usage = obj.get("usage", {})
        elif event == "message_stop" and self.final_delta:
            return event
        else:
            raise ValueError("Unexpected event")
        if not isinstance(usage, dict):
            raise ValueError("Invalid usage")
        if _tokens(usage.get("input_tokens")):
            self.input_tokens = usage["input_tokens"]
        if _tokens(usage.get("output_tokens")):
            self.output_tokens = usage["output_tokens"]
        return event


def model_info(alias):
    return {
        "type": "model",
        "id": alias,
        "display_name": alias,
        "lifecycle": "active",
        "created_at": "1970-01-01T00:00:00Z",
    }


def model_list(aliases, params):
    """Page through the router's public names without querying any provider."""
    if any(len(params.getlist(k)) != 1 for k in params) or set(params) - {
        "limit",
        "before_id",
        "after_id",
    }:
        raise ValueError("Invalid parameters")
    before = params.get("before_id")
    after = params.get("after_id")
    limit = int(params.get("limit", "20"))
    if not 1 <= limit <= 1000 or (before is not None and after is not None):
        raise ValueError("Invalid pagination")
    if before is not None:
        end = aliases.index(before)
        start = max(0, end - limit)
        more = start > 0
    else:
        start = aliases.index(after) + 1 if after is not None else 0
        end = start + limit
        more = end < len(aliases)
    page = aliases[start:end]
    return {
        "data": [model_info(alias) for alias in page],
        "has_more": more,
        "first_id": page[0] if page else None,
        "last_id": page[-1] if page else None,
    }
