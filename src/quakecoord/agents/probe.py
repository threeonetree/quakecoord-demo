"""One-request live configuration/API/tool-call check; never prints credentials."""

import json

from pydantic import ValidationError

from quakecoord.agents.http_model import HTTPChatModel
from quakecoord.agents.llm_config import LLMSettings, MissingModelConfiguration
from quakecoord.agents.model import ChatModel, ModelError
from quakecoord.tools.commander import CommanderTools


def check_tool_call(model: ChatModel) -> None:
    """Request one read-only tool and validate its name and arguments."""
    specs = [t for t in CommanderTools.specifications() if t["function"]["name"] == "get_incidents"]
    reply = model.complete(
        [
            {
                "role": "user",
                "content": (
                    "Call get_incidents exactly once with empty arguments. Do not answer in text."
                ),
            }
        ],
        specs,
    )
    print("[PASS] API response")
    if len(reply.tool_calls) != 1 or reply.tool_calls[0].function.name != "get_incidents":
        raise ModelError("expected_tool_call_not_returned")
    try:
        arguments = json.loads(reply.tool_calls[0].function.arguments)
    except (ValueError, TypeError):
        raise ModelError("invalid_tool_arguments_json") from None
    if arguments != {}:
        raise ModelError("unexpected_tool_arguments")
    print("[PASS] Structured tool calling")


def main() -> int:
    """Use the existing environment, spend at most one request, report safe failures."""
    try:
        cfg = LLMSettings.from_env()
    except MissingModelConfiguration as error:
        print("[FAIL] Configuration:", str(error))
        return 1
    except ValidationError:
        print("[FAIL] invalid_llm_configuration")
        return 1
    cfg = cfg.model_copy(
        update={"max_retries": 0, "max_model_calls": 1, "max_completion_tokens": 256}
    )
    print("[PASS] Configuration loaded")
    client = HTTPChatModel(cfg)
    try:
        check_tool_call(client)
        usage = client.receipts[-1]
        print("Input tokens:", usage.input_tokens)
        print("Output tokens:", usage.output_tokens)
        return 0
    except ModelError as error:
        print("[FAIL]", str(error))
        if client.receipts and client.receipts[-1].provider_error_code:
            print("Provider code:", client.receipts[-1].provider_error_code)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
