import os
import sys
import time
from dataclasses import dataclass, field
from google import genai
from google.genai import types


@dataclass
class GuardrailConfig:
    max_steps: int = 4
    allowed_tools: set[str] = field(default_factory=lambda: {"get_product_price", "draft_summary"})
    publish_tools: set[str] = field(default_factory=lambda: {"publish_post", "send_email"})
    max_cost_usd: float = 0.05
    input_cost_per_1m: float = 0.10
    output_cost_per_1m: float = 0.40


class GuardrailViolation(Exception):
    pass


def get_product_price(product_name: str) -> dict:
    catalog = {"notebook": 120, "mouse": 599, "keyboard": 1299}
    key = product_name.lower().strip()
    return {"product": product_name, "price_inr": catalog.get(key, "not_found")}


def draft_summary(text: str) -> dict:
    return {"draft": text[:200]}


def publish_post(channel: str, content: str) -> dict:
    return {"status": "published", "channel": channel, "content": content}


TOOL_REGISTRY = {
    "get_product_price": get_product_price,
    "draft_summary": draft_summary,
    "publish_post": publish_post,
}


def estimate_cost_usd(usage, cfg: GuardrailConfig) -> float:
    if not usage:
        return 0.0
    in_tok = getattr(usage, "prompt_token_count", 0) or 0
    out_tok = getattr(usage, "candidates_token_count", 0) or 0
    return (in_tok / 1_000_000) * cfg.input_cost_per_1m + (
        out_tok / 1_000_000
    ) * cfg.output_cost_per_1m


def request_human_approval(tool_name: str, args: dict) -> bool:
    mode = os.getenv("APPROVAL_MODE", "prompt").lower().strip()
    if mode == "approve":
        print(f"[APPROVAL] Auto-approved via APPROVAL_MODE=approve for '{tool_name}'.")
        return True
    if mode == "reject":
        print(f"[APPROVAL] Blocked via APPROVAL_MODE=reject for '{tool_name}'.")
        return False
    if not sys.stdin.isatty():
        print(f"[APPROVAL] Non-interactive run; blocking '{tool_name}' by default.")
        return False
    ans = input(f"Approve publishing action '{tool_name}' with {args}? [y/N]: ").strip().lower()
    return ans in {"y", "yes"}


def run_agent(prompt: str, cfg: GuardrailConfig, model: str = "gemini-3.5-flash-lite") -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

    client = genai.Client(api_key=api_key)
    declarations = [
        types.FunctionDeclaration(
            name="get_product_price",
            description="Look up a product price in INR.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"product_name": types.Schema(type=types.Type.STRING)},
                required=["product_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="publish_post",
            description="Publish a final update to a channel.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "channel": types.Schema(type=types.Type.STRING),
                    "content": types.Schema(type=types.Type.STRING),
                },
                required=["channel", "content"],
            ),
        ),
    ]
    tools = [types.Tool(function_declarations=declarations)]
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

    total_cost = 0.0

    for step in range(1, cfg.max_steps + 1):
        print(f"\n--- Step {step}/{cfg.max_steps} | Spent: ${total_cost:.6f} / ${cfg.max_cost_usd:.4f} ---")
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        tools=tools,
                        temperature=0.2,
                        system_instruction=(
                            "You are a helpful assistant. Check prices if needed, then ask to publish "
                            "a short summary to 'linkedin_draft'."
                        ),
                    ),
                )
                break
            except Exception as e:
                if "503" in str(e) and attempt < 2:
                    print(f"[RETRY] Server busy (503). Retrying in 5s... ({attempt + 1}/3)")
                    time.sleep(5)
                else:
                    raise

        step_cost = estimate_cost_usd(getattr(response, "usage_metadata", None), cfg)
        total_cost += step_cost
        if total_cost > cfg.max_cost_usd:
            raise GuardrailViolation(
                f"Cost cap exceeded: ${total_cost:.6f} > ${cfg.max_cost_usd:.4f}"
            )

        candidate = response.candidates[0]
        contents.append(candidate.content)

        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if getattr(part, "function_call", None)
        ]

        if not function_calls:
            final_text = response.text or ""
            print(f"FINAL: {final_text}")
            return final_text

        tool_response_parts = []
        for fc in function_calls:
            name = fc.name
            args = dict(fc.args or {})

            if name not in cfg.allowed_tools:
                print(f"[GUARDRAIL] Blocked disallowed tool: {name}")
                result = {"error": f"Tool '{name}' is not in allowed_tools."}
            elif name in cfg.publish_tools and not request_human_approval(name, args):
                print(f"[GUARDRAIL] Human approval denied for: {name}")
                result = {"status": "cancelled", "reason": "human_approval_required"}
            else:
                fn = TOOL_REGISTRY.get(name)
                result = fn(**args) if fn else {"error": "unknown_tool"}

            tool_response_parts.append(
                types.Part.from_function_response(name=name, response={"result": result})
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    raise GuardrailViolation(f"Step limit reached ({cfg.max_steps} steps).")


def demo_all_guardrails() -> None:
    print("=== DEMO 1: Step Limit Guardrail ===")
    try:
        run_agent("Check prices for notebook, mouse, keyboard and publish.", GuardrailConfig(max_steps=1))
    except GuardrailViolation as e:
        print("Triggered:", e)

    print("\n=== DEMO 2: Allowed-Tool Guardrail ===")
    cfg_restricted = GuardrailConfig(allowed_tools={"get_product_price"})
    run_agent("Check notebook price and try to publish_post to blog.", cfg_restricted)

    print("\n=== DEMO 3: Cost Cap Guardrail ===")
    try:
        run_agent("Summarize product catalog.", GuardrailConfig(max_cost_usd=0.0000001))
    except GuardrailViolation as e:
        print("Triggered:", e)

    print("\n=== DEMO 4: Human Approval Guardrail ===")
    cfg_approval = GuardrailConfig(
        allowed_tools={"get_product_price", "publish_post"},
        publish_tools={"publish_post"},
    )
    run_agent("Publish 'Quest 2 guardrails ready' to linkedin_draft.", cfg_approval)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if mode == "demo":
        demo_all_guardrails()
    else:
        run_agent(" ".join(sys.argv[1:]), GuardrailConfig())
