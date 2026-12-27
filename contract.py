
import json


CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence explaining the extraction.",
    },
    "customer_name": {
        "type": ["string", "null"],
    },
    "product": {
        "type": ["string", "null"],
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {
        "type": "boolean",
    },
    "amount_inr": {
        "type": ["number", "null"],
    },
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    contract_json = json.dumps(CONTRACT, indent=2)

    parts = [
        "Extract the requested fields from the customer message.",
        "Write only valid JSON following this contract:",
        contract_json,
    ]

    if feedback:
        parts.append(feedback)

    # Keep this as the final line. The mock model reads everything
    # after the last MESSAGE: marker as the customer's message.
    parts.append("MESSAGE: " + clean_for_prompt(text))

    return "\n".join(parts)


def parse(raw):
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse: response is not valid JSON") from exc

    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")

    return result


def check(result):
    problems = []

    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        value = result[key]
        expected = rule["type"]

        if isinstance(expected, list):
            valid = False

            for kind in expected:
                if kind == "null" and value is None:
                    valid = True
                elif kind == "string" and isinstance(value, str):
                    valid = True
                elif kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                    valid = True

            if not valid:
                problems.append(f"{key} must be one of {expected}")
                continue

        elif expected == "string":
            if not isinstance(value, str):
                problems.append(f"{key} must be a string")
                continue

        elif expected == "boolean":
            if not isinstance(value, bool):
                problems.append(f"{key} must be a boolean")
                continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(
                f"{key} must be one of {rule['allowed']}"
            )

        if key == "reasoning" and isinstance(value, str):
            sentence_count = sum(
                value.count(mark) for mark in ".!?"
            )
            if sentence_count != 1:
                problems.append(
                    "reasoning must contain exactly one sentence"
                )

    return problems
