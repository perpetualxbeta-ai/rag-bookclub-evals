"""Token prices. A price is {"input", "output", "source"} in USD per 1 million tokens.

An unknown price is None, never 0, so a missing entry cannot look like a free model.
"""

import json
from datetime import date
from pathlib import Path

PRICES_PATH = Path(__file__).resolve().parent / "prices.json"


def file_price(model: str, today: date | None = None, path: Path = PRICES_PATH) -> dict | None:
    """The price in prices.json that applies today."""
    entry = json.loads(path.read_text(encoding="utf-8")).get(model)
    if entry is None:
        return None
    today = (today or date.today()).isoformat()
    for period in entry if isinstance(entry, list) else [entry]:
        if today <= period.get("until", "9999"):
            return {"input": period["input"], "output": period["output"], "source": path.name}
    return None


def openrouter_price(model_id: str, catalogue: dict) -> dict | None:
    """The live OpenRouter price. A ':free' model gets the price of its paid twin, if it has one,
    so it can be compared with other models. What you were really charged is billed_usd."""
    paid = model_id.removesuffix(":free")
    listed = paid if paid in catalogue else model_id
    try:
        pricing = catalogue[listed]["pricing"]
        price = {"input": float(pricing["prompt"]) * 1e6, "output": float(pricing["completion"]) * 1e6}
    except (KeyError, TypeError, ValueError):
        return None
    if min(price.values()) < 0:  # routers such as openrouter/auto have no fixed price
        return None
    return {**{k: round(v, 6) for k, v in price.items()}, "source": f"OpenRouter, {listed}"}


def cost_usd(price: dict | None, input_tokens: int | None, output_tokens: int | None) -> float | None:
    """Tokens x price, or None when either is unknown."""
    if price is None:
        return None
    if not price["input"] and not price["output"]:
        return 0.0
    if input_tokens is None or output_tokens is None:
        return None
    return round((input_tokens * price["input"] + output_tokens * price["output"]) / 1e6, 9)


def usd(amount: float | None) -> str:
    """Show dollars with enough digits for amounts far below a cent."""
    if amount is None:
        return "unknown"
    if amount == 0:
        return "$0"
    return f"${amount:.2f}" if amount >= 1 else f"${amount:.4f}" if amount >= 0.01 else f"${amount:.6f}"
