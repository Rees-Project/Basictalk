"""Typed, validated model registry loaded from models.json.

Standard library only. Every validation error names the file, the model
and the field. A model or price change needs no code change.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from app.core.paths import models_file

PROVIDERS = frozenset({"anthropic", "openai", "google", "local"})
KNOWN_EFFORTS = frozenset({"off", "low", "medium", "high", "xhigh", "max"})

_PRICE_KEYS = ("input_per_mtok", "output_per_mtok", "cache_read_per_mtok", "cache_write_per_mtok")
_MODEL_REQUIRED = frozenset({
    "provider", "id", "label", *_PRICE_KEYS, "price_tiers",
    "efforts", "default_effort", "thinking_always_on",
})
_MODEL_OPTIONAL = frozenset({"base_url", "off", "vision", "pdf"})
_TIER_REQUIRED = frozenset({"above_input_tokens", *_PRICE_KEYS})
_ENDPOINT_REQUIRED = frozenset({"name", "base_url", "api_key"})
# Fixed placeholders that local servers ignore. Real keys never go in this file.
LOCAL_API_KEY_PLACEHOLDERS = frozenset({"ollama", "local"})


class RegistryError(ValueError):
    """models.json is missing, damaged or invalid. The message names file, model and field."""


class UnknownModelError(LookupError):
    """No model has the requested provider and id."""


@dataclass(frozen=True)
class Prices:
    """USD per million tokens. None means unknown. cache_write is keyed by TTL name."""

    input_per_mtok: float | None
    output_per_mtok: float | None
    cache_read_per_mtok: float | None
    cache_write_per_mtok: dict[str, float | None]


@dataclass(frozen=True)
class PriceTier:
    """A price set that applies to prompts above above_input_tokens."""

    above_input_tokens: int
    prices: Prices


@dataclass(frozen=True)
class LocalEndpoint:
    name: str
    base_url: str
    api_key: str  # placeholder: "ollama" or "local"


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    id: str
    label: str
    prices: Prices
    price_tiers: tuple[PriceTier, ...]
    efforts: tuple[str, ...]
    default_effort: str | None
    # Exact request fragment that turns thinking off, or None when no off rule exists.
    off_request: dict[str, Any] | None
    thinking_always_on: bool
    base_url: str | None
    # Vendor facts from models.json. A missing flag means False: the app sends no such file.
    vision: bool = False
    pdf: bool = False

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.id}"

    def price_for(self, prompt_tokens: int) -> Prices:
        """Return the price set for a prompt of prompt_tokens tokens.

        A tier applies only when prompt_tokens is strictly greater than its limit.
        """
        if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int) or prompt_tokens < 0:
            raise ValueError("prompt_tokens must be a whole number, zero or more")
        chosen = self.prices
        for tier in self.price_tiers:  # sorted ascending, so the highest matching tier wins
            if prompt_tokens > tier.above_input_tokens:
                chosen = tier.prices
        return chosen


@dataclass
class Registry:
    source: str
    models: tuple[ModelSpec, ...]
    local_endpoints: tuple[LocalEndpoint, ...] = ()
    _index: dict[tuple[str, str], ModelSpec] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        self._index = {(m.provider, m.id): m for m in self.models}

    def get(self, provider: str, model_id: str) -> ModelSpec:
        """Return the model with this provider and id, or raise UnknownModelError."""
        try:
            return self._index[(provider, model_id)]
        except KeyError:
            raise UnknownModelError(
                f"{self.source}: unknown model '{provider}/{model_id}'"
            ) from None


class _Reader:
    """Checks one model, or one endpoint, and names it in every error."""

    def __init__(self, source: str, label: str) -> None:
        self.source = source
        self.label = label

    def fail(self, path: str, problem: str) -> RegistryError:
        return RegistryError(
            f"{self.source}: model {self.label}: field '{path or '(root)'}': {problem}"
        )

    def mapping(self, value: Any, path: str, required: frozenset[str],
                optional: frozenset[str] = frozenset()) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise self.fail(path, "must be a JSON object")
        for key in sorted(required):
            if key not in value:
                raise self.fail(_join(path, key), "missing required field")
        allowed = required | optional
        for key in value:
            if key not in allowed:
                raise self.fail(_join(path, key), "unknown field")
        return value

    def text(self, value: Any, path: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise self.fail(path, "must be a non-empty string")
        return value

    def choice(self, value: Any, path: str, allowed: frozenset[str]) -> str:
        if not isinstance(value, str) or value not in allowed:
            raise self.fail(path, f"must be one of {sorted(allowed)}, got {value!r}")
        return value

    def flag(self, value: Any, path: str) -> bool:
        if not isinstance(value, bool):
            raise self.fail(path, "must be true or false")
        return value

    def price(self, value: Any, path: str) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise self.fail(path, "must be a number or null")
        if not math.isfinite(value):
            raise self.fail(path, "must be a finite number")
        if value < 0:
            raise self.fail(path, "must not be negative")
        return float(value)

    def whole_number(self, value: Any, path: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise self.fail(path, "must be a positive whole number")
        return value

    def url(self, value: Any, path: str) -> str:
        text = self.text(value, path)
        if any(ch.isspace() for ch in text):
            raise self.fail(path, "must not contain spaces")
        try:
            parts = urlsplit(text)
            _ = parts.port  # raises ValueError for a bad port
        except ValueError:
            raise self.fail(path, "is not a valid URL") from None
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise self.fail(path, "must be an http or https URL with a host")
        return text

    def prices(self, obj: dict[str, Any], prefix: str) -> Prices:
        cache_path = _join(prefix, "cache_write_per_mtok")
        cache_raw = obj["cache_write_per_mtok"]
        if not isinstance(cache_raw, dict):
            raise self.fail(cache_path, "must be a JSON object of TTL name to price")
        cache = {str(ttl): self.price(val, f"{cache_path}.{ttl}") for ttl, val in cache_raw.items()}
        return Prices(
            input_per_mtok=self.price(obj["input_per_mtok"], _join(prefix, "input_per_mtok")),
            output_per_mtok=self.price(obj["output_per_mtok"], _join(prefix, "output_per_mtok")),
            cache_read_per_mtok=self.price(obj["cache_read_per_mtok"], _join(prefix, "cache_read_per_mtok")),
            cache_write_per_mtok=cache,
        )

    def tiers(self, value: Any) -> tuple[PriceTier, ...]:
        if not isinstance(value, list):
            raise self.fail("price_tiers", "must be a JSON array")
        tiers: list[PriceTier] = []
        for i, raw in enumerate(value):
            path = f"price_tiers[{i}]"
            item = self.mapping(raw, path, _TIER_REQUIRED)
            limit = self.whole_number(item["above_input_tokens"], _join(path, "above_input_tokens"))
            tiers.append(PriceTier(limit, self.prices(item, path)))
        tiers.sort(key=lambda t: t.above_input_tokens)
        for before, after in zip(tiers, tiers[1:]):
            if before.above_input_tokens == after.above_input_tokens:
                raise self.fail("price_tiers", f"duplicate above_input_tokens {after.above_input_tokens}")
        return tuple(tiers)

    def efforts(self, value: Any) -> tuple[str, ...]:
        if not isinstance(value, list):
            raise self.fail("efforts", "must be a JSON array of strings")
        out: list[str] = []
        for i, item in enumerate(value):
            path = f"efforts[{i}]"
            if not isinstance(item, str):
                raise self.fail(path, "must be a string")
            if item not in KNOWN_EFFORTS:
                raise self.fail(path, f"unknown effort {item!r}")
            if item in out:
                raise self.fail(path, f"duplicate effort {item!r}")
            out.append(item)
        return tuple(out)

    def default_effort(self, value: Any, efforts: tuple[str, ...]) -> str:
        if not efforts:
            raise self.fail("efforts", "must not be empty")
        if not isinstance(value, str) or value not in efforts:
            raise self.fail("default_effort", f"must be one of efforts, got {value!r}")
        return value

    def api_key(self, value: Any, path: str) -> str:
        if not isinstance(value, str) or value not in LOCAL_API_KEY_PLACEHOLDERS:
            # Never print the value: it may be a real key typed in by mistake.
            raise self.fail(path, "must be the placeholder 'ollama' or 'local', not a real key")
        return value

    def off_rule(self, value: Any) -> dict[str, Any] | None:
        """Return the exact request fragment for off, or None when there is no off rule.

        An empty object {} is a valid off rule: send no thinking field.
        """
        if value is None:
            return None
        if not isinstance(value, dict):
            raise self.fail("off", "must be a JSON object")
        if not value:
            return {}
        if len(value) != 1:
            raise self.fail("off", "must have exactly one key: 'thinking' or 'effort', or be {}")
        key = next(iter(value))
        if key == "thinking":
            thinking = value["thinking"]
            if not isinstance(thinking, dict):
                raise self.fail("off.thinking", "must be a JSON object")
            if "display" in thinking:
                raise self.fail("off.thinking.display", "must not be sent with off")
            if set(thinking) != {"type"}:
                raise self.fail("off.thinking", "must contain only the key 'type'")
            return {"thinking": {"type": self.text(thinking["type"], "off.thinking.type")}}
        if key == "effort":
            return {"effort": self.text(value["effort"], "off.effort")}
        raise self.fail("off", f"unknown key {key!r}, use 'thinking' or 'effort'")


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _model_label(raw: Any, index: int) -> str:
    if isinstance(raw, dict) and isinstance(raw.get("provider"), str) and isinstance(raw.get("id"), str):
        return f"'{raw['provider']}/{raw['id']}'"
    return f"#{index}"


def _parse_model(raw: Any, index: int, source: str) -> ModelSpec:
    r = _Reader(source, _model_label(raw, index))
    obj = r.mapping(raw, "", _MODEL_REQUIRED, _MODEL_OPTIONAL)
    provider = r.choice(obj["provider"], "provider", PROVIDERS)
    model_id = r.text(obj["id"], "id")
    r.label = f"'{provider}/{model_id}'"
    label = r.text(obj["label"], "label")

    if provider == "local":
        base_url = r.url(obj.get("base_url"), "base_url") if "base_url" in obj else None
        if base_url is None:
            raise r.fail("base_url", "is required for a local model")
    elif "base_url" in obj:
        raise r.fail("base_url", "is only allowed for a local model")
    else:
        base_url = None

    prices = r.prices(obj, "")
    tiers = r.tiers(obj["price_tiers"])
    efforts = r.efforts(obj["efforts"])
    default_effort = r.default_effort(obj["default_effort"], efforts)
    off_request = r.off_rule(obj.get("off"))

    if ("off" in efforts) != (off_request is not None):
        if off_request is None:
            raise r.fail("off", "efforts contains 'off' but no off rule is given")
        raise r.fail("off", "an off rule is given but efforts does not contain 'off'")

    thinking_always_on = r.flag(obj["thinking_always_on"], "thinking_always_on")
    expected = off_request is None
    if thinking_always_on != expected:
        state = "no off rule" if expected else "an off rule"
        raise r.fail("thinking_always_on", f"must be {str(expected).lower()} because there is {state}")
    vision = r.flag(obj.get("vision", False), "vision")
    pdf = r.flag(obj.get("pdf", False), "pdf")

    return ModelSpec(
        provider=provider,
        id=model_id,
        label=label,
        prices=prices,
        price_tiers=tiers,
        efforts=efforts,
        default_effort=default_effort,
        off_request=off_request,
        thinking_always_on=thinking_always_on,
        base_url=base_url,
        vision=vision,
        pdf=pdf,
    )


def parse_registry(text: str, source: str = "models.json") -> Registry:
    """Parse and validate models.json text. source is the file name used in errors."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RegistryError(
            f"{source}: bad JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    top = _Reader(source, "(top level)")
    top.mapping(data, "", frozenset({"models"}), frozenset({"local_endpoints"}))

    endpoint_raw = data.get("local_endpoints", [])
    if not isinstance(endpoint_raw, list):
        raise top.fail("local_endpoints", "must be a JSON array")
    endpoints: list[LocalEndpoint] = []
    for i, raw in enumerate(endpoint_raw):
        r = _Reader(source, f"local endpoint #{i}")
        path = f"local_endpoints[{i}]"
        item = r.mapping(raw, path, _ENDPOINT_REQUIRED)
        endpoints.append(LocalEndpoint(
            name=r.text(item["name"], _join(path, "name")),
            base_url=r.url(item["base_url"], _join(path, "base_url")),
            api_key=r.api_key(item["api_key"], _join(path, "api_key")),
        ))

    if not isinstance(data["models"], list):
        raise top.fail("models", "must be a JSON array")

    specs: list[ModelSpec] = []
    seen: set[str] = set()
    for i, raw in enumerate(data["models"]):
        spec = _parse_model(raw, i, source)
        if spec.key in seen:
            raise RegistryError(
                f"{source}: model '{spec.key}': field 'id': duplicate provider and id"
            )
        seen.add(spec.key)
        specs.append(spec)

    return Registry(source=source, models=tuple(specs), local_endpoints=tuple(endpoints))


def load_registry(path: Path | str | None = None) -> Registry:
    """Load models.json. With no path, use paths.models_file() for this run mode."""
    file_path = Path(path) if path is not None else models_file()
    source = str(file_path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise RegistryError(f"{source}: file not found") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise RegistryError(f"{source}: cannot read file as UTF-8: {exc}") from exc
    return parse_registry(text, source)
