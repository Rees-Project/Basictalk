"""Token usage and cost calculation.

Standard library only. A Usage holds four token groups that never overlap:
uncached input, cache read, cache write (by TTL) and output. Output includes
thinking tokens. The converters take plain numbers from each provider and
return a Usage. calc_cost turns a Usage and a ModelSpec into a Decimal cost.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from app.core.registry import ModelSpec

CACHE_WRITE_TTLS = ("5m", "1h", "30m", "12h")
_BATCH_FACTOR = Decimal("0.5")
_PER_MILLION = Decimal(1_000_000)


def _count(name: str, value: object) -> int:
    """Return value as an int. Reject bool, floats, text and negative numbers."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def _opt(value: object) -> int:
    """Return 0 for None, otherwise the checked count. Vendor SDKs use None for absent fields."""
    return 0 if value is None else _count("token count", value)


@dataclass(frozen=True)
class Usage:
    """Token counts for one request. The four groups never overlap."""

    uncached_input: int = 0
    cache_read: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0
    cache_write_30m: int = 0
    cache_write_12h: int = 0
    output: int = 0

    def __post_init__(self) -> None:
        for name in ("uncached_input", "cache_read", "cache_write_5m", "cache_write_1h",
                     "cache_write_30m", "cache_write_12h", "output"):
            _count(name, getattr(self, name))

    @property
    def cache_write(self) -> dict[str, int]:
        """Return the cache write counts keyed by TTL name."""
        return {
            "5m": self.cache_write_5m,
            "1h": self.cache_write_1h,
            "30m": self.cache_write_30m,
            "12h": self.cache_write_12h,
        }

    @property
    def prompt_tokens(self) -> int:
        """Return the total prompt size: uncached input, cache read and cache write."""
        return self.uncached_input + self.cache_read + sum(self.cache_write.values())


def _cache_writes(writes: Mapping[str, int] | None) -> dict[str, int]:
    """Check a TTL-keyed cache write map and return the four fixed fields."""
    out = {ttl: 0 for ttl in CACHE_WRITE_TTLS}
    for ttl, value in (writes or {}).items():
        if ttl not in out:
            raise ValueError(f"unknown cache write TTL {ttl!r}, use one of {CACHE_WRITE_TTLS}")
        out[ttl] = _opt(value)
    return out


def _build(uncached: int, cache_read: int, writes: dict[str, int], output: int) -> Usage:
    return Usage(
        uncached_input=uncached,
        cache_read=cache_read,
        cache_write_5m=writes["5m"],
        cache_write_1h=writes["1h"],
        cache_write_30m=writes["30m"],
        cache_write_12h=writes["12h"],
        output=output,
    )


def claude_usage(input_tokens: int | None, output_tokens: int | None,
                 cache_read_tokens: int | None = None,
                 cache_writes: Mapping[str, int] | None = None) -> Usage:
    """Convert Claude fields. input_tokens already excludes cache tokens. Output includes thinking."""
    return _build(_opt(input_tokens), _opt(cache_read_tokens), _cache_writes(cache_writes),
                  _opt(output_tokens))


def openai_usage(input_tokens: int | None, output_tokens: int | None,
                 cached_tokens: int | None = None,
                 cache_writes: Mapping[str, int] | None = None) -> Usage:
    """Convert OpenAI fields. input_tokens includes cached tokens and cache writes.

    Output already includes reasoning tokens, so reasoning is not added again.
    """
    writes = _cache_writes(cache_writes)
    total_in = _opt(input_tokens)
    cached = _opt(cached_tokens)
    uncached = total_in - cached - sum(writes.values())
    if uncached < 0:
        raise ValueError(
            f"openai input_tokens {total_in} is less than cached {cached} plus cache writes"
        )
    return _build(uncached, cached, writes, _opt(output_tokens))


def gemini_usage(prompt_tokens: int | None, cached_tokens: int | None,
                 candidates_tokens: int | None, thoughts_tokens: int | None = None) -> Usage:
    """Convert Gemini fields. prompt includes cached. Output is candidates plus thoughts."""
    total_in = _opt(prompt_tokens)
    cached = _opt(cached_tokens)
    uncached = total_in - cached
    if uncached < 0:
        raise ValueError(f"gemini prompt_tokens {total_in} is less than cached {cached}")
    output = _opt(candidates_tokens) + _opt(thoughts_tokens)
    return _build(uncached, cached, _cache_writes(None), output)


def local_usage(input_tokens: int | None, output_tokens: int | None) -> Usage:
    """Convert local server fields. Local models have no cache and cost zero."""
    return _build(_opt(input_tokens), 0, _cache_writes(None), _opt(output_tokens))


def calc_cost(model: ModelSpec, usage: Usage, batch: bool = False) -> Decimal | None:
    """Return the cost in USD as a Decimal, or None when a needed price is unknown.

    Local models cost zero. The price tier is chosen by total prompt tokens.
    A group with zero tokens needs no price. Batch halves every token price.
    """
    if model.provider == "local":
        return Decimal("0")
    prices = model.price_for(usage.prompt_tokens)
    groups: list[tuple[int, object]] = [
        (usage.uncached_input, prices.input_per_mtok),
        (usage.cache_read, prices.cache_read_per_mtok),
        (usage.output, prices.output_per_mtok),
    ]
    for ttl, count in usage.cache_write.items():
        groups.append((count, prices.cache_write_per_mtok.get(ttl)))

    total = Decimal("0")
    for count, price in groups:
        if count == 0:
            continue
        if price is None:
            return None
        total += Decimal(count) * Decimal(str(price)) / _PER_MILLION
    if batch:
        total = total * _BATCH_FACTOR
    return total
