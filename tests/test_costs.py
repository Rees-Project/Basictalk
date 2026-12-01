"""Tests for app.core.costs. Prices are inline fixtures, so models.json edits cannot break them.

Expected values are calculated by hand: tokens * price / 1,000,000, then summed.
"""
from __future__ import annotations

import json
from decimal import Decimal

import pytest

from app.core.costs import (
    Usage,
    calc_cost,
    claude_usage,
    gemini_usage,
    local_usage,
    openai_usage,
)
from app.core.registry import parse_registry

_TIER_HAIKU = {
    "above_input_tokens": 100000,
    "input_per_mtok": 0.5,
    "output_per_mtok": 2.5,
    "cache_read_per_mtok": 0.05,
    "cache_write_per_mtok": {"5m": 0.625, "1h": 1.0, "30m": 0.75, "12h": 1.25},
}
_TIER_GPT = {
    "above_input_tokens": 272000,
    "input_per_mtok": 4.0,
    "output_per_mtok": 15.0,
    "cache_read_per_mtok": 0.2,
    "cache_write_per_mtok": {},
}


def _model(provider, model_id, **overrides):
    base = {
        "provider": provider,
        "id": model_id,
        "label": model_id,
        "input_per_mtok": 1.0,
        "output_per_mtok": 2.0,
        "cache_read_per_mtok": 0.1,
        "cache_write_per_mtok": {"5m": 1.25, "1h": 2.0, "30m": 1.5, "12h": 2.5},
        "price_tiers": [],
        "efforts": ["low"],
        "default_effort": "low",
        "thinking_always_on": True,
    }
    base.update(overrides)
    return base


@pytest.fixture(scope="module")
def reg():
    models = [
        _model("anthropic", "haiku-test", input_per_mtok=0.1, output_per_mtok=0.5,
               cache_read_per_mtok=0.01,
               cache_write_per_mtok={"5m": 0.125, "1h": 0.2, "30m": 0.15, "12h": 0.25},
               price_tiers=[_TIER_HAIKU]),
        _model("openai", "gpt-test", input_per_mtok=2.0, output_per_mtok=10.0,
               cache_read_per_mtok=0.1, cache_write_per_mtok={}, price_tiers=[_TIER_GPT]),
        _model("google", "gem-test", input_per_mtok=3.0, output_per_mtok=None,
               cache_read_per_mtok=0.15, cache_write_per_mtok={"5m": 1.0}),
        _model("local", "llama-test", input_per_mtok=None, output_per_mtok=None,
               cache_read_per_mtok=None, cache_write_per_mtok={},
               base_url="http://localhost:11434/v1", efforts=["low"],
               default_effort="low", thinking_always_on=True),
    ]
    doc = {"models": models}
    return parse_registry(json.dumps(doc), source="test")


# --- Usage checks ---------------------------------------------------------

def test_usage_defaults_are_zero_and_prompt_is_sum_of_input_groups():
    u = Usage(uncached_input=10, cache_read=20, cache_write_5m=3, cache_write_12h=4, output=99)
    assert u.prompt_tokens == 37
    assert u.cache_write == {"5m": 3, "1h": 0, "30m": 0, "12h": 4}
    assert Usage().prompt_tokens == 0


@pytest.mark.parametrize("field", ["uncached_input", "cache_read", "cache_write_1h", "output"])
def test_usage_rejects_negative(field):
    with pytest.raises(ValueError):
        Usage(**{field: -1})


@pytest.mark.parametrize("bad", [True, 1.5, "3", None])
def test_usage_rejects_non_int(bad):
    with pytest.raises(ValueError):
        Usage(output=bad)


# --- Converters -----------------------------------------------------------

def test_claude_input_excludes_cache_and_output_includes_thinking():
    u = claude_usage(500, 80, cache_read_tokens=300, cache_writes={"5m": 100, "1h": 50})
    assert u == Usage(uncached_input=500, cache_read=300, cache_write_5m=100,
                      cache_write_1h=50, output=80)
    assert u.prompt_tokens == 950


def test_openai_subtracts_cached_and_writes_and_does_not_add_reasoning():
    u = openai_usage(1000, 80, cached_tokens=300, cache_writes={"5m": 100})
    assert u == Usage(uncached_input=600, cache_read=300, cache_write_5m=100, output=80)
    # Output already holds the reasoning tokens. The total prompt equals the input count.
    assert u.prompt_tokens == 1000


def test_openai_negative_uncached_raises():
    with pytest.raises(ValueError):
        openai_usage(100, 0, cached_tokens=300)
    with pytest.raises(ValueError):
        openai_usage(100, 0, cached_tokens=60, cache_writes={"5m": 50})


def test_gemini_prompt_includes_cached_and_output_is_candidates_plus_thoughts():
    u = gemini_usage(1000, 400, 50, 30)
    assert u == Usage(uncached_input=600, cache_read=400, output=80)
    assert u.prompt_tokens == 1000


def test_gemini_negative_uncached_raises():
    with pytest.raises(ValueError):
        gemini_usage(10, 20, 0, 0)


def test_none_counts_become_zero():
    assert claude_usage(None, None) == Usage()
    assert openai_usage(None, None, None) == Usage()
    assert gemini_usage(None, None, None, None) == Usage()
    assert local_usage(None, 5) == Usage(output=5)


def test_local_usage_is_plain_input_and_output():
    assert local_usage(10, 20) == Usage(uncached_input=10, output=20)


def test_unknown_ttl_raises():
    with pytest.raises(ValueError):
        claude_usage(1, 1, cache_writes={"2h": 1})


# --- calc_cost: hand-calculated literals ----------------------------------

def test_normal_cost(reg):
    # 1000 * 0.1 / 1e6 + 2000 * 0.5 / 1e6 = 0.0001 + 0.001
    cost = calc_cost(reg.get("anthropic", "haiku-test"), Usage(uncached_input=1000, output=2000))
    assert cost == Decimal("0.0011")


@pytest.mark.parametrize("usage, expected", [
    (Usage(cache_read=50000), "0.0005"),        # 50000 * 0.01 / 1e6
    (Usage(cache_write_5m=10000), "0.00125"),   # 10000 * 0.125 / 1e6
    (Usage(cache_write_1h=10000), "0.002"),     # 10000 * 0.2 / 1e6
    (Usage(cache_write_30m=10000), "0.0015"),   # 10000 * 0.15 / 1e6
    (Usage(cache_write_12h=10000), "0.0025"),   # 10000 * 0.25 / 1e6
])
def test_each_cache_type_cost(reg, usage, expected):
    assert calc_cost(reg.get("anthropic", "haiku-test"), usage) == Decimal(expected)


def test_all_groups_mixed_cost(reg):
    # 1000 + 200 + 625 + 1000 + 750 + 1250 + 500 = 5325 (units of 1e-6 USD)
    usage = Usage(uncached_input=10000, cache_read=20000, cache_write_5m=5000,
                  cache_write_1h=5000, cache_write_30m=5000, cache_write_12h=5000, output=1000)
    assert calc_cost(reg.get("anthropic", "haiku-test"), usage) == Decimal("0.005325")


def test_haiku_tier_at_100000_uses_base_price(reg):
    # 100000 * 0.1 / 1e6 + 1000 * 0.5 / 1e6 = 0.01 + 0.0005
    usage = Usage(uncached_input=100000, output=1000)
    assert calc_cost(reg.get("anthropic", "haiku-test"), usage) == Decimal("0.0105")


def test_haiku_tier_at_100001_uses_tier_price(reg):
    # 100001 * 0.5 / 1e6 + 1000 * 2.5 / 1e6 = 0.0500005 + 0.0025
    usage = Usage(uncached_input=100001, output=1000)
    assert calc_cost(reg.get("anthropic", "haiku-test"), usage) == Decimal("0.0525005")


def test_tier_counts_cache_tokens_in_prompt_total(reg):
    # Uncached 60000 + read 40001 = 100001 prompt tokens, so the tier applies.
    # 60000 * 0.5 / 1e6 + 40001 * 0.05 / 1e6 + 0 = 0.03 + 0.00200005
    usage = Usage(uncached_input=60000, cache_read=40001)
    assert calc_cost(reg.get("anthropic", "haiku-test"), usage) == Decimal("0.03200005")


def test_openai_tier_at_272000_uses_base_price(reg):
    # 272000 * 2.0 / 1e6 = 0.544
    cost = calc_cost(reg.get("openai", "gpt-test"), Usage(uncached_input=272000))
    assert cost == Decimal("0.544")


def test_openai_tier_at_272001_uses_tier_price(reg):
    # 272001 * 4.0 / 1e6 = 1.088004
    cost = calc_cost(reg.get("openai", "gpt-test"), Usage(uncached_input=272001))
    assert cost == Decimal("1.088004")


def test_openai_tier_counts_cached_tokens(reg):
    # Converter: input 272001, cached 1 -> uncached 272000, read 1. Prompt 272001 -> tier.
    # 272000 * 4 / 1e6 + 1 * 0.2 / 1e6 = 1.088 + 0.0000002
    usage = openai_usage(272001, 0, cached_tokens=1)
    assert calc_cost(reg.get("openai", "gpt-test"), usage) == Decimal("1.0880002")


def test_batch_halves_every_token_price(reg):
    usage = Usage(uncached_input=1000, output=2000)
    assert calc_cost(reg.get("anthropic", "haiku-test"), usage, batch=True) == Decimal("0.00055")


def test_local_model_costs_zero_even_with_null_prices(reg):
    cost = calc_cost(reg.get("local", "llama-test"), local_usage(10**6, 10**6))
    assert cost == Decimal("0")


def test_zero_usage_costs_zero_even_with_unknown_prices(reg):
    assert calc_cost(reg.get("google", "gem-test"), Usage()) == Decimal("0")


def test_unknown_output_price_returns_none_not_zero(reg):
    assert calc_cost(reg.get("google", "gem-test"), Usage(output=1)) is None


def test_unknown_price_returns_none_in_batch_too(reg):
    assert calc_cost(reg.get("google", "gem-test"), Usage(output=1), batch=True) is None


def test_missing_ttl_price_returns_none(reg):
    # gem-test has only a 5m write price.
    assert calc_cost(reg.get("google", "gem-test"), Usage(cache_write_1h=5)) is None
    assert calc_cost(reg.get("google", "gem-test"), Usage(cache_write_5m=5)) == Decimal("0.000005")


def test_unknown_tier_price_returns_none(reg):
    # OpenAI tier above 272000 has no cache write price. A cache write above the tier returns None.
    assert calc_cost(reg.get("openai", "gpt-test"),
                     Usage(uncached_input=272001, cache_write_5m=1)) is None


# --- Prompt caching: hand calculations with two Claude models -----------------
# Prices are copied from app/models.json. Prompt caching pricing: vendor page
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching (Pricing).

_SONNET_DOC = {
    "provider": "anthropic", "id": "sonnet-cache", "label": "Sonnet", "efforts": ["off", "high"],
    "default_effort": "high", "off": {"thinking": {"type": "between_tools"}},
    "thinking_always_on": False,
    "input_per_mtok": 2.0, "output_per_mtok": 10.0, "cache_read_per_mtok": 0.10,
    "cache_write_per_mtok": {"5m": 2.50, "1h": 4.0}, "price_tiers": [],
}
_HAIKU_CACHE_DOC = {
    "provider": "anthropic", "id": "haiku-cache", "label": "Haiku", "efforts": ["off", "high"],
    "default_effort": "high", "off": {"thinking": {"type": "disabled"}},
    "thinking_always_on": False,
    "input_per_mtok": 0.1, "output_per_mtok": 0.5, "cache_read_per_mtok": 0.01,
    "cache_write_per_mtok": {"5m": 0.125, "1h": 0.2},
    "price_tiers": [{
        "above_input_tokens": 100000, "input_per_mtok": 0.5, "output_per_mtok": 2.5,
        "cache_read_per_mtok": 0.05, "cache_write_per_mtok": {"5m": 0.625, "1h": 1.0},
    }],
}


@pytest.fixture
def cache_reg():
    return parse_registry(json.dumps({"models": [_SONNET_DOC, _HAIKU_CACHE_DOC]}), "cache.json")


def test_claude_cache_usage_split_is_priced_per_ttl(cache_reg):
    # Sonnet, prompt 24500 tokens. The 5m and 1h writes are separate groups.
    usage = claude_usage(1000, 400, 20000, {"5m": 3000, "1h": 500})
    assert usage == Usage(uncached_input=1000, cache_read=20000, cache_write_5m=3000,
                          cache_write_1h=500, output=400)
    # 1000 * 2 / 1e6        = 0.002     (uncached input)
    # 20000 * 0.10 / 1e6    = 0.002     (cache read)
    # 3000 * 2.50 / 1e6     = 0.0075    (5m write)
    # 500 * 4.0 / 1e6       = 0.002     (1h write)
    # 400 * 10 / 1e6        = 0.004     (output)
    # total                 = 0.0175
    assert calc_cost(cache_reg.get("anthropic", "sonnet-cache"), usage) == Decimal("0.0175")


def test_haiku_cache_usage_split_is_priced_per_ttl(cache_reg):
    usage = Usage(uncached_input=1000, cache_read=20000, cache_write_5m=3000,
                  cache_write_1h=500, output=400)
    # 1000 * 0.1 / 1e6     = 0.0001
    # 20000 * 0.01 / 1e6   = 0.0002
    # 3000 * 0.125 / 1e6   = 0.000375
    # 500 * 0.2 / 1e6      = 0.0001
    # 400 * 0.5 / 1e6      = 0.0002
    # total                = 0.000975
    assert calc_cost(cache_reg.get("anthropic", "haiku-cache"), usage) == Decimal("0.000975")


@pytest.mark.parametrize("model_id, usage, expected", [
    ("sonnet-cache", Usage(cache_write_5m=1000), "0.0025"),    # 1000 * 2.50 / 1e6
    ("sonnet-cache", Usage(cache_write_1h=1000), "0.004"),     # 1000 * 4.0 / 1e6
    ("sonnet-cache", Usage(cache_read=1000), "0.0001"),        # 1000 * 0.10 / 1e6
    ("haiku-cache", Usage(cache_write_5m=1000), "0.000125"),   # 1000 * 0.125 / 1e6
    ("haiku-cache", Usage(cache_write_1h=1000), "0.0002"),     # 1000 * 0.2 / 1e6
    ("haiku-cache", Usage(cache_read=1000), "0.00001"),        # 1000 * 0.01 / 1e6
])
def test_single_cache_group_costs_per_ttl(cache_reg, model_id, usage, expected):
    assert calc_cost(cache_reg.get("anthropic", model_id), usage) == Decimal(expected)


def test_haiku_above_100k_prompt_uses_tier_prices_for_cache(cache_reg):
    # Prompt 50000 + 60000 + 5000 + 5000 = 120000 tokens, above 100000: tier prices.
    usage = Usage(uncached_input=50000, cache_read=60000, cache_write_5m=5000,
                  cache_write_1h=5000, output=1000)
    # 50000 * 0.5 / 1e6    = 0.025
    # 60000 * 0.05 / 1e6   = 0.003
    # 5000 * 0.625 / 1e6   = 0.003125
    # 5000 * 1.0 / 1e6     = 0.005
    # 1000 * 2.5 / 1e6     = 0.0025
    # total                = 0.038625
    assert calc_cost(cache_reg.get("anthropic", "haiku-cache"), usage) == Decimal("0.038625")


def test_cache_groups_add_to_prompt_tokens_for_tier_choice(cache_reg):
    # Uncached 50000 alone is below 100000. Cache read and writes raise it above the limit.
    usage = Usage(uncached_input=50000, cache_read=50001)
    assert usage.prompt_tokens == 100001
    # 50000 * 0.5 / 1e6 + 50001 * 0.05 / 1e6 = 0.025 + 0.00250005 = 0.02750005
    assert calc_cost(cache_reg.get("anthropic", "haiku-cache"), usage) == Decimal("0.02750005")
