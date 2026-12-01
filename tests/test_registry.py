"""Tests for app.core.registry. All data lives in temporary files."""
from __future__ import annotations

import copy
import json

import pytest

from app.core.registry import (
    RegistryError,
    UnknownModelError,
    load_registry,
    parse_registry,
)


def _model(**overrides):
    base = {
        "provider": "anthropic",
        "id": "m-one",
        "label": "M One",
        "input_per_mtok": 1.0,
        "output_per_mtok": 2.0,
        "cache_read_per_mtok": 0.1,
        "cache_write_per_mtok": {"5m": 1.25, "1h": 2.0},
        "price_tiers": [],
        "efforts": ["low", "high"],
        "default_effort": "low",
        "thinking_always_on": True,
    }
    base.update(overrides)
    return base


def _doc(*models, endpoints=None):
    doc = {"models": list(models)}
    if endpoints is not None:
        doc["local_endpoints"] = endpoints
    return doc


def _write(tmp_path, doc):
    path = tmp_path / "models.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _expect(tmp_path, doc, *fragments):
    """Assert that loading doc fails and the message names the file and each fragment."""
    path = _write(tmp_path, doc)
    with pytest.raises(RegistryError) as info:
        load_registry(path)
    message = str(info.value)
    assert str(path) in message
    for fragment in fragments:
        assert fragment in message, message
    return message


# ---------- the real models.json ----------

def test_real_models_json_loads():
    reg = load_registry()
    assert reg.source.endswith("models.json")
    keys = {m.key for m in reg.models}
    assert keys == {
        "anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5",
        "anthropic/claude-haiku-5-5", "anthropic/claude-fable-5-2",
        "openai/gpt-6.2-sol", "openai/gpt-6.2-astra", "openai/gpt-6-luna",
        "google/gemini-4-neon", "google/gemini-4-hydrogen", "local/gemma4",
    }
    assert [e.base_url for e in reg.local_endpoints] == [
        "http://localhost:11434/v1",
        "http://localhost:1234/v1",
        "http://localhost:9931/v1",
    ]
    assert reg.get("anthropic", "claude-sonnet-5-5").default_effort == "high"


def test_real_gemini_has_no_off_effort():
    reg = load_registry()
    for model_id in ("gemini-4-neon", "gemini-4-hydrogen"):
        assert "off" not in reg.get("google", model_id).efforts


# ---------- thinking rules ----------

@pytest.mark.parametrize("provider,model_id,off,always_on", [
    ("anthropic", "claude-sonnet-5-5", {"thinking": {"type": "between_tools"}}, False),
    ("anthropic", "claude-haiku-5-5", {"thinking": {"type": "disabled"}}, False),
    ("openai", "gpt-6-luna", {"effort": "none"}, False),
    ("anthropic", "claude-opus-5-5", None, True),
    ("anthropic", "claude-fable-5-2", None, True),
    ("openai", "gpt-6.2-sol", None, True),
    ("openai", "gpt-6.2-astra", None, True),
    ("google", "gemini-4-neon", None, True),
    ("google", "gemini-4-hydrogen", None, True),
    ("local", "gemma4", {}, False),
])
def test_thinking_rules_per_model(provider, model_id, off, always_on):
    spec = load_registry().get(provider, model_id)
    assert spec.off_request == off
    assert spec.thinking_always_on is always_on
    assert ("off" in spec.efforts) == (off is not None)


def test_off_rule_has_no_display_key():
    reg = load_registry()
    for provider, model_id in (("anthropic", "claude-sonnet-5-5"), ("anthropic", "claude-haiku-5-5")):
        assert "display" not in json.dumps(reg.get(provider, model_id).off_request)


def test_off_without_rule_fails(tmp_path):
    _expect(tmp_path, _doc(_model(efforts=["off", "low"], default_effort="low")),
            "anthropic/m-one", "field 'off'", "no off rule")


def test_off_rule_without_off_effort_fails(tmp_path):
    _expect(tmp_path, _doc(_model(off={"effort": "none"})),
            "anthropic/m-one", "field 'off'", "does not contain 'off'")


def test_thinking_always_on_disagrees_with_off_rule_fails(tmp_path):
    doc = _doc(_model(efforts=["off", "low"], default_effort="low",
                      off={"thinking": {"type": "disabled"}}, thinking_always_on=True))
    _expect(tmp_path, doc, "anthropic/m-one", "field 'thinking_always_on'", "must be false")


def test_thinking_always_on_false_without_off_fails(tmp_path):
    _expect(tmp_path, _doc(_model(thinking_always_on=False)),
            "anthropic/m-one", "field 'thinking_always_on'", "must be true")


def test_off_display_key_fails(tmp_path):
    doc = _doc(_model(efforts=["off", "low"], default_effort="low",
                      off={"thinking": {"type": "disabled", "display": "summarized"}},
                      thinking_always_on=False))
    _expect(tmp_path, doc, "anthropic/m-one", "off.thinking.display", "must not be sent with off")


def test_off_with_two_keys_fails(tmp_path):
    doc = _doc(_model(efforts=["off", "low"], default_effort="low",
                      off={"effort": "none", "thinking": {"type": "disabled"}},
                      thinking_always_on=False))
    _expect(tmp_path, doc, "anthropic/m-one", "field 'off'", "exactly one key")


# ---------- field validation ----------

@pytest.mark.parametrize("value", [-1.0, "1.0", True, [1.0]])
def test_bad_price_values_fail(tmp_path, value):
    _expect(tmp_path, _doc(_model(input_per_mtok=value)),
            "anthropic/m-one", "field 'input_per_mtok'")


def test_nan_price_fails(tmp_path):
    doc = _doc(_model(input_per_mtok=1.0))
    text = json.dumps(doc).replace('"input_per_mtok": 1.0', '"input_per_mtok": NaN')
    assert "NaN" in text
    path = tmp_path / "models.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RegistryError) as info:
        load_registry(path)
    assert str(path) in str(info.value)
    assert "anthropic/m-one" in str(info.value)
    assert "field 'input_per_mtok'" in str(info.value)
    assert "finite" in str(info.value)


def test_infinite_price_fails(tmp_path):
    doc = _doc(_model())
    text = json.dumps(doc).replace('"output_per_mtok": 2.0', '"output_per_mtok": Infinity')
    path = tmp_path / "models.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RegistryError, match="field 'output_per_mtok'"):
        load_registry(path)


def test_null_price_is_allowed(tmp_path):
    spec = parse_registry(json.dumps(_doc(_model(cache_read_per_mtok=None))), "t.json").models[0]
    assert spec.prices.cache_read_per_mtok is None


def test_bad_cache_write_price_names_ttl(tmp_path):
    _expect(tmp_path, _doc(_model(cache_write_per_mtok={"5m": -2})),
            "anthropic/m-one", "field 'cache_write_per_mtok.5m'")


def test_unknown_effort_fails(tmp_path):
    _expect(tmp_path, _doc(_model(efforts=["low", "turbo"])),
            "anthropic/m-one", "field 'efforts[1]'", "unknown effort 'turbo'")


def test_default_not_in_efforts_fails(tmp_path):
    _expect(tmp_path, _doc(_model(default_effort="max")),
            "anthropic/m-one", "field 'default_effort'", "one of efforts")


def test_empty_efforts_fails(tmp_path):
    _expect(tmp_path, _doc(_model(efforts=[], default_effort=None, thinking_always_on=True)),
            "anthropic/m-one", "field 'efforts'", "must not be empty")


def test_null_default_effort_fails(tmp_path):
    _expect(tmp_path, _doc(_model(default_effort=None)),
            "anthropic/m-one", "field 'default_effort'", "one of efforts")


def test_empty_off_rule_is_valid_and_differs_from_null():
    model = _model(efforts=["off", "low"], default_effort="low", off={}, thinking_always_on=False)
    spec = parse_registry(json.dumps(_doc(model)), "t.json").models[0]
    assert spec.off_request == {}
    assert spec.off_request is not None
    no_rule = parse_registry(json.dumps(_doc(_model())), "t.json").models[0]
    assert no_rule.off_request is None


def test_empty_off_rule_needs_off_effort(tmp_path):
    _expect(tmp_path, _doc(_model(off={})), "anthropic/m-one", "field 'off'", "does not contain 'off'")


def test_thinking_always_on_true_with_empty_off_rule_fails(tmp_path):
    doc = _doc(_model(efforts=["off"], default_effort="off", off={}, thinking_always_on=True))
    _expect(tmp_path, doc, "anthropic/m-one", "field 'thinking_always_on'", "must be false")


def test_gemma4_local_model_is_real_and_has_empty_off():
    gemma = load_registry().get("local", "gemma4")
    assert gemma.efforts == ("off",)
    assert gemma.default_effort == "off"
    assert gemma.off_request == {}
    assert gemma.thinking_always_on is False
    assert gemma.base_url == "http://localhost:11434/v1"


def test_local_endpoints_api_key_placeholders_in_real_file():
    keys = {e.name: e.api_key for e in load_registry().local_endpoints}
    assert keys == {
        "Local Ollama": "ollama",
        "Local llama.cpp / LM Studio": "local",
        "Local llama-server": "local",
    }


@pytest.mark.parametrize("key", ["ollama", "local"])
def test_placeholder_api_key_accepted(tmp_path, key):
    doc = _doc(endpoints=[{"name": "A", "base_url": "http://localhost:1234/v1", "api_key": key}])
    assert load_registry(_write(tmp_path, doc)).local_endpoints[0].api_key == key


def test_real_looking_api_key_rejected_without_echo(tmp_path):
    secret = "sk-test-DO-NOT-PRINT-12345"
    doc = _doc(endpoints=[{"name": "A", "base_url": "http://localhost:1234/v1", "api_key": secret}])
    path = _write(tmp_path, doc)
    with pytest.raises(RegistryError) as info:
        load_registry(path)
    message = str(info.value)
    assert secret not in message
    assert str(path) in message
    assert "local_endpoints[0].api_key" in message
    assert "placeholder" in message


def test_missing_endpoint_api_key_fails(tmp_path):
    _expect(tmp_path, _doc(endpoints=[{"name": "A", "base_url": "http://localhost:1234/v1"}]),
            "local endpoint #0", "field 'local_endpoints[0].api_key'", "missing required field")


def test_duplicate_provider_and_id_fails(tmp_path):
    _expect(tmp_path, _doc(_model(), _model(label="Other")),
            "anthropic/m-one", "duplicate")


def test_unknown_provider_fails(tmp_path):
    _expect(tmp_path, _doc(_model(provider="mistral")),
            "'mistral/m-one'", "field 'provider'")


def test_missing_field_fails(tmp_path):
    model = _model()
    del model["label"]
    _expect(tmp_path, _doc(model), "field 'label'", "missing required field")


def test_unknown_field_fails(tmp_path):
    _expect(tmp_path, _doc(_model(input_per_mtk=1.0)), "field 'input_per_mtk'", "unknown field")


def test_top_level_missing_models_fails(tmp_path):
    _expect(tmp_path, {"local_endpoints": []}, "field 'models'", "missing required field")


def test_models_not_list_fails(tmp_path):
    _expect(tmp_path, {"models": {}}, "field 'models'", "JSON array")


def test_bad_json_names_file(tmp_path):
    path = tmp_path / "models.json"
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(RegistryError) as info:
        load_registry(path)
    assert str(path) in str(info.value)
    assert "bad JSON" in str(info.value)


def test_damaged_bytes_fail(tmp_path):
    path = tmp_path / "models.json"
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(RegistryError, match="cannot read file as UTF-8"):
        load_registry(path)


def test_missing_file_fails(tmp_path):
    path = tmp_path / "absent.json"
    with pytest.raises(RegistryError, match="file not found"):
        load_registry(path)


# ---------- URLs and local models ----------

@pytest.mark.parametrize("url", ["localhost:11434/v1", "ftp://localhost/v1", "http://", "http://h:99x/v1", "http://a b/v1"])
def test_bad_url_fails(tmp_path, url):
    model = _model(provider="local", id="x", base_url=url, efforts=[], default_effort=None,
                   thinking_always_on=True)
    _expect(tmp_path, _doc(model), "local/x", "field 'base_url'")


def test_local_model_needs_base_url(tmp_path):
    model = _model(provider="local", id="x", efforts=[], default_effort=None, thinking_always_on=True)
    _expect(tmp_path, _doc(model), "local/x", "field 'base_url'", "required")


def test_cloud_model_rejects_base_url(tmp_path):
    _expect(tmp_path, _doc(_model(base_url="http://localhost:1234/v1")),
            "anthropic/m-one", "field 'base_url'", "only allowed for a local")


def test_bad_endpoint_url_fails(tmp_path):
    _expect(tmp_path, _doc(endpoints=[{"name": "x", "base_url": "nope", "api_key": "local"}]),
            "local endpoint #0", "field 'local_endpoints[0].base_url'")


def test_local_endpoints_load(tmp_path):
    path = _write(tmp_path, _doc(endpoints=[
        {"name": "A", "base_url": "http://localhost:9931/v1", "api_key": "local"}]))
    reg = load_registry(path)
    assert reg.local_endpoints[0].base_url == "http://localhost:9931/v1"
    assert reg.local_endpoints[0].api_key == "local"


# ---------- tiers ----------

def _tier(**overrides):
    tier = {
        "above_input_tokens": 100,
        "input_per_mtok": 5.0,
        "output_per_mtok": 6.0,
        "cache_read_per_mtok": 0.5,
        "cache_write_per_mtok": {"5m": 6.0},
    }
    tier.update(overrides)
    return tier


@pytest.mark.parametrize("limit", [0, -5, True, 1.5, "100"])
def test_bad_tier_limit_fails(tmp_path, limit):
    _expect(tmp_path, _doc(_model(price_tiers=[_tier(above_input_tokens=limit)])),
            "price_tiers[0].above_input_tokens", "positive whole number")


def test_duplicate_tier_limit_fails(tmp_path):
    _expect(tmp_path, _doc(_model(price_tiers=[_tier(), _tier(input_per_mtok=7.0)])),
            "anthropic/m-one", "field 'price_tiers'", "duplicate above_input_tokens 100")


def test_tier_missing_price_fails(tmp_path):
    tier = _tier()
    del tier["output_per_mtok"]
    _expect(tmp_path, _doc(_model(price_tiers=[tier])),
            "anthropic/m-one", "field 'price_tiers[0].output_per_mtok'")


def test_tier_negative_price_fails(tmp_path):
    _expect(tmp_path, _doc(_model(price_tiers=[_tier(input_per_mtok=-1)])),
            "field 'price_tiers[0].input_per_mtok'", "not be negative")


def test_tiers_sorted_and_highest_match_wins():
    model = _model(price_tiers=[_tier(above_input_tokens=200, input_per_mtok=9.0),
                                _tier(above_input_tokens=100, input_per_mtok=5.0)])
    spec = parse_registry(json.dumps(_doc(model)), "t.json").models[0]
    assert [t.above_input_tokens for t in spec.price_tiers] == [100, 200]
    assert spec.price_for(150).input_per_mtok == 5.0
    assert spec.price_for(201).input_per_mtok == 9.0


def test_haiku_tier_exact_limit_and_plus_one():
    haiku = load_registry().get("anthropic", "claude-haiku-5-5")
    assert haiku.price_for(100000).input_per_mtok == 0.1
    assert haiku.price_for(100001).input_per_mtok == 0.5
    assert haiku.price_for(100001).output_per_mtok == 2.5
    assert haiku.price_for(100001).cache_read_per_mtok == 0.05
    assert haiku.price_for(100001).cache_write_per_mtok == {"5m": 0.625, "1h": 1.0}


@pytest.mark.parametrize("model_id", ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6-luna"])
def test_openai_tier_exact_limit_and_plus_one(model_id):
    spec = load_registry().get("openai", model_id)
    base = spec.price_for(272000)
    tier = spec.price_for(272001)
    assert base is spec.prices
    assert tier is not spec.prices
    assert tier.input_per_mtok == pytest.approx(spec.prices.input_per_mtok * 2)


@pytest.mark.parametrize("model_id", ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6-luna"])
def test_openai_tiers_equal_base_times_multipliers(model_id):
    """Input and cache x2, output x1.5, as the vendor page states."""
    spec = load_registry().get("openai", model_id)
    base = spec.prices
    tier = spec.price_for(300000)
    assert tier.input_per_mtok == pytest.approx(base.input_per_mtok * 2)
    assert tier.output_per_mtok == pytest.approx(base.output_per_mtok * 1.5)
    assert tier.cache_read_per_mtok == pytest.approx(base.cache_read_per_mtok * 2)
    for ttl, value in base.cache_write_per_mtok.items():
        if value is None:
            assert tier.cache_write_per_mtok[ttl] is None
        else:
            assert tier.cache_write_per_mtok[ttl] == pytest.approx(value * 2)


def test_sol_cache_write_values():
    sol = load_registry().get("openai", "gpt-6.2-sol")
    assert sol.prices.cache_write_per_mtok == {"30m": 2.5, "12h": 5.0}


def test_price_for_rejects_bad_counts():
    spec = load_registry().get("anthropic", "claude-haiku-5-5")
    for bad in (-1, True, 1.5, "10"):
        with pytest.raises(ValueError):
            spec.price_for(bad)


def test_gemini_has_no_tiers():
    reg = load_registry()
    assert reg.get("google", "gemini-4-neon").price_tiers == ()
    assert reg.get("google", "gemini-4-hydrogen").price_tiers == ()


# ---------- lookup ----------

def test_get_unknown_model_names_file_and_key(tmp_path):
    reg = parse_registry(json.dumps(_doc(_model())), str(tmp_path / "models.json"))
    with pytest.raises(UnknownModelError) as info:
        reg.get("openai", "gpt-nope")
    assert "gpt-nope" in str(info.value)
    assert "models.json" in str(info.value)


def test_get_known_model(tmp_path):
    reg = parse_registry(json.dumps(_doc(_model())), "t.json")
    assert reg.get("anthropic", "m-one").label == "M One"


def test_copy_of_valid_doc_round_trips(tmp_path):
    doc = copy.deepcopy(_doc(_model()))
    path = _write(tmp_path, doc)
    assert load_registry(path).get("anthropic", "m-one").efforts == ("low", "high")
