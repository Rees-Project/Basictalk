"""Orchestrator review tests for the Gemini and local model modules. Offline."""
from __future__ import annotations

import pytest
from google.genai import errors

from app.core.providers import gemini_adapter, local_models
from app.core.providers.base import ERROR_BAD_KEY, ERROR_BAD_REQUEST
from app.core.registry import LocalEndpoint


@pytest.mark.parametrize("error", [
    {"code": 400, "message": "API key not valid. Pass a valid API key.", "status": "INVALID_ARGUMENT"},
    {"code": 400, "message": "refused", "details": [{"reason": "API_KEY_INVALID"}]},
])
def test_http_400_for_a_bad_key_is_a_bad_key(error):
    kind, detail = gemini_adapter.classify_error(errors.ClientError(400, {"error": error}))
    assert (kind, detail) == (ERROR_BAD_KEY, "")


def test_other_http_400_stays_a_bad_request():
    exc = errors.ClientError(400, {"error": {"code": 400, "message": "bad field"}})
    assert gemini_adapter.classify_error(exc) == (ERROR_BAD_REQUEST, "bad field")


def test_two_failed_servers_with_one_name_give_two_errors(monkeypatch):
    def broken(*_):
        raise OSError("no server")

    monkeypatch.setattr(local_models, "_probe", broken)
    result = local_models.discover_local_models([
        LocalEndpoint("Same", "http://127.0.0.1:1/v1", "local"),
        LocalEndpoint("Same", "http://127.0.0.1:2/v1", "local"),
    ])
    assert list(result.errors) == ["Same", "Same (http://127.0.0.1:2/v1)"]
