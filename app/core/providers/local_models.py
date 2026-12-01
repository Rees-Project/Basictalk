"""Find the models that local servers list. No Qt.

``discover_local_models`` calls ``GET /v1/models`` on each local endpoint.
The endpoints run in parallel. Each endpoint has DISCOVERY_TIMEOUT_S seconds
in total, and the probe checks the clock for every piece of the body. At the
deadline the client of each unfinished probe is closed, so its thread ends.
A dead or slow endpoint does not stop the others. A probe does not retry and
does not follow a redirect. Only the placeholder key is sent. Duplicate
endpoints and duplicate models are removed.
"""
from __future__ import annotations

import concurrent.futures
import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import openai

from app.core.providers.base import ERROR_API, ERROR_BAD_KEY, ERROR_NETWORK, ERROR_RATE_LIMIT
from app.core.providers.openai_adapter import classify_error
from app.core.registry import LocalEndpoint, ModelSpec, Prices

PROVIDER = "local"
DISCOVERY_TIMEOUT_S = 3.0
THREAD_PREFIX = "local-discovery"
_ZERO_PRICES = Prices(input_per_mtok=0.0, output_per_mtok=0.0, cache_read_per_mtok=0.0,
                      cache_write_per_mtok={})
_STATUS_KIND = {401: ERROR_BAD_KEY, 403: ERROR_BAD_KEY, 429: ERROR_RATE_LIMIT}


@dataclass(frozen=True)
class LocalModel:
    """One model that an endpoint lists. ``api_key`` is the endpoint placeholder."""

    endpoint_name: str
    base_url: str
    api_key: str = field(repr=False)
    model_id: str

    def spec(self) -> ModelSpec:
        """Return a local model spec. It has no thinking control: the only effort is off."""
        return ModelSpec(
            provider=PROVIDER,
            id=self.model_id,
            label=f"{self.endpoint_name}: {self.model_id}",
            prices=_ZERO_PRICES,
            price_tiers=(),
            efforts=("off",),
            default_effort="off",
            off_request={},
            thinking_always_on=False,
            base_url=self.base_url,
        )


@dataclass(frozen=True)
class DiscoveryResult:
    """The models found, in endpoint order. ``errors`` maps an endpoint name to a short message."""

    models: tuple[LocalModel, ...]
    errors: dict[str, str]


class _ProbeFailed(Exception):
    """A probe got an HTTP status that is not 200. ``kind`` is an error kind."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def normal_url(url: str) -> str:
    """Return the URL without a trailing slash, so that two spellings compare equal."""
    return url.strip().rstrip("/")


def _unique_endpoints(endpoints: Sequence[LocalEndpoint]) -> list[LocalEndpoint]:
    seen: set[str] = set()
    unique: list[LocalEndpoint] = []
    for endpoint in endpoints:
        key = normal_url(endpoint.base_url)
        if key not in seen:
            seen.add(key)
            unique.append(endpoint)
    return unique


def _new_client(timeout_s: float) -> openai.DefaultHttpxClient:
    # follow_redirects=False: a redirect must not move the request to another host.
    # trust_env=False: no proxy from the environment takes the request.
    return openai.DefaultHttpxClient(timeout=timeout_s, follow_redirects=False, trust_env=False)


def _probe(client: Any, base_url: str, api_key: str, deadline: float) -> list[str]:
    """Return the model ids that one endpoint lists. Raises on failure or at the deadline."""
    body = bytearray()
    try:
        with client.stream("GET", base_url + "/models",
                           headers={"Authorization": f"Bearer {api_key}"}) as response:
            if response.status_code != 200:
                raise _ProbeFailed(_STATUS_KIND.get(response.status_code, ERROR_API))
            for piece in response.iter_bytes():
                if time.monotonic() > deadline:
                    raise _ProbeFailed(ERROR_NETWORK)
                body.extend(piece)
    finally:
        client.close()
    data = json.loads(bytes(body))
    items = data.get("data", []) if isinstance(data, dict) else []
    return [item["id"] for item in items if isinstance(item, dict) and isinstance(item.get("id"), str)]


def _failure_kind(failure: BaseException) -> str:
    if isinstance(failure, _ProbeFailed):
        return failure.kind
    if isinstance(failure, ValueError):  # the body is not JSON in the expected form
        return ERROR_API
    return classify_error(failure)[0]


def discover_local_models(
    endpoints: Sequence[LocalEndpoint],
    *,
    known: Iterable[ModelSpec] = (),
    timeout_s: float = DISCOVERY_TIMEOUT_S,
) -> DiscoveryResult:
    """Probe every endpoint in parallel and return the models found.

    A model already in ``known`` is left out, so the list shows no duplicate.
    An endpoint that does not answer within ``timeout_s`` seconds is an error.
    The client of each unfinished probe is closed at the deadline, so the
    probe thread ends. Its result is dropped.
    """
    unique = _unique_endpoints(endpoints)
    if not unique:
        return DiscoveryResult(models=(), errors={})
    seen = {(normal_url(spec.base_url or ""), spec.id) for spec in known if spec.provider == PROVIDER}
    deadline = time.monotonic() + timeout_s
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(unique),
                                                 thread_name_prefix=THREAD_PREFIX)
    probes = []
    for endpoint in unique:
        client = _new_client(timeout_s)
        future = pool.submit(_probe, client, normal_url(endpoint.base_url), endpoint.api_key, deadline)
        probes.append((endpoint, client, future))
    done, _ = concurrent.futures.wait([future for _, _, future in probes], timeout=timeout_s)
    for _, client, future in probes:
        if future not in done:
            _close_quietly(client)  # ends the blocked read, so the probe thread ends
    pool.shutdown(wait=False, cancel_futures=True)

    found: list[LocalModel] = []
    errors: dict[str, str] = {}
    for endpoint, _, future in probes:
        name = endpoint.name
        if name in errors:  # two servers can have the same name
            name = f"{name} ({normal_url(endpoint.base_url)})"
        if future not in done:
            errors[name] = f"no answer within {timeout_s:g} seconds"
            continue
        failure = future.exception()
        if failure is not None:
            errors[name] = f"could not list models ({_failure_kind(failure)})"
            continue
        base = normal_url(endpoint.base_url)
        for model_id in future.result():
            if (base, model_id) in seen:
                continue
            seen.add((base, model_id))
            found.append(LocalModel(name, base, endpoint.api_key, model_id))
    return DiscoveryResult(models=tuple(found), errors=errors)


def _close_quietly(client: Any) -> None:
    try:
        client.close()
    except Exception:  # already closed or closing in another thread
        pass
