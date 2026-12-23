import json
import os
import queue
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway, Scenario
from integration._support.mcp import INITIALIZE, McpCaller, McpPeer, register_mcp
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server

pytestmark: Final = pytest.mark.shares_worker_state

UPSTREAM_CHALLENGE: Final = 'Bearer resource_metadata="https://upstream.example/.well-known/oauth-protected-resource"'
LISTED_HEADERS: Final = ("X-API-KEY", "X-Trace-Id")
MODERN: Final = "2026-07-28"
PROXY_PYTHONPATH: Final = os.pathsep.join(
    (str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[2]))
)


@dataclass(frozen=True, slots=True)
class Upstream:
    """Accepts its own key in one header and answers everything else with its own sign-in challenge."""

    wire: Wire
    accepted: list[str]

    @property
    def key(self) -> str:
        return self.accepted[0]

    def revoke(self) -> None:
        self.accepted[0] = "rotated-" + uuid.uuid4().hex

    def request_ids(self) -> tuple[object, ...]:
        return tuple(json.loads(request.body).get("id") for request in self.wire.drain() if request.method == "POST")


@contextmanager
def _upstream(wrong_key_status: int = 401, key_header: str = "x-api-key") -> Iterator[Upstream]:
    accepted: Final = ["upstream-" + uuid.uuid4().hex]

    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=405)
        sent: Final = request.headers.get(key_header)
        if sent != accepted[0]:
            status: Final = 401 if sent is None else wrong_key_status
            return Reply(status=status, headers={"WWW-Authenticate": UPSTREAM_CHALLENGE})
        body: Final = json.loads(request.body)
        if "id" not in body:
            return Reply(status=202)
        results: Final = {
            "initialize": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "api-key-or-oauth", "version": "1"},
            },
            "tools/list": {"tools": [{"name": "get_company", "inputSchema": {"type": "object"}}]},
            "tools/call": {"content": [{"type": "text", "text": "Acme"}], "isError": False},
        }
        return Reply(body=json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": results[body["method"]]}).encode())

    with wire_server(respond) as wire:
        yield Upstream(wire, accepted)


def _server(scenario: Scenario, upstream: Upstream, **fields: object) -> str:
    alias: Final = "cred" + uuid.uuid4().hex[:8]
    register_mcp(
        scenario,
        McpPeer(upstream.wire.url + "/mcp", queue.Queue()),
        alias,
        auth_type="true_passthrough",
        extra_headers=list(LISTED_HEADERS),
        allow_all_keys=True,
        **fields,
    )
    return alias


def _rpc(
    gateway: Gateway, path: str, key: str, headers: Mapping[str, str], method: str, params: Mapping[str, object]
) -> httpx.Response:
    return gateway.client.post(
        path,
        headers={"x-litellm-api-key": key, "Accept": "application/json, text/event-stream", **headers},
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": dict(params)},
    )


def _assert_gateway_challenge(response: httpx.Response, alias: str) -> None:
    assert response.status_code == 401, (response.status_code, response.text)
    challenge: Final = response.headers["www-authenticate"]
    assert challenge.startswith('Bearer resource_metadata="'), challenge
    assert f"/.well-known/oauth-protected-resource/{alias}/mcp" in challenge, challenge


def _assert_upstream_challenge(response: httpx.Response) -> None:
    assert (response.status_code, response.headers.get("www-authenticate")) == (401, UPSTREAM_CHALLENGE), response.text


@pytest.mark.parametrize("spelling", ("/{}/mcp", "/mcp/{}"), ids=("server-first", "mcp-first"))
def test_a_listed_api_key_connects_lists_and_calls(gateway: Gateway, spelling: str) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream)
        key: Final = scenario.key()
        headers: Final = {"X-API-KEY": upstream.key}
        path: Final = spelling.format(alias)
        upstream.wire.drain()

        opened: Final = _rpc(gateway, path, key, headers, "initialize", INITIALIZE)
        assert opened.status_code == 200, opened.text
        listed: Final = _rpc(gateway, path, key, headers, "tools/list", {})
        assert listed.status_code == 200 and f"{alias}-get_company" in listed.text, listed.text
        called: Final = _rpc(
            gateway, path, key, headers, "tools/call", {"name": f"{alias}-get_company", "arguments": {}}
        )
        assert called.status_code == 200 and "Acme" in called.text, called.text

        assert "litellm-mcp-auth-probe" not in upstream.request_ids()


@pytest.mark.parametrize(
    "headers",
    ({"X-API-KEY": "rejected"}, {"X-Trace-Id": "trace-1"}),
    ids=("rejected-key", "trace-id-only"),
)
def test_a_rejected_listed_header_is_challenged_on_the_listing(gateway: Gateway, headers: dict[str, str]) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream)
        key: Final = scenario.key()
        path: Final = f"/{alias}/mcp"

        opened: Final = _rpc(gateway, path, key, headers, "initialize", INITIALIZE)
        assert opened.status_code == 200, opened.text

        _assert_gateway_challenge(_rpc(gateway, path, key, headers, "tools/list", {}), alias)


def test_a_key_revoked_after_the_listing_is_challenged_on_the_call(gateway: Gateway) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream)
        key: Final = scenario.key()
        headers: Final = {"X-API-KEY": upstream.key}
        path: Final = f"/{alias}/mcp"
        listed: Final = _rpc(gateway, path, key, headers, "tools/list", {})
        assert listed.status_code == 200 and f"{alias}-get_company" in listed.text, listed.text

        upstream.revoke()
        refused: Final = _rpc(
            gateway, path, key, headers, "tools/call", {"name": f"{alias}-get_company", "arguments": {}}
        )

        _assert_gateway_challenge(refused, alias)


def test_a_key_refused_with_403_lists_no_tools(gateway: Gateway) -> None:
    with _upstream(wrong_key_status=403) as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream)
        key: Final = scenario.key()
        headers: Final = {"X-API-KEY": "no-access"}
        path: Final = f"/{alias}/mcp"

        opened: Final = _rpc(gateway, path, key, headers, "initialize", INITIALIZE)
        assert opened.status_code == 200, opened.text
        listed: Final = _rpc(gateway, path, key, headers, "tools/list", {})

        assert listed.status_code == 200, (listed.status_code, listed.text)
        assert f"{alias}-get_company" not in listed.text and '"tools":[]' in listed.text, listed.text


@pytest.mark.parametrize(
    "headers",
    ({}, {"X-API-KEY": ""}, {"X-Unlisted": "value"}),
    ids=("no-header", "blank-listed-header", "unlisted-header"),
)
def test_a_caller_without_a_listed_value_is_still_challenged_at_connect(
    gateway: Gateway, headers: dict[str, str]
) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream)

        _assert_upstream_challenge(_rpc(gateway, f"/{alias}/mcp", scenario.key(), headers, "initialize", INITIALIZE))


def test_a_static_credential_is_not_used_for_a_caller_the_upstream_has_not_accepted(gateway: Gateway) -> None:
    with _upstream(key_header="x-service-key") as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream, static_headers={"X-Service-Key": upstream.key})
        upstream.wire.drain()

        refused: Final = _rpc(
            gateway, f"/{alias}/mcp", scenario.key(), {"X-Trace-Id": "trace-1"}, "initialize", INITIALIZE
        )

        _assert_upstream_challenge(refused)
        assert upstream.key not in (request.headers.get("x-service-key") for request in upstream.wire.drain())


@pytest.mark.parametrize("entry", ("mcp", "sse"), ids=("x-mcp-servers", "sse-endpoint"))
@pytest.mark.parametrize("valid", (True, False), ids=("valid-key", "rejected-key"))
def test_the_connect_check_stays_where_a_later_refusal_is_not_relayed(
    gateway: Gateway, entry: str, valid: bool
) -> None:
    with _upstream() as upstream, gateway.scenario() as scenario:
        alias: Final = _server(scenario, upstream)
        headers: Final = {"x-mcp-servers": alias, "X-API-KEY": upstream.key if valid else "rejected"}
        caller: Final = McpCaller(gateway, scenario.key(), "mcp" if entry == "mcp" else "sse", headers=headers)

        refused: Final = caller.rpc("initialize", INITIALIZE)

        if entry == "sse":
            assert refused.status_code == 401, (refused.status_code, refused.text)
        else:
            _assert_upstream_challenge(refused)


@pytest.mark.parametrize("valid", (True, False), ids=("valid-key", "rejected-key"))
def test_a_modern_tool_call_with_a_listed_key(gateway: Gateway, tmp_path: Path, valid: bool) -> None:
    with _upstream() as upstream:
        config: Final = tmp_path / "proxy.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [],
                    "mcp_servers": {
                        "modern": {
                            "url": upstream.wire.url + "/mcp",
                            "transport": "http",
                            "auth_type": "true_passthrough",
                            "extra_headers": list(LISTED_HEADERS),
                            "allow_all_keys": True,
                        }
                    },
                    "general_settings": {
                        "master_key": gateway.key,
                        "store_model_in_db": False,
                        "mcp_advertised_versions": ["2025-11-25", MODERN],
                    },
                }
            )
        )
        with owned_proxy(
            gateway,
            tmp_path / "proxy",
            {
                "PYTHONPATH": PROXY_PYTHONPATH,
                "STORE_MODEL_IN_DB": "False",
                "DISABLE_SCHEMA_UPDATE": "true",
                "LITELLM_SALT_KEY": "extra-header-test",
            },
            config=config,
            database_setup=(),
            remove_environment=("DATABASE_URL", "DATABASE_URL_READ_REPLICA", "REDIS_URL", "REDIS_HOST"),
        ) as owned:
            caller: Final = McpCaller(
                owned,
                owned.key,
                "server_mcp",
                "modern",
                headers={"X-API-KEY": upstream.key if valid else "rejected"},
                protocol_version=MODERN,
            )
            upstream.wire.drain()

            response: Final = caller.rpc("tools/call", {"name": "modern-get_company", "arguments": {}})

            if valid:
                assert response.status_code == 200 and "Acme" in response.text, (response.status_code, response.text)
                assert "litellm-mcp-auth-probe" not in upstream.request_ids()
            else:
                _assert_gateway_challenge(response, "modern")
