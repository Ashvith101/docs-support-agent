import json

import pytest
from mcp.client.client import Client
from mcp.server.auth.middleware.auth_context import AuthenticatedUser, auth_context_var
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver.exceptions import ToolError
from starlette.testclient import TestClient

from app import mcp_server
from app.mcp_server import ANALYTICS_SCOPE, SEARCH_SCOPE, ApiKeyVerifier, hash_key, parse_keys

SEARCH_ONLY_KEY = "search-only-key"
FULL_KEY = "full-access-key"
KEYS = {hash_key(SEARCH_ONLY_KEY): [SEARCH_SCOPE], hash_key(FULL_KEY): [SEARCH_SCOPE, ANALYTICS_SCOPE]}


def test_keys_are_parsed_from_hashes():
    assert parse_keys(json.dumps(KEYS)) == KEYS
    assert parse_keys("") == {}


@pytest.mark.parametrize(
    "raw",
    ['["not", "an", "object"]', json.dumps({"short": [SEARCH_SCOPE]}), json.dumps({hash_key("k"): ["admin"]})],
)
def test_bad_key_config_is_rejected(raw):
    with pytest.raises(ValueError):
        parse_keys(raw)


async def test_only_a_configured_key_is_accepted():
    verifier = ApiKeyVerifier(KEYS)
    token = await verifier.verify_token(SEARCH_ONLY_KEY)
    assert token is not None and token.scopes == [SEARCH_SCOPE]
    assert await verifier.verify_token("wrong-key") is None
    assert await verifier.verify_token(hash_key(SEARCH_ONLY_KEY)) is None  # the stored hash is not a key


def _as_caller(scopes):
    user = AuthenticatedUser(AccessToken(token="t", client_id="test", scopes=scopes))
    return auth_context_var.set(user)


def test_a_tool_needs_its_scope():
    reset = _as_caller([SEARCH_SCOPE])
    try:
        mcp_server.require_scope(SEARCH_SCOPE)
        with pytest.raises(ToolError, match=ANALYTICS_SCOPE):
            mcp_server.require_scope(ANALYTICS_SCOPE)
    finally:
        auth_context_var.reset(reset)


def test_a_local_stdio_caller_has_every_scope():
    mcp_server.require_scope(ANALYTICS_SCOPE)  # no token in the context: started by the local client


async def test_the_server_lists_two_read_only_tools():
    async with Client(mcp_server.build_server()) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert set(tools) == {"search_docs", "query_analytics"}
    assert all(tool.annotations.read_only_hint for tool in tools.values())


@pytest.mark.db
async def test_search_docs_over_mcp_finds_the_right_page(corpus):
    async with Client(mcp_server.build_server()) as client:
        result = await client.call_tool("search_docs", {"query": "how do I let the user interrupt the bot", "top_k": 3})
    assert not result.is_error
    hits = result.structured_content["result"]
    assert hits and hits[0]["title"] == "Interruptions"
    assert {"title", "url", "section", "content", "score"} <= set(hits[0])


@pytest.mark.db
async def test_query_analytics_over_mcp_rejects_a_write(corpus):
    async with Client(mcp_server.build_server()) as client:
        result = await client.call_tool("query_analytics", {"sql": "DELETE FROM turns"})
    assert result.is_error
    assert "rejected" in result.content[0].text.lower()


def test_http_requires_a_valid_key():
    server = mcp_server.build_server(token_verifier=ApiKeyVerifier(KEYS), public_url="http://localhost:8765")
    with TestClient(server.streamable_http_app()) as http:
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        headers = {"Accept": "application/json, text/event-stream"}
        assert http.post("/mcp", json=body, headers=headers).status_code == 401
        wrong = {**headers, "Authorization": "Bearer wrong-key"}
        assert http.post("/mcp", json=body, headers=wrong).status_code == 401
        right = {**headers, "Authorization": f"Bearer {FULL_KEY}"}
        assert http.post("/mcp", json=body, headers=right).status_code != 401


def test_http_refuses_to_start_without_keys(monkeypatch):
    monkeypatch.setenv("MCP_API_KEYS", "")
    mcp_server.get_settings.cache_clear()
    with pytest.raises(SystemExit, match="MCP_API_KEYS"):
        mcp_server.main(["--http"])
    mcp_server.get_settings.cache_clear()
