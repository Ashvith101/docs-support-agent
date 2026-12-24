"""MCP server: the agent's two tools, served to any MCP client.

Two transports:

- ``stdio`` (default) for a local client such as Claude Desktop or an IDE. The client starts this
  process itself, so the caller is trusted and every tool is available.
- Streamable HTTP (``--http``) for remote clients. Every request needs ``Authorization: Bearer <key>``.
  Each key has scopes, and each tool needs one scope, so a key can be given search only and no
  access to usage data.

Keys are configured as SHA-256 hashes in ``MCP_API_KEYS`` (JSON: hash -> list of scopes), so the
plain keys are never stored. ``python -m app.mcp_server hash-key <key>`` prints the hash.

    python -m app.mcp_server                       # stdio
    python -m app.mcp_server --http --port 8765    # HTTP on /mcp, keys required
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import sys
from dataclasses import asdict
from typing import Any

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from app import retrieval, sqltool
from app.config import get_settings

SEARCH_SCOPE = "docs:search"
ANALYTICS_SCOPE = "analytics:read"
ALL_SCOPES = [SEARCH_SCOPE, ANALYTICS_SCOPE]
MAX_TOP_K = 20

INSTRUCTIONS = (
    "Tools for the Pipecat documentation. Use search_docs to find passages, and cite the page URL of "
    "every passage you use. query_analytics runs read-only SQL on the usage relations of the docs agent."
)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def parse_keys(raw: str) -> dict[str, list[str]]:
    """Parse ``MCP_API_KEYS``. Unknown scopes are rejected, so a typo does not silently grant nothing."""
    if not raw.strip():
        return {}
    keys = json.loads(raw)
    if not isinstance(keys, dict):
        raise ValueError("MCP_API_KEYS must be a JSON object: {sha256-hash: [scopes]}")
    for digest, scopes in keys.items():
        if len(digest) != 64 or not isinstance(scopes, list) or not set(scopes) <= set(ALL_SCOPES):
            raise ValueError(f"bad MCP_API_KEYS entry for {digest[:8]}...: scopes must be a subset of {ALL_SCOPES}")
    return {digest.lower(): list(scopes) for digest, scopes in keys.items()}


class ApiKeyVerifier(TokenVerifier):
    """Checks a bearer key against the stored hashes in constant time."""

    def __init__(self, keys: dict[str, list[str]]):
        self._keys = keys

    async def verify_token(self, token: str) -> AccessToken | None:
        digest = hash_key(token)
        for stored, scopes in self._keys.items():
            if hmac.compare_digest(stored, digest):
                return AccessToken(token=token, client_id=f"key-{stored[:8]}", scopes=scopes)
        return None


def require_scope(scope: str) -> None:
    """Over HTTP the caller must hold ``scope``. Over stdio there is no token and the caller is local."""
    token = get_access_token()
    if token is not None and scope not in token.scopes:
        raise ToolError(f"This API key does not have the '{scope}' scope.")


def build_server(*, token_verifier: TokenVerifier | None = None, public_url: str = "") -> MCPServer:
    auth = None
    if token_verifier is not None:
        auth = AuthSettings(
            issuer_url=public_url, resource_server_url=public_url, required_scopes=[], validate_token_resource=False
        )
    server = MCPServer(
        name="docs-support-agent",
        instructions=INSTRUCTIONS,
        token_verifier=token_verifier,
        auth=auth,
    )
    read_only = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

    @server.tool(annotations=read_only)
    def search_docs(query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Search the Pipecat documentation. Returns the best passages with page title, URL, section and score."""
        require_scope(SEARCH_SCOPE)
        if not query.strip():
            raise ToolError("query is empty")
        result = retrieval.search(query, top_k=max(1, min(top_k, MAX_TOP_K)))
        fields = ("title", "url", "section", "heading", "score", "content")
        return [{k: v for k, v in asdict(hit).items() if k in fields} for hit in result.hits]

    @server.tool(annotations=read_only)
    def query_analytics(sql: str) -> list[dict[str, Any]]:
        """Run one read-only PostgreSQL SELECT on the usage analytics relations. Returns at most 200 rows."""
        require_scope(ANALYTICS_SCOPE)
        try:
            rows = sqltool.run(sql)
        except sqltool.UnsafeQuery as err:
            raise ToolError(f"Query rejected: {err}") from err
        return json.loads(json.dumps(rows, default=str))

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app.mcp_server", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("hash-key", help="print the SHA-256 hash of a key for MCP_API_KEYS").add_argument("key")
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    if args.command == "hash-key":
        print(hash_key(args.key))
        return
    if not args.http:
        build_server().run("stdio")
        return

    settings = get_settings()
    keys = parse_keys(settings.mcp_api_keys)
    if not keys:
        sys.exit("Refusing to serve HTTP without keys. Set MCP_API_KEYS (see python -m app.mcp_server hash-key).")
    public_url = settings.mcp_public_url or f"http://{args.host}:{args.port}"
    server = build_server(token_verifier=ApiKeyVerifier(keys), public_url=public_url)

    import uvicorn

    uvicorn.run(server.streamable_http_app(host=args.host), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
