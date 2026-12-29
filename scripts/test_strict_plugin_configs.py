"""Duplicate-key rejection in plugin configs and exact MCP transport tokens.

Run: python3 -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import unittest

import plugin_catalog
from plugin_catalog import PluginExtractionError
from test_fail_closed_catalog import PluginDir, REPO_ROOT, generate_index

# Raw JSON text: "type" and "t\u0079pe" are the same key once unescaped.
ESCAPED_DUP_MANIFEST = '{"version": "1", "\\u0076ersion": "2"}'
ESCAPED_DUP_HOOKS = '{"hooks": {"PreToolUse": [], "PreToolUs\\u0065": []}}'
ESCAPED_DUP_MCP = (
    '{"mcpServers": {"srv": {"type": "http", "t\\u0079pe": "stdio", '
    '"url": "https://x"}}}'
)


class DuplicateKeyTest(PluginDir):
    def test_escaped_duplicate_in_manifest_fails(self) -> None:
        for rel in (".grok-plugin/plugin.json", ".claude-plugin/plugin.json"):
            with self.subTest(rel=rel):
                self.write(rel, ESCAPED_DUP_MANIFEST)
                self.assertFails(r"plugin\.json: duplicate JSON object key 'version'")
                (self.root / rel).unlink()

    def test_escaped_duplicate_in_default_hooks_fails(self) -> None:
        self.write("hooks/hooks.json", ESCAPED_DUP_HOOKS)
        self.assertFails(r"hooks/hooks\.json: duplicate JSON object key 'PreToolUse'")

    def test_escaped_duplicate_in_manifest_declared_hooks_fails(self) -> None:
        self.write(".grok-plugin/plugin.json", {"hooks": "./cfg/hooks.json"})
        self.write("cfg/hooks.json", ESCAPED_DUP_HOOKS)
        self.assertFails(r"cfg/hooks\.json.*duplicate JSON object key 'PreToolUse'")

    def test_escaped_duplicate_in_default_mcp_config_fails(self) -> None:
        self.write(".mcp.json", ESCAPED_DUP_MCP)
        self.assertFails(r"\.mcp\.json: duplicate JSON object key 'type'")

    def test_escaped_duplicate_in_manifest_declared_mcp_config_fails(self) -> None:
        self.write(".grok-plugin/plugin.json", {"mcpServers": "./cfg/mcp.json"})
        self.write("cfg/mcp.json", ESCAPED_DUP_MCP)
        self.assertFails(r"cfg/mcp\.json.*duplicate JSON object key 'type'")

    def test_escaped_duplicate_in_lsp_config_fails(self) -> None:
        self.write(".lsp.json", '{"lspServers": {"a": {}, "\\u0061": {}}}')
        self.assertFails(r"\.lsp\.json: duplicate JSON object key 'a'")

    def test_distinct_keys_still_load(self) -> None:
        self.write(".mcp.json", {"mcpServers": {"a": {"url": "https://x"}, "b": {"url": "https://y"}}})
        self.assertEqual([i["name"] for i in self.components()["mcpServers"]], ["a", "b"])


class TransportTokenTest(PluginDir):
    def mcp(self, config: dict) -> None:
        self.write(".mcp.json", {"mcpServers": {"srv": config}})

    def test_exact_tokens_are_published_raw(self) -> None:
        for token in ("http", "sse", "stdio"):
            with self.subTest(token=token):
                self.mcp({"type": token, "url": "https://x"} if token != "stdio" else {"type": token, "command": "run"})
                self.assertEqual(self.components()["mcpServers"], [{"name": "srv", "description": token}])

    def test_transport_key_accepts_exact_tokens(self) -> None:
        self.mcp({"transport": "sse", "url": "https://x"})
        self.assertEqual(self.components()["mcpServers"][0]["description"], "sse")

    def test_non_exact_type_fails(self) -> None:
        cases = {
            "zero-width space": "http\u200b",
            "trailing space": "http ",
            "leading space": " http",
            "uppercase": "HTTP",
            "bidi override": "ht\u202etp",
            "unknown token": "websocket",
            "empty": "",
        }
        for label, token in cases.items():
            for key in ("type", "transport"):
                with self.subTest(case=label, key=key):
                    self.mcp({key: token, "url": "https://x"})
                    self.assertFails(r"mcp server 'srv': transport .* must be exactly one of")

    def test_escaped_zero_width_type_in_raw_json_fails(self) -> None:
        self.write(".mcp.json", '{"mcpServers": {"srv": {"type": "http\\u200b", "url": "https://x"}}}')
        self.assertFails(r"must be exactly one of http, sse, stdio")

    def test_non_string_type_fails(self) -> None:
        for value in (None, 1, True, ["http"], {"a": 1}):
            with self.subTest(value=value):
                self.mcp({"type": value, "url": "https://x"})
                self.assertFails(r"must be exactly one of")

    def test_type_and_transport_disagreeing_fails(self) -> None:
        self.mcp({"type": "http", "transport": "sse", "url": "https://x"})
        self.assertFails(r"`type` and `transport` disagree")

    def test_command_with_non_stdio_type_fails(self) -> None:
        for token in ("http", "sse"):
            with self.subTest(token=token):
                self.mcp({"type": token, "command": "run", "url": "https://x"})
                self.assertFails(r"has a `command` but transport is .* must be exactly 'stdio'")

    def test_command_with_lookalike_stdio_fails(self) -> None:
        self.mcp({"type": "stdio\u200b", "command": "run"})
        self.assertFails(r"must be exactly one of")

    def test_command_without_declared_type_is_stdio(self) -> None:
        self.mcp({"command": "run"})
        self.assertEqual(self.components()["mcpServers"][0]["description"], "stdio")

    def test_inline_manifest_servers_are_checked(self) -> None:
        self.write(".grok-plugin/plugin.json", {"mcpServers": {"srv": {"type": "http\u200b", "url": "https://x"}}})
        self.assertFails(r"must be exactly one of")


class CurrentCatalogTest(unittest.TestCase):
    def test_current_catalog_regenerates_unchanged(self) -> None:
        # Fetches every pinned url source, as the CI `--check` step does.
        rendered = generate_index.render(generate_index.generate(REPO_ROOT))
        committed = (REPO_ROOT / generate_index.INDEX_PATH).read_text(encoding="utf-8")
        self.assertEqual(rendered, committed)

    def test_committed_transports_are_exact_tokens(self) -> None:
        index = plugin_catalog.load_catalog_file(REPO_ROOT / generate_index.INDEX_PATH)
        for name, record in index["plugins"].items():
            for item in record["components"].get("mcpServers", []):
                with self.subTest(plugin=name, server=item["name"]):
                    self.assertIn(item.get("description"), plugin_catalog.MCP_TRANSPORTS)


if __name__ == "__main__":
    unittest.main()
