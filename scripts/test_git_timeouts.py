"""Unit tests for remote git timeouts and low-speed guards in catalog tooling.

Run: python3 -B -m unittest discover -s scripts -p 'test_*.py'
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import plugin_catalog

SCRIPTS = Path(__file__).resolve().parent
SHA = "a" * 40
URL = "https://slow.example/plugin.git"


def load_script(filename: str):
    name = filename.replace("-", "_").removesuffix(".py")
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generate_index = load_script("generate-plugin-index.py")
bump = load_script("bump-plugin-shas.py")


class TimeoutConfigTest(unittest.TestCase):
    def test_default_timeout(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(plugin_catalog.GIT_REMOTE_TIMEOUT_ENV, None)
            self.assertEqual(
                plugin_catalog.git_remote_timeout(),
                float(plugin_catalog.DEFAULT_GIT_REMOTE_TIMEOUT),
            )

    def test_env_var_overrides_timeout(self) -> None:
        with mock.patch.dict(
            os.environ, {plugin_catalog.GIT_REMOTE_TIMEOUT_ENV: "45"}
        ):
            self.assertEqual(plugin_catalog.git_remote_timeout(), 45.0)
        with mock.patch.dict(
            os.environ, {plugin_catalog.GIT_REMOTE_TIMEOUT_ENV: "12.5"}
        ):
            self.assertEqual(plugin_catalog.git_remote_timeout(), 12.5)

    def test_invalid_env_var_raises(self) -> None:
        for bad in ("0", "-5", "abc", "inf", "nan"):
            with self.subTest(bad=bad):
                with mock.patch.dict(
                    os.environ, {plugin_catalog.GIT_REMOTE_TIMEOUT_ENV: bad}
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, plugin_catalog.GIT_REMOTE_TIMEOUT_ENV
                    ):
                        plugin_catalog.git_remote_timeout()

    def test_low_speed_time_scales_with_higher_timeout_and_can_be_overridden(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(plugin_catalog.GIT_HTTP_LOW_SPEED_TIME_ENV, None)
            self.assertEqual(
                plugin_catalog.git_remote_config_args(120),
                ("-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=30"),
            )
            self.assertEqual(
                plugin_catalog.git_remote_config_args(240),
                ("-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=60"),
            )
        with mock.patch.dict(
            os.environ, {plugin_catalog.GIT_HTTP_LOW_SPEED_TIME_ENV: "0"}
        ):
            self.assertEqual(plugin_catalog.git_remote_config_args(120), ())
        with mock.patch.dict(
            os.environ, {plugin_catalog.GIT_HTTP_LOW_SPEED_TIME_ENV: "90"}
        ):
            self.assertEqual(
                plugin_catalog.git_remote_config_args(120),
                ("-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=90"),
            )
        for bad in ("-1", "abc", "1.5"):
            with self.subTest(bad=bad):
                with mock.patch.dict(
                    os.environ, {plugin_catalog.GIT_HTTP_LOW_SPEED_TIME_ENV: bad}
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, plugin_catalog.GIT_HTTP_LOW_SPEED_TIME_ENV
                    ):
                        plugin_catalog.git_remote_config_args(120)


class FetchTimeoutTest(unittest.TestCase):
    def test_fetch_passes_timeout_and_low_speed_args(self) -> None:
        ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "repo"
            with mock.patch.object(
                plugin_catalog.subprocess, "run", return_value=ok
            ) as run_mock:
                plugin_catalog.fetch_at_sha(
                    URL, SHA, dest, name="slow-plugin", timeout=30
                )

        self.assertEqual(run_mock.call_count, 3)
        fetch_call = run_mock.call_args_list[1]
        cmd = fetch_call.args[0]
        self.assertEqual(fetch_call.kwargs["timeout"], 30.0)
        self.assertEqual(fetch_call.kwargs["env"]["GIT_TERMINAL_PROMPT"], "0")
        self.assertIn(
            f"http.lowSpeedLimit={plugin_catalog.GIT_HTTP_LOW_SPEED_LIMIT}", cmd
        )
        self.assertIn(
            f"http.lowSpeedTime={plugin_catalog.GIT_HTTP_LOW_SPEED_TIME}", cmd
        )
        self.assertIn("fetch", cmd)

    def test_fetch_timeout_fails_immediately_with_plugin_and_url(self) -> None:
        ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")

        def fake_run(cmd, *args, **kwargs):
            if "fetch" in cmd:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
            return ok

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "repo"
            with mock.patch.object(
                plugin_catalog.subprocess, "run", side_effect=fake_run
            ) as run_mock, mock.patch.object(plugin_catalog.time, "sleep") as sleep_mock:
                with self.assertRaises(plugin_catalog.GitTimeoutError) as ctx:
                    plugin_catalog.fetch_at_sha(
                        URL, SHA, dest, name="slow-plugin", timeout=15
                    )

        msg = str(ctx.exception)
        self.assertIn("plugin 'slow-plugin'", msg)
        self.assertIn(URL, msg)
        self.assertIn("timed out after 15s", msg)
        # init + single fetch attempt (no retries on timeout)
        self.assertEqual(run_mock.call_count, 2)
        sleep_mock.assert_not_called()

    def test_fetch_nonzero_exit_still_retries_and_names_plugin(self) -> None:
        ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        fail = subprocess.CompletedProcess([], 128, stdout="", stderr="transient error")

        def fake_run(cmd, *args, **kwargs):
            return fail if "fetch" in cmd else ok

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "repo"
            with mock.patch.object(
                plugin_catalog.subprocess, "run", side_effect=fake_run
            ) as run_mock, mock.patch.object(plugin_catalog.time, "sleep") as sleep_mock:
                with self.assertRaises(RuntimeError) as ctx:
                    plugin_catalog.fetch_at_sha(
                        URL, SHA, dest, name="flaky-plugin", timeout=15
                    )

        msg = str(ctx.exception)
        self.assertIn("plugin 'flaky-plugin'", msg)
        self.assertIn(URL, msg)
        self.assertEqual(run_mock.call_count, 1 + plugin_catalog.FETCH_ATTEMPTS)
        self.assertEqual(sleep_mock.call_count, plugin_catalog.FETCH_ATTEMPTS - 1)


class GenerateIndexTimeoutTest(unittest.TestCase):
    def test_generate_reports_plugin_and_url_on_timeout(self) -> None:
        ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")

        def fake_run(cmd, *args, **kwargs):
            if "fetch" in cmd:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
            return ok

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".grok-plugin").mkdir()
            (repo / ".grok-plugin/marketplace.json").write_text(
                json.dumps(
                    {
                        "plugins": [
                            {
                                "name": "hung-plugin",
                                "source": {"source": "url", "url": URL, "sha": SHA},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ, {plugin_catalog.GIT_REMOTE_TIMEOUT_ENV: "10"}
            ), mock.patch.object(
                plugin_catalog.subprocess, "run", side_effect=fake_run
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    generate_index.generate(repo)

        msg = str(ctx.exception)
        self.assertIn("plugin 'hung-plugin'", msg)
        self.assertIn(URL, msg)
        self.assertIn("timed out after 10s", msg)


class BumpRemoteTimeoutTest(unittest.TestCase):
    def test_ls_remote_head_passes_timeout_and_low_speed_args(self) -> None:
        ok = subprocess.CompletedProcess([], 0, stdout=f"{SHA}\tHEAD\n", stderr="")
        with mock.patch.object(
            bump.subprocess, "run", return_value=ok
        ) as run_mock:
            sha = bump.ls_remote_head(URL, name="slow-plugin", timeout=25)

        self.assertEqual(sha, SHA)
        cmd = run_mock.call_args.args[0]
        self.assertEqual(run_mock.call_args.kwargs["timeout"], 25.0)
        self.assertEqual(run_mock.call_args.kwargs["env"]["GIT_TERMINAL_PROMPT"], "0")
        self.assertIn(
            f"http.lowSpeedLimit={plugin_catalog.GIT_HTTP_LOW_SPEED_LIMIT}", cmd
        )
        self.assertIn(
            f"http.lowSpeedTime={plugin_catalog.GIT_HTTP_LOW_SPEED_TIME}", cmd
        )
        self.assertIn("ls-remote", cmd)

    def test_ls_remote_head_timeout_names_plugin_and_url(self) -> None:
        def fake_run(cmd, *args, **kwargs):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

        with mock.patch.object(bump.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(plugin_catalog.GitTimeoutError) as ctx:
                bump.ls_remote_head(URL, name="slow-plugin", timeout=20)

        msg = str(ctx.exception)
        self.assertIn("plugin 'slow-plugin'", msg)
        self.assertIn(URL, msg)
        self.assertIn("timed out after 20s", msg)

    def test_remote_branch_exists_and_origin_base_set_timeout(self) -> None:
        ok = subprocess.CompletedProcess([], 0, stdout=f"{SHA}\n", stderr="")
        with mock.patch.dict(
            os.environ, {plugin_catalog.GIT_REMOTE_TIMEOUT_ENV: "35"}
        ), mock.patch.object(bump.subprocess, "run", return_value=ok) as run_mock:
            bump.remote_branch_exists("bump/daily-2026-12-14")
            bump.origin_base("main")

        ls_call = run_mock.call_args_list[0]
        fetch_call = run_mock.call_args_list[1]
        self.assertEqual(ls_call.kwargs["timeout"], 35.0)
        self.assertIn("ls-remote", ls_call.args[0])
        self.assertEqual(fetch_call.kwargs["timeout"], 35.0)
        self.assertIn("fetch", fetch_call.args[0])


if __name__ == "__main__":
    unittest.main()
