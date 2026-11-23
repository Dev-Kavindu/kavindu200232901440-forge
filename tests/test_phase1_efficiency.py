import io
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest

from forge.orchestrator.loop import ModelTurnResponse
from forge.orchestrator.model_router import CostMeter, ModelRouter, ProviderConfig, ProviderError
from forge.orchestrator.providers import (
    GeminiProviderAdapter,
    OpenAIProviderAdapter,
    _retry_after,
    _sanitize_gemini_schema,
)
from forge.runtime import ForgeRuntime
from forge.tools.file_tools import EditInput, FileToolSet, ReadInput
from forge.tools.search_tools import GlobInput, GrepInput, SearchAndTodoToolSet


def test_grep_default_cap_and_truncation_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "lines.txt"
    target.write_text("\n".join(f"MATCH line {i}" for i in range(30)), encoding="utf-8")

    monkeypatch.setattr("forge.tools.search_tools.shutil.which", lambda _: None)
    tools = SearchAndTodoToolSet(tmp_path)
    result = tools.grep(GrepInput(pattern="MATCH"))

    assert result.ok is True
    assert result.output["engine"] == "python"
    assert result.output["count"] == 20
    assert result.output["truncated"] is True
    assert "note" in result.output


def test_grep_ripgrep_truncation_and_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("forge.tools.search_tools.shutil.which", lambda _: "rg")

    fake_stdout = "\n".join(f"file.py:{i}:MATCH" for i in range(1, 31))
    monkeypatch.setattr(
        "forge.tools.search_tools.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout=fake_stdout, stderr=""),
    )
    tools = SearchAndTodoToolSet(tmp_path)
    res = tools.grep(GrepInput(pattern="MATCH", case_sensitive=False, glob="*.py"))
    assert res.ok is True
    assert res.output["engine"] == "ripgrep"
    assert res.output["count"] == 20
    assert res.output["truncated"] is True
    assert res.output["total_matches"] == 30

    # Ripgrep execution error branch
    monkeypatch.setattr(
        "forge.tools.search_tools.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 2, stdout="", stderr="rg failed"),
    )
    err_res = tools.grep(GrepInput(pattern="MATCH"))
    assert err_res.ok is False
    assert err_res.error_code == "GREP_EXECUTION_ERROR"


def test_glob_ignores_build_directories(tmp_path: Path) -> None:
    for rel in (".next/chunk.js", "dist/bundle.js", "build/out.js", "src/index.ts"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ok", encoding="utf-8")

    tools = SearchAndTodoToolSet(tmp_path)
    result = tools.glob(GlobInput(pattern="**/*"))

    assert result.ok is True
    assert result.output["files"] == ["src/index.ts"]


def test_read_deduplication_and_cache_invalidation(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text("x = 1\ny = 2\n", encoding="utf-8")

    tools = FileToolSet(tmp_path)

    first = tools.read(ReadInput(path="sample.py"))
    assert first.ok is True
    assert first.output.get("cached") is not True
    assert "1: x = 1" in first.output["content"]

    second = tools.read(ReadInput(path="sample.py"))
    assert second.ok is True
    assert second.output.get("cached") is True
    assert "[Cached]" in second.output["content"]

    forced = tools.read(ReadInput(path="sample.py", force_refresh=True))
    assert forced.ok is True
    assert forced.output.get("cached") is not True

    edit_res = tools.edit(EditInput(path="sample.py", old_string="x = 1", new_string="x = 99"))
    assert edit_res.ok is True

    after_edit = tools.read(ReadInput(path="sample.py"))
    assert after_edit.ok is True
    assert after_edit.output.get("cached") is not True
    assert "1: x = 99" in after_edit.output["content"]


def test_model_router_rolls_back_reservation_on_retry() -> None:
    attempts = {"count": 0}

    def flaky_adapter(messages, tool_schemas):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ProviderError("Temporary 503", status_code=503)
        return ModelTurnResponse(content="ok", input_tokens=10, output_tokens=5, cost_usd=0.001)

    meter = CostMeter(hard_cap_usd=1.0)
    router = ModelRouter(
        providers={"openai": ProviderConfig(name="openai", model="gpt-6.2-sol", adapter=flaky_adapter)},
        role_routes={"default": ["openai"]},
        cost_meter=meter,
        sleep_fn=lambda _: None,
        free_tier_pacing=False,
    )

    provider, resp = router.call("default", [{"role": "user", "content": "hi"}], [])
    assert provider == "openai"
    assert resp.content == "ok"
    assert attempts["count"] == 2
    assert meter.reserved_usd == 0.0


def test_runtime_static_prompt_includes_repo_map_and_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "package.json").write_text(
        json.dumps({"dependencies": {"next": "16.4.6", "tailwindcss": "^4.0.0"}}),
        encoding="utf-8",
    )
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "page.tsx").write_text("export default function Page() {}", encoding="utf-8")
    (tmp_path / ".env.local").write_text("SECRET=123", encoding="utf-8")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("", encoding="utf-8")

    runtime = ForgeRuntime(workspace_root=tmp_path, dry_run=True)
    prompt = runtime._build_static_system_prompt()

    assert "Next.js (16.4.6)" in prompt
    assert "Tailwind CSS v4" in prompt
    assert "app/page.tsx" in prompt
    assert ".env.local" not in prompt
    assert "node_modules" not in prompt

    # POSIX platform + pyproject.toml + >45 files truncation
    py_dir = tmp_path / "pyproj"
    py_dir.mkdir()
    (py_dir / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    for i in range(50):
        (py_dir / f"f{i:02d}.py").write_text("pass", encoding="utf-8")

    monkeypatch.setattr("forge.runtime.sys.platform", "linux")
    py_runtime = ForgeRuntime(workspace_root=py_dir, dry_run=True)
    py_prompt = py_runtime._build_static_system_prompt()
    assert "POSIX shell" in py_prompt
    assert "Python project" in py_prompt
    assert "... (truncated)" in py_prompt


def test_provider_helpers_and_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _retry_after({"Retry-After": "12.5"}) == 12.5
    assert _retry_after({"Retry-After": "bad"}) is None
    assert _retry_after(None) is None

    schema = {
        "$defs": {"Item": {"type": "object", "properties": {"id": {"type": "string"}}}},
        "type": "object",
        "title": "Root",
        "properties": {
            "item": {"$ref": "#/$defs/Item"},
            "missing_ref": {"$ref": "#/$defs/Unknown"},
            "opt": {"anyOf": [{"type": "string"}, {"type": "null"}], "description": "Optional field"},
        },
    }
    cleaned = _sanitize_gemini_schema(schema)
    assert "$defs" not in cleaned
    assert cleaned["properties"]["item"]["type"] == "object"
    assert cleaned["properties"]["missing_ref"] == {"type": "object"}
    assert cleaned["properties"]["opt"]["nullable"] is True

    # OpenAI adapter error branches
    openai_adapter = OpenAIProviderAdapter(api_key="sk-test")

    def raise_http(*args, **kwargs):
        raise urllib.error.HTTPError("http://test", 429, "Too Many", {"Retry-After": "5"}, io.BytesIO(b"rate limit"))

    monkeypatch.setattr("urllib.request.urlopen", raise_http)
    with pytest.raises(ProviderError) as exc_info:
        openai_adapter([{"role": "user", "content": "hi"}], [])
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == 5.0

    def raise_url(*args, **kwargs):
        raise urllib.error.URLError("down")

    monkeypatch.setattr("urllib.request.urlopen", raise_url)
    with pytest.raises(ProviderError) as exc_info:
        openai_adapter([{"role": "user", "content": "hi"}], [])
    assert exc_info.value.status_code == 503

    # Gemini adapter error + tool/assistant message formatting
    gemini_adapter = GeminiProviderAdapter(api_key="gm-test")

    def raise_timeout(*args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", raise_timeout)
    with pytest.raises(ProviderError) as exc_info:
        gemini_adapter(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "calling", "tool_calls": [{"id": "1", "name": "Read", "arguments": {}}]},
                {"role": "tool", "name": "Read", "content": '{"ok": true}'},
            ],
            [{"name": "Read", "description": "read", "parameters": schema}],
        )
    assert exc_info.value.status_code == 504