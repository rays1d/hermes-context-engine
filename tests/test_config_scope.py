"""Config channel, foreign tool scope, and automatic queueing on a permitted rebuild."""

from __future__ import annotations

import json

import pytest
from hce_plugin.render import PLACEHOLDER
from host_sim import build_request, fingerprint_list, make_turn


def run_pass(engine, conversation):
    request = build_request(conversation)
    output = engine.select_context(
        request, conversation_messages=conversation, budget_tokens=engine.context_length
    )
    assert output is not None
    return output


class Counter:
    def __init__(self) -> None:
        self.n = 0

    def turn(self, **kwargs) -> list[dict]:
        rows = make_turn(self.n, **kwargs)
        self.n += 1
        return rows


# ----------------------------------------------------------------------
# config channel: process env, then the profile's secret scope
# ----------------------------------------------------------------------


def test_env_float_reads_profile_secret_scope(monkeypatch):
    """profile .env 在多 profile gateway 里不进 os.environ，只能经 secret scope 取。"""
    import hce_plugin.engine as engine_module
    import agent.secret_scope as scope

    monkeypatch.delenv("HCE_EXECUTE_THRESHOLD", raising=False)
    monkeypatch.setattr(
        scope, "get_secret",
        lambda name, default=None: "20" if name == "HCE_EXECUTE_THRESHOLD" else default,
    )
    assert engine_module._env_float("HCE_EXECUTE_THRESHOLD", 65.0) == 20.0


def test_env_float_prefers_process_env(monkeypatch):
    """进程环境优先：运维显式 export 的值不该被 profile 覆盖。"""
    import hce_plugin.engine as engine_module
    import agent.secret_scope as scope

    monkeypatch.setenv("HCE_EXECUTE_THRESHOLD", "30")
    monkeypatch.setattr(scope, "get_secret", lambda name, default=None: "20")
    assert engine_module._env_float("HCE_EXECUTE_THRESHOLD", 65.0) == 30.0


def test_env_float_falls_back_when_scope_raises(monkeypatch):
    """fail-closed 的 scope（未安装/非 profile 上下文）只意味着“没配”，不是崩溃。"""
    import hce_plugin.engine as engine_module
    import agent.secret_scope as scope

    monkeypatch.delenv("HCE_EXECUTE_THRESHOLD", raising=False)

    def boom(*_a, **_k):
        raise RuntimeError("no scope")

    monkeypatch.setattr(scope, "get_secret", boom)
    assert engine_module._env_float("HCE_EXECUTE_THRESHOLD", 65.0) == 65.0


def test_env_bool_reads_profile_secret_scope(monkeypatch):
    import hce_plugin.engine as engine_module
    import agent.secret_scope as scope

    monkeypatch.delenv("HCE_ENABLED", raising=False)
    monkeypatch.setattr(scope, "get_secret", lambda name, default=None: "off")
    assert engine_module._env_bool("HCE_ENABLED", True) is False


# ----------------------------------------------------------------------
# review forks: inherit the snapshot, but never act on it
# ----------------------------------------------------------------------


def test_pass_passthrough_inside_foreign_tool_scope(make_engine, monkeypatch):
    """background review fork 继承带提醒的快照且没有 ctx_reduce：原样返回。"""
    from hermes_cli.plugins import clear_thread_tool_whitelist, set_thread_tool_whitelist

    engine = make_engine(auto_reclaim=0)
    counter = Counter()
    conversation: list[dict] = []
    for _ in range(3):
        conversation.extend(counter.turn())
    engine.update_from_response({"prompt_tokens": 10_000})

    baseline = run_pass(engine, conversation)
    assert baseline is not None

    set_thread_tool_whitelist({"skill_view", "read_file"})
    try:
        assert engine.select_context(
            build_request(conversation), conversation_messages=conversation, budget_tokens=0
        ) is None, "review fork must not be re-rendered"
    finally:
        clear_thread_tool_whitelist()


def test_pass_resumes_after_scope_cleared(make_engine):
    from hermes_cli.plugins import clear_thread_tool_whitelist, set_thread_tool_whitelist

    engine = make_engine(auto_reclaim=0)
    counter = Counter()
    conversation: list[dict] = []
    for _ in range(2):
        conversation.extend(counter.turn())
    engine.update_from_response({"prompt_tokens": 5_000})

    set_thread_tool_whitelist({"skill_view"})
    clear_thread_tool_whitelist()
    assert run_pass(engine, conversation) is not None


# ----------------------------------------------------------------------
# permitted rebuild with an empty queue: queue the oldest ourselves
# ----------------------------------------------------------------------


def test_auto_queue_lands_oldest_when_threshold_fires(make_engine):
    """重建放行但队列为空 → 自动入队最老的一批，而不是空转烧缓存。"""
    engine = make_engine(context_length=200_000, threshold=20, auto_reclaim=1_000)
    counter = Counter()
    conversation: list[dict] = []
    for n in range(8):
        conversation.extend(counter.turn(tool_result="r" * 4_000 + str(n)))
    engine.update_from_response({"prompt_tokens": 60_000})       # 30% > 20%

    out = run_pass(engine, conversation)
    placeholders = [m for m in out if m.get("role") == "tool"
                    and m.get("content", "").startswith("[dropped §")]
    assert placeholders, "oldest outputs should have landed"
    # Newest arcs stay visible: the tail is protected.
    assert out[-1].get("content") or out[-2].get("content")


def test_auto_queue_is_off_at_zero(make_engine):
    engine = make_engine(context_length=200_000, threshold=20, auto_reclaim=0)
    counter = Counter()
    conversation: list[dict] = []
    for n in range(8):
        conversation.extend(counter.turn(tool_result="r" * 4_000 + str(n)))
    engine.update_from_response({"prompt_tokens": 60_000})

    out = run_pass(engine, conversation)
    assert not any(m.get("content", "").startswith("[dropped §") for m in out
                   if m.get("role") == "tool")


def test_auto_queue_skips_when_pressure_did_not_drop(make_engine):
    """上一趟自动砍完压力没降 → 不接着砍（避免无限烧缓存）。"""
    engine = make_engine(context_length=200_000, threshold=20, auto_reclaim=1_000)
    counter = Counter()
    conversation: list[dict] = []
    for n in range(10):
        conversation.extend(counter.turn(tool_result="r" * 4_000 + str(n)))

    engine.update_from_response({"prompt_tokens": 60_000})
    first = run_pass(engine, conversation)
    landed_first = sum(1 for m in first if m.get("content", "").startswith("[dropped §"))

    engine.update_from_response({"prompt_tokens": 60_000})       # 没降
    second = run_pass(engine, conversation)
    landed_second = sum(1 for m in second if m.get("content", "").startswith("[dropped §"))
    assert landed_second == landed_first, "no further auto-queue while pressure stays flat"


def test_no_rebuild_when_nothing_to_reclaim(make_engine):
    """阈值越线但一个可回收单元都没有：不放行重建（否则纯烧缓存）。"""
    engine = make_engine(context_length=200_000, threshold=10, auto_reclaim=25_000)
    counter = Counter()
    conversation: list[dict] = []
    for _ in range(3):
        conversation.extend(counter.turn(with_tool=False))
    engine.update_from_response({"prompt_tokens": 50_000})       # 25% > 10%

    out = run_pass(engine, conversation)
    assert not any(m.get("content", "").startswith("[dropped §") for m in out)
    with engine._store.transaction() as conn:
        row = conn.execute(
            "SELECT value FROM session_meta WHERE session_id=? AND key='rebuilds'",
            (engine._session_id,),
        ).fetchone()
    assert row is None, "a rebuild with nothing to land must not be counted"


def test_session_start_refreshes_config_from_scope(tmp_path, monkeypatch):
    """模板实例可能在 profile 的 secret scope 装好之前构造：会话开始必须重读一次。

    gateway 会懒加载插件并缓存模板，再 clone 给每个 agent。构造时若还没有 scope，
    `_threshold_pct` 会停在默认 65；只靠构造期读取，运维配的 20 永远到不了。
    """
    import hce_plugin.engine as engine_module
    import agent.secret_scope as scope

    monkeypatch.delenv("HCE_EXECUTE_THRESHOLD", raising=False)
    monkeypatch.setattr(scope, "get_secret", lambda name, default=None: default)
    engine = engine_module.HermesContextEngine()
    assert engine._threshold_pct == 65.0

    monkeypatch.setattr(
        scope, "get_secret",
        lambda name, default=None: "20" if name == "HCE_EXECUTE_THRESHOLD" else default,
    )
    engine.update_model("test-model", 200_000)
    engine.bind_session_state(session_id="s-refresh")
    engine.on_session_start("s-refresh", hermes_home=str(tmp_path), model="test-model")
    assert engine._threshold_pct == 20.0
    assert engine.threshold_tokens == 40_000
