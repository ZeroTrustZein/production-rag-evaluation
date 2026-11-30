"""Coverage tests for the MCP subsystem: server dispatch, tools, handlers, resources, models."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
from pydantic import ValidationError

from production_rag_evaluation.core.cache import SemanticCache
from production_rag_evaluation.mcp import tools as tools_mod
from production_rag_evaluation.mcp.handlers import (
    MCPIntegrationHandler,
    MCPNotificationDispatcher,
    MCPSessionHandler,
)
from production_rag_evaluation.mcp.models import (
    JSONRPCRequest,
    MCPConfig,
    MCPPrompt,
    MCPPromptArgument,
    MCPResource,
    MCPSession,
    MCPTool,
    MCPTransport,
    ToolCallResult,
    ToolExecutionStats,
    ToolParameter,
)
from production_rag_evaluation.mcp.prompts import MCPPromptRegistry
from production_rag_evaluation.mcp.resources import (
    MCPResourceRegistry,
    get_default_resource_registry,
)
from production_rag_evaluation.mcp.server import MCPServer, create_mcp_server, main
from production_rag_evaluation.mcp.tools import (
    MCPToolRegistry,
    get_default_tool_registry,
    handle_rag_cache_lookup,
    handle_rag_detect_hallucinations,
    handle_rag_evaluate,
    handle_rag_feature_stats,
    handle_rag_risk_metrics,
    handle_rag_stress_test,
    handle_rag_swarm_evaluate,
)
from production_rag_evaluation.models.schemas import DocumentChunk, DocumentType

# ---------------------------------------------------------------- server.py


def _rpc(method: str, **extra: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "method": method, **extra}


def test_server_rejects_request_without_method() -> None:
    resp = MCPServer().handle_request({"id": 7})
    assert resp is not None
    assert resp["id"] == 7
    assert resp["error"]["code"] == -32600


def test_server_initialize_defaults_protocol_and_capabilities() -> None:
    server = MCPServer()
    resp = server.handle_request(_rpc("initialize", params={}))
    assert resp is not None
    assert resp["result"]["protocolVersion"] == "2024-11-05"
    assert resp["result"]["serverInfo"]["name"] == "production-rag-evaluation-mcp"
    assert "sessionId" not in resp["result"]
    assert server._is_initialized is True


def test_server_initialize_creates_session_when_handler_configured() -> None:
    server = create_mcp_server(enable_session_handler=True)
    assert server.session_handler is not None
    resp = server.handle_request(
        _rpc(
            "initialize",
            params={"protocolVersion": "2025-01-01", "clientInfo": {"name": "c"}},
        )
    )
    assert resp is not None
    assert resp["result"]["protocolVersion"] == "2025-01-01"
    session_id = resp["result"]["sessionId"]
    assert server.session_handler.get_session(session_id) is not None


def test_server_notification_initialized_with_and_without_id() -> None:
    server = MCPServer()
    assert server.handle_request({"method": "notifications/initialized"}) is None
    resp = server.handle_request(_rpc("notifications/initialized"))
    assert resp == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert server._is_initialized is True


def test_server_ping_and_resources_and_prompts_lists() -> None:
    server = MCPServer()
    assert server.handle_request(_rpc("ping"))["result"] == {}
    tools_resp = server.handle_request(_rpc("tools/list"))
    assert len(tools_resp["result"]["tools"]) == 7
    res_resp = server.handle_request(_rpc("resources/list"))
    assert len(res_resp["result"]["resources"]) == 4
    prompts_resp = server.handle_request(_rpc("prompts/list"))
    assert len(prompts_resp["result"]["prompts"]) == 3


def test_server_tools_call_requires_name() -> None:
    resp = MCPServer().handle_request(_rpc("tools/call", params={}))
    assert resp["error"]["code"] == -32602


def test_server_tools_call_unknown_tool_returns_error_result() -> None:
    resp = MCPServer().handle_request(
        _rpc("tools/call", params={"name": "no_such_tool", "arguments": None})
    )
    assert resp["result"]["isError"] is True
    assert resp["result"]["metadata"]["error_type"] == "ToolNotFound"


def test_server_resources_read_requires_uri() -> None:
    resp = MCPServer().handle_request(_rpc("resources/read", params={}))
    assert resp["error"]["code"] == -32602


def test_server_resources_read_success_and_not_found() -> None:
    server = MCPServer()
    ok = server.handle_request(_rpc("resources/read", params={"uri": "rag://system/health"}))
    assert ok["result"]["contents"][0]["mimeType"] == "application/json"
    missing = server.handle_request(_rpc("resources/read", params={"uri": "rag://nope"}))
    assert missing["error"]["code"] == -32002
    assert "Resource not found" in missing["error"]["message"]


def test_server_resources_read_provider_exception_maps_to_internal_error() -> None:
    registry = MCPResourceRegistry()
    registry.register(
        MCPResource(uri="x://boom", name="boom"),
        provider=lambda: 1 / 0,
    )
    server = MCPServer(resource_registry=registry)
    resp = server.handle_request(_rpc("resources/read", params={"uri": "x://boom"}))
    assert resp["error"]["code"] == -32603
    assert "Resource read error" in resp["error"]["message"]


def test_server_prompts_get_requires_name() -> None:
    resp = MCPServer().handle_request(_rpc("prompts/get", params={}))
    assert resp["error"]["code"] == -32602


def test_server_prompts_get_success_and_validation_errors() -> None:
    server = MCPServer()
    ok = server.handle_request(
        _rpc(
            "prompts/get",
            params={
                "name": "sec_10k_verification",
                "arguments": {
                    "ticker": "AAPL",
                    "fiscal_year": "FY2024",
                    "filing_excerpt": "x",
                    "model_claim": "y",
                },
            },
        )
    )
    assert ok["result"]["messages"][0]["role"] == "user"

    unknown = server.handle_request(_rpc("prompts/get", params={"name": "nope"}))
    assert unknown["error"]["code"] == -32602
    assert "not found" in unknown["error"]["message"]

    missing_arg = server.handle_request(
        _rpc("prompts/get", params={"name": "sec_10k_verification", "arguments": {}})
    )
    assert missing_arg["error"]["code"] == -32602
    assert "Missing required prompt argument" in missing_arg["error"]["message"]


class _ExplodingPromptRegistry(MCPPromptRegistry):
    def render(self, name: str, arguments: Dict[str, str]) -> Dict[str, Any]:
        raise RuntimeError("render blew up")


def test_server_prompts_get_generic_exception_maps_to_internal_error() -> None:
    server = MCPServer(prompt_registry=_ExplodingPromptRegistry())
    resp = server.handle_request(_rpc("prompts/get", params={"name": "anything"}))
    assert resp["error"]["code"] == -32603
    assert "Prompt render error: render blew up" in resp["error"]["message"]


def test_server_unknown_method_returns_method_not_found() -> None:
    resp = MCPServer().handle_request(_rpc("bogus/method"))
    assert resp["error"]["code"] == -32601
    assert "bogus/method" in resp["error"]["message"]


def test_server_handle_message_blank_and_parse_error() -> None:
    server = MCPServer()
    assert server.handle_message("   \n") is None
    out = json.loads(server.handle_message("{not json"))
    assert out["error"]["code"] == -32700
    assert "id" not in out


def test_server_handle_message_single_object_and_notification() -> None:
    server = MCPServer()
    out = json.loads(server.handle_message(json.dumps(_rpc("ping"))))
    assert out["result"] == {}
    assert server.handle_message(json.dumps({"method": "notifications/initialized"})) is None


def test_server_handle_message_batch_filters_non_dicts_and_notifications() -> None:
    server = MCPServer()
    batch = [
        _rpc("ping"),
        "junk",
        {"method": "notifications/initialized"},
    ]
    out = json.loads(server.handle_message(json.dumps(batch)))
    assert len(out) == 1
    assert out[0]["result"] == {}


def test_server_handle_message_batch_of_only_notifications_returns_none() -> None:
    server = MCPServer()
    batch = [{"method": "notifications/initialized"}, 5]
    assert server.handle_message(json.dumps(batch)) is None


def test_server_handle_message_scalar_json_returns_none() -> None:
    assert MCPServer().handle_message("42") is None


def test_server_run_stdio_writes_responses_only_for_requests(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stdin_lines = "\n".join(
        [
            json.dumps(_rpc("ping")),
            json.dumps({"method": "notifications/initialized"}),
            "",
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin_lines))
    MCPServer().run_stdio()
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln]
    assert len(lines) == 1
    assert json.loads(lines[0])["result"] == {}


def test_create_mcp_server_passes_config_and_session_handler_flag() -> None:
    cfg = MCPConfig(auth_token="tok")
    server = create_mcp_server(cfg)
    assert server.config is cfg
    assert server.session_handler is None
    authed = create_mcp_server(cfg, enable_session_handler=True)
    assert isinstance(authed.session_handler, MCPSessionHandler)
    assert authed.session_handler._auth_token == "tok"


def test_main_stdio_default_runs_server(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[MCPConfig] = []

    def fake_run(self: MCPServer) -> None:
        calls.append(self.config)

    monkeypatch.setattr(MCPServer, "run_stdio", fake_run)
    monkeypatch.setattr(sys, "argv", ["mcp"])
    main()
    assert len(calls) == 1
    assert calls[0].transport == MCPTransport.STDIO
    assert calls[0].log_level == "INFO"


def test_main_network_transport_logs_warning_and_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: List[MCPConfig] = []

    def fake_run(self: MCPServer) -> None:
        calls.append(self.config)

    monkeypatch.setattr(MCPServer, "run_stdio", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mcp", "--transport", "http", "--host", "0.0.0.0", "--port", "9001", "--debug"],
    )
    with caplog.at_level("WARNING"):
        main()
    assert calls[0].transport == MCPTransport.HTTP
    assert calls[0].port == 9001
    assert calls[0].debug is True
    assert calls[0].log_level == "DEBUG"
    assert any("listener initiated" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------- tools.py


def _echo_tool(handler: Any) -> MCPToolRegistry:
    reg = MCPToolRegistry()
    reg.register(MCPTool(name="t", description="d", handler=handler))
    return reg


def test_tool_registry_call_unknown_and_no_handler() -> None:
    reg = MCPToolRegistry()
    missing = reg.call("nope", {})
    assert missing.isError is True
    assert missing.metadata["error_type"] == "ToolNotFound"

    reg.register(MCPTool(name="bare", description="d"))
    no_handler = reg.call("bare", {})
    assert no_handler.isError is True
    assert no_handler.metadata["error_type"] == "NoHandler"


def test_tool_registry_call_return_type_normalisation() -> None:
    passthrough = ToolCallResult.text("raw")
    assert _echo_tool(lambda **_: passthrough).call("t", {}) is passthrough
    assert _echo_tool(lambda **_: "plain").call("t", {}).content[0]["text"] == "plain"
    as_json = _echo_tool(lambda **_: {"k": 1}).call("t", {}).content[0]["text"]
    assert json.loads(as_json) == {"k": 1}


def test_tool_registry_call_missing_required_argument() -> None:
    def needs_two(a: int, b: int) -> str:
        return str(a + b)

    res = _echo_tool(needs_two).call("t", {"a": 1})
    assert res.isError is True
    assert res.metadata["error_type"] == "InvalidArgument"
    assert "Missing required argument for tool 't'" in res.content[0]["text"]


def test_tool_registry_call_invalid_argument_type() -> None:
    def picky(**_: Any) -> str:
        raise TypeError("bad type")

    res = _echo_tool(picky).call("t", {})
    assert res.isError is True
    assert "Invalid arguments for tool 't'" in res.content[0]["text"]


def test_tool_registry_call_execution_error_wraps_exception() -> None:
    def boom(**_: Any) -> None:
        raise ValueError("kaboom")

    res = _echo_tool(boom).call("t", {})
    assert res.isError is True
    assert res.metadata["error_type"] == "ValueError"
    assert res.content[0]["text"] == "Tool execution failed: kaboom"


def test_default_tool_registry_has_expected_tools() -> None:
    reg = get_default_tool_registry()
    names = {t["name"] for t in reg.list_tools()}
    assert names == {
        "rag_evaluate",
        "rag_detect_hallucinations",
        "rag_risk_metrics",
        "rag_stress_test",
        "rag_feature_stats",
        "rag_cache_lookup",
        "rag_swarm_evaluate",
    }
    assert reg.get("missing") is None


def test_handle_rag_evaluate_dict_and_string_chunks_without_ticker() -> None:
    result = handle_rag_evaluate(
        query_text="What was net sales?",
        generated_answer="Net sales were 391.0 billion.",
        context_chunks=[
            {"text": "Net sales were 391.0 billion.", "chunk_id": "c-1"},
            {"content": "Gross margin was 46.2%."},
            "Plain string chunk about revenue.",
        ],
        mode="not-a-mode",
        numerical_targets=[{"metric_name": "net_sales", "expected_value": 391.0, "unit": "B"}],
    )
    assert 0.0 <= result["overall_score"] <= 1.0
    assert result["claim_verifications_count"] >= 0


def test_handle_rag_evaluate_typed_chunk_with_ticker() -> None:
    chunk = DocumentChunk(
        chunk_id="chunk-1",
        text="Apple net sales were 391.0 billion in FY2024.",
        doc_type=DocumentType.SEC_10K,
        ticker="AAPL",
    )
    result = handle_rag_evaluate(
        query_text="Net sales?",
        generated_answer="Apple net sales were 391.0 billion.",
        context_chunks=[chunk, {"text": "extra context"}],
        ticker="AAPL",
        mode="fast",
        numerical_targets=[{"metric_name": "x", "target_value": 1.0}],
    )
    assert "faithfulness_score" in result


def test_handle_rag_detect_hallucinations_returns_structure() -> None:
    result = handle_rag_detect_hallucinations(
        generated_answer="Revenue grew 500% to 9999 billion.",
        context_chunks=["Revenue was 391.0 billion in FY2024."],
    )
    assert set(result) == {
        "has_hallucinations",
        "numerical_distortions",
        "contradictions",
        "ungrounded_claims",
        "total_claims_checked",
    }
    assert isinstance(result["has_hallucinations"], bool)


def test_handle_rag_risk_metrics_argument_validation() -> None:
    missing = handle_rag_risk_metrics(returns=None)
    assert missing.isError is True and missing.metadata["error_type"] == "MissingArgument"

    empty_dict = handle_rag_risk_metrics(returns={})
    assert empty_dict.metadata["error_type"] == "MissingArgument"

    wrong_type = handle_rag_risk_metrics(returns="0.01,0.02")
    assert wrong_type.metadata["error_type"] == "InvalidArgument"

    bad_values = handle_rag_risk_metrics(returns=["x", "y"])
    assert bad_values.isError is True
    assert "Invalid return series" in bad_values.content[0]["text"]


def test_handle_rag_risk_metrics_success_with_benchmark() -> None:
    returns = [0.01, -0.02, 0.015, -0.01, 0.02, 0.005, -0.004, 0.011]
    bench = [0.008, -0.015, 0.012, -0.007, 0.018, 0.004, -0.003, 0.009]
    result = handle_rag_risk_metrics(returns=returns, benchmark_returns=bench)
    assert isinstance(result, dict)
    assert "sharpe_ratio" in result
    assert result["beta"] is not None


def test_handle_rag_stress_test_argument_validation() -> None:
    assert handle_rag_stress_test(returns=None).metadata["error_type"] == "MissingArgument"
    assert handle_rag_stress_test(returns={}).metadata["error_type"] == "MissingArgument"
    assert handle_rag_stress_test(returns=3.5).metadata["error_type"] == "InvalidArgument"
    bad = handle_rag_stress_test(returns=["a"])
    assert bad.isError is True
    assert "Invalid return series" in bad.content[0]["text"]


def test_handle_rag_stress_test_success_and_unknown_scenario_defaults_to_baseline() -> None:
    returns = [0.001 * ((i % 7) - 3) for i in range(60)]
    black = handle_rag_stress_test(
        returns=returns, num_simulations=10, horizon_days=5, scenario="black_swan"
    )
    assert black["scenario"] == "BLACK_SWAN"
    assert black["n_simulations"] == 10

    fallback = handle_rag_stress_test(
        returns=returns, num_simulations=10, horizon_days=5, scenario="made_up"
    )
    assert fallback["scenario"] == "BASELINE"


def test_handle_rag_feature_stats_filters_group_and_custom_store(tmp_path: Path) -> None:
    store_dir = str(tmp_path / "fs")
    filtered = handle_rag_feature_stats(feature_group="query", store_path=store_dir)
    assert filtered["total_registered_features"] >= 1
    assert all(d["group"] == "QUERY" for d in filtered["feature_definitions"])
    assert "storage_summary" in filtered

    unfiltered = handle_rag_feature_stats(feature_group="bogus", store_path=store_dir)
    assert unfiltered["total_registered_features"] >= filtered["total_registered_features"]


def test_handle_rag_feature_stats_default_store(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeStore:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.args = args

        def storage_summary(self) -> Dict[str, Any]:
            return {"files": 0}

    monkeypatch.setattr(tools_mod, "ParquetFeatureStore", _FakeStore)
    result = handle_rag_feature_stats()
    assert result["storage_summary"] == {"files": 0}


def test_handle_rag_cache_lookup_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = SemanticCache()
    monkeypatch.setattr(tools_mod, "_shared_semantic_cache", cache)

    stats = handle_rag_cache_lookup(action="stats")
    assert stats["action"] == "STATS"
    assert "total_entries" in stats["stats"]

    missing_text = handle_rag_cache_lookup(query_text=None, action="GET")
    assert missing_text.isError is True
    assert missing_text.metadata["error_type"] == "MissingArgument"

    miss = handle_rag_cache_lookup(query_text="zebra xylophone", action="GET")
    assert miss == {"action": "GET", "hit": False, "query_text": "zebra xylophone"}

    cache.put("net sales fy2024", {"answer": 391})
    hit = handle_rag_cache_lookup(query_text="net sales fy2024", action="GET")
    assert hit["hit"] is True
    assert hit["cached_data"] == {"answer": 391}

    cleared = handle_rag_cache_lookup(action="CLEAR")
    assert cleared == {"action": "CLEAR", "success": True, "size": 0}


def test_handle_rag_swarm_evaluate_mixed_chunks_with_returns() -> None:
    chunk = DocumentChunk(
        chunk_id="chunk-9",
        text="Services revenue reached 96.2 billion.",
        doc_type=DocumentType.SEC_10K,
        ticker="AAPL",
    )
    result = handle_rag_swarm_evaluate(
        query_text="Services revenue?",
        generated_answer="Services revenue reached 96.2 billion.",
        context_chunks=[chunk, {"text": "dict chunk", "chunk_id": "d-1"}, "string chunk"],
        ticker="AAPL",
        returns=[0.01, -0.005, 0.007, -0.002, 0.004],
        mode="balanced",
    )
    assert result["workflow_id"]
    assert "status" in result
    assert "steps_completed" in result


def test_get_default_tool_registry_call_rejects_missing_args_via_server() -> None:
    resp = MCPServer().handle_request(
        _rpc("tools/call", params={"name": "rag_risk_metrics", "arguments": {}})
    )
    assert resp["result"]["isError"] is True
    assert "Missing required argument" in resp["result"]["content"][0]["text"]


# ---------------------------------------------------------------- handlers.py


def test_session_handler_auth_validation_and_lifecycle() -> None:
    handler = MCPSessionHandler(auth_token="secret", session_ttl_seconds=60.0)
    bad = handler.create_session(auth_token="wrong")
    good = handler.create_session(client_info={"name": "c"}, auth_token="secret")
    assert bad.is_authenticated is False
    assert good.is_authenticated is True
    assert good.client_info == {"name": "c"}

    assert handler.validate_session(bad.session_id) is False
    assert handler.validate_session(good.session_id) is True
    assert handler.validate_session("unknown") is False

    assert handler.touch_session(good.session_id) is True
    assert handler.get_session(good.session_id).request_count == 1
    assert handler.touch_session("unknown") is False

    active_ids = {s.session_id for s in handler.list_active_sessions()}
    assert active_ids == {good.session_id}

    assert handler.close_session(good.session_id) is True
    assert handler.close_session(good.session_id) is False


def test_session_handler_expired_sessions_are_invalid() -> None:
    handler = MCPSessionHandler(session_ttl_seconds=-1.0)
    session = handler.create_session()
    assert handler.validate_session(session.session_id) is False
    assert handler.list_active_sessions() == []


def test_notification_dispatcher_topic_wildcard_and_errors() -> None:
    dispatcher = MCPNotificationDispatcher()
    seen: List[str] = []

    def topic_listener(topic: str, payload: Dict[str, Any]) -> None:
        seen.append(f"topic:{topic}")

    def wildcard_listener(topic: str, payload: Dict[str, Any]) -> None:
        seen.append(f"wild:{topic}")

    def broken(topic: str, payload: Dict[str, Any]) -> None:
        raise RuntimeError("listener failed")

    dispatcher.subscribe("evt", topic_listener)
    dispatcher.subscribe("*", wildcard_listener)
    dispatcher.subscribe("evt", broken)
    assert dispatcher.get_subscribers_count("evt") == 2

    delivered = dispatcher.publish("evt", {"x": 1})
    assert delivered == 2
    assert seen == ["topic:evt", "wild:evt"]

    dispatcher.unsubscribe("evt", broken)
    assert dispatcher.get_subscribers_count("evt") == 1
    dispatcher.unsubscribe("unknown-topic", broken)
    assert dispatcher.publish("nobody", {}) == 1


def test_notification_dispatcher_does_not_double_deliver_wildcard_listener() -> None:
    dispatcher = MCPNotificationDispatcher()
    hits: List[str] = []

    def both(topic: str, payload: Dict[str, Any]) -> None:
        hits.append(topic)

    dispatcher.subscribe("evt", both)
    dispatcher.subscribe("*", both)
    assert dispatcher.publish("evt", {}) == 1
    assert hits == ["evt"]


class _FakeTelemetry:
    def __init__(self) -> None:
        self.recorded: List[Any] = []

    def record_evaluation(self, metrics: Any) -> None:
        self.recorded.append(metrics)


class _FakeFeatureStore:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.written: List[Any] = []

    def write_records(self, records: List[Any]) -> None:
        if self.fail:
            raise OSError("disk full")
        self.written.extend(records)


def _eval_registry(payload: Any) -> MCPToolRegistry:
    reg = MCPToolRegistry()
    reg.register(
        MCPTool(
            name="rag_evaluate",
            description="fake evaluate",
            handler=lambda **_: payload,
        )
    )
    return reg


_EVAL_PAYLOAD = {
    "faithfulness_score": 0.9,
    "answer_relevance_score": 0.8,
    "context_recall_score": 0.7,
    "context_precision_score": 0.6,
    "citation_grounding_score": 0.5,
    "hallucination_rate": 0.1,
    "overall_pass": True,
    "evaluation_latency_ms": 1.0,
}


def test_integration_execute_tool_records_stats_telemetry_and_features() -> None:
    telemetry = _FakeTelemetry()
    store = _FakeFeatureStore()
    dispatcher = MCPNotificationDispatcher()
    events: List[Dict[str, Any]] = []
    dispatcher.subscribe("tool_executed", lambda t, p: events.append(p))
    handler = MCPIntegrationHandler(
        tool_registry=_eval_registry(_EVAL_PAYLOAD),
        telemetry_collector=telemetry,  # type: ignore[arg-type]
        feature_store=store,  # type: ignore[arg-type]
        notification_dispatcher=dispatcher,
    )
    args = {"query_text": "Q?", "generated_answer": "A", "context_chunks": []}
    res = handler.execute_tool("rag_evaluate", args)
    assert res.isError is False
    assert len(telemetry.recorded) == 1
    assert len(store.written) == 3
    assert events[0]["tool_name"] == "rag_evaluate"

    stats = handler.get_execution_stats()
    assert stats["total_invocations"] == 1
    assert stats["stats_by_tool"]["rag_evaluate"]["call_count"] == 1
    handler.reset_stats()
    assert handler.get_execution_stats()["total_invocations"] == 0


def test_integration_post_execution_skips_empty_content_and_swallows_errors() -> None:
    empty = MCPToolRegistry()
    empty.register(
        MCPTool(
            name="rag_evaluate",
            description="returns nothing",
            handler=lambda **_: ToolCallResult(content=[]),
        )
    )
    telemetry = _FakeTelemetry()
    handler = MCPIntegrationHandler(tool_registry=empty, telemetry_collector=telemetry)  # type: ignore[arg-type]
    handler.execute_tool("rag_evaluate", {})
    assert telemetry.recorded == []

    failing = MCPIntegrationHandler(
        tool_registry=_eval_registry("not json"),
        feature_store=_FakeFeatureStore(fail=True),  # type: ignore[arg-type]
    )
    res = failing.execute_tool("rag_evaluate", {"query_text": "q"})
    assert res.isError is False


def test_integration_execute_tool_error_counted_and_not_ingested() -> None:
    telemetry = _FakeTelemetry()
    handler = MCPIntegrationHandler(telemetry_collector=telemetry)  # type: ignore[arg-type]
    res = handler.execute_tool("unknown_tool", {})
    assert res.isError is True
    stats = handler.get_execution_stats()
    assert stats["total_errors"] == 1
    assert telemetry.recorded == []


def test_integration_dispatch_jsonrpc_routes() -> None:
    handler = MCPIntegrationHandler(tool_registry=_eval_registry(_EVAL_PAYLOAD))

    no_name = handler.dispatch_jsonrpc({"id": 1, "method": "tools/call", "params": {}})
    assert no_name["error"]["code"] == -32602

    called = handler.dispatch_jsonrpc(
        {
            "id": 2,
            "method": "tools/call",
            "params": {"name": "rag_evaluate", "arguments": {"query_text": "q"}},
        }
    )
    assert called["result"]["isError"] is False

    fallthrough = handler.dispatch_jsonrpc({"id": 3, "method": "ping"})
    assert fallthrough["error"]["code"] == -32601

    server_backed = MCPIntegrationHandler(server=MCPServer())
    delegated = server_backed.dispatch_jsonrpc({"id": 4, "method": "ping"})
    assert delegated["result"] == {}


def test_integration_handle_batch_evaluation_success_and_error() -> None:
    handler = MCPIntegrationHandler(tool_registry=_eval_registry(_EVAL_PAYLOAD))
    results = handler.handle_batch_evaluation(
        [{"query_text": "q1", "generated_answer": "a1"}],
        mode="FAST",
    )
    assert results == [_EVAL_PAYLOAD]

    failing = MCPIntegrationHandler(tool_registry=MCPToolRegistry())
    errors = failing.handle_batch_evaluation([{"query_text": "q"}])
    assert errors[0]["error"] is True
    assert errors[0]["details"]["error_type"] == "ToolNotFound"


def test_integration_handle_batch_evaluation_empty_content_is_error() -> None:
    reg = MCPToolRegistry()
    reg.register(
        MCPTool(
            name="rag_evaluate",
            description="no content",
            handler=lambda **_: ToolCallResult(content=[], metadata={"k": "v"}),
        )
    )
    handler = MCPIntegrationHandler(tool_registry=reg)
    out = handler.handle_batch_evaluation([{"query_text": "q"}])
    assert out == [{"error": True, "details": {"k": "v"}}]


# ---------------------------------------------------------------- resources.py


def test_resource_registry_static_text_and_missing_text() -> None:
    reg = MCPResourceRegistry()
    reg.register(MCPResource(uri="x://static", name="static", text="hello"))
    reg.register(MCPResource(uri="x://empty", name="empty"))
    assert reg.get("x://static") is not None
    assert reg.get("x://nope") is None
    assert reg.read("x://static")["contents"][0]["text"] == "hello"
    assert reg.read("x://empty")["contents"][0]["text"] == ""
    assert {r["uri"] for r in reg.list_resources()} == {"x://static", "x://empty"}


def test_resource_registry_read_unknown_uri_raises_key_error() -> None:
    with pytest.raises(KeyError):
        MCPResourceRegistry().read("x://missing")


def test_default_resource_providers_return_json() -> None:
    reg = get_default_resource_registry()
    for uri in [
        "rag://system/health",
        "rag://features/schema",
        "rag://finance/scenarios",
        "rag://evaluations/summary",
    ]:
        payload = json.loads(reg.read(uri)["contents"][0]["text"])
        assert isinstance(payload, dict)

    health = json.loads(reg.read("rag://system/health")["contents"][0]["text"])
    assert health["status"] == "HEALTHY"
    scenarios = json.loads(reg.read("rag://finance/scenarios")["contents"][0]["text"])
    assert any(s["name"] == "BLACK_SWAN" for s in scenarios["scenarios"])


# ---------------------------------------------------------------- models.py


def test_mcp_config_is_frozen_and_defaults() -> None:
    cfg = MCPConfig()
    assert cfg.transport == MCPTransport.STDIO
    assert cfg.port == 8000
    with pytest.raises(ValidationError):
        cfg.port = 9  # type: ignore[misc]


def test_mcp_tool_builds_input_schema_from_parameters() -> None:
    tool = MCPTool(
        name="calc",
        description="calc tool",
        parameters=[
            ToolParameter(name="a", type="number", description="first", required=True),
            ToolParameter(name="b", type="number", required=False),
            {"name": "c", "type": "string", "description": "third"},
        ],
    )
    assert tool.inputSchema["type"] == "object"
    assert set(tool.inputSchema["properties"]) == {"a", "b", "c"}
    assert tool.inputSchema["properties"]["a"] == {"type": "number", "description": "first"}
    assert tool.inputSchema["properties"]["b"] == {"type": "number"}
    assert tool.inputSchema["required"] == ["a", "c"]


def test_mcp_tool_keeps_extra_schema_keys_when_building_from_parameters() -> None:
    tool = MCPTool(
        name="calc",
        description="d",
        parameters=[{"name": "x"}],
        inputSchema={"type": "object", "additionalProperties": False},
    )
    assert tool.inputSchema["additionalProperties"] is False
    assert tool.inputSchema["properties"] == {"x": {"type": "string"}}


def test_mcp_tool_keeps_explicit_properties_schema() -> None:
    explicit = {"type": "object", "properties": {"z": {"type": "integer"}}, "required": ["z"]}
    tool = MCPTool(
        name="explicit",
        description="d",
        parameters=[{"name": "ignored"}],
        inputSchema=explicit,
    )
    assert tool.inputSchema == explicit


def test_tool_call_result_text_helper_defaults() -> None:
    res = ToolCallResult.text("ok")
    assert res.content == [{"type": "text", "text": "ok"}]
    assert res.isError is False
    assert res.metadata == {}
    err = ToolCallResult.text("bad", is_error=True, metadata={"k": 1})
    assert err.isError is True
    assert err.metadata == {"k": 1}


def test_jsonrpc_request_and_session_defaults() -> None:
    req = JSONRPCRequest(method="ping")
    assert req.jsonrpc == "2.0"
    assert req.id is None
    assert req.params is None

    session = MCPSession(session_id="s-1")
    assert session.protocol_version == "2024-11-05"
    assert session.is_authenticated is True
    assert session.request_count == 0
    assert session.created_at > 0
    assert session.last_active_at > 0


def test_tool_execution_stats_defaults_and_prompt_models() -> None:
    stats = ToolExecutionStats(tool_name="t")
    assert stats.call_count == 0
    assert stats.last_executed_at is None

    prompt = MCPPrompt(
        name="p",
        description="d",
        arguments=[MCPPromptArgument(name="a")],
    )
    assert prompt.template is None
    assert prompt.arguments[0].required is True
