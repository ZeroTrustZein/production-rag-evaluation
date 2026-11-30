"""Branch coverage for agent swarm orchestration edge cases (orchestrator, handlers, specialized)."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from production_rag_evaluation.agents import orchestrator as orchestrator_module
from production_rag_evaluation.agents.base import AgentRegistry, BaseAgent
from production_rag_evaluation.agents.handlers import (
    AgentMessageBroker,
    AgentWorkflowIntegrationHandler,
    WorkflowEventDispatcher,
    WorkflowTelemetryBridge,
)
from production_rag_evaluation.agents.models import (
    AgentMessage,
    AgentRole,
    AgentWorkflowConfig,
    StepExecutionMode,
    WorkflowExecutionResult,
    WorkflowPlan,
    WorkflowStatus,
    WorkflowStep,
)
from production_rag_evaluation.agents.orchestrator import AgentSwarmOrchestrator
from production_rag_evaluation.agents.specialized import (
    AuditorAgent,
    EvaluatorAgent,
    PlannerAgent,
    SynthesizerAgent,
)
from production_rag_evaluation.finance.telemetry import RiskTelemetryCollector
from production_rag_evaluation.models.schemas import (
    AlertSeverity,
    DocumentChunk,
    HallucinationFinding,
    HallucinationType,
    RAGQuery,
    RAGResponse,
    RiskMetrics,
    Severity,
)

# COORDINATOR has no default agent, so stubs never collide with the swarm defaults.
STUB_ROLE = AgentRole.COORDINATOR


class StubAgent(BaseAgent):
    """Agent that fails the first `failures` calls, then returns `output`."""

    def __init__(
        self, role: AgentRole = STUB_ROLE, output: Dict[str, Any] | None = None, failures: int = 0
    ):
        super().__init__(name=f"stub-{role.value}", role=role)
        self.output = output or {}
        self.failures = failures
        self.calls = 0

    def execute(self, step: WorkflowStep, context: Dict[str, Any]) -> Dict[str, Any]:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("stub failed")
        return self.output


def make_orchestrator(
    *agents: BaseAgent,
    config: AgentWorkflowConfig | None = None,
    message_broker: Any = None,
) -> AgentSwarmOrchestrator:
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    return AgentSwarmOrchestrator(registry=registry, config=config, message_broker=message_broker)


def make_inputs() -> tuple[RAGQuery, RAGResponse]:
    query = RAGQuery(query_id="q-agents", ticker="AAPL", query_text="Sales?")
    response = RAGResponse(query_id=query.query_id, generated_answer="Sales were stable.")
    return query, response


def make_plan(*steps: WorkflowStep) -> WorkflowPlan:
    return WorkflowPlan(query_id="q-agents", steps=list(steps))


def test_registry_clear_empties_agents() -> None:
    registry = AgentRegistry()
    registry.register(PlannerAgent())
    registry.clear()
    assert registry.count() == 0


def test_dispatcher_unsubscribe_unknown_and_listener_error_isolated() -> None:
    dispatcher = WorkflowEventDispatcher()
    assert dispatcher.unsubscribe("missing", lambda event, payload: None) is False

    def broken(event: str, payload: Dict[str, Any]) -> None:
        raise ValueError("listener failed")

    dispatcher.subscribe("event", broken)
    assert dispatcher.publish("event", {}) == 0


def test_broker_history_eviction_drops_oldest() -> None:
    registry = AgentRegistry()
    broker = AgentMessageBroker(max_history=1)
    first = AgentMessage(sender="a", receiver="missing", role=AgentRole.PLANNER, content="1")
    second = AgentMessage(sender="b", receiver="missing", role=AgentRole.PLANNER, content="2")
    assert broker.route_message(first, registry) is False
    assert broker.route_message(second, registry) is False
    assert broker.get_history() == [second]


def test_telemetry_bridge_survives_raising_listener() -> None:
    collector = RiskTelemetryCollector()
    seen: List[AlertSeverity] = []

    def broken(alert: Any) -> None:
        raise RuntimeError("listener failed")

    collector.add_alert_listener(broken)
    collector.add_alert_listener(lambda alert: seen.append(alert.severity))
    bridge = WorkflowTelemetryBridge(collector)
    plan = make_plan()

    failed = WorkflowExecutionResult(
        workflow_id="failed-id", status=WorkflowStatus.FAILED, plan=plan, error="oops"
    )
    finding = HallucinationFinding(
        finding_type=HallucinationType.NUMERICAL_DISTORTION,
        severity=Severity.CRITICAL,
        claim_text="wrong",
        explanation="bad claim",
    )
    risk = RiskMetrics(
        sharpe_ratio=0.0,
        sortino_ratio=0.0,
        max_drawdown=0.3,
        calmar_ratio=0.0,
        annualized_return=0.0,
        annualized_volatility=0.0,
        downside_deviation=0.0,
        var_95=0.0,
        cvar_95=0.0,
    )
    hal = WorkflowExecutionResult(
        workflow_id="risk-id", plan=plan, findings=[finding], risk_metrics=risk
    )

    assert len(bridge.record_workflow_result(failed)) == 1
    alerts = bridge.record_workflow_result(hal)
    assert len(alerts) == 2
    assert seen == [AlertSeverity.CRITICAL, AlertSeverity.CRITICAL, AlertSeverity.WARNING]


def test_orchestrator_creates_missing_planner_and_falls_back_for_non_planner() -> None:
    query, response = make_inputs()

    orchestrator = make_orchestrator()
    orchestrator.registry.unregister("planner-agent")
    assert orchestrator.create_plan(query, response).steps

    stub_planner = StubAgent(role=AgentRole.PLANNER)
    other = make_orchestrator(stub_planner)
    assert other.create_plan(query, response).steps


def test_orchestrator_cycle_falls_back_to_declaration_order() -> None:
    a = WorkflowStep(step_id="a", name="a", agent_role=AgentRole.PLANNER, dependencies=["b"])
    b = WorkflowStep(step_id="b", name="b", agent_role=AgentRole.EVALUATOR, dependencies=["a"])
    cycle = make_plan(a, b)
    orchestrator = make_orchestrator()
    assert orchestrator._build_execution_order(cycle) == [a, b]
    assert orchestrator._build_execution_waves(cycle) == [[a], [b]]


def test_invalid_dag_fails_without_running_steps() -> None:
    query, response = make_inputs()
    bad = WorkflowStep(name="bad", agent_role=AgentRole.PLANNER, dependencies=["absent"])
    result = make_orchestrator().execute_workflow(query, response, plan=make_plan(bad))
    assert result.status == WorkflowStatus.FAILED
    assert result.error and "unknown dependency" in result.error
    assert bad.status == WorkflowStatus.PENDING


def test_step_without_agent_and_exhausted_retries_fail() -> None:
    orchestrator = make_orchestrator()
    no_agent = WorkflowStep(name="none", agent_role=AgentRole.COORDINATOR)
    _, _, error = orchestrator._execute_step_with_retry(no_agent, {})
    assert isinstance(error, RuntimeError)
    assert no_agent.status == WorkflowStatus.FAILED

    always_fail = StubAgent(failures=10)
    orchestrator = make_orchestrator(always_fail)
    step = WorkflowStep(name="boom", agent_role=STUB_ROLE)
    _, out, error = orchestrator._execute_step_with_retry(step, {})
    assert out is None and isinstance(error, RuntimeError)
    assert step.status == WorkflowStatus.FAILED
    assert step.error == "stub failed"
    assert always_fail.calls == 1


def test_auto_retry_recovers_after_transient_failure() -> None:
    flaky = StubAgent(output={"ok": True}, failures=1)
    config = AgentWorkflowConfig(auto_retry_failed_steps=True, max_retries=1)
    orchestrator = make_orchestrator(flaky, config=config)
    step = WorkflowStep(name="retry", agent_role=STUB_ROLE)
    executed, out, error = orchestrator._execute_step_with_retry(step, {})
    assert error is None and out == {"ok": True}
    assert executed.status == WorkflowStatus.COMPLETED
    assert flaky.calls == 2


def test_timeout_cancels_remaining_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    query, response = make_inputs()
    ticks = iter([0.0])
    monkeypatch.setattr(orchestrator_module.time, "perf_counter", lambda: next(ticks, 1.0))
    orchestrator = make_orchestrator(
        config=AgentWorkflowConfig(timeout_seconds=0.01),
    )
    step = WorkflowStep(name="timeout", agent_role=AgentRole.PLANNER)
    result = orchestrator.execute_workflow(query, response, plan=make_plan(step))
    assert result.status == WorkflowStatus.FAILED
    assert result.error == "Workflow timed out after 0.0s"
    assert step.status == WorkflowStatus.CANCELLED


def test_sequential_failure_stops_later_waves() -> None:
    query, response = make_inputs()
    config = AgentWorkflowConfig(concurrency_limit=1)
    orchestrator = make_orchestrator(StubAgent(failures=10), config=config)
    first = WorkflowStep(name="first", agent_role=STUB_ROLE)
    second = WorkflowStep(name="second", agent_role=AgentRole.PLANNER, dependencies=[first.step_id])
    result = orchestrator.execute_workflow(query, response, plan=make_plan(first, second))
    assert result.status == WorkflowStatus.FAILED
    assert result.error == "stub failed"
    assert second.status == WorkflowStatus.PENDING


def test_parallel_failure_marks_workflow_failed() -> None:
    query, response = make_inputs()
    orchestrator = make_orchestrator(StubAgent(failures=10))
    bad = WorkflowStep(name="bad", agent_role=STUB_ROLE, mode=StepExecutionMode.PARALLEL)
    ok = WorkflowStep(name="ok", agent_role=AgentRole.PLANNER, mode=StepExecutionMode.PARALLEL)
    result = orchestrator.execute_workflow(query, response, plan=make_plan(bad, ok))
    assert result.status == WorkflowStatus.FAILED
    assert result.error == "stub failed"


def test_halt_on_critical_hallucination_stops_workflow() -> None:
    query, response = make_inputs()
    auditor = StubAgent(output={"has_critical_findings": True})
    config = AgentWorkflowConfig(halt_on_high_severity_hallucination=True)
    orchestrator = make_orchestrator(auditor, config=config)
    step = WorkflowStep(name="audit", agent_role=STUB_ROLE)
    result = orchestrator.execute_workflow(query, response, plan=make_plan(step))
    assert result.error == "Halting workflow: Critical hallucination detected."


def test_route_messages_via_broker() -> None:
    broker = AgentMessageBroker()
    orchestrator = make_orchestrator(message_broker=broker)
    message = AgentMessage(
        sender="x", receiver="planner-agent", role=AgentRole.PLANNER, content="hi"
    )
    orchestrator.route_messages([message])
    assert broker.total_messages == 1


def test_specialized_agents_branches(sample_chunk_apple: DocumentChunk) -> None:
    query, response = make_inputs()
    response = response.model_copy(update={"retrieved_chunks": [sample_chunk_apple]})
    context: Dict[str, Any] = {"query": query, "response": response}

    plan = PlannerAgent().execute(WorkflowStep(name="plan", agent_role=AgentRole.PLANNER), context)
    assert plan["step_count"] == 4

    evaluated = EvaluatorAgent().execute(
        WorkflowStep(name="eval", agent_role=AgentRole.EVALUATOR, inputs={"mode": "not-a-mode"}),
        {**context, "messages": []},
    )
    assert "faithfulness_score" in evaluated

    audit = AuditorAgent().execute(
        WorkflowStep(name="audit", agent_role=AgentRole.AUDITOR, inputs={"mode": "FAST"}),
        context,
    )
    assert audit["finding_count"] == len(audit["findings"])


def test_synthesizer_recommendation_branches() -> None:
    synth = SynthesizerAgent()
    step = WorkflowStep(name="synth", agent_role=AgentRole.SYNTHESIZER)

    breach = synth.execute(
        step,
        {"step_results": {"financial_risk_analysis": {"hallucination_breach_rate": 0.2}}},
    )
    assert len(breach["recommendations"]) == 2
    assert breach["recommendations"][0].startswith("High risk breach rate")

    warnings = synth.execute(
        step,
        {"step_results": {"hallucination_audit": {"finding_count": 1}}},
    )
    assert warnings["recommendations"] == [
        "Response passed with minor warnings; monitor drift in feature store."
    ]


def test_failed_workflow_publishes_failed_event() -> None:
    query, response = make_inputs()

    class FailingOrchestrator:
        def execute_workflow(self, **kwargs: Any) -> WorkflowExecutionResult:
            return WorkflowExecutionResult(
                workflow_id="failed",
                status=WorkflowStatus.FAILED,
                plan=make_plan(),
                error="execution failed",
            )

    handler = AgentWorkflowIntegrationHandler(orchestrator=FailingOrchestrator())  # type: ignore[arg-type]
    events: List[str] = []
    handler.event_dispatcher.subscribe(
        "workflow_failed", lambda event, payload: events.append(event)
    )
    result = handler.execute_and_record(query, response, use_cache=False)
    assert result.status == WorkflowStatus.FAILED
    assert events == ["workflow_failed"]
    assert handler.get_execution_stats()["total_errors"] == 1
    handler.reset_stats()
    assert handler.get_execution_stats()["total_executions"] == 0
