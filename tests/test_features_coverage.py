"""Branch coverage for feature extraction, storage, and drift handling."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from production_rag_evaluation.features.drift import FeatureDriftDetector
from production_rag_evaluation.features.extractors import (
    ChunkFeatureExtractor,
    EvaluationFeatureExtractor,
    FinancialFeatureExtractor,
    QueryFeatureExtractor,
    ResponseFeatureExtractor,
)
from production_rag_evaluation.features.handlers import (
    FeatureCompactionHandler,
    FeatureExportHandler,
)
from production_rag_evaluation.features.models import (
    ExportFormat,
    FeatureDefinition,
    FeatureDriftReport,
    FeatureGroup,
    FeatureRecord,
    FeatureSchema,
    FeatureValueType,
    ensure_utc,
)
from production_rag_evaluation.features.pipeline import StreamingFeaturePipeline
from production_rag_evaluation.features.registry import FeatureRegistry
from production_rag_evaluation.features.store import ParquetFeatureStore
from production_rag_evaluation.models.schemas import (
    AlertSeverity,
    Citation,
    DocumentChunk,
    EvaluationMetrics,
    RAGQuery,
    RAGResponse,
    RiskMetrics,
    RiskProfile,
)


def _record(
    entity_id: str,
    group: FeatureGroup = FeatureGroup.QUERY,
    **features: object,
) -> FeatureRecord:
    return FeatureRecord(entity_id=entity_id, feature_group=group, features=features)


def _risk_metrics(**overrides: object) -> RiskMetrics:
    values: dict[str, object] = {
        "sharpe_ratio": 1.0,
        "sortino_ratio": 1.2,
        "max_drawdown": 0.05,
        "calmar_ratio": 2.0,
        "annualized_return": 0.1,
        "annualized_volatility": 0.1,
        "downside_deviation": 0.04,
        "var_95": 0.02,
        "cvar_95": 0.03,
    }
    values.update(overrides)
    return RiskMetrics(**values)


def _evaluation_metrics(**overrides: object) -> EvaluationMetrics:
    values: dict[str, object] = {
        "faithfulness_score": 0.9,
        "answer_relevance_score": 0.8,
        "context_recall_score": 0.85,
        "context_precision_score": 0.9,
        "citation_grounding_score": 0.95,
        "hallucination_rate": 0.0,
        "overall_pass": True,
    }
    values.update(overrides)
    return EvaluationMetrics(**values)


def test_ensure_utc_and_feature_value_type_branches() -> None:
    naive = datetime(2024, 1, 1)
    assert ensure_utc(naive).tzinfo == timezone.utc
    aware = datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=2)))
    assert ensure_utc(aware) is aware
    assert ensure_utc("not-a-timestamp").tzinfo == timezone.utc
    assert ensure_utc("2024-01-01T00:00:00+00:00").year == 2024
    assert ensure_utc(object()).tzinfo == timezone.utc

    assert not FeatureValueType.FLOAT.is_valid(None)
    assert FeatureValueType.BOOLEAN.is_valid(True)
    assert not FeatureValueType.BOOLEAN.is_valid(1)
    assert FeatureValueType.INT.is_valid(1)
    assert not FeatureValueType.INT.is_valid(True)
    assert FeatureValueType.FLOAT.is_valid(1)
    assert not FeatureValueType.FLOAT.is_valid(False)
    assert FeatureValueType.STRING.is_valid("x")
    assert FeatureValueType.TIMESTAMP.is_valid(naive)
    assert FeatureValueType.TIMESTAMP.is_valid("today")
    assert FeatureValueType.LIST_FLOAT.is_valid((1, 2.0))
    assert FeatureValueType.LIST_FLOAT.is_valid(np.array([1.0]))
    assert not FeatureValueType.LIST_FLOAT.is_valid([True])
    assert not FeatureValueType.LIST_FLOAT.is_valid("1")


def test_schema_helpers_and_registry_validation() -> None:
    schema = FeatureSchema(
        name="test",
        feature_group=FeatureGroup.QUERY,
        features=[
            FeatureDefinition(
                name="required",
                feature_group=FeatureGroup.QUERY,
                value_type=FeatureValueType.INT,
                nullable=False,
            ),
            FeatureDefinition(
                name="optional",
                feature_group=FeatureGroup.QUERY,
                value_type=FeatureValueType.STRING,
            ),
        ],
    )
    assert schema.names() == ["required", "optional"]
    assert schema.get_feature("missing") is None
    registry = FeatureRegistry(load_defaults=False)
    assert registry.get_schema(FeatureGroup.QUERY) is None
    assert registry.list_definitions(FeatureGroup.QUERY) == []
    registry.register_schema(schema)
    assert registry.get_feature_definition(FeatureGroup.QUERY, "required") == schema.features[0]
    assert registry.get_feature_definition(FeatureGroup.QUERY, "missing") is None
    assert (
        FeatureRegistry(load_defaults=False).get_feature_definition(FeatureGroup.QUERY, "required")
        is None
    )

    lenient_unknown = registry.validate_record(_record("x", unknown=1))
    assert lenient_unknown.valid and lenient_unknown.warnings
    strict_unknown = registry.validate_record(_record("x", unknown=1), strict=True)
    assert not strict_unknown.valid and "Unrecognized" in strict_unknown.errors[0]
    wrong_type = registry.validate_record(_record("x", required=True))
    assert not wrong_type.valid and any("expected INT" in e for e in wrong_type.errors)
    null_required = registry.validate_record(_record("x", required=None))
    assert any("Non-nullable" in e for e in null_required.errors)
    missing_required = registry.validate_record(_record("x"), strict=True)
    assert any("missing" in error for error in missing_required.errors)
    assert registry.validate_record(_record("x")).valid

    unknown_group = _record("x", FeatureGroup.FINANCIAL)
    assert registry.validate_record(unknown_group).warnings
    assert registry.validate_record(unknown_group, strict=True).errors


def test_extractors_validate_and_handle_edge_inputs(sample_chunk_apple: DocumentChunk) -> None:
    query_extractor = QueryFeatureExtractor()
    query = RAGQuery(query_id="q1", query_text="Revenue grew 5.5%", ticker="AAPL")
    query_record = query_extractor.extract(query)
    assert query_record.features["has_ticker"] is True
    assert query_record.features["has_numerical_target"] is True
    assert query_extractor.feature_group == FeatureGroup.QUERY
    assert query_extractor.validate(query_record)
    assert not query_extractor.validate(_record("x", FeatureGroup.CHUNK))
    assert not query_extractor.validate(
        _record("x", query_extractor.feature_group, query_char_len="wrong")
    )
    assert query_extractor.validate(
        _record(
            "x",
            query_extractor.feature_group,
            query_char_len=1,
            query_word_count=1,
            has_ticker=True,
            financial_intent_density=0.0,
            has_numerical_target=False,
        )
    )

    chunk_extractor = ChunkFeatureExtractor()
    chunk_record = chunk_extractor.extract(sample_chunk_apple.model_copy(update={"text": ""}))
    assert chunk_record.features["numerical_token_density"] == 0.0
    assert chunk_record.features["has_tables"] is False
    table_chunk = sample_chunk_apple.model_copy(update={"text": "Revenue | 10\t---"})
    assert chunk_extractor.extract(table_chunk).features["has_tables"] is True

    response_extractor = ResponseFeatureExtractor()
    empty_context = RAGResponse(
        query_id="q1",
        generated_answer="",
        citations=[Citation(chunk_id="c1", quote="quoted")],
    )
    assert response_extractor.extract(empty_context).features["citation_ratio"] == 1.0

    evaluation_extractor = EvaluationFeatureExtractor()
    metrics = _evaluation_metrics(metadata={"query_id": "q-metadata"})
    assert evaluation_extractor.extract(metrics).entity_id == "q-metadata"
    assert evaluation_extractor.extract(_evaluation_metrics()).entity_id == "eval_record"
    metrics.metadata["evaluation_id"] = 7
    assert evaluation_extractor.extract(metrics).entity_id == "7"


def test_base_validate_rejects_missing_or_null_non_nullable_features() -> None:
    schema = FeatureSchema(
        name="strict",
        feature_group=FeatureGroup.QUERY,
        features=[
            FeatureDefinition(
                name="must_have",
                feature_group=FeatureGroup.QUERY,
                value_type=FeatureValueType.INT,
                nullable=False,
            )
        ],
    )

    class StrictExtractor(QueryFeatureExtractor):
        def __init__(self) -> None:
            super(QueryFeatureExtractor, self).__init__(schema)

    extractor = StrictExtractor()
    assert not extractor.validate(_record("x", FeatureGroup.QUERY))
    assert not extractor.validate(_record("x", FeatureGroup.QUERY, must_have=None))
    assert extractor.validate(_record("x", FeatureGroup.QUERY, must_have=1))


def test_financial_extractor_accepts_supported_types_and_profiles() -> None:
    extractor = FinancialFeatureExtractor()
    assert extractor.extract([0.01, -0.01, 0.02]).feature_group == FeatureGroup.FINANCIAL
    assert extractor.extract(np.array([0.01, -0.01, 0.02])).features["risk_profile"]
    assert extractor.extract(_risk_metrics()).features["risk_profile"] == "CONSERVATIVE"
    assert (
        extractor.extract(_risk_metrics(max_drawdown=0.15)).features["risk_profile"] == "BALANCED"
    )
    assert (
        extractor.extract(_risk_metrics(annualized_volatility=0.35)).features["risk_profile"]
        == "AGGRESSIVE"
    )

    class ProfileCarrier:
        risk_metrics = _risk_metrics()

    assert extractor.extract(ProfileCarrier()).features["risk_profile"] == "CONSERVATIVE"

    class EnumProfile(RiskMetrics):
        risk_profile: RiskProfile = RiskProfile.MODERATE

    class TextProfile(RiskMetrics):
        risk_profile: str = "CUSTOM"

    assert (
        extractor.extract(EnumProfile(**_risk_metrics().model_dump())).features["risk_profile"]
        == "MODERATE"
    )
    assert (
        extractor.extract(TextProfile(**_risk_metrics().model_dump())).features["risk_profile"]
        == "CUSTOM"
    )
    with pytest.raises(ValueError, match="Unsupported item type"):
        extractor.extract(object())


def test_psi_edge_cases_and_drift_severity(tmp_path, monkeypatch) -> None:
    assert FeatureDriftDetector.calculate_psi(np.array([]), np.array([1.0, 2.0])) == 0.0
    assert FeatureDriftDetector.calculate_psi(np.array([1.0]), np.array([1.0, 2.0])) == 0.0
    assert FeatureDriftDetector.calculate_psi(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.0
    assert FeatureDriftDetector.calculate_psi(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == 1.0
    assert (
        FeatureDriftDetector.calculate_psi(np.array([1.0, 1.0, np.nan]), np.array([1.0, 2.0, 3.0]))
        >= 0.0
    )
    fallback_psi = FeatureDriftDetector.calculate_psi(
        np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.0, 1.0, 2.0, 3.0])
    )
    assert fallback_psi > 0.0

    store = ParquetFeatureStore(tmp_path / "drift")
    store.write_records([_record(f"b{i}", value=float(i)) for i in range(10)])
    detector = FeatureDriftDetector(store)
    insufficient = detector.detect_feature_drift(
        "value", FeatureGroup.QUERY, [_record("one", value=1)]
    )
    assert insufficient.details["reason"] == "insufficient_sample_size"
    no_current = detector.detect_feature_drift("value", FeatureGroup.QUERY)
    assert no_current.target_mean is None
    close = [_record(f"c{i}", value=float(i)) for i in range(10)]
    report = detector.detect_feature_drift("value", FeatureGroup.QUERY, close, psi_threshold=100.0)
    assert report.severity == AlertSeverity.INFO and not report.drift_detected
    drifted = [_record(f"d{i}", value=float(i + 100)) for i in range(10)]
    critical = detector.detect_feature_drift("value", FeatureGroup.QUERY, drifted)
    assert critical.drift_detected and critical.severity == AlertSeverity.CRITICAL
    monkeypatch.setattr(FeatureDriftDetector, "calculate_psi", staticmethod(lambda **_: 0.3))
    warning = detector.detect_feature_drift("value", FeatureGroup.QUERY, drifted)
    assert warning.severity == AlertSeverity.WARNING
    monkeypatch.setattr(FeatureDriftDetector, "calculate_psi", staticmethod(lambda **_: 0.15))
    assert (
        detector.detect_feature_drift("value", FeatureGroup.QUERY, drifted).severity
        == AlertSeverity.INFO
    )


def test_drift_pipeline_discovery_alert_listeners_and_missing_partitions(tmp_path) -> None:
    store = ParquetFeatureStore(tmp_path / "drift-groups")
    pipeline = StreamingFeaturePipeline(store=store, auto_flush=False)
    records = [_record(f"v{i}", value=float(i)) for i in range(8)]
    for record in records:
        pipeline.ingest(record)
    store.write_records(records)
    detector = FeatureDriftDetector(store, pipeline=pipeline)
    reports = detector.check_all_features_drift(current_records=records)
    assert [r.feature_name for r in reports] == ["value"]
    assert detector.check_all_features_drift(group=FeatureGroup.CHUNK) == []
    windowed = detector.detect_feature_drift("value", FeatureGroup.QUERY)
    assert windowed.details["target_count"] == 8
    report = FeatureDriftReport(
        feature_name="value",
        feature_group=FeatureGroup.QUERY,
        psi_score=0.8,
        drift_detected=True,
        severity=AlertSeverity.WARNING,
    )
    listener_calls: list[object] = []

    class Collector:
        _alert_listeners = [lambda alert: listener_calls.append(alert)]

    alerts = detector.generate_telemetry_alerts(Collector(), [report])
    assert len(alerts) == 1 and listener_calls == alerts

    class BadListener:
        def __call__(self, alert: object) -> None:
            raise RuntimeError("listener failure")

    Collector._alert_listeners.append(BadListener())
    assert detector.generate_telemetry_alerts(Collector(), [report])
    assert detector.generate_telemetry_alerts(reports=[]) == []


def test_pipeline_ingest_batch_deduplicate_flush_and_failure(tmp_path, monkeypatch) -> None:
    store = ParquetFeatureStore(tmp_path / "pipeline")
    pipeline = StreamingFeaturePipeline(
        store=store, buffer_size=2, auto_flush=False, deduplicate=True, window_size=2
    )
    assert pipeline.ingest(object()) is None
    record = _record("same", value=1)
    assert pipeline.ingest(record) == record
    assert pipeline.ingest(record) == record
    assert pipeline.buffer_count == 1
    records = pipeline.ingest_batch([object(), _record("other", value=2)])
    assert len(records) == 1 and pipeline.buffer_count == 2
    original_write = store.write_records

    def fail_write(records: list[FeatureRecord]) -> int:
        raise OSError("disk unavailable")

    monkeypatch.setattr(store, "write_records", fail_write)
    failed = pipeline.flush()
    assert not failed.storage_flush_success and failed.error_count == 2
    assert pipeline.buffer_count == 2
    monkeypatch.setattr(store, "write_records", original_write)
    done = pipeline.flush()
    assert done.storage_flush_success and done.features_materialized == 2
    assert pipeline.flush().records_ingested == 0
    stats = pipeline.stats()
    assert stats["total_ingested"] == 5 and stats["total_extracted"] == 2


def test_pipeline_empty_window_evaluation_stats_and_auto_flush(tmp_path) -> None:
    store = ParquetFeatureStore(tmp_path / "pipeline-stats")
    pipeline = StreamingFeaturePipeline(store=store, buffer_size=1, window_size=1)
    empty_stats = pipeline.get_sliding_window_stats()
    assert empty_stats.count == 0 and empty_stats.overall_pass_rate == 1.0
    evaluation = _record(
        "evaluation",
        FeatureGroup.EVALUATION,
        overall_pass=False,
        hallucination_count=1,
    )
    pipeline.ingest(evaluation)
    assert pipeline.buffer_count == 0
    stats = pipeline.get_sliding_window_stats()
    assert stats.overall_pass_rate == 0.0
    assert stats.avg_faithfulness == 1.0
    assert stats.rolling_hallucination_rate == 1.0
    no_latency = StreamingFeaturePipeline(store=store, auto_flush=False)
    no_latency.ingest(_record("plain", arbitrary="value"))
    assert no_latency.get_sliding_window_stats().avg_latency_ms == 0.0


def test_store_disk_fallback_corrupt_metadata_and_empty_operations(tmp_path) -> None:
    store = ParquetFeatureStore(tmp_path / "store")
    assert store.write_records([]) == 0
    assert store.read_records(FeatureGroup.QUERY) == []
    assert store.get_online_features(["missing"], group=FeatureGroup.QUERY) == {"missing": {}}
    record = _record("disk", value=1, other="kept")
    store.write_records([record])
    store._online_cache.clear()
    assert store.get_online_features(["disk"], ["value"], FeatureGroup.QUERY) == {
        "disk": {"value": 1}
    }
    assert store.read_records(FeatureGroup.QUERY, entity_id="absent") == []
    assert store.read_records(FeatureGroup.QUERY, columns=["value"], limit=1)[0].features == {
        "value": 1
    }
    assert store.count_records(FeatureGroup.QUERY) == 1
    assert store.get_as_of("unknown", datetime.now(timezone.utc), FeatureGroup.QUERY) is None
    store.put_online_record(_record("cached", value=5))
    assert store.get_as_of("cached", datetime.now(timezone.utc), FeatureGroup.QUERY).features == {
        "value": 5
    }
    assert store.compute_feature_statistics(FeatureGroup.CHUNK) == {}

    reconstructed = store._row_to_record(
        {
            "entity_id": "legacy",
            "feature_group": "QUERY",
            "timestamp": "invalid",
            "metadata": "{broken",
            "feat_keep": 2,
            "feat_skip": 3,
        },
        columns=["keep"],
    )
    assert reconstructed.metadata == {} and reconstructed.features == {"keep": 2}
    store.overwrite_records(FeatureGroup.QUERY, [])
    assert store.read_records(FeatureGroup.QUERY) == []
    assert store.storage_summary()["total_records"] == 0


def test_compaction_ttl_and_dataset_empty_exports(tmp_path) -> None:
    store = ParquetFeatureStore(tmp_path / "handlers")
    compactor = FeatureCompactionHandler(store)
    absent = compactor.compact_group(FeatureGroup.QUERY)
    assert absent.records_compacted == 0
    old = _record("old", value=1)
    old.timestamp = datetime.now(timezone.utc) - timedelta(days=5)
    fresh = _record("fresh", value=2)
    store.write_records([old, fresh])
    result = compactor.compact_group(FeatureGroup.QUERY, ttl_seconds=60)
    assert result.expired_records_pruned == 1 and result.records_compacted == 1
    assert [r.entity_id for r in store.read_records(FeatureGroup.QUERY)] == ["fresh"]
    assert (
        compactor.prune_expired_records(
            FeatureGroup.QUERY, datetime.now(timezone.utc) + timedelta(seconds=1)
        )
        == 1
    )
    assert store.read_records(FeatureGroup.QUERY) == []

    exporter = FeatureExportHandler(store)
    csv_path = tmp_path / "empty.csv"
    parquet_path = tmp_path / "empty.parquet"
    assert exporter.export_dataset([], csv_path, ExportFormat.CSV) == csv_path
    assert csv_path.read_text(encoding="utf-8") == ""
    assert exporter.export_dataset([], parquet_path, ExportFormat.PARQUET) == parquet_path
    assert parquet_path.exists()
    assert exporter.export_dataset([], format=ExportFormat.DICT) == []
