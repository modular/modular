# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
import itertools
import pickle
from unittest import mock

import pytest
from max.serve.config import Settings
from max.serve.telemetry import common, metrics
from max.support._telemetry import drop_metrics_matching
from opentelemetry.metrics import (
    NoOpCounter,
    NoOpMeterProvider,
    get_meter_provider,
)
from opentelemetry.metrics._internal.instrument import (
    _ProxyCounter,
    _ProxyGauge,
    _ProxyHistogram,
    _ProxyInstrument,
)
from opentelemetry.sdk.metrics._internal.aggregation import (
    ExplicitBucketHistogramAggregation,
    ExponentialBucketHistogramAggregation,
)
from opentelemetry.sdk.metrics._internal.point import (
    Buckets,
    ExponentialHistogram,
    ExponentialHistogramDataPoint,
    HistogramDataPoint,
    Metric,
    MetricsData,
    NumberDataPoint,
    ResourceMetrics,
    ScopeMetrics,
    Sum,
)
from opentelemetry.sdk.metrics._internal.point import (
    Histogram as ExplicitHistogramData,
)
from opentelemetry.sdk.metrics.export import AggregationTemporality
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.util.instrumentation import InstrumentationScope

_meter = get_meter_provider().get_meter("testing")


def test_correct_metric_names() -> None:
    for name, inst in metrics.SERVE_METRICS.items():
        if isinstance(inst, _ProxyInstrument):
            assert name == inst._name
        else:
            assert name == inst.name


def test_max_measurement() -> None:
    m = metrics.MaxMeasurement("max.itl", 1)
    m.commit()


def test_time_per_output_token_measurement() -> None:
    common.configure_metrics(Settings())
    assert "max.time_per_output_token" in metrics.SERVE_METRICS
    m = metrics.MaxMeasurement("max.time_per_output_token", 1.5)
    m.commit()  # Should not raise


def test_serialization() -> None:
    measurements = [
        metrics.MaxMeasurement("max.itl", 1),
        metrics.MaxMeasurement("max.itl", -3.4),
        metrics.MaxMeasurement("max.itl", 1, attributes={"att1": "val"}),
    ]
    for m in measurements:
        b = pickle.dumps(m)
        m2 = pickle.loads(b)

        assert m.instrument_name == m2.instrument_name
        assert m.value == m2.value
        assert m.attributes == m2.attributes
        assert m.time_unix_nano == m2.time_unix_nano


def test_reject_unknown_metric() -> None:
    m = metrics.MaxMeasurement("bogus", 1)
    with pytest.raises(metrics.UnknownMetric):
        m.commit()


def test_instrument_called() -> None:
    common.configure_metrics(Settings())
    itl = metrics.SERVE_METRICS["max.itl"]
    assert isinstance(itl, _ProxyInstrument)
    assert itl._real_instrument is not None
    with mock.patch.object(
        itl._real_instrument, "_measurement_consumer"
    ) as mock_consumer:
        # make _real_instrument None & verify that the measurement does _not_ get consumed
        with mock.patch.object(itl, "_real_instrument", None):
            metrics.MaxMeasurement("max.itl", 1).commit()
            assert mock_consumer.consume_measurement.call_count == 0

        # put things back together and verify that it does get consumed
        metrics.MaxMeasurement("max.itl", 1).commit()
        # make sure the consumer got called
        assert mock_consumer.consume_measurement.call_count == 1


def test_model_load_time_with_component_attribute() -> None:
    """Pins down the ``component`` tag on the model_load_time histogram.

    The model worker records the per-phase startup breakdown (build, compile,
    init, ...) on the same histogram as the untagged model-load aggregate,
    split by the ``component`` tag.
    """
    common.configure_metrics(Settings())
    assert "max.model_load_time" in metrics.SERVE_METRICS

    # Untagged aggregate.
    metrics.MaxMeasurement("max.model_load_time", 1234.5).commit()

    # Per-phase records, tagged by component.
    for component in ("build", "compile", "total"):
        metrics.MaxMeasurement(
            "max.model_load_time",
            100.0,
            attributes={"component": component},
        ).commit()  # Should not raise


def test_batch_execution_time_with_attributes() -> None:
    """Test that batch_execution_time metric works with batch_type attribute."""
    common.configure_metrics(Settings())

    # Test with CE (prefill) batch type
    m_ce = metrics.MaxMeasurement(
        "max.batch.execution_time", 100.5, attributes={"batch_type": "CE"}
    )
    m_ce.commit()  # Should not raise

    # Test with TG (decode) batch type
    m_tg = metrics.MaxMeasurement(
        "max.batch.execution_time", 50.2, attributes={"batch_type": "TG"}
    )
    m_tg.commit()  # Should not raise


def test_tokens_per_request_histograms() -> None:
    """Test that per-request token histogram metrics can be recorded."""
    common.configure_metrics(Settings())

    # Verify metrics exist in SERVE_METRICS
    assert "max.input_tokens_per_request" in metrics.SERVE_METRICS
    assert "max.output_tokens_per_request" in metrics.SERVE_METRICS
    assert "max.request.cached_input_tokens" in metrics.SERVE_METRICS
    assert "max.request.uncached_input_tokens" in metrics.SERVE_METRICS

    # Test recording input tokens per request
    m_input = metrics.MaxMeasurement("max.input_tokens_per_request", 256)
    m_input.commit()  # Should not raise

    # Test recording output tokens per request
    m_output = metrics.MaxMeasurement("max.output_tokens_per_request", 128)
    m_output.commit()  # Should not raise


@pytest.mark.parametrize(
    "method",
    [
        "input_tokens_per_request",
        "output_tokens_per_request",
        "prefix_coverage_per_request",
        "request_cached_input_tokens",
        "request_uncached_input_tokens",
    ],
)
@pytest.mark.parametrize(
    ("turn", "expected_attributes"),
    [
        pytest.param(None, {"model": "m"}, id="no_turn"),
        pytest.param("first", {"model": "m", "turn": "first"}, id="first"),
        pytest.param("later", {"model": "m", "turn": "later"}, id="later"),
    ],
)
def test_tokens_per_request_carry_the_turn_when_given(
    method: str,
    turn: metrics.ConversationTurn | None,
    expected_attributes: dict[str, str],
) -> None:
    client = mock.Mock()
    async_metrics = metrics._AsyncMetrics()
    async_metrics.configure(client, extra_attributes={"model": "m"})

    getattr(async_metrics, method)(7, turn)

    measurement = client.send_measurement.call_args.args[0]
    assert measurement.value == 7
    assert measurement.attributes == expected_attributes
    assert async_metrics.extra_attributes == {"model": "m"}


@pytest.mark.parametrize(
    ("method", "value", "instrument", "is_gauge"),
    [
        ("dkv_settle_queue_depth", 3, "max.dkv.settle_queue_depth", True),
        (
            "dkv_settle_queue_oldest_age_ms",
            2.5,
            "max.dkv.settle_queue_oldest_age_ms",
            True,
        ),
        (
            "dkv_owner_releases_halted",
            1,
            "max.dkv.owner_releases_halted",
            True,
        ),
        (
            "dkv_settle_jobs_finished",
            9,
            "max.dkv.settle_jobs_finished",
            False,
        ),
        (
            "dkv_offloads_capacity_refused",
            4,
            "max.dkv.offloads_capacity_refused",
            False,
        ),
    ],
)
def test_dkv_settle_metrics_record_on_their_own_instruments(
    method: str, value: float, instrument: str, is_gauge: bool
) -> None:
    """Each settle metric lands on its own instrument, the levels as gauges.

    The finished count is a per-window delta, so it is a counter. A gauge would
    keep only the last window's count and drop the rest.
    """
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})

    getattr(recorder, method)(value)

    measurement = client.send_measurement.call_args.args[0]
    assert (measurement.instrument_name, measurement.value) == (
        instrument,
        value,
    )
    assert (
        isinstance(metrics.SERVE_METRICS[instrument], _ProxyGauge) == is_gauge
    )


@pytest.mark.parametrize(
    ("method", "instrument", "is_gauge"),
    [
        (
            "dkv_orphan_cleanups_reissued",
            "max.dkv.orphan_cleanups_reissued",
            False,
        ),
        (
            "dkv_orphan_cleanups_abandoned",
            "max.dkv.orphan_cleanups_abandoned",
            False,
        ),
        (
            "dkv_orphan_cleanups_dropped",
            "max.dkv.orphan_cleanups_dropped",
            False,
        ),
        (
            "dkv_orphan_cleanups_refused",
            "max.dkv.orphan_cleanups_refused",
            False,
        ),
        (
            "dkv_orphan_cleanups_expired",
            "max.dkv.orphan_cleanups_expired",
            False,
        ),
        ("dkv_orphan_queue_depth", "max.dkv.orphan_queue_depth", True),
    ],
)
def test_dkv_orphan_metrics_record_on_their_own_instruments(
    method: str, instrument: str, is_gauge: bool
) -> None:
    """Each orphan queue metric lands on its own instrument.

    The outcome counts are per-window deltas, so they are counters, and the
    depth is a level, so it is a gauge.
    """
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})

    getattr(recorder, method)(7)

    measurement = client.send_measurement.call_args.args[0]
    assert (measurement.instrument_name, measurement.value) == (instrument, 7)
    assert (
        isinstance(metrics.SERVE_METRICS[instrument], _ProxyGauge) == is_gauge
    )


def test_connector_quarantined_blocks_record_on_a_gauge() -> None:
    """Quarantined blocks are a level, so they land on a gauge."""
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})

    recorder.cache_connector_quarantined_blocks(7)

    measurement = client.send_measurement.call_args.args[0]
    assert (measurement.instrument_name, measurement.value) == (
        "max.cache.connector_quarantined_blocks",
        7,
    )
    assert isinstance(
        metrics.SERVE_METRICS["max.cache.connector_quarantined_blocks"],
        _ProxyGauge,
    )


def test_dkv_unused_hints_record_on_their_own_instruments() -> None:
    """Unused hints land on their own total and per-reason instruments."""
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})

    recorder.dkv_hints_unused(5)
    recorder.dkv_hints_unused_by_reason(3, reason="past_end")

    total, by_reason = (
        c.args[0] for c in client.send_measurement.call_args_list
    )
    assert (total.instrument_name, total.value, total.attributes) == (
        "max.dkv.hints_unused",
        5,
        {"model": "m"},
    )
    assert (by_reason.instrument_name, by_reason.value) == (
        "max.dkv.hints_unused_by_reason",
        3,
    )
    assert by_reason.attributes == {"model": "m", "reason": "past_end"}
    assert {total.instrument_name, by_reason.instrument_name} <= set(
        metrics.SERVE_METRICS
    )


def _is_histogram(inst: object) -> bool:
    """True if a SERVE_METRICS instrument is a Histogram.

    Entries in SERVE_METRICS are created at import time (before any real meter
    provider is configured), so they are always proxy instruments.
    """
    return isinstance(inst, _ProxyHistogram)


def test_all_histograms_have_explicit_buckets() -> None:
    """Every primary histogram must have tuned bucket boundaries.

    The default latency-ms buckets are wrong for non-latency histograms
    (percentages, token counts, throughput, ...), so common.py assigns
    per-metric buckets by exact instrument name. Guard against a new histogram
    being added without a matching bucket View (which would silently fall back
    to the SDK default buckets), and against stale map entries. Excludes the
    exponential-histogram shadow metrics (metrics.HISTOGRAM_SHADOW_SUFFIX),
    which are deliberately not in this map -- they're covered by the glob
    View in _histogram_views instead.
    """
    histogram_names = {
        name
        for name, inst in metrics.SERVE_METRICS.items()
        if _is_histogram(inst)
        and not name.endswith(metrics.HISTOGRAM_SHADOW_SUFFIX)
    }
    mapped = set(common.HISTOGRAM_BUCKETS_BY_METRIC)

    missing = histogram_names - mapped
    assert not missing, (
        f"Histograms missing explicit bucket Views: {sorted(missing)}"
    )

    stale = mapped - histogram_names
    assert not stale, (
        f"HISTOGRAM_BUCKETS_BY_METRIC references non-histograms: {sorted(stale)}"
    )


def test_histogram_buckets_are_strictly_increasing() -> None:
    """OTEL rejects unsorted boundaries, and duplicates waste Prometheus series.

    The log-spaced ladders round to three significant digits, so this also
    guards against a future range/ratio change rounding two boundaries together.
    """
    for name, buckets in common.HISTOGRAM_BUCKETS_BY_METRIC.items():
        assert all(lo < hi for lo, hi in itertools.pairwise(buckets)), (
            f"{name} boundaries are not strictly increasing: {buckets}"
        )


def test_log_spaced_bucket_ranges() -> None:
    """Pins the endpoints and step ratio of each log-spaced ladder.

    Latency reaches 8 hours so slow compiles and long agentic requests land in a
    real bucket rather than the overflow bucket, and generic counts reach 100M
    for batch-level token totals over very long contexts. A coarser step ratio
    than these would make quantile interpolation too imprecise to act on.
    """
    for buckets, first, last, max_ratio in (
        (common.HISTOGRAM_LATENCY_BUCKETS_MS, 1.0, 8 * 60 * 60 * 1000.0, 1.5),
        (common.HISTOGRAM_COUNT_BUCKETS, 1.0, 100_000_000.0, 1.5),
        (common.HISTOGRAM_THROUGHPUT_TOKENS_BUCKETS, 10.0, 1_000_000.0, 1.5),
        (common.HISTOGRAM_GIB_PER_S_BUCKETS, 0.1, 800.0, 2.0),
    ):
        # The leading 0 keeps exact zeros out of the smallest real bucket.
        assert buckets[0] == 0.0
        assert buckets[1] == first
        assert buckets[-1] == last
        # Checked on the ladder as a whole, since rounding boundaries to three
        # significant digits nudges individual steps either side of the ratio.
        ratio = (buckets[-1] / buckets[1]) ** (1 / (len(buckets) - 2))
        assert ratio <= max_ratio


def test_batch_size_buckets_are_linear_then_log_spaced() -> None:
    """Pins one bucket per batch size through 20, then 5% steps out to 512.

    Batch sizes are integers, so the linear run gives each small size its own
    bucket, and the 5% ladder above it keeps a batch at a max_batch_size cap
    within a few requests instead of a 50%-wide bucket.
    """
    buckets = common.HISTOGRAM_BATCH_SIZE_BUCKETS
    assert buckets[:21] == (0.0, *(float(size) for size in range(1, 21)))
    assert buckets[-1] == 512.0
    tail = buckets[20:]
    ratio = (tail[-1] / tail[0]) ** (1 / (len(tail) - 1))
    assert ratio <= 1.05


def test_percent_buckets_tighten_near_saturation() -> None:
    """Percent buckets step linearly by 5, and by 1 above 90.

    Utilization (KV cache usage, occupancy, hit rates) is only actionable near
    saturation, so a geometric ladder would put the resolution at the wrong end
    and leave 85% and 99% sharing a bucket. The count stays modest because
    several of these metrics carry a label (batch_type, draft position) that
    multiplies every boundary into more Prometheus series.
    """
    buckets = common.HISTOGRAM_PERCENT_BUCKETS
    assert (buckets[0], buckets[-1]) == (0.0, 100.0)
    assert len(buckets) == 29
    pairs = list(itertools.pairwise(buckets))
    assert {hi - lo for lo, hi in pairs if hi <= 90.0} == {5.0}
    assert {hi - lo for lo, hi in pairs if hi > 90.0} == {1.0}


def test_every_histogram_has_an_exponential_shadow() -> None:
    """Every primary histogram gets a same-named exponential shadow metric.

    Created unconditionally at import time (see metrics.py) so
    configure_histogram_shadow_emission can be toggled purely at commit
    time, without touching instrument setup.
    """
    for name in common.HISTOGRAM_BUCKETS_BY_METRIC:
        shadow_name = name + metrics.HISTOGRAM_SHADOW_SUFFIX
        assert shadow_name in metrics.SERVE_METRICS, (
            f"{name} has no exponential shadow metric ({shadow_name})"
        )
        assert _is_histogram(metrics.SERVE_METRICS[shadow_name])


def test_histogram_views_default_uses_explicit_buckets_only() -> None:
    """With no OTLP metrics endpoint configured, only Prometheus's buckets.

    Verifies the default (flag-off) path stays on today's per-metric,
    hand-tuned ``ExplicitBucketHistogramAggregation`` Views, matched by
    exact instrument name -- and that no exponential View is added, since
    the shadow metrics are never committed to in this mode.
    """
    views = common._histogram_views(Settings())

    assert len(views) == len(common.HISTOGRAM_BUCKETS_BY_METRIC)
    for view in views:
        assert view._instrument_name in common.HISTOGRAM_BUCKETS_BY_METRIC
        assert isinstance(view._aggregation, ExplicitBucketHistogramAggregation)


def test_histogram_views_with_otlp_endpoint_adds_exponential_shadow() -> None:
    """Setting an OTLP metrics endpoint adds an exponential shadow View.

    The explicit-bucket Views (Prometheus's) stay exactly as in the default
    case -- this is additive, not a replacement -- plus one more View,
    matched by a name glob rather than per-metric, covering every shadow
    histogram at once with a self-calibrating aggregation (see MXSERV-258).
    """
    views = common._histogram_views(
        Settings(otlp_metrics_endpoint="http://localhost:4318")
    )

    explicit_views = [
        v
        for v in views
        if isinstance(v._aggregation, ExplicitBucketHistogramAggregation)
    ]
    exponential_views = [
        v
        for v in views
        if isinstance(v._aggregation, ExponentialBucketHistogramAggregation)
    ]

    assert len(explicit_views) == len(common.HISTOGRAM_BUCKETS_BY_METRIC)
    assert len(exponential_views) == 1
    assert exponential_views[0]._instrument_name == (
        "*" + metrics.HISTOGRAM_SHADOW_SUFFIX
    )


def test_histogram_shadow_emission_mirrors_commits() -> None:
    """configure_histogram_shadow_emission gates the shadow commit.

    Disabled (the default): committing a primary histogram measurement
    doesn't touch its shadow. Enabled: it does, with the same value.
    """
    metrics.configure_histogram_shadow_emission(False)
    try:
        with mock.patch(
            "max.serve.telemetry.metrics._commit_measurement"
        ) as mock_commit:
            metrics.MaxMeasurement("max.itl", 12.5).commit()
            assert mock_commit.call_count == 1
            assert mock_commit.call_args[0][0] == "max.itl"

        metrics.configure_histogram_shadow_emission(True)
        with mock.patch(
            "max.serve.telemetry.metrics._commit_measurement"
        ) as mock_commit:
            metrics.MaxMeasurement("max.itl", 12.5).commit()
            assert mock_commit.call_count == 2
            committed_names = {
                call.args[0] for call in mock_commit.call_args_list
            }
            assert committed_names == {
                "max.itl",
                "max.itl" + metrics.HISTOGRAM_SHADOW_SUFFIX,
            }
    finally:
        metrics.configure_histogram_shadow_emission(False)


def _synthetic_metrics_data(
    *data: Sum | ExplicitHistogramData | ExponentialHistogram,
) -> MetricsData:
    """Builds a minimal MetricsData tree wrapping the given data payloads.

    Exercises drop_metrics_matching (shared by both reader guards)
    directly, without needing a real MeterProvider/exporter -- these are
    frozen dataclasses, cheap to construct by hand.
    """
    return MetricsData(
        resource_metrics=[
            ResourceMetrics(
                resource=Resource.create({}),
                schema_url="",
                scope_metrics=[
                    ScopeMetrics(
                        scope=InstrumentationScope("test"),
                        schema_url="",
                        metrics=[
                            Metric(
                                name=f"metric_{i}",
                                description=None,
                                unit=None,
                                data=payload,
                            )
                            for i, payload in enumerate(data)
                        ],
                    )
                ],
            )
        ]
    )


def _sum_payload() -> Sum:
    return Sum(
        data_points=[
            NumberDataPoint(
                attributes={},
                start_time_unix_nano=0,
                time_unix_nano=1,
                value=1,
            )
        ],
        aggregation_temporality=AggregationTemporality.CUMULATIVE,
        is_monotonic=True,
    )


def _explicit_histogram_payload() -> ExplicitHistogramData:
    return ExplicitHistogramData(
        data_points=[
            HistogramDataPoint(
                attributes={},
                start_time_unix_nano=0,
                time_unix_nano=1,
                count=1,
                sum=1.0,
                bucket_counts=[1, 0],
                explicit_bounds=[1.0],
                min=1.0,
                max=1.0,
            )
        ],
        aggregation_temporality=AggregationTemporality.CUMULATIVE,
    )


def _exponential_histogram_payload() -> ExponentialHistogram:
    return ExponentialHistogram(
        data_points=[
            ExponentialHistogramDataPoint(
                attributes={},
                start_time_unix_nano=0,
                time_unix_nano=1,
                count=1,
                sum=1.0,
                scale=1,
                zero_count=0,
                positive=Buckets(offset=0, bucket_counts=[1]),
                negative=Buckets(offset=0, bucket_counts=[]),
                flags=0,
                min=1.0,
                max=1.0,
            )
        ],
        aggregation_temporality=AggregationTemporality.CUMULATIVE,
    )


def _metric_data_types(filtered: MetricsData | None) -> list[type]:
    assert filtered is not None
    return [
        type(m.data)
        for rm in filtered.resource_metrics
        for sm in rm.scope_metrics
        for m in sm.metrics
    ]


def test_drop_metrics_matching_keeps_and_drops_by_data_type() -> None:
    """drop_metrics_matching is the shared primitive behind both reader
    guards: SkipExponentialHistogramsPrometheusReader filters out
    ExponentialHistogram data (so Prometheus never sees a shape it can't
    render), and _ExponentialShadowOnlyReader filters out the classic
    Histogram data (so the OTLP endpoint carries only the shadow metric,
    per MXSERV-258). Exercised directly against a synthetic MetricsData
    tree containing all three payload shapes at once.
    """
    data = _synthetic_metrics_data(
        _sum_payload(),
        _explicit_histogram_payload(),
        _exponential_histogram_payload(),
    )

    # Mirrors SkipExponentialHistogramsPrometheusReader's filter.
    prometheus_bound = drop_metrics_matching(
        data, lambda m: isinstance(m.data, ExponentialHistogram)
    )
    assert set(_metric_data_types(prometheus_bound)) == {
        Sum,
        ExplicitHistogramData,
    }

    # Mirrors _ExponentialShadowOnlyReader's filter.
    otlp_bound = drop_metrics_matching(
        data, lambda m: isinstance(m.data, ExplicitHistogramData)
    )
    assert set(_metric_data_types(otlp_bound)) == {
        Sum,
        ExponentialHistogram,
    }

    # Neither guard drops everything, and a None input passes through as
    # None (both readers' _receive_metrics skip the export call in that
    # case, matching the base SDK's own no-op-on-None convention).
    assert drop_metrics_matching(None, lambda m: True) is None


def test_block_level_metrics_are_gauges() -> None:
    """num_used_blocks / num_total_blocks are instantaneous levels (gauges).

    Emitting an absolute level into a counter would sum the levels into a
    meaningless running total, so these must be gauges (LastValue).
    """
    for name in (
        "max.cache.num_used_blocks",
        "max.cache.num_total_blocks",
    ):
        inst = metrics.SERVE_METRICS[name]
        assert isinstance(inst, _ProxyGauge), (
            f"{name} should be a gauge, got {type(inst)}"
        )


def test_disk_byte_counters_record() -> None:
    """The disk-tier block transfer counters exist and record without raising."""
    common.configure_metrics(Settings())
    for name in (
        "max.cache.disk_bytes_read",
        "max.cache.disk_bytes_written",
    ):
        assert name in metrics.SERVE_METRICS
        metrics.MaxMeasurement(name, 7).commit()  # Should not raise


def test_connector_refusal_counters_record() -> None:
    """The connector refusal and failure counters exist and record."""
    common.configure_metrics(Settings())
    for name in (
        "max.cache.connector_loads_refused",
        "max.cache.connector_load_failures",
        "max.cache.connector_offload_blocks_dropped",
    ):
        assert name in metrics.SERVE_METRICS
        metrics.MaxMeasurement(name, 7).commit()  # Should not raise


def test_dkv_fail_open_counters_are_counters() -> None:
    """The dKV fail-open meters are counters, since each publish is a delta."""
    common.configure_metrics(Settings())
    for name in (
        "max.dkv.prepare_load_degraded",
        "max.dkv.load_with_plan_degraded",
        "max.dkv.load_with_plan_expired",
        "max.dkv.expired_leases_released",
        "max.dkv.expired_lease_keys_released",
    ):
        assert isinstance(metrics.SERVE_METRICS[name], _ProxyCounter), name
        metrics.MaxMeasurement(name, 7).commit()  # Should not raise


def test_dkv_peer_rounds_while_degraded_is_a_counter() -> None:
    """Published beside the fail-opens as a per-batch delta, so a counter."""
    common.configure_metrics(Settings())
    name = "max.dkv.peer_rounds_while_degraded"
    assert isinstance(metrics.SERVE_METRICS[name], _ProxyCounter)
    metrics.MaxMeasurement(name, 7).commit()  # Should not raise


def test_dkv_overlapped_lookup_counters_are_counters() -> None:
    """Per-batch deltas like the peer counters, so counters."""
    common.configure_metrics(Settings())
    for name in (
        "max.dkv.own_runs_short_of_hint",
        "max.dkv.split_loads",
        "max.dkv.overlapped_peer_lookups",
        "max.dkv.overlap_reads_moved_by_probe",
        "max.dkv.overlap_blocks_moved_by_probe",
        "max.dkv.own_runs_short_of_probe",
        "max.dkv.own_run_blocks_short_of_probe",
        "max.dkv.hinted_lookups",
    ):
        assert isinstance(metrics.SERVE_METRICS[name], _ProxyCounter), name
        metrics.MaxMeasurement(name, 7).commit()  # Should not raise


def test_dkv_hint_loss_counters_are_counters() -> None:
    """The hint denominator and the blocks each loss costs are per-batch
    deltas, so counters, and the per-reason one carries its reason."""
    common.configure_metrics(Settings())
    for name in (
        "max.dkv.hints_received",
        "max.dkv.hint_blocks_forgone_by_reason",
        "max.dkv.own_run_blocks_short_of_hint",
        "max.dkv.peer_blocks_short_of_hint",
        "max.dkv.hint_blocks_unserved",
    ):
        assert isinstance(metrics.SERVE_METRICS[name], _ProxyCounter), name
        metrics.MaxMeasurement(name, 7).commit()  # Should not raise

    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})
    recorder.dkv_hint_blocks_forgone_by_reason(9, reason="chain_mismatch")
    measurement = client.send_measurement.call_args.args[0]
    assert (
        measurement.instrument_name == "max.dkv.hint_blocks_forgone_by_reason"
    )
    assert measurement.attributes == {"model": "m", "reason": "chain_mismatch"}


def test_dkv_peer_writeback_counters_are_counters() -> None:
    """Per-batch deltas like the split-load counter, so counters."""
    common.configure_metrics(Settings())
    for name in (
        "max.dkv.peer_writeback_blocks",
        "max.dkv.peer_writeback_blocks_evicted",
        "max.dkv.peer_writeback_blocks_dropped",
        "max.dkv.peer_writeback_hold_expired",
        "max.dkv.peer_writeback_held_offloads",
    ):
        assert isinstance(metrics.SERVE_METRICS[name], _ProxyCounter), name
        metrics.MaxMeasurement(name, 7).commit()  # Should not raise


def test_dkv_attach_wait_metrics_are_counters_and_a_latency_histogram() -> None:
    """The wait's counts are per-batch deltas, so counters, and its mean is
    bucketed like the hinted lookup's."""
    common.configure_metrics(Settings())
    for name in (
        "max.dkv.hinted_attach_waits",
        "max.dkv.hinted_attach_wait_timeouts",
    ):
        assert isinstance(metrics.SERVE_METRICS[name], _ProxyCounter), name
        metrics.MaxMeasurement(name, 7).commit()  # Should not raise
    name = "max.dkv.hinted_attach_wait_latency"
    assert isinstance(metrics.SERVE_METRICS[name], _ProxyHistogram)
    assert (
        common.HISTOGRAM_BUCKETS_BY_METRIC[name]
        == common.HISTOGRAM_BUCKETS_BY_METRIC["max.dkv.hinted_lookup_latency"]
    )
    metrics.MaxMeasurement(name, 250.0).commit()  # Should not raise


def test_dkv_hinted_lookup_latency_is_a_latency_histogram() -> None:
    """A window's mean hinted lookup, bucketed like the rpc latencies."""
    common.configure_metrics(Settings())
    name = "max.dkv.hinted_lookup_latency"
    assert isinstance(metrics.SERVE_METRICS[name], _ProxyHistogram)
    assert (
        common.HISTOGRAM_BUCKETS_BY_METRIC[name]
        == common.HISTOGRAM_BUCKETS_BY_METRIC["max.dkv.rpc_read_latency"]
    )
    metrics.MaxMeasurement(name, 2.5).commit()  # Should not raise


def test_dkv_peer_writeback_hold_latency_is_a_latency_histogram() -> None:
    """A window's mean hold behind a write-back, bucketed like the rpcs."""
    common.configure_metrics(Settings())
    name = "max.dkv.peer_writeback_hold_latency"
    assert isinstance(metrics.SERVE_METRICS[name], _ProxyHistogram)
    assert (
        common.HISTOGRAM_BUCKETS_BY_METRIC[name]
        == common.HISTOGRAM_BUCKETS_BY_METRIC["max.dkv.rpc_read_latency"]
    )
    metrics.MaxMeasurement(name, 2.5).commit()  # Should not raise


def test_tool_call_conformance_error_counter() -> None:
    """The tool-call conformance counter records with a bounded 'outcome' tag."""
    common.configure_metrics(Settings())
    assert "max.tool_call.conformance_errors" in metrics.SERVE_METRICS
    for outcome in ("invalid_json", "unknown_tool", "schema_mismatch"):
        metrics.METRICS.tool_call_conformance_error(outcome)  # Should not raise


def test_response_format_conformance_error_counter() -> None:
    """The response_format conformance counter records with a bounded 'outcome' tag."""
    common.configure_metrics(Settings())
    assert "max.response_format.conformance_errors" in metrics.SERVE_METRICS
    for outcome in ("invalid_json", "schema_mismatch"):
        metrics.METRICS.response_format_conformance_error(
            outcome
        )  # Should not raise


def test_structured_output_grammar_rejection_counter() -> None:
    """The 400-rejection counter records with a bounded 'kind' tag."""
    common.configure_metrics(Settings())
    assert "max.structured_output.grammar_rejections" in metrics.SERVE_METRICS
    for kind in ("tool_grammar", "json_schema"):
        metrics.METRICS.structured_output_grammar_rejection(
            kind
        )  # Should not raise


def test_client_disconnect_cancellation_counter() -> None:
    """The disconnect counter records with a bounded 'phase' tag."""
    common.configure_metrics(Settings())
    assert (
        "max.request.client_disconnect_cancellations" in metrics.SERVE_METRICS
    )
    for phase in ("before_response", "during_response"):
        metrics.METRICS.client_disconnect_cancellation(
            phase
        )  # Should not raise
    metrics.METRICS.export_zero_client_disconnect_cancellations()


def test_disconnect_phases_are_exported_at_zero() -> None:
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})
    recorder.export_zero_client_disconnect_cancellations()
    sent = [call.args[0] for call in client.send_measurement.call_args_list]
    assert [(m.instrument_name, m.value, m.attributes) for m in sent] == [
        (
            "max.request.client_disconnect_cancellations",
            0,
            {"model": "m", "phase": "before_response"},
        ),
        (
            "max.request.client_disconnect_cancellations",
            0,
            {"model": "m", "phase": "during_response"},
        ),
    ]


def test_structured_output_kinds_are_exported_at_zero() -> None:
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})
    recorder.export_zero_structured_output_requests()
    sent = [call.args[0] for call in client.send_measurement.call_args_list]
    assert [(m.instrument_name, m.value, m.attributes) for m in sent] == [
        (
            "max.structured_output.requests",
            0,
            {"model": "m", "kind": "json_object"},
        ),
        (
            "max.structured_output.requests",
            0,
            {"model": "m", "kind": "json_schema"},
        ),
    ]


def test_tool_call_requests_counter() -> None:
    """The tool-call usage counter records with a bounded 'choice' tag."""
    common.configure_metrics(Settings())
    assert "max.tool_call.requests" in metrics.SERVE_METRICS
    for choice in ("auto", "required", "named", "none", "other"):
        metrics.METRICS.tool_call_requests(choice)  # Should not raise


def test_tool_call_responses_counter() -> None:
    """The emitted-tool-call counter records once per request, untagged."""
    common.configure_metrics(Settings())
    assert "max.tool_call.responses" in metrics.SERVE_METRICS
    metrics.METRICS.tool_call_responses()  # Should not raise


def test_tool_call_tools_per_request_histogram() -> None:
    """The declared-tool-count histogram records an untagged distribution."""
    common.configure_metrics(Settings())
    assert "max.tool_call.tools_per_request" in metrics.SERVE_METRICS
    for count in (1, 8, 64):
        metrics.METRICS.tool_call_tools_per_request(count)  # Should not raise


def test_structured_output_requests_counter() -> None:
    """The structured-output usage counter records with a bounded 'kind' tag."""
    common.configure_metrics(Settings())
    assert "max.structured_output.requests" in metrics.SERVE_METRICS
    for kind in ("json_object", "json_schema"):
        metrics.METRICS.structured_output_requests(kind)  # Should not raise


def test_batch_metrics_with_batch_type_attribute() -> None:
    """Pins down the ``batch_type`` label on the new graduated batch histograms.
    ``max.batch.prompt_throughput`` is representative of the batch-level
    instruments declared in this PR; the per-instrument plumbing is identical
    so a single test guards the whole class.
    """
    common.configure_metrics(Settings())
    assert "max.batch.prompt_throughput" in metrics.SERVE_METRICS
    metrics.MaxMeasurement(
        "max.batch.prompt_throughput",
        9100.0,
        attributes={"batch_type": "CE"},
    ).commit()
    metrics.MaxMeasurement(
        "max.batch.prompt_throughput",
        4.9,
        attributes={"batch_type": "TG"},
    ).commit()


def test_create_counter_accepts_a_no_op_meter() -> None:
    """A no-op provider's counter does not fail the import of serve metrics.

    The dKV counters are created at import, so a host that installs a no-op
    or disabled meter provider first gets a counter that is neither the
    proxy nor the SDK one, and recording through it is skipped later.
    """
    with mock.patch.object(
        metrics, "_meter", NoOpMeterProvider().get_meter("t")
    ):
        counter = metrics._create_counter("test.counter", "A test counter.")

    assert isinstance(counter, NoOpCounter)


@pytest.mark.parametrize(
    ("prompt_tokens", "bucket"),
    [
        (0, "0-8k"),
        (8191, "0-8k"),
        (8192, "8k-32k"),
        (32767, "8k-32k"),
        (32768, "32k-64k"),
        (65536, "64k-128k"),
        (131072, "128k-256k"),
        (262143, "128k-256k"),
        (262144, "256k-plus"),
        (1_000_000, "256k-plus"),
    ],
)
def test_prompt_length_bucket_edges(prompt_tokens: int, bucket: str) -> None:
    """Each bucket includes its lower bound, in 1024-token k."""
    assert metrics._prompt_length_bucket(prompt_tokens) == bucket


def test_ttft_by_prompt_length_carries_the_bucket() -> None:
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})

    recorder.ttft_by_prompt_length(125.0, 20_000)

    measurement = client.send_measurement.call_args.args[0]
    assert (
        measurement.instrument_name,
        measurement.value,
        measurement.attributes,
    ) == (
        "max.time_to_first_token_by_prompt_length",
        125.0,
        {"model": "m", "prompt_length": "8k-32k"},
    )
    assert recorder.extra_attributes == {"model": "m"}
    assert isinstance(
        metrics.SERVE_METRICS["max.time_to_first_token_by_prompt_length"],
        _ProxyHistogram,
    )


@pytest.mark.parametrize(
    ("method", "value", "instrument"),
    [
        (
            "connector_cordon_wait_time",
            42.5,
            "max.cache.connector_cordon_wait_time",
        ),
        (
            "connector_cordon_passes",
            3,
            "max.cache.connector_cordon_passes",
        ),
    ],
)
def test_connector_cordon_metrics_are_histograms(
    method: str, value: float, instrument: str
) -> None:
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})

    getattr(recorder, method)(value)

    measurement = client.send_measurement.call_args.args[0]
    assert (
        measurement.instrument_name,
        measurement.value,
        measurement.attributes,
    ) == (instrument, value, {"model": "m"})
    assert isinstance(metrics.SERVE_METRICS[instrument], _ProxyHistogram)


@pytest.mark.parametrize("reason", ["budget", "max_pending", "held"])
def test_connector_lookup_admission_stop_carries_the_reason(
    reason: metrics.LookupAdmissionStop,
) -> None:
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})

    recorder.connector_lookup_admission_stop(reason)

    measurement = client.send_measurement.call_args.args[0]
    assert (
        measurement.instrument_name,
        measurement.value,
        measurement.attributes,
    ) == (
        "max.cache.connector_lookup_admission_stops",
        1,
        {"model": "m", "reason": reason},
    )
    assert isinstance(
        metrics.SERVE_METRICS["max.cache.connector_lookup_admission_stops"],
        _ProxyCounter,
    )


@pytest.mark.parametrize(
    ("answer", "hinted"),
    [("offered", False), ("empty", True), ("unseen", False)],
)
def test_connector_lookup_drops_carry_the_reason_answer_and_hint(
    answer: metrics.LookupDropAnswer, hinted: bool
) -> None:
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})

    recorder.cache_connector_lookup_drops(
        3, reason="shrink_cap", answer=answer, hinted=hinted
    )
    recorder.cache_connector_lookup_dropped_blocks(
        9, reason="shrink_cap", hinted=hinted
    )

    drops, blocks = (c.args[0] for c in client.send_measurement.call_args_list)
    assert (drops.instrument_name, drops.value, drops.attributes) == (
        "max.cache.connector_lookup_drops",
        3,
        {
            "model": "m",
            "reason": "shrink_cap",
            "answer": answer,
            "hinted": str(hinted).lower(),
        },
    )
    assert (blocks.instrument_name, blocks.value, blocks.attributes) == (
        "max.cache.connector_lookup_dropped_blocks",
        9,
        {"model": "m", "reason": "shrink_cap", "hinted": str(hinted).lower()},
    )


@pytest.mark.parametrize(
    ("name", "is_histogram"),
    [
        ("max.cache.connector_lookup_drops", False),
        ("max.cache.connector_lookup_dropped_blocks", False),
        ("max.cache.connector_lookup_shrink_cap_blocks", False),
        ("max.cache.connector_lookup_shrink_depth", True),
        ("max.cache.connector_lookup_reasks_per_request", True),
        ("max.cache.connector_lookup_hand_backs_per_request", True),
    ],
)
def test_connector_lookup_drop_instruments(
    name: str, is_histogram: bool
) -> None:
    common.configure_metrics(Settings())
    instrument = metrics.SERVE_METRICS[name]
    if is_histogram:
        assert _is_histogram(instrument)
        assert name in common.HISTOGRAM_BUCKETS_BY_METRIC
    else:
        assert isinstance(instrument, _ProxyCounter)
    metrics.MaxMeasurement(name, 2).commit()  # Should not raise


def test_scheduler_step_time_is_a_separate_histogram() -> None:
    name = "max.scheduler.batch_step_time"
    assert _is_histogram(metrics.SERVE_METRICS[name])
    client = mock.Mock()
    recorder = metrics._AsyncMetrics()
    recorder.configure(client, {"model": "m"})
    recorder.scheduler_batch_step_time(3.0, "CE")
    measurement = client.send_measurement.call_args.args[0]
    assert measurement.instrument_name == name
    assert measurement.value == 3.0
    assert measurement.attributes == {"model": "m", "batch_type": "CE"}
