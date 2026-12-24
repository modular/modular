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

"""Unit tests for benchmark_shared.distribution module."""

from collections.abc import Callable
from unittest.mock import Mock

import numpy as np
import pytest
from max.benchmark.benchmark_shared.datasets.distribution import (
    BaseDistribution,
    Burr12Distribution,
    CategoricalDistribution,
    ConstantDistribution,
    ContinuousDistribution,
    DiscreteDistribution,
    DiscreteUniformDistribution,
    GammaDistribution,
    LogNormalDistribution,
    NegativeBinomialDistribution,
    NormalDistribution,
    UniformDistribution,
)
from max.benchmark.benchmark_shared.seeds import Seeds, Stream


@pytest.fixture
def rng() -> Stream:
    """A fresh stream, so each test draws the same values on every run."""
    return Seeds(0).conversation(0).stream()


# ---------------------------------------------------------------------------
# ConstantDistribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "param",
    [
        pytest.param(42.0, id="float"),
        pytest.param("42.0", id="str_float"),
    ],
)
def test_float_returns_constant(param: float | str) -> None:
    dist = BaseDistribution.from_distribution_parameter(param)
    assert isinstance(dist, ConstantDistribution)
    assert dist.value == 42.0


def test_returns_same_value(rng: Stream) -> None:
    dist = ConstantDistribution(value=42.0)
    assert dist.sample_value(rng) == 42.0
    assert dist.sample_value(rng) == 42.0


# ---------------------------------------------------------------------------
# CategoricalDistribution
# ---------------------------------------------------------------------------


def test_categorical_empty_values_raises() -> None:
    with pytest.raises(ValueError, match="at least one value"):
        CategoricalDistribution(values=[], weights=[])


def test_categorical_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError, match="same length"):
        CategoricalDistribution(values=[1.0, 2.0], weights=[1.0])


def test_categorical_negative_weight_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        CategoricalDistribution(values=[1.0, 2.0], weights=[1.0, -1.0])


def test_categorical_nonfinite_weight_raises() -> None:
    """nan passes both `w < 0` and `sum(w) <= 0`, so it must be caught here or
    it surfaces later inside np.random.choice."""
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            CategoricalDistribution(values=[1.0, 2.0], weights=[1.0, bad])


def test_categorical_nonfinite_value_raises() -> None:
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            CategoricalDistribution(values=[1.0, bad], weights=[1.0, 1.0])


def test_categorical_all_zero_weights_raises() -> None:
    with pytest.raises(ValueError, match="positive value"):
        CategoricalDistribution(values=[1.0, 2.0], weights=[0.0, 0.0])


def test_categorical_weights_summing_to_inf_still_sample(rng: Stream) -> None:
    """Each weight is finite, but their sum overflows; dividing by that sum
    would send every probability to 0 and ``choice`` would reject it."""
    dist = CategoricalDistribution(values=[1.0, 2.0], weights=[1e308, 1e308])
    samples = [dist.sample_value(rng) for _ in range(200)]
    assert set(samples) == {1.0, 2.0}
    assert 0.3 < samples.count(1.0) / len(samples) < 0.7


def test_categorical_string_with_weights() -> None:
    dist = BaseDistribution.from_distribution_parameter(
        "Cat(1024:0.7, 512:0.2, 2048:0.1)"
    )
    assert isinstance(dist, CategoricalDistribution)
    assert dist.values == [1024.0, 512.0, 2048.0]
    assert dist.weights == [0.7, 0.2, 0.1]


def test_categorical_string_lowercase() -> None:
    dist = BaseDistribution.from_distribution_parameter("cat(1, 2, 3)")
    assert isinstance(dist, CategoricalDistribution)


def test_categorical_string_uniform_weights_default_to_one() -> None:
    dist = BaseDistribution.from_distribution_parameter("Cat(512, 1024)")
    assert isinstance(dist, CategoricalDistribution)
    assert dist.weights == [1.0, 1.0]


def test_categorical_string_single_value(rng: Stream) -> None:
    dist = BaseDistribution.from_distribution_parameter("Cat(512)")
    assert isinstance(dist, CategoricalDistribution)
    assert dist.sample_value(rng) == 512.0


def test_categorical_string_empty_entry_raises() -> None:
    with pytest.raises(ValueError, match="Cat"):
        BaseDistribution.from_distribution_parameter("Cat()")


def test_categorical_string_non_numeric_raises() -> None:
    with pytest.raises(ValueError, match="Cannot parse numeric"):
        BaseDistribution.from_distribution_parameter("Cat(1:1, 2:notaweight)")


def test_categorical_samples_only_given_values(rng: Stream) -> None:
    dist = CategoricalDistribution(values=[1.0, 2.0, 3.0], weights=[1, 1, 1])
    samples = {dist.sample_value(rng) for _ in range(200)}
    assert samples <= {1.0, 2.0, 3.0}


def test_categorical_weights_need_not_sum_to_one(rng: Stream) -> None:
    dist = CategoricalDistribution(values=[1.0, 2.0], weights=[9.0, 1.0])
    samples = [dist.sample_value(rng) for _ in range(5000)]
    frequency_of_1 = samples.count(1.0) / len(samples)
    assert abs(frequency_of_1 - 0.9) < 0.03


def test_categorical_is_not_continuous_or_discrete() -> None:
    assert not issubclass(CategoricalDistribution, ContinuousDistribution)
    assert not issubclass(CategoricalDistribution, DiscreteDistribution)


# ---------------------------------------------------------------------------
# NormalDistribution
# ---------------------------------------------------------------------------


def test_negative_std_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        NormalDistribution(mean=100.0, std=-1.0)


def test_samples_near_mean_std(rng: Stream) -> None:
    dist = NormalDistribution(mean=100.0, std=1.0)
    samples = [dist.sample_value(rng) for _ in range(500)]
    assert abs(np.mean(samples) - 100.0) < 5.0
    assert abs(np.std(samples) - 1.0) < 0.05


# ---------------------------------------------------------------------------
# UniformDistribution
# ---------------------------------------------------------------------------


def test_lower_greater_than_upper_raises() -> None:
    with pytest.raises(ValueError, match="Lower bound"):
        UniformDistribution(lower=10.0, upper=1.0)


def test_equal_bounds_returns_that_value(rng: Stream) -> None:
    dist = UniformDistribution(lower=3.0, upper=3.0)
    assert dist.sample_value(rng) == 3.0


def test_get_value_within_bounds(rng: Stream) -> None:
    dist = UniformDistribution(lower=1.0, upper=10.0)
    for _ in range(100):
        val = dist.sample_value(rng)
        assert 1.0 <= val <= 10.0


# ---------------------------------------------------------------------------
# DiscreteUniformDistribution
# ---------------------------------------------------------------------------


def test_discrete_uniform_lower_greater_than_upper_raises() -> None:
    with pytest.raises(ValueError, match="Lower bound"):
        DiscreteUniformDistribution(lower=10, upper=1)


def test_discrete_uniform_equal_bounds(rng: Stream) -> None:
    dist = DiscreteUniformDistribution(lower=5, upper=5)
    assert dist.sample_value(rng) == 5


def test_discrete_uniform_returns_ints_within_bounds(rng: Stream) -> None:
    dist = DiscreteUniformDistribution(lower=1, upper=10)
    for _ in range(200):
        val = dist.sample_value(rng)
        assert isinstance(val, int)
        assert 1 <= val <= 10


def test_discrete_uniform_non_int_raises() -> None:
    with pytest.raises(ValueError, match="Cannot parse integer"):
        DiscreteUniformDistribution.parse_from_str_schema("DU(1.5, 3.7)")


# ---------------------------------------------------------------------------
# NegativeBinomialDistribution
# ---------------------------------------------------------------------------


def test_nb_non_positive_n_raises() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        NegativeBinomialDistribution(n=0, p=0.5)
    with pytest.raises(ValueError, match="must be positive"):
        NegativeBinomialDistribution(n=-1, p=0.5)


def test_nb_samples_always_at_least_one(rng: Stream) -> None:
    dist = NegativeBinomialDistribution(n=1, p=0.99)
    for _ in range(500):
        val = dist.sample_value(rng)
        assert isinstance(val, int)
        assert val >= 1


def test_nb_samples_near_expected_mean(rng: Stream) -> None:
    n, p = 3, 0.4
    dist = NegativeBinomialDistribution(n=n, p=p)
    # Shifted NB mean = 1 + n*(1-p)/p
    expected_mean = 1 + n * (1 - p) / p
    samples = [dist.sample_value(rng) for _ in range(2000)]
    assert abs(np.mean(samples) - expected_mean) < 0.5


# ---------------------------------------------------------------------------
# GammaDistribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "scale", "message"),
    [
        pytest.param(0.0, 1.0, "Shape must be positive", id="zero-shape"),
        pytest.param(-1.0, 1.0, "Shape must be positive", id="negative-shape"),
        pytest.param(1.0, 0.0, "Scale must be positive", id="zero-scale"),
        pytest.param(1.0, -1.0, "Scale must be positive", id="negative-scale"),
    ],
)
def test_gamma_non_positive_parameter_raises(
    shape: float, scale: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        GammaDistribution(shape=shape, scale=scale)


def test_gamma_string() -> None:
    dist = GammaDistribution.parse_from_str_schema("G(2, 100)")
    assert dist.shape == 2.0
    assert dist.scale == 100.0


def test_get_value_near_mean(rng: Stream) -> None:
    dist = GammaDistribution(shape=2.0, scale=100.0)
    # Gamma(k=2, theta=100) has mean = k*theta = 200 and std ~141, so the
    # mean of 5000 draws has std ~2 and the bound below holds for any seed.
    values = [dist.sample_value(rng) for _ in range(5000)]
    mean = float(np.mean(values))
    assert 190 < mean < 210, f"Expected mean ~200, got {mean}"


# ---------------------------------------------------------------------------
# LogNormalDistribution
# ---------------------------------------------------------------------------


def test_lognormal_negative_std_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        LogNormalDistribution(mean=0.0, std=-1.0)


def test_lognormal_samples_positive(rng: Stream) -> None:
    dist = LogNormalDistribution(mean=0.0, std=1.0)
    for _ in range(100):
        assert dist.sample_value(rng) > 0.0


def test_lognormal_samples_near_expected_mean(rng: Stream) -> None:
    dist = LogNormalDistribution(mean=1.0, std=0.5)
    # LogNormal(mu=1, sigma=0.5) has mean = exp(mu + sigma^2/2) ≈ 3.08
    expected_mean = np.exp(1.0 + 0.5**2 / 2)
    samples = [dist.sample_value(rng) for _ in range(1000)]
    assert abs(np.mean(samples) - expected_mean) < 0.5


# ---------------------------------------------------------------------------
# BaseDistribution.from_distribution_parameter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("schema", "distribution_cls", "expected_fields"),
    [
        pytest.param(
            "N(100, 1)",
            NormalDistribution,
            {"mean": 100.0, "std": 1.0},
            id="normal",
        ),
        pytest.param(
            "U(1, 10)",
            UniformDistribution,
            {"lower": 1.0, "upper": 10.0},
            id="uniform",
        ),
        pytest.param(
            "DU(1, 10)",
            DiscreteUniformDistribution,
            {"lower": 1, "upper": 10},
            id="discrete_uniform",
        ),
        pytest.param(
            "NB(3, 0.4)",
            NegativeBinomialDistribution,
            {"n": 3, "p": 0.4},
            id="negative_binomial",
        ),
        pytest.param(
            "LN(1, 0.5)",
            LogNormalDistribution,
            {"mean": 1.0, "std": 0.5},
            id="lognormal",
        ),
    ],
)
def test_string_schema_parses_to_its_distribution(
    schema: str,
    distribution_cls: type[BaseDistribution],
    expected_fields: dict[str, float],
) -> None:
    dist = BaseDistribution.from_distribution_parameter(schema)
    assert isinstance(dist, distribution_cls)
    assert {
        name: getattr(dist, name) for name in expected_fields
    } == expected_fields


def test_unrecognized_string_raises() -> None:
    with pytest.raises(ValueError, match="Unrecognized distribution"):
        BaseDistribution.from_distribution_parameter("1,2,3,4,5")
    with pytest.raises(ValueError, match="Unrecognized distribution"):
        BaseDistribution.from_distribution_parameter("X(1, 2)")


# ---------------------------------------------------------------------------
# Hierarchy checks
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Burr12Distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param(dict(c=0.0, d=1.0, scale=1.0), "c", id="c"),
        pytest.param(dict(c=1.0, d=-0.5, scale=1.0), "d", id="d"),
        pytest.param(dict(c=1.0, d=1.0, scale=0.0), "scale", id="scale"),
    ],
)
def test_burr12_non_positive_param_raises(
    kwargs: dict[str, float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        Burr12Distribution(**kwargs)


def test_burr12_string() -> None:
    dist = BaseDistribution.from_distribution_parameter(
        "Burr12(2.389, 0.569, 214.8)"
    )
    assert isinstance(dist, Burr12Distribution)
    assert dist.c == pytest.approx(2.389)
    assert dist.d == pytest.approx(0.569)
    assert dist.scale == pytest.approx(214.8)


def test_burr12_string_lowercase() -> None:
    dist = BaseDistribution.from_distribution_parameter("burr12(2, 1, 5)")
    assert isinstance(dist, Burr12Distribution)


def test_burr12_string_missing_param_raises() -> None:
    with pytest.raises(ValueError, match="Burr12"):
        BaseDistribution.from_distribution_parameter("Burr12(1, 2)")


def test_burr12_sample_is_stable_for_tiny_u() -> None:
    # For u below ~2^-53, (1 - u) rounds to 1.0 and the naive form
    # (1 - u)**(-1/d) - 1.0 collapses to 0.0. The expm1/log1p form preserves
    # precision: the true value is ~u/d for small u.
    tiny_u = 1e-18
    d = 0.569
    rng = Mock(uniform=lambda low=0.0, high=1.0: tiny_u)

    # Sanity check: the naive form is broken at this u.
    assert (1.0 - tiny_u) ** (-1.0 / d) - 1.0 == 0.0

    dist = Burr12Distribution(c=2.389, d=d, scale=214.8)
    sample = dist.sample_value(rng)
    assert sample > 0.0
    # Expected: scale * (u/d)**(1/c). Within 1% of the analytic small-u limit.
    expected = dist.scale * (tiny_u / d) ** (1.0 / dist.c)
    assert abs(sample - expected) / expected < 0.01


def test_burr12_samples_positive_and_match_median(rng: Stream) -> None:
    c, d, scale = 2.389, 0.569, 214.8
    dist = Burr12Distribution(c=c, d=d, scale=scale)
    samples = np.array([dist.sample_value(rng) for _ in range(20_000)])
    assert (samples > 0).all()
    expected_median = scale * (2.0 ** (1.0 / d) - 1.0) ** (1.0 / c)
    assert abs(np.median(samples) - expected_median) / expected_median < 0.05


def test_continuous_distributions_are_continuous() -> None:
    for dist_cls in (
        NormalDistribution,
        UniformDistribution,
        GammaDistribution,
        LogNormalDistribution,
        Burr12Distribution,
    ):
        assert issubclass(dist_cls, ContinuousDistribution)


def test_discrete_distributions_are_discrete() -> None:
    for dist_cls in (
        DiscreteUniformDistribution,
        NegativeBinomialDistribution,
    ):
        assert issubclass(dist_cls, DiscreteDistribution)


# ---------------------------------------------------------------------------
# Random stream selection
# ---------------------------------------------------------------------------


def _burr12_from_uniform(stream: Stream) -> float:
    u = stream.uniform(low=0.0, high=1.0)
    return float(214.8 * np.expm1(-np.log1p(-u) / 0.569) ** (1.0 / 2.389))


# Each distribution that draws, paired with the stream call it must match.
_DRAWING_DISTRIBUTIONS = [
    pytest.param(
        CategoricalDistribution(
            values=[1.0, 2.0, 3.0], weights=[1.0, 1.0, 2.0]
        ),
        lambda s: float(s.choice([1.0, 2.0, 3.0], p=[0.25, 0.25, 0.5])),
        id="categorical",
    ),
    pytest.param(
        NormalDistribution(mean=100.0, std=5.0),
        lambda s: float(s.normal(loc=100.0, scale=5.0)),
        id="normal",
    ),
    pytest.param(
        UniformDistribution(lower=1.0, upper=9.0),
        lambda s: float(s.uniform(low=1.0, high=9.0)),
        id="uniform",
    ),
    pytest.param(
        GammaDistribution(shape=2.0, scale=3.0),
        lambda s: float(s.gamma(shape=2.0, scale=3.0)),
        id="gamma",
    ),
    pytest.param(
        LogNormalDistribution(mean=1.0, std=0.5),
        lambda s: float(s.lognormal(mean=1.0, sigma=0.5)),
        id="lognormal",
    ),
    pytest.param(
        Burr12Distribution(c=2.389, d=0.569, scale=214.8),
        _burr12_from_uniform,
        id="burr12",
    ),
    pytest.param(
        DiscreteUniformDistribution(lower=1, upper=1000),
        lambda s: int(s.randint(low=1, high=1001)),
        id="discrete_uniform",
    ),
    pytest.param(
        NegativeBinomialDistribution(n=3, p=0.2),
        lambda s: int(s.negative_binomial(n=3, p=0.2)) + 1,
        id="negative_binomial",
    ),
]


@pytest.mark.parametrize(("dist", "stream_draw"), _DRAWING_DISTRIBUTIONS)
def test_sample_matches_the_streams_own_draws(
    dist: BaseDistribution, stream_draw: Callable[[Stream], float]
) -> None:
    expected_stream = np.random.RandomState(1234)
    expected = [stream_draw(expected_stream) for _ in range(8)]

    stream = np.random.RandomState(1234)
    assert [dist.sample_value(stream) for _ in range(8)] == expected


@pytest.mark.parametrize(
    "dist",
    [pytest.param(p.values[0], id=p.id) for p in _DRAWING_DISTRIBUTIONS],
)
def test_explicit_rng_is_seeded_and_independent_of_global_stream(
    dist: BaseDistribution,
) -> None:
    np.random.seed(0)
    rng = np.random.RandomState(7)
    expected = [dist.sample_value(rng) for _ in range(8)]
    # Draws from rng must not advance the global stream.
    assert np.random.random() == np.random.RandomState(0).random()

    np.random.seed(99)
    rng = np.random.RandomState(7)
    actual = []
    for _ in range(8):
        actual.append(dist.sample_value(rng))
        np.random.random()
    assert actual == expected
