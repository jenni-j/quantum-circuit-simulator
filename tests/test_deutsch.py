import numpy as np
import pytest

from qsim.deutsch import DEUTSCH_ORACLES, deutsch_probabilities


@pytest.mark.parametrize(
    ("oracle_name", "expected_result"),
    [
        ("constant_zero", [1.0, 0.0]),
        ("constant_one", [1.0, 0.0]),
        ("balanced_x", [0.0, 1.0]),
        ("balanced_one_minus_x", [0.0, 1.0]),
    ],
)
def test_deutsch_probabilities(oracle_name, expected_result):
    result = deutsch_probabilities(DEUTSCH_ORACLES[oracle_name])

    np.testing.assert_allclose(result, expected_result, atol=1e-14)


@pytest.mark.parametrize("oracle", list(DEUTSCH_ORACLES.values()))
def test_oracles_are_unitary(oracle):
    np.testing.assert_allclose(
        oracle.conj().T @ oracle,
        np.eye(4),
        atol=1e-14,
    )
