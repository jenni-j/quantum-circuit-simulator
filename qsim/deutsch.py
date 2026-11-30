import numpy as np

from qsim.gates import CNOT, HADAMARD, PAULI_X
from qsim.state import ONE_STATE, ZERO_STATE, marginal_probabilities, tensor_product

IDENTITY = np.eye(2, dtype=np.complex128)

DEUTSCH_ORACLES = {
    "constant_zero": np.eye(4, dtype=np.complex128),
    "constant_one": np.kron(IDENTITY, PAULI_X),
    "balanced_x": CNOT,
    "balanced_one_minus_x": np.kron(IDENTITY, PAULI_X) @ CNOT,
}


def deutsch_probabilities(oracle):
    state = tensor_product(ZERO_STATE, ONE_STATE)

    state = np.kron(HADAMARD, HADAMARD) @ state

    state = oracle @ state

    state = np.kron(HADAMARD, IDENTITY) @ state

    return marginal_probabilities(state, 0)
