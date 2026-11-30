# Quantum Circuit Simulator

An early-stage state-vector quantum circuit simulator implemented from first principles in Python using NumPy.

I am building this project to deepen my understanding of quantum computation while developing my software-engineering skills through testing and version control. The simulator implements the underlying linear algebra directly in order to get familiar with the theory from first principles, rather than relying on an existing quantum-computing framework.

Currently implemented:

- Computational basis states |0⟩ and |1⟩ using complex NumPy state vectors
- State normalisation checking
- Born-rule measurement probabilities
- Hadamard, Pauli-X, Pauli-Z, and CNOT gates using NumPy arrays
- Tensor-product construction of multi-qubit states
- Creation and testing of Bell states and entanglement
- Two-qubit marginal probabilities
- Single-qubit measurement within two-qubit states using probabilistic sampling
- Post-measurement state collapse
- Deutsch's algorithm, including all four Boolean oracles and tests verifying the distinction between constant and balanced functions
- Tests covering basis states, normalisation, gates, tensor products, entanglement, measurement, and Deutsch's algorithm
- Testing with pytest and linting/formatting with Ruff

## Planned

The project is being developed incrementally, with planned features including:

- General n-qubit gate application
- General-purpose quantum circuit construction and execution
- Generalisation of measurement beyond the current two-qubit implementation
- Further implementation of quantum algorithms
- Verification against an established quantum-computing framework such as Qiskit
