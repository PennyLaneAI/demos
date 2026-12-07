r"""
Compiling near-infrared spectroscopy with the PennyLane2 beta
=============================================================

.. note::

    This demo is only compatible with ``pennylane2``, which can be installed with
    ``pip install --pre pennylane2`` in your Python environment.

.. warning::

    TODO: Link to the PennyLane2 documentation here (URLs TBD). This demo is not executed when
    the website is built. The outputs shown were generated with the development versions of
    PennyLane and Catalyst; update them to the open beta release versions.

    TODO: The documentation links in this demo are hardcoded and point to
    ``docs.pennylane.ai/en/latest``, since the PennyLane2 documentation URLs are not final yet.
    Verify every link manually before publishing.

    TODO: Once the beta is published, install it with ``pip install --pre pennylane2`` and verify
    that the demo runs and its outputs match.

    TODO: Publish the HC\ :sub:`2`\ N\ :sub:`3` data files and add their download links (URLs TBD)
    to the start of the "Loading the molecule" section.

The PennyLane2 beta is out (TODO: link to blog?), and it's here to do something better than ever
before: take your meaningful quantum algorithms from inspiration to implementation.
Fault-tolerant quantum algorithms are a topic of much research, and often times the published
result includes an estimate of an algorithm's quantum resources, but not necessarily an end-to-end
software implementation.
With PennyLane2, can we do both at once?

In this demo, we'll answer this with a real application: near-infrared (NIR) spectroscopy
[#Loaiza2025]_. By the end of this tutorial, we will have

* written the full circuit with three high-level PennyLane2 operations,
* estimated its cost in Clifford gates, :math:`T` gates and :math:`R_Z` rotations, and
* compiled it to Pauli-based computation (TODO: add link to compilation page for PBC),
  with its resources analyzed after each compilation pass is applied.

PennyLane2 runs every program through a single compilation pipeline, powered by
`Catalyst <https://docs.pennylane.ai/projects/catalyst>`__. That is what makes estimating,
compiling and analyzing algorithms at this scale fast.
"""

######################################################################
# Near-infrared spectroscopy
# --------------------------
#
# The near-infrared spectrum is described by the Fourier transform of the time-correlation function
# :math:`C(t) = \langle \psi | e^{-iHt} | \psi \rangle`, where :math:`H` is the vibrational
# Hamiltonian of the molecule and :math:`|\psi\rangle` the state created when it absorbs light
# [#Loaiza2025]_. A quantum computer estimates :math:`C(t)` with a Hadamard test, at the times
# :math:`t_k = k\tau` for :math:`k = 1, \dots, k_{\max}`. The time evolution is a product formula
# of the fragments of :math:`H` in Christiansen form, with :math:`r` Trotter steps per time step
# [#Malpathak2026]_.
# The theory behind this algorithm is not unlike that of other spectroscopy applications,
# which we explain in detail in our demo on `X-ray absorption spectroscopy
# <https://pennylane.ai/qml/demos/tutorial_xas>`__.
#
# We follow from [#Malpathak2026]_ with :math:`\tau = 250` atomic units, :math:`k_{\max} = 300` and
# :math:`r = 2`, and synthesize every rotation to an accuracy of :math:`\epsilon = 10^{-10}`. The
# longest evolution (:math:`t = k_{\max}\tau`) needs the largest circuit, and that is the one we
# will build.

tau = 250.0  # time step, in atomic units
k_max = 300  # number of time steps
r = 2  # Trotter steps per time step
epsilon = 1e-10  # accuracy of each rotation

######################################################################
# Loading the molecule
# --------------------
# We study azidoacetylene (HC\ :sub:`2`\ N\ :sub:`3`), which is the molecule [#Loaiza2025]_ uses to
# motivate NIR-based chemical detection.
# The Hamiltonian of HC\ :sub:`2`\ N\ :sub:`3` and its initial state are stored as NumPy arrays.
# These were computed classically.
#
# The Hamiltonian is split into fragments with Christiansen Greedy Fragmentation (CGF),
# which is quite similar to the Compressed Double Factorization (CDF) technique
# [#Cohn2021]_ [#Oumarou2024]_.
# PennyLane2 provides a
# `CGFHamiltonian <https://docs.pennylane.ai/en/latest/code/api/pennylane2.CGFHamiltonian.html>`__
# which holds the tensors that define the fragments.
# The initial state is a superposition of a few basis states,
# described by indices and their respective coefficients.

import pennylane2 as qp
import numpy as np

ham_data = np.load("nirs_data/hc2n3/cgf_regrouped.npz")
hamiltonian = qp.CGFHamiltonian(
    core_tensors=ham_data["core_tensors"],
    leaf_tensors=ham_data["leaf_tensors"],
    nuc_constant=ham_data["nuc_constant"].item(),
)

state_data = np.load("nirs_data/hc2n3/vscf_state.npz")
coefficients = state_data["coefficients"]
indices = tuple(int(i) for i in state_data["indices"])
num_qubits = state_data["num_qubits"].item()

print(hamiltonian)
print(f"{len(indices)} basis states on {num_qubits} qubits")

######################################################################
# .. rst-class:: sphx-glr-script-out
#
#   .. code-block:: none
#
#     CGFHamiltonian(core_tensors=tensor(shape=(5, 12, 12, 4, 4)), leaf_tensors=tensor(shape=(5, 12, 4, 4)), nuc_constant=array(0.01672215))
#     19 basis states on 48 qubits

######################################################################
# Building the circuit
# --------------------
#
# The circuit implementation takes the form of a Hadamard test. It consists of two primary
# components:
#
# * `SumOfSlatersPrep
#   <https://docs.pennylane.ai/en/latest/code/api/pennylane2.SumOfSlatersPrep.html>`__ prepares
#   the initial state :math:`|\psi\rangle`.
# * `TrotterCGF <https://docs.pennylane.ai/en/latest/code/api/pennylane2.TrotterCGF.html>`__ applies
#   the time evolution, controlled on the Hadamard-test qubit with `ctrl()
#   <https://docs.pennylane.ai/en/latest/code/api/pennylane2.ctrl.html>`__.
#
# A helper, `PhaseGradientStatePrep
# <https://docs.pennylane.ai/en/latest/code/api/pennylane2.PhaseGradientStatePrep.html>`__, also
# prepares a phase gradient state. The decomposition of the state preparation uses it to apply its
# rotations with cheap arithmetic (see the `phase gradient demo
# <https://pennylane.ai/qml/demos/efficient_rotations_with_phase_gradient_states>`__).
#
# Each component needs its own wires. `required_register_sizes()
# <https://docs.pennylane.ai/en/latest/code/api/pennylane2.SumOfSlatersPrep.html#pennylane2.SumOfSlatersPrep.required_register_sizes>`__
# tells us how many auxiliary wires the state preparation needs, and the phase gradient registers
# need one qubit per bit of precision in the rotation angles. `registers()
# <https://docs.pennylane.ai/en/latest/code/api/pennylane2.registers.html>`__ assigns wires to every
# register.

precision = qp.math.ceil_log2(1 / epsilon)
sos_sizes = qp.SumOfSlatersPrep.required_register_sizes(indices, num_qubits)
sos_sizes.pop("wires")

registers = qp.registers(
    {
        "hadamard": 1,
        "system": num_qubits,
        "angle_wires": precision,
        "phase_grad_wires": precision,
        **sos_sizes,
        "work_wires": max(precision - 1, qp.math.ceil_log2(len(indices)) - 2),
    }
)

######################################################################
# We now write the circuit as a QNode and compile it with `qjit()
# <https://docs.pennylane.ai/en/latest/code/api/pennylane2.qjit.html>`__. With
# ``enable_aot_compilation=False``, compilation is delayed until the QNode is called, so we can
# still apply transforms before then.

num_wires = sum(len(wires) for wires in registers.values())


@qp.qjit(enable_aot_compilation=False)
@qp.qnode(qp.device("null.qubit", wires=num_wires))
def circuit():
    qp.PhaseGradientStatePrep(registers["phase_grad_wires"])
    qp.SumOfSlatersPrep(
        coefficients,
        wires=registers["system"],
        indices=indices,
        **{name: registers[name] for name in sos_sizes},
    )
    qp.ctrl(
        qp.TrotterCGF(
            evolution_time=k_max * tau,
            num_trotter_steps=r * k_max,
            hamiltonian=hamiltonian,
            wires=registers["system"],
            double_phase=True,
        ),
        control=registers["hadamard"],
    )
    return qp.expval(qp.X(registers["hadamard"])), qp.expval(qp.Y(registers["hadamard"]))


######################################################################
# A critical step in compiling a quantum algorithm is decomposing its operators into a target gate
# set. PennyLane2 allows individual operators to register several decomposition rules, alongside
# compact descriptions of their resources. The `decompose()
# <https://docs.pennylane.ai/en/latest/code/api/pennylane2.decompose.html>`__ transform takes a
# target gate set with weighted costs, and searches through the registered rules to find the
# cheapest decomposition.
#
# This is where the phase gradient register comes in. We register two rules that use it:
# `make_selectpaulirot_to_phase_gradient_decomp()
# <https://docs.pennylane.ai/en/latest/code/api/pennylane2.decomposition_rules.make_selectpaulirot_to_phase_gradient_decomp.html>`__
# implements the multiplexed rotations (`SelectPauliRot
# <https://docs.pennylane.ai/en/latest/code/api/pennylane2.SelectPauliRot.html>`__) of the state
# preparation as additions into the phase gradient register, and
# `make_phase_gradient_distillation_decomp()
# <https://docs.pennylane.ai/en/latest/code/api/pennylane2.decomposition_rules.make_phase_gradient_distillation_decomp.html>`__
# prepares the phase gradient state itself.

decomps = qp.decomposition_rules
pg_wires = {name: registers[name] for name in ("angle_wires", "phase_grad_wires", "work_wires")}

spr_rule = decomps.make_selectpaulirot_to_phase_gradient_decomp(**pg_wires)
spr_rule.name = "nirs_spr_phase_gradient"
pgsp_rule = decomps.make_phase_gradient_distillation_decomp(
    pg_wires["angle_wires"], pg_wires["work_wires"]
)

qp.add_decomps(qp.SelectPauliRot, spr_rule)
qp.add_decomps(qp.PhaseGradientStatePrep, pgsp_rule)

######################################################################
# A quick estimate
# ----------------
#
# Before compiling in full, we'll estimate the resources to get an idea of the scale of our
# algorithm. We'll include Clifford gates, :math:`T` gates and :math:`R_Z` rotations in our target
# gate set, the standard way to count the cost of fault-tolerant algorithms. Each gate has a
# weight, which tells the decomposition system how much it costs. An :math:`R_Z` rotation weighs
# about as much as the 50 :math:`T` gates it takes to synthesize it.

clifford = (
    dict.fromkeys(["X", "Y", "Z"], 1)
    | dict.fromkeys(["S", "Hadamard", "SX", "Adjoint(S)", "Adjoint(SX)"], 10)
    | dict.fromkeys(["CNOT", "CY", "CZ"], 50)
    | {"GlobalPhase": 0, "Identity": 0}
)
measurements = dict.fromkeys(
    ["PauliMeasure", "PauliMeasureMP", "MidMeasure", "MidMeasureMP", "MidCircuitMeasure"], 1
)
gate_set = {"T": 100, "Adjoint(T)": 100, "RZ": 5000} | clifford | measurements

######################################################################
# The `estimate() <https://docs.pennylane.ai/en/latest/code/api/pennylane2.estimate.html>`__
# function provides a resource projection by querying the decomposition system: it picks the
# cheapest registered rule for every operator, by the weights of our gate set, and compounds the
# resources without the cost of decomposing the operators.

print(qp.estimate(circuit, target=gate_set)())

######################################################################
# .. rst-class:: sphx-glr-script-out
#
#   .. code-block:: none
#
#     Device: null.qubit
#     Device wires: 176
#     Shots: Shots(total=None)
#     Level: top
#
#     Quantum operations:
#     - Total: 2.053E+7
#       - Adjoint(S): 6.920E+5
#       - Adjoint(T): 928
#       - CNOT: 1.184E+7
#       - CZ: 464
#       - GlobalPhase: 1
#       - Hadamard: 2.076E+6
#       - PPM-w-1: 1,837
#       - PauliX: 5,691
#       - PauliZ: 57,713
#       - RZ: 5.157E+6
#       - S: 6.915E+5
#       - T: 928
#     Measurement processes:
#     - expval(PauliX): 1
#     - expval(PauliY): 1
#     Total wires: 176
#     Circuit Depth: Not computed

######################################################################
# Most of the cost is in the :math:`R_Z` rotations of the time evolution: over five million of
# them, each worth about 50 :math:`T` gates at our accuracy [#Malpathak2026]_.
#
# A thorough analysis
# -------------------
#
# The estimate counts :math:`R_Z` rotations, but does not synthesize them. To get exact counts, we
# compile the circuit all the way to `Pauli-based computation
# <https://pennylane.ai/compilation/pauli-based-computation>`__ (PBC), whose instructions are
# Pauli product rotations (PPRs) and measurements (PPMs). PBC suits surface-code architectures
# based on lattice surgery, where multi-qubit Pauli measurements are the native operations
# [#Litinski2019]_.
#
# A `CompilePipeline
# <https://docs.pennylane.ai/en/latest/code/api/pennylane2.CompilePipeline.html>`__ chains the
# compilation passes:
#
# #. ``decompose`` breaks the circuit down into our gate set. Unlike the estimate, we fix the rule
#    for ``SelectPauliRot`` by its name: by our weights, its default decomposition into
#    :math:`R_Z` rotations is cheaper than our phase gradient rule.
# #. Catalyst's ``symbol-dce`` pass removes the decomposition rules that were not used, some of
#    which contain controlled rotations that the next pass cannot handle.
# #. `gridsynth() <https://docs.pennylane.ai/en/latest/code/api/pennylane2.gridsynth.html>`__
#    synthesizes each :math:`R_Z` rotation to accuracy :math:`\epsilon` with :math:`\pi/8` and
#    Clifford PPRs.
# #. `to_ppr() <https://docs.pennylane.ai/en/latest/code/api/pennylane2.transforms.to_ppr.html>`__
#    converts the remaining gates into PPRs, and `ppr_to_ppm()
#    <https://docs.pennylane.ai/en/latest/code/api/pennylane2.transforms.ppr_to_ppm.html>`__
#    replaces every PPR with PPMs.

decompose = qp.decompose(gate_set=gate_set, fixed_decomps={qp.SelectPauliRot: spr_rule.name})
pipeline = qp.CompilePipeline(
    decompose,
    qp.transform(pass_name="symbol-dce"),
    qp.gridsynth(epsilon=epsilon, method="mixed", ppr_basis=True),
    qp.transforms.to_ppr,
    qp.transforms.ppr_to_ppm,
)

######################################################################
# `analyze() <https://docs.pennylane.ai/en/latest/code/api/pennylane2.analyze.html>`__ reports the
# resources of the compiled circuit after every pass.

print(qp.analyze(pipeline(circuit), level="all")())

######################################################################
# .. rst-class:: sphx-glr-script-out
#
#   .. code-block:: none
#
#     Device: null.qubit
#     Device wires: 176
#     Shots: Shots(total=None)
#     Levels:
#     - 0: Before MLIR Passes
#     - 1: After graph-decomposition
#     - 2: After symbol-dce
#     - 3: After gridsynth
#     - 4: After to-ppr
#     - 5: After ppr-to-ppm
#     - 6: After Device Preprocessing
#
#     ↓Metric             Level→ |        0 |        1 |        2 |        3 |        4 |        5 |        6
#     -------------------------------------------------------------------------------------------------------
#     Quantum operations:        |
#     - Total                    |        3 | 2.054E+7 | 2.054E+7 | 2.853E+8 | 3.285E+8 | 1.209E+9 | 1.209E+9
#       - 1C(TrotterCGF)         |        1 |        0 |        0 |        0 |        0 |        0 |        0
#       - PhaseGradientStatePrep |        1 |        0 |        0 |        0 |        0 |        0 |        0
#       - SumOfSlatersPrep       |        1 |        0 |        0 |        0 |        0 |        0 |        0
#       - Adjoint(S)             |        0 | 6.923E+5 | 6.923E+5 | 6.923E+5 |        0 |        0 |        0
#       - Adjoint(T)             |        0 |    1,419 |    1,419 |    1,419 |        0 |        0 |        0
#       - CNOT                   |        0 | 1.185E+7 | 1.185E+7 | 1.185E+7 |        0 |        0 |        0
#       - CZ                     |        0 |      710 |      710 |      710 |        0 |        0 |        0
#       - GlobalPhase            |        0 |        1 |        1 | 5.157E+6 | 2.053E+7 | 2.053E+7 | 2.053E+7
#       - Hadamard               |        0 | 2.076E+6 | 2.076E+6 | 2.076E+6 |        0 |        0 |        0
#       - PPM-w1                 |        0 |    2,519 |    2,519 |    2,519 |    2,519 | 3.079E+8 | 3.079E+8
#       - PPM-w2                 |        0 |       73 |       73 |       73 |       73 | 2.960E+8 | 2.960E+8
#       - PPM-w3                 |        0 |       71 |       71 |       71 |       71 | 1.185E+7 | 1.185E+7
#       - ...                    |      ... |      ... |      ... |      ... |      ... |      ... |      ...
#       - PauliX                 |        0 |   10,952 |   10,952 |   10,952 |        0 |        0 |        0
#       - PauliZ                 |        0 |   57,747 |   57,747 |   57,747 |        0 |        0 |        0
#       - RZ                     |        0 | 5.157E+6 | 5.157E+6 |        0 |        0 |        0 |        0
#       - S                      |        0 | 6.915E+5 | 6.915E+5 | 6.915E+5 |        0 |        0 |        0
#       - T                      |        0 |    1,419 |    1,419 |    1,419 |        0 |        0 |        0
#       - PPR-pi/2-w1            |        0 |        0 |        0 |    4,855 |   73,553 | 2.961E+8 | 2.961E+8
#       - PPR-pi/4-w1            |        0 |        0 |        0 |    5,975 | 3.131E+7 |        0 |        0
#       - PPR-pi/8-w1            |        0 |        0 |        0 | 2.647E+8 | 2.647E+8 |        0 |        0
#       - PPR-pi/4-w2            |        0 |        0 |        0 |        0 | 1.185E+7 |        0 |        0
#       - PPR-pi/2-w2            |        0 |        0 |        0 |        0 |        0 | 1.185E+7 | 1.185E+7
#       - pbc.fabricate          |        0 |        0 |        0 |        0 |        0 | 2.647E+8 | 2.647E+8
#     Measurement processes:     |
#     - expval(PauliX)           |        1 |        1 |        1 |        1 |        1 |        1 |        1
#     - expval(PauliY)           |        1 |        1 |        1 |        1 |        1 |        1 |        1
#     Total wires                |      176 |      176 |      176 |      176 |      176 | 3.079E+8 | 3.079E+8
#     PBC Depths:                |
#     - Any commuting depth      |        - |        - |        - | 2.647E+8 | 2.842E+8 | 8.569E+8 | 8.569E+8
#     - Qubit disjoint depth     |        - |        - |        - | 2.647E+8 | 2.961E+8 | 8.687E+8 | 8.687E+8

######################################################################
# We left out the rows of the PPMs on 4 to 49 qubits, which come from ``SumOfSlatersPrep`` and
# stay the same through every pass. The three operations we wrote become twenty million gates, and
# finally over a billion PBC instructions. Every :math:`R_Z` rotation becomes about 50
# :math:`\pi/8` PPRs, and each of those consumes a magic state (``pbc.fabricate``), the most
# expensive resource on a fault-tolerant quantum computer.
#
# Conclusion
# ----------
#
# Can we use PennyLane2 to go from a published algorithm to exact fault-tolerant resource counts,
# for over a billion operations, in seconds? Yes. We wrote the NIRS algorithm of
# [#Loaiza2025]_ and [#Malpathak2026]_ for HC\ :sub:`2`\ N\ :sub:`3` as three high-level
# operations, estimated its Clifford+T cost, and compiled it to over a billion Pauli-based
# instructions, with its resources analyzed after every pass. The whole compilation takes about
# half a minute.
#
# To learn more, see the PennyLane2 documentation, including the guide for users
# `coming from PennyLane Classic
# <https://docs.pennylane.ai/en/latest/introduction/coming_from_classic.html>`__, and the
# `resource estimation demo for spectroscopy
# <https://pennylane.ai/qml/demos/tutorial_resource_estimation_spectroscopy>`__.
#
# References
# ----------
#
# .. [#Cohn2021]
#
#     J. Cohn, M. Motta, R. M. Parrish,
#     "Quantum Filter Diagonalization with Compressed Double-Factorized Hamiltonians".
#     `PRX Quantum 2, 040352 (2021) <https://doi.org/10.1103/PRXQuantum.2.040352>`__.
#
# .. [#Loaiza2025]
#
#     I. Loaiza, S. Fomichev, D. Motlagh, P. A. M. Casares, D. Honciuc Menendez, S. Shum,
#     A. Delgado, J. M. Arrazola,
#     "Simulating near-infrared spectroscopy on a quantum computer for enhanced chemical
#     detection". `arXiv:2504.10602 <https://arxiv.org/abs/2504.10602>`__ (2025).
#
# .. [#Litinski2019]
#
#     D. Litinski,
#     "A Game of Surface Codes: Large-Scale Quantum Computing with Lattice Surgery".
#     `Quantum 3, 128 (2019) <https://doi.org/10.22331/q-2019-03-05-128>`__.
#
# .. [#Malpathak2026]
#
#     S. Malpathak, S. D. Kallullathil, I. Loaiza, S. Fomichev, J. M. Arrazola, A. F. Izmaylov,
#     "Trotter simulation of vibrational Hamiltonians on a quantum computer".
#     `J. Chem. Theory Comput. 22, 95 (2026) <https://doi.org/10.1021/acs.jctc.5c01600>`__.
#
# .. [#Oumarou2024]
#
#     O. Oumarou, M. Scheurer, R. M. Parrish, E. G. Hohenstein, C. Gogolin,
#     "Accelerating Quantum Computations of Chemistry Through Regularized Compressed Double
#     Factorization". `Quantum 8, 1371 (2024) <https://doi.org/10.22331/q-2024-06-13-1371>`__.
#
