r"""
Using PennyLane 2 to compile near-infrared spectroscopy with 176 qubits
=======================================================================

.. note::

    | This demo is compatible with ``pennylane2``, which can be installed in your Python environment
      with:
    | ``pip install --pre pennylane2``.

`PennyLane 2 has just been launched
<https://pennylane.ai/blog/2026/12/pennylane2-release-2.0.0b1/>`__ in open beta, and it's here to
do something better than ever before: take your meaningful quantum algorithms from inspiration to an
end-to-end implementation. Fault-tolerant quantum algorithms are a topic of much research, and often
times a published result will include an *estimate* of an algorithm's quantum resources, but not
necessarily a fully compiled software implementation, which can provide a more accurate resource
profile and a route to execution. With PennyLane 2, why not do both at once?

`PennyLane 2 <https://docs.pennylane.ai/en/v2.0.0b1/>`__ runs every program through a single
compilation pipeline, powered by `Catalyst <https://docs.pennylane.ai/projects/catalyst>`__. That is
what makes estimating, compiling and analyzing algorithms at the FTQC scale fast.

In this demo, we'll answer this with a real application: near-infrared (NIR) spectroscopy
[#Loaiza2025]_. By the end of this tutorial, we will have written the full circuit with three
high-level PennyLane 2 operations, estimated its cost in Clifford gates, :math:`T` gates and
:math:`Z` rotations, and compiled it to `Pauli-based computation
<https://pennylane.ai/compilation/pauli-based-computation>`__, with its resources analyzed
throughout the compilation pipeline.
"""

######################################################################
# Near-infrared spectroscopy
# --------------------------
#
# The near-infrared spectrum of a molecule is described by the Fourier transform of the
# time-correlation function :math:`C(t) = \langle \psi | e^{-iHt} | \psi \rangle`, where :math:`H`
# is the Hamiltonian of the molecule and :math:`|\psi\rangle` the state created when it absorbs
# light [#Loaiza2025]_. A quantum computer estimates :math:`C(t)` with a `Hadamard test
# <https://en.wikipedia.org/wiki/Hadamard_test>`__, at the times :math:`t_k = k\tau` for
# :math:`k = 1, \dots, k_{\max}`. In this algorithm, the time evolution is performed using a
# second-order Trotter product formula applied to the fragments of :math:`H`, with :math:`r` Trotter
# steps per time step [#Malpathak2026]_. The theory behind this algorithm is not unlike that of
# other spectroscopy applications, which we explain in detail in our demo on :doc:`X-ray absorption
# spectroscopy (XAS) <demos/tutorial_xas>`. The main difference is that XAS probes electronic
# transitions, whereas NIR spectroscopy probes molecular vibrations. Here, :math:`H` is a
# vibrational Hamiltonian describing the motion of the nuclei, which we write in the Christiansen
# form [#Malpathak2026]_.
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
# In this demo, we choose azidoacetylene (HC\ :sub:`2`\ N\ :sub:`3`) as the representative chemical
# system to study; this is a benchmark molecule whose NIR spectrum can be challenging to calculate
# with classical computing methods [#Loaiza2025]_.
# The Hamiltonian of HC\ :sub:`2`\ N\ :sub:`3`
# (`hc2n3_hamiltonian.npz <../_static/demonstration_assets/pennylane2_NIR_spectroscopy/hc2n3_hamiltonian.npz>`__)
# and its initial state
# (`hc2n3_state.npz <../_static/demonstration_assets/pennylane2_NIR_spectroscopy/hc2n3_state.npz>`__)
# were pre-computed classically. To run this demo, click on the links provided to download
# both data files (stored as NumPy arrays) and place them in your working directory.
#
# The Hamiltonian is split into fragments with Christiansen Greedy Fragmentation (CGF),
# which is quite similar to the Compressed Double Factorization (CDF) technique
# [#Cohn2021]_ [#Oumarou2024]_.
# PennyLane 2 provides a
# `CGFHamiltonian <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.CGFHamiltonian.html>`__
# class which holds the tensors that define the fragments.
# The initial state is a superposition of several computational basis states with their respective
# coefficients where each basis state corresponds to a Christiansen-like hardcore boson
# occupation-number index.

import time

import numpy as np
import pennylane2 as qp

ham_data = np.load("hc2n3_hamiltonian.npz")
hamiltonian = qp.CGFHamiltonian(
    core_tensors=ham_data["core_tensors"],
    leaf_tensors=ham_data["leaf_tensors"],
    nuc_constant=ham_data["nuc_constant"].item(),
)

state_data = np.load("hc2n3_state.npz")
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
#   <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.SumOfSlatersPrep.html>`__ prepares
#   the initial state :math:`|\psi\rangle`.
# * `TrotterCGF <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.TrotterCGF.html>`__
#   applies the time evolution, controlled on the Hadamard-test qubit with `ctrl()
#   <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.ctrl.html>`__. With
#   ``double_phase=True``, the control qubit selects between :math:`e^{-iHt}` and
#   :math:`e^{iHt}`, a cheaper variant of the Hadamard test that measures :math:`C(2t)` up to
#   complex conjugation [#Fomichev2025]_ [#Loaiza2025]_, while we keep the evolution time and
#   Trotter steps of [#Malpathak2026]_.
#
# Additionally, `PhaseGradientStatePrep
# <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.PhaseGradientStatePrep.html>`__
# prepares a phase gradient state on a subset of wires. The decomposition of the state preparation
# uses it to apply its rotations with cheap arithmetic (see our :doc:`demo on phase gradients
# <demos/efficient_rotations_with_phase_gradient_states>` for more information).
#
# Each component needs its own wires. The `required_register_sizes()
# <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.SumOfSlatersPrep.html#pennylane2.SumOfSlatersPrep.required_register_sizes>`__
# method of ``SumOfSlatersPrep`` tells us how many auxiliary wires the state preparation needs, and
# the phase gradient registers need one qubit per bit of precision in the rotation angles. We can
# collect every register size with `registers()
# <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.registers.html>`__, which takes care
# of exact wire labels.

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
# <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.qjit.html>`__. With
# ``enable_aot_compilation=False``, the program is not compiled in full ahead-of-time, so the
# resource estimation and analysis below only run the compilation passes they need.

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
    qp.Hadamard(registers["hadamard"])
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
# A critical step in compiling a quantum algorithm is decomposing its operations into a lower-level
# gate set. PennyLane 2 allows individual operators to register several decomposition rules,
# alongside compact descriptions of their resources. The `decompose()
# <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.decompose.html>`__ transform takes a
# target gate set with weighted costs, and searches through the registered rules to find the
# cheapest decomposition.
#
# This is where the phase gradient register comes in. We register two rules that use it:
# `make_selectpaulirot_to_phase_gradient_decomp()
# <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.decomposition_rules.make_selectpaulirot_to_phase_gradient_decomp.html>`__
# implements the multiplexed rotations (`SelectPauliRot
# <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.SelectPauliRot.html>`__) of the state
# preparation as additions into the phase gradient register, and
# `make_phase_gradient_distillation_decomp()
# <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.decomposition_rules.make_phase_gradient_distillation_decomp.html>`__
# prepares the phase gradient state itself.

decomps = qp.decomposition_rules
pg_names = ("angle_wires", "phase_grad_wires", "work_wires")
pg_wires = {name: registers[name] for name in pg_names}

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
# algorithm. We'll include Clifford gates, :math:`T` gates and :math:`Z` rotations in our target
# gate set, along with the Pauli product measurements. We
# provide our own weights to the gates included in the gate set, which the decomposition system
# will account for during optimization.

gate_set = (
    {"RZ": 5000}
    | {"T": 100, "Adjoint(T)": 100}
    | {"CNOT": 50, "CZ": 50}
    | {"Hadamard": 10, "S": 10, "Adjoint(S)": 10}
    | {"X": 1, "Z": 1, "PauliMeasure": 1}
    | {"GlobalPhase": 0}
)

######################################################################
# The `estimate() <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.estimate.html>`__
# function provides a resource projection by querying the decomposition system: it selects the most
# efficient registered rule for every operator with respect to the weighted gate set, and compounds
# the resources without the cost of *actually* decomposing the operators and performing operator
# replacement.

t1 = time.time()
resources = qp.estimate(circuit, target=gate_set)()
t2 = time.time()

print(f"Processing time: {t2 - t1:.3g} seconds")
print(resources)

######################################################################
# .. rst-class:: sphx-glr-script-out
#
#   .. code-block:: none
#
#     Processing time: 4.37 seconds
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
#     Circuit Depth: Not computed

######################################################################
# In just a few seconds, we have the resources of a circuit with over 20 million operations. Most of
# the cost is in the :math:`Z` rotations of the time evolution: about :math:`5.2 \times 10^6` of
# them, each worth approximately 50 :math:`T` gates at our desired accuracy when discretized with
# the ``"mixed"`` method of ``gridsynth`` [#Kliuchnikov2023]_, as we'll see below. That amounts to
# roughly :math:`2.6 \times 10^8` :math:`T` gates in total.
#
# A thorough analysis
# -------------------
#
# Now, for a more complete analysis of the resources, we compile the circuit down to
# `Clifford + T <https://pennylane.ai/compilation/clifford-t-gate-set>`__ and then to
# `Pauli-based computation <https://pennylane.ai/compilation/pauli-based-computation>`__ (PBC)
# instructions: Pauli product rotations (PPRs) and measurements (PPMs). PBC instructions suit
# surface-code architectures based on lattice surgery, where multi-qubit Pauli measurements are the
# native operations [#Litinski2019]_.
#
# We use a `CompilePipeline
# <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.CompilePipeline.html>`__ to chain
# compilation passes together:
#
# #. `decompose() <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.decompose.html>`__
#    takes our gate set with its weighted costs, and searches through the registered rules to find
#    the cheapest decomposition. With the ``fixed_decomps`` keyword argument, we enforce that our
#    phase gradient rule is used for ``SelectPauliRot``.
# #. `symbol-dce <https://mlir.llvm.org/docs/Passes/#-symbol-dce>`__ removes latent decomposition
#    rules that were not chosen by ``decompose``, some of which contain controlled rotations that
#    the next pass cannot handle.
# #. `gridsynth() <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.gridsynth.html>`__
#    discretizes each :math:`Z` rotation to accuracy :math:`\epsilon`, directly as :math:`\pi/8`
#    and Clifford PPRs (``ppr_basis=True``).
# #. `to_ppr() <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.transforms.to_ppr.html>`__
#    converts the remaining gates into PPRs.
# #. `ppr_to_ppm() <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.transforms.ppr_to_ppm.html>`__
#    compiles every PPR into PPMs.

pipeline = qp.CompilePipeline(
    qp.decompose(
        gate_set=gate_set,
        fixed_decomps={qp.SelectPauliRot: spr_rule.name},
    ),
    qp.transform(pass_name="symbol-dce"),
    qp.gridsynth(epsilon=epsilon, method="mixed", ppr_basis=True),
    qp.transforms.to_ppr,
    qp.transforms.ppr_to_ppm,
)

######################################################################
# The `analyze() <https://docs.pennylane.ai/en/v2.0.0b1/code/api/pennylane2.analyze.html>`__
# function reports the resources at specific levels we ask for. In this case: before any pass is
# applied (``0``), after ``gridsynth`` (``3``), and after ``ppr_to_ppm`` (``5``).

print(qp.analyze(pipeline(circuit), level=[0, 3, 5])())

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
#     - 3: After gridsynth
#     - 5: After ppr-to-ppm
#
#     ↓Metric             Level→ |        0 |        3 |        5
#     -----------------------------------------------------------
#     Quantum operations:        |
#     - Total                    |        4 | 2.853E+8 | 1.209E+9
#       - 1C(TrotterCGF)         |        1 |        0 |        0
#       - Hadamard               |        1 | 2.076E+6 |        0
#       - PhaseGradientStatePrep |        1 |        0 |        0
#       - SumOfSlatersPrep       |        1 |        0 |        0
#       - Adjoint(S)             |        0 | 6.923E+5 |        0
#       - Adjoint(T)             |        0 |    1,419 |        0
#       - CNOT                   |        0 | 1.185E+7 |        0
#       - CZ                     |        0 |      710 |        0
#       - GlobalPhase            |        0 | 5.157E+6 | 2.053E+7
#       - PPM-w1                 |        0 |    2,519 | 3.079E+8
#       - PPM-w2                 |        0 |       73 | 2.960E+8
#       - PPM-w3                 |        0 |       71 | 1.185E+7
#       - ...                    |      ... |      ... |      ...
#       - PPR-pi/2-w1            |        0 |    4,855 | 2.961E+8
#       - PPR-pi/4-w1            |        0 |    5,975 |        0
#       - PPR-pi/8-w1            |        0 | 2.647E+8 |        0
#       - PauliX                 |        0 |   10,952 |        0
#       - PauliZ                 |        0 |   57,747 |        0
#       - S                      |        0 | 6.915E+5 |        0
#       - T                      |        0 |    1,419 |        0
#       - PPR-pi/2-w2            |        0 |        0 | 1.185E+7
#       - pbc.fabricate          |        0 |        0 | 2.647E+8
#     Measurement processes:     |
#     - expval(PauliX)           |        1 |        1 |        1
#     - expval(PauliY)           |        1 |        1 |        1
#     PBC Depths:                |
#     - Any commuting depth      |        - | 2.647E+8 | 8.569E+8
#     - Qubit disjoint depth     |        - | 2.647E+8 | 8.687E+8

######################################################################
# We've left out the rows of PPMs acting on 4 to 49 wires for brevity, which account for a tiny
# fraction of the total number of instructions. The three high-level operations we initially wrote
# our circuit with have now become over a quarter of a billion operations after ``gridsynth``, and
# finally over one billion PBC instructions. Every :math:`Z` rotation becomes about 50
# :math:`\pi/8` PPRs, and each of those consumes a magic state (``pbc.fabricate``), the dominant
# cost of fault-tolerant computation [#Litinski2019]_.
#
# Conclusion
# ----------
#
# In this demo, we used PennyLane 2 to implement an algorithm for near-infrared spectroscopy with
# just three high-level quantum operators. We were able to estimate its resources in the
# Clifford + T gate set without incurring the full cost of compilation, and after that, compile
# the circuit into over one billion Pauli-based computation instructions.
# With PennyLane 2, all of this was done in just *seconds*.
#
# To learn more about PennyLane 2, check out our `documentation
# <https://docs.pennylane.ai/en/v2.0.0b1/>`__ for the recent beta release, and if you're coming from
# PennyLane Classic (v0.45 or earlier), read our migration guide on `Coming from Classic
# <https://docs.pennylane.ai/en/v2.0.0b1/introduction/coming_from_classic.html>`__.
#
# References
# ----------
#
# .. [#Loaiza2025]
#
#     I. Loaiza, S. Fomichev, D. Motlagh, P. A. M. Casares, D. Honciuc Menendez, S. Shum,
#     A. Delgado, J. M. Arrazola,
#     "Simulating near-infrared spectroscopy on a quantum computer for enhanced chemical
#     detection". `arXiv:2504.10602 <https://arxiv.org/abs/2504.10602>`__ (2025).
#
# .. [#Malpathak2026]
#
#     S. Malpathak, S. D. Kallullathil, I. Loaiza, S. Fomichev, J. M. Arrazola, A. F. Izmaylov,
#     "Trotter simulation of vibrational Hamiltonians on a quantum computer".
#     `J. Chem. Theory Comput. 22, 95 (2026) <https://doi.org/10.1021/acs.jctc.5c01600>`__.
#
# .. [#Cohn2021]
#
#     J. Cohn, M. Motta, R. M. Parrish,
#     "Quantum Filter Diagonalization with Compressed Double-Factorized Hamiltonians".
#     `PRX Quantum 2, 040352 (2021) <https://doi.org/10.1103/PRXQuantum.2.040352>`__.
#
# .. [#Oumarou2024]
#
#     O. Oumarou, M. Scheurer, R. M. Parrish, E. G. Hohenstein, C. Gogolin,
#     "Accelerating Quantum Computations of Chemistry Through Regularized Compressed Double
#     Factorization". `Quantum 8, 1371 (2024) <https://doi.org/10.22331/q-2024-06-13-1371>`__.
#
# .. [#Fomichev2025]
#
#     S. Fomichev, P. A. M. Casares, J. Soni, U. Azad, A. Kunitsa, A.-C. Voigt, J. E. Mueller,
#     J. M. Arrazola,
#     "Fast simulations of X-ray absorption spectroscopy for battery materials on a quantum
#     computer". `arXiv:2506.15784 <https://arxiv.org/abs/2506.15784>`__ (2025).
#
# .. [#Kliuchnikov2023]
#
#     V. Kliuchnikov, K. Lauter, R. Minko, A. Paetznick, C. Petit,
#     "Shorter quantum circuits via single-qubit gate approximation".
#     `Quantum 7, 1208 (2023) <https://doi.org/10.22331/q-2023-12-18-1208>`__.
#
# .. [#Litinski2019]
#
#     D. Litinski,
#     "A Game of Surface Codes: Large-Scale Quantum Computing with Lattice Surgery".
#     `Quantum 3, 128 (2019) <https://doi.org/10.22331/q-2019-03-05-128>`__.
#
