# Optical experiments

`profile_zemax.py` separates native forward calculation, repeated metadata
reads, cached value reads and a compiled C# read loop. `profile_merit_export.py`
measures bulk export accuracy, cost and derivative error. Results go to an
explicit private output directory.

`retracted_lm.py` is an experimental constrained Gauss–Newton/LM baseline.
With scaled coordinates it solves a normal correction and a damped tangent
least-squares problem, then corrects the nonlinear equalities. Step acceptance
uses consistent Lagrangian corrections for the remaining feasibility error.
An optional scaled Broyden update reuses residual changes. These mechanisms
are established numerical ideas; their value here must be measured on optics.

The experiment handles equality constraints and the original scalar penalties.
It does not implement explicit box-bound subproblems. Failure of an optical
forward evaluation contracts the trial step and still consumes evaluation work.

`paired_retracted.py` runs the native reference and the independent method
from the same copied initial state, saves intermediate vectors and models,
and verifies the final MF through native API values. It runs on Linux through
`--command-file`, using a worker-host `--lens` path and a local private `--output`.
`expand_lens_variables.py`
creates a separate sample with positive fixed thicknesses made variable; its
definition records these changes. Such samples do not replace customer lenses.

`composite_step.py` preserves grouped center/edge violations in the local model.
`export_center_penalties.py` and `observe_edge_thickness.py` obtain the required
geometry on a copied single-configuration lens. See
[the model and reproduction instructions](../docs/composite-model.md).
`characterize_native_cycles.py` distinguishes one Automatic run from native
continuation. `plot_comparison.py` plots measured accepted states and references.

`profile_feasible_curve.py` and `profile_reduced_hessian.py` measure the smooth
curvature omitted by the local residual model. The optional
`--residual-curvature` comparison reuses trial-step model errors to learn a
quadratic correction. [The derivation](../docs/residual-curvature.md) separates
this inexpensive candidate from a directly measured reduced Hessian.
`profile_batch.py` compares scalar and existing batch transport on the same
finite-difference points; batching alone did not materially reduce measured cost.

The current measurements establish an evaluation path and useful limitations:
per-row transport is expensive, the forward model can reject large steps, and
unnecessary derivative refreshes dominate some runs. A composite-model run
improves the final MF within the time allowance on one course sample. Customer
comparisons are recorded privately. The public experiments do not establish a
formal customer benchmark or general superiority.
