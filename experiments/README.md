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
and verifies the final MF through native API values. `expand_lens_variables.py`
creates a separate sample with positive fixed thicknesses made variable; its
definition records these changes. Such samples do not replace customer lenses.

The current measurements establish an evaluation path and useful limitations:
per-row transport is expensive, the forward model can reject large steps, and
unnecessary derivative refreshes dominate some runs. No customer benchmark or
general superiority result has been obtained.
