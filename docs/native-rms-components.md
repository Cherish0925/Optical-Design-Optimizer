# Native RMS components and Gauss–Newton curvature

A merit operand may already aggregate many optical errors into one RMS value.
Suppose its native, weighted constituents form a vector `q(x)` and the operand
is `R(x) = ||q(x)||`. For a zero target, replacing the single residual `R` with
`q` preserves the squared optical objective. It can change the local model:

\[
J_R=u^T J_q,\qquad u=q/\|q\|,
\]

\[
J_q^T J_q-J_R^T J_R
=J_q^T(I-uu^T)J_q\succeq0.
\]

For nonzero `q`, the compressed representation discards constituent motion orthogonal to the
current residual vector. This is a representation effect in a known
Gauss–Newton model; it does not establish a new optimization method or a
performance improvement.

The general relation is `F(x) = Phi(g(x))`: linearize the physical quantities
`g`, then retain the actual outer merit relation `Phi` in the step model.
Here the zero-target norm gives `Phi(q) = ||q||^2/2`, so its exact outer model
is ordinary component least squares. A nonzero RMS target instead gives
`Phi(q) = (||q||-t)^2/2`; replacing it by component least squares changes the
problem. Its tangential curvature is `1-t/||q||`, which can be negative.
The current expansion therefore does not implement nonzero RMS targets or
add an aggregate-curvature correction to components that already carry that
directional information.

For a native RWCE row with positive weight `w`, zero target, total original
absolute weight `W`, and native quadrature weights `a_j`, use

\[
r_j=\sqrt{\frac{w}{W}\frac{a_j}{\sum_i a_i}}\;\mathrm{OPDX}_j.
\]

The original non-RWCE rows keep their weights and positions. The expanded
weights still sum to the original row weight. This also preserves the
normalization of other native residuals and hard equality rows.

`experiments/native_rms_components.py` is an optional Windows experiment. It
wraps the installed backend and leaves its native variable setters, original
merit editor, default DLS operation, and saved lens unchanged. A second copied
system exposes OPDX constituents. Each complete group is constructed from a
matching native optimization-wizard quadrature template, retaining the
original configuration, normalized field, wavelength, and ring count. No
quadrature weight is fitted to an observed merit.

The currently tested definition is monochromatic, positive-weight, zero-target
RWCE with Gaussian quadrature and centroid reference. The prototype requires
a common ring count, six-arm axial-symmetry templates, and a complete matching
native template. Polychromatic groups and nonzero RWCE targets are unsupported.
An absent template is not replaced by a different pupil grid. OPDX must be
calculated as a complete native group because its mean/tilt reference depends
on the group.

The two-system worker reports the original scalar MF at every evaluation. Its virtual
operand description corresponds to the expanded residual vector; the original
MFE remains separately available as `native_operands`. A component norm that
disagrees with the original native residual fails evaluation. It is never
rescaled to fit the original MF.

The prototype evaluates both the primary and component systems for every
residual request. Both computation times belong to the optimization budget.
Report outer residual-vector requests separately from the actual primary and
shadow MFE calculations. The frozen numerical solver counts one vector request
per call; backend work fields alone do not change that counter. Shadow attempts,
including failed merit evaluations or norm mismatches, are recorded separately.
Cold application creation and component preparation are additional setup time.

`experiments/native_rms_augmented_worker.py` is a separate one-calculation
candidate. Its auxiliary editor retains every original row at its original
index, then appends complete native OPDX groups. The original weighted rows
give the iterative original-objective MF; the augmented editor's own scalar
has a different normalization and is recorded separately. Iteration and time
prefix records therefore identify `original_operand_mf` explicitly. Final
evaluation uses the untouched primary editor's native scalar, and saving
retains that original editor. Both final primary and auxiliary calculations
are counted outside the timed optimization result. The numerical optimizer is
unchanged. Zero appended weights were rejected by a native 61-state probe:
the original scalar stayed unchanged but the OPDX constituents no longer
reproduced the RWCE groups. The native mean/tilt removal requires the group's
actual quadrature weights, so this candidate retains them.

The optional `native_rms_augmented_bulk_worker.py` also obtains the original
rows from the existing 13-digit bulk export. Six native states showed a maximum
original-MF error of `3.54e-13`, while the otherwise repeated 15 API value reads
cost a median `17.44 ms` per request. This mode records a distinct bulk-source
label and retains the unchanged primary editor's final verification. It does
not replace the full-precision-original-row candidate by default.

The optional `native_rms_augmented_retained_worker.py` keeps API precision for
all original rows that survive in the returned residual. Rows replaced entirely
by components need no extra API read. Its residual therefore has the same
precision as the full-precision-original-row candidate; its scalar remains the
explicitly labeled bulk original-row reconstruction. The untouched primary
editor still supplies final native verification. `inspect_native_rms_retained.py`
compares the returned arrays at saved optical states before a trajectory test.

Component equivalence uses the complete original objective's numerical scale:
the sum of absolute group squared-cost errors divided by the original MF
squared must satisfy the existing native residual-norm precision contract.
Opposite group errors cannot cancel. This avoids rejecting valid low-aberration
groups merely because their own near-zero squared costs make a relative test
ill conditioned; no component is fitted or rescaled to the observed scalar.

The comparison must use a fresh native reference on the original merit editor,
the same starting lens and original variables, and a shared measured time
budget. A better local curvature model alone does not establish a better final
lens. The native scalar MF and actual work determine the result.

Sources: [OpticStudio operand definitions](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v26103/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Optimization_Operands_Alphabetically.html),
[optimization reference points](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Optimization_Function_Reference_Points.html),
and [sequential optimization wizard API](https://developer.synopsys.com/docs/zos-api-interface-2025-r2/interface_z_o_s_a_p_i_1_1_wizards_1_1_i_s_e_q_optimization_wizard2.xhtml).
