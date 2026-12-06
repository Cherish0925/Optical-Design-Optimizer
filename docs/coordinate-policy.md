# Initial-state coordinate selection

This bounded experiment learns one initial choice between the existing
structured optimizer in physical coordinates and its tangent-preserving focal
chart. It uses the fixed 24 public starts from eight refractive families and
the two completed action trajectories for each start. The optimizer, optical
residual and problem definitions remain unchanged.

Let the initial residual be `r`, its physical Jacobian `J`, and the focal
residual `a(x) = w_f (f(x)-f_target)/|f_target|`. Use the existing first-step
metric `D = diag(||J[:,j]||)` with the solver's zero-column convention. The
feature vector is

1. `a(x)^2 / ||r||^2`;
2. the signed cosine between `D^-1 J^T r` and `D^-1 grad(a)`;
3. `log1p(|a(x+p)-a(x)-grad(a)^T p| / ||r||)`.

Here `p` is exactly `HingePenalties.step(x,r,J,[],D,.001)`. The focal value and
gradient come from the existing analytic paraxial model. Feature acquisition
uses one forward-first finite-difference Jacobian, including its centre and
all failed or contracted probes. It does not trace the physical trial. The
feature vector contains no sample name, family identifier or terminal result.

The target is `log(MF_physical / MF_focal)` at the original 1500-forward-call
allowance. Positive prediction chooses focal coordinates. Ridge strength is
fixed to one; standardization and the intercept are fit only on training
families, with an unpenalized intercept. Each fold excludes all three starts
of one entire family. There is no hyperparameter or feature search in this
experiment.

The selected action is assessed at the last saved accepted state within
`1500 - feature_forward_calls`. No initial Jacobian reuse is credited: the
selected trajectory starts independently and pays its own derivative work.
Fixed physical, fixed focal and the constant action selected from the training
families retain their full 1500-call allowance. Exact stopping and consumed
calls remain in the result. Training uses full information from both actions;
those offline data-generation costs are reported separately.

This is offline full-information contextual decision learning. It neither
trains a multistep policy nor establishes transfer beyond these public optical
families or superiority over a commercial evaluator. Leave-family-out outcomes,
including regressions and the cost of acquiring features, determine whether
the measured state has useful predictive information in this collection.
