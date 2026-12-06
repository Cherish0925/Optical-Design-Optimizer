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

## Completed first experiment

All 24 feature acquisitions completed without an optical failure, using 366
forward calls in total (4–26 per start). The computed first physical step is
bitwise equal to the saved campaign trial on the two checked local starts
(Achromat and Petzval). The 48 action trajectories used 44,445 forward calls;
their ordinary initial setup and final verification remain outside the common
optimization allowance, as in the original campaign.

The eight held-family-out fits choose focal coordinates on 10 of 24 starts.
Every training-fold best constant chooses physical coordinates. Charging
feature acquisition gives:

| Reference | Geometric mean learned/reference MF | Median ratio | Worst ratio | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| Fixed physical | 1.000812554 | 1.000000000 | 1.009114598 | 0 / 16 / 8 |
| Fixed focal | 0.998180961 | 1.000000000 | 1.020460188 | 5 / 15 / 4 |
| Training-selected constant | 1.000812554 | 1.000000000 | 1.009114598 | 0 / 16 / 8 |

Relative differences within `1e-6` count as practical ties. The charged learned
policy does not improve on the better constant. Its log-advantage
prediction RMSE is 0.0187928.

Two effects explain the result. At the original full allowance, the selected
actions have a geometric mean MF ratio of 1.000370769 relative to physical.
The reduction in remaining calls contributes a further factor 1.000441621.
Their product is the charged ratio above. The former is only an attribution
calculation; the reported policy outcome includes both costs.

Focal coordinates improve all three Double-Gauss starts, worsen the three
retrofocus and three telephoto starts, and practically tie on the other five
families. With Double Gauss excluded, its training fold contains no material
positive focal example. The policy chooses physical for all three held-out
Double-Gauss starts. Of its ten focal choices, nine are practical ties and one
(the nominal telephoto start) is worse. These three initial features have not
identified a cross-family relation that earns its acquisition cost. The result
does not justify installing this selector into the optimizer or tuning it to
the eight family names.

The complete 24 feature vectors, predictions, charged prefixes and eight fitted
models are in [the public result](results/coordinate-policy-24.json). The
feature source is `41434b2`, the action source is `20df873`, and the analysis
that produced these predictions is `a233e5f`. Two focused tests establish that
held-family outcomes and feature scaling cannot enter their own fit, and that
an unaffordable later terminal state cannot enter a charged prefix.

Reproduction uses the existing job runner with `coordinate_features.py` as
each job's command and eight local lanes. Once both fixed action trajectories
are complete, run:

```sh
python experiments/learn_coordinate_policy.py \
  --features /results/features-coordinator \
  --campaign /results/action-coordinator \
  --manifest /results/action-jobs.json \
  --output /results/coordinate-policy.json
```

The reader follows each action's saved output owner locally or through its
recorded SSH node. It performs no new optical optimization. The saved action
and feature tasks must match exactly.
