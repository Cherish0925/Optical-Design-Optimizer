# Copied native optical problems

`experiments/prepare_native_problems.py` runs in the Windows environment that
provides ZOS-API. It loads copied designs, preserves their independent variables
and solves, and saves a prepared lens, native merit definition, geometry,
physical finite-difference scales and task metadata. Source files are retained.
Vendor examples and their prescriptions are not distributed by this repository.

A manifest is a JSON list. `source` names an existing lens on that worker:

```json
[
  {"id":"doublet-original", "family":"doublet", "source":"D:/lenses/Doublet.zmx", "profile":"existing"},
  {"id":"cooke-spot", "family":"triplet", "source":"D:/lenses/Cooke.zmx", "profile":"spot_focal"}
]
```

```sh
python experiments/prepare_native_problems.py --manifest problems.json --output prepared
```

`--install-dir` and `--net-helper` select a particular installed engine when
needed. Each output directory contains `initial.zos`, `initial.mf`, `problem.json`,
`geometry.json`, `physical-scales.json`, `center-penalties.json` and `task.json`. The original variable
definition and merit export are retained separately. Failed preparations remain
in the aggregate result and do not prevent independent tasks from being read.

`existing` keeps the entire original optimization problem. A lens needs both
continuous variables and nonzero merit weights to define an optimization task;
an installed optical example with neither is still a useful seed design.

`spot_focal` explicitly creates a different problem for a one-configuration,
centered imaging seed. It keeps its original variables, fields, wavelengths,
aperture and solves. The native sequential wizard builds RMS spot terms about
its centroid, using three Gaussian-quadrature rings and six arms, all fields,
the existing wavelength weights, axial symmetry, no ignored lateral color,
no deleted vignetted rays and zero pupil obscuration. No manufacturing boundary
or distortion terms are silently added.

Let `f0` be the nominal primary-wavelength effective focal length and `w_i`
the wizard's spot weights. The unnormalized squared objective is

```
sum_i w_i * (spot_term_i / abs(f0))**2 + ((EFFL - f0) / abs(f0))**2.
```

The focal target and normalization remain fixed at preparation. OpticStudio's
displayed MF additionally divides the weighted sum by the sum of absolute
weights; the metadata records that sum. Thus the dimensionless cost is
`0.5 * native_MF**2 * native_active_weight_sum`. Native Automatic DLS and the
independent optimizer must use this identical saved MFE. This is an explicit
image-quality problem, not a complete manufacturability specification.

The [native wizard](https://developer.synopsys.com/docs/zemax-opticstudio-zos-api-2026-r1/reference/interface_z_o_s_a_p_i_1_1_wizards_1_1_i_s_e_q_optimization_wizard2.md)
owns ray sampling and centroid semantics. An open engine may use different
pupil nodes, vignetting, reference centroids or wavelength weighting even when
the high-level purpose is similar. Cross-engine merit numbers are not treated
as interchangeable; exported native operands and the actual task conditions
remain available for direct comparison.

For supported LDE variables, the largest initial clear radius across configurations
`a` gives curvature scale `1/a`, spacing scale `a`, conic scale `1`, and even
asphere coefficient scale `a**(1-p)` for radial power `p`. Changing length units
changes these scales with their physical dimensions. An MCE `THIC` variable uses
its actual operand's surface and configuration aperture for its spacing scale.
An MCE `APER` variable uses its initial system aperture value when the native
type is entrance-pupil diameter or float-by-stop-size; these are lengths.
Configuration ownership, cell solves, system aperture type/value and
per-configuration surface geometry are saved in `configured-geometry.json`.
Explicit `physical_scales`
in the task can describe other variable families; arbitrary coefficient scales
are not inferred for unsupported dependencies. These scales choose derivative
intervals. They do not themselves provide a full-rank asphere basis transform.

For a native [Binary 3 surface](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v261/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Binary_3.html),
the outer radius and zone radii use scale `a`, and conic parameters use `1`.
Sag coefficients multiplying `r**p` use `a**(1-p)` in either zone. Phase
coefficients multiply a normalized radius and use one radian as their natural
coefficient scale. Diffraction order multiplies the resulting phase; it is
retained as part of the original surface. The inner zone boundary is also its
phase normalization radius, while the outer phase uses a separate normalization
radius. Their original values, orders and boundary continuity setting are saved.
Moving a boundary can therefore change both ray-zone membership and normalized
phase; the preparation retains these native dependencies and the original merit.

## Running a serial campaign

Preparation reuses the center-thickness exporter to describe supported affine
aggregates from actual LDE/MCE ownership. It preserves each sum of positive
violations before squaring. Unresolved pickup dependencies, unsupported native
terms and negative-weight equalities remain in the original residual vector.
The generated groups are checked against the original native residuals; this
metadata supplies an existing solver capability and does not edit the merit.
Run preparation from the repository so its sibling exporters are available.

`experiments/run_native_campaign.py` reuses one `WorkerClient` and one optical
application across copied lens sessions. It calls the same paired-comparison
implementation as `paired_retracted.py`; no optimizer is duplicated. Each task
loads its own source, runs native Automatic DLS, saves that endpoint, restores
its original snapshot, and then runs the independent optimizer. `close_lens`
ends each session; worker shutdown closes the application at campaign end.

After collecting the preparation output on the optimizer host, this entry
passes the physical scales and available affine center groups automatically:

```sh
python experiments/run_native_campaign.py --prepared-directory prepared \
  --command-file worker-command.json --output results \
  --cores 16 --reference-time-multiplier 10 --jacobian-policy secant \
  --fd-method forward-first --fd-response-scaled --half-step-trial
```

The lens source remains on the Windows worker; collected model inputs are
resolved beside each local task definition. Record a run that omits these model
inputs separately as a raw-residual baseline. An explicit manifest can still
select a particular experiment and its arguments:

```json
{
  "arguments": ["--cores", "16", "--reference-time-multiplier", "10",
                "--jacobian-policy", "secant", "--fd-method", "forward-first"],
  "tasks": [
    {"id":"doublet", "lens":"D:/prepared/doublet/initial.zos",
     "arguments":["--step-scale-file","/research/doublet/physical-scales.json"]},
    {"id":"cooke", "lens":"D:/prepared/cooke/initial.zos",
     "arguments":["--step-scale-file","/research/cooke/physical-scales.json"]}
  ]
}
```

```sh
python experiments/run_native_campaign.py --manifest campaign.json \
  --command-file worker-command.json --output results
```

Common arguments specify one numerical method. Task arguments describe physical
coordinates or other explicit task data. `--reference-time-multiplier` derives
the independent allowance from that task's native optimizer time. Separate
fields record worker/application startup and shutdown, lens open and close,
task wall time, and the two optimizer timings. A failed optical task is retained
and later independent tasks continue. The output directory is new for a new
campaign; existing task results are not silently rerun or replaced.
