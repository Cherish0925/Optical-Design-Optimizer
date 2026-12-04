# Optical local optimization: public background

## Zemax OpticStudio

OpticStudio exposes Damped Least Squares as a local optimization algorithm through ZOS-API. The API supports selecting DLS, running automatic cycles, and reading initial and current merit values.

Public reference:

- ZOS-API local optimization interface: https://developer.synopsys.com/docs/zos-api-interface-2024-r2/interface_z_o_s_a_p_i_1_1_tools_1_1_optimization_1_1_i_local_optimization.xhtml
- Ansys/Synopsys article on DLS and Orthogonal Descent: https://optics.synopsys.com/hc/en-us/articles/42661692035475-How-to-optimize-non-sequential-optical-systems

The published guidance describes DLS as the preferred gradient-based method for classical imaging optimization, while Orthogonal Descent is useful when the merit landscape is less smooth.

## CODE V

Synopsys states publicly that CODE V local optimization is based on damped least squares and that proprietary enhancements include exact constraint handling and other optical-design-specific improvements. CODE V also provides Step Optimization for cases where traditional DLS convergence is inefficient.

Public references:

- CODE V brochure: https://www.synopsys.com/content/dam/synopsys/optical-solutions/documents/brochures/code-v-optical-design-software.pdf
- Choosing Optical Design Software: https://www.synopsys.com/content/dam/synopsys/optical-solutions/documents/choosing/choosingopticaldesignsoftware.pdf

## Consequence for this project

Reimplementing the textbook DLS equation is insufficient. The research opportunity lies in the update geometry and information policy around it:

$$
\text{metric} + \text{damping} + \text{step length} + \text{bounds}
+ \text{subspace} + \text{Jacobian usage} + \text{trajectory}.
$$

Zemax can also serve as an observable reference through its public API. Controlled runs under rescaling, bounds, different starting points, and different lens structures can reveal which behaviors matter in practice. The goal is an independently designed optimizer with better optical outcomes, not a binary-level reproduction of commercial software.
