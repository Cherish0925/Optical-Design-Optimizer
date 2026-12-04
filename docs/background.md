# Public background

## OpticStudio

OpticStudio documents two local optimization algorithms: Damped Least Squares and Orthogonal Descent. DLS uses numerical derivatives and is recommended for imaging and classical optical optimization; Orthogonal Descent is useful when the merit landscape is noisy or discontinuous. Both are local methods and depend on the starting point.

ZOS-API supports external programs in Python, C#, C++ and MATLAB. A standalone program can launch OpticStudio as a background process, and official samples include opening a sequential lens and running local optimization.

## CODE V

CODE V publicly describes its local optimization as damped least squares with proprietary optical-design enhancements, including exact constraint handling. It also advertises Step Optimization for some cases where traditional DLS is inefficient.

## Consequence

The research target is not the textbook DLS equation alone. The relevant object is

$$
\text{metric}+\text{damping}+\text{step geometry}+\text{constraints}
+\text{derivative policy}+\text{trajectory}.
$$

Commercial methods are strong references, not proof that one fixed DLS formulation is optimal. The search space remains open wherever a different representation produces better real-lens outcomes.
