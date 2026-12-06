# References

## Optical software

- Ansys/Synopsys OpticStudio User Guide, **Optimize!** and **Optimization Overview**: public descriptions of DLS, Orthogonal Descent, variables, merit operands and local dependence on the starting point.
- Ansys/Synopsys Optics, **Sample code for ZOS-API users**: standalone and interactive API modes, including sequential optimization examples.
- Synopsys, **CODE V Optical Design Software** brochure: public description of DLS-based local optimization, exact constraint handling and Step Optimization.

## Numerical least squares

- J. J. Moré, *The Levenberg–Marquardt Algorithm: Implementation and Theory*, 1978.
- J. J. Moré, B. S. Garbow and K. E. Hillstrom, *User Guide for MINPACK-1*, 1980.
- J. Nocedal and S. J. Wright, *Numerical Optimization*, second edition.
- K. Madsen, H. B. Nielsen and O. Tingleff, *Methods for Non-Linear Least Squares Problems*, second edition.
- Ceres Solver documentation: trust-region nonlinear least squares and a modern C++ implementation.
- SciPy `least_squares` documentation and source: public implementations of TRF, dogbox and LM interfaces.

## Program improvement and reinforcement learning

- Silver et al., [*Mastering the game of Go without human knowledge*](https://www.nature.com/articles/nature24270), 2017: generated experience, policy/value learning and search.
- Google DeepMind, [AlphaZero and MuZero](https://deepmind.google/research/alphazero-and-muzero/): learning and search in sequential decision problems.
- Google DeepMind, [FunSearch](https://deepmind.google/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/): language-model program proposals judged by executable results.
- Google DeepMind, [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/): repeated code modification and automatic numerical evaluation.
- Hubert et al., [*Olympiad-level formal mathematical reasoning with reinforcement learning*](https://www.nature.com/articles/s41586-025-09833-y): AlphaProof, large generated problem sets and further learning on related difficult problems.
- Google DeepMind, [AlphaDev discovers faster sorting algorithms](https://deepmind.google/blog/alphadev-discovers-faster-sorting-algorithms/): reinforcement learning over executable low-level algorithms with exact performance feedback.

Use primary papers or official documentation when a result depends on an algorithmic detail. Commercial documentation supports only the behavior it states publicly. Ideas from the Alpha systems are used only after the optical state, decision, evaluator and learning signal have been defined explicitly.