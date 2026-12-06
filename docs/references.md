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
- Ceres Solver documentation: trust-region nonlinear least squares and robust engineering implementation.
- SciPy `least_squares` documentation and source: public implementations of TRF, dogbox and LM interfaces.

## Automated algorithm discovery and learning

- Silver et al., [*Mastering the game of Go without human knowledge*](https://www.nature.com/articles/nature24270), 2017: self-generated experience, policy/value learning and search.
- Google DeepMind, [AlphaZero and MuZero](https://deepmind.google/research/alphazero-and-muzero/): general search and learning across sequential decision problems.
- Google DeepMind, [FunSearch](https://deepmind.google/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/): LLM-generated programs, executable evaluation and evolutionary selection.
- Google DeepMind, [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/): codebase evolution through language models, automated evaluators and a program population.
- Hubert et al., [*Olympiad-level formal mathematical reasoning with reinforcement learning*](https://www.nature.com/articles/s41586-025-09833-y): AlphaProof, large generated problem distributions and test-time reinforcement learning in a verifiable environment.
- Google DeepMind, [AlphaDev discovers faster sorting algorithms](https://deepmind.google/blog/alphadev-discovers-faster-sorting-algorithms/): reinforcement learning over low-level program construction with exact execution feedback.

Use primary papers or official documentation when a result depends on a specific algorithmic detail. A commercial brochure supports only the claims it states publicly; it does not reveal the private implementation. An analogy to an Alpha system supports a research design only when the state, action, evaluator and learning signal are defined for the optical problem.
