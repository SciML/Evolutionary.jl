# Convergence

Convergence criteria can be specified for each optimization algorithm by setting
`metrics` parameter with an array of [`ConvergenceMetric`](@ref)`-derived objects,
e.g.

```julia
Evolutionary.optimize( f, x0, CMAES(metrics=[Evolutionary.AbsDiff(1e-5)]) )
```

Use `Evolutionary.converged(result)` to check convergence of the optimization
algorithm. It is possible to access a minimizer using `Evolutionary.minimizer(result)`
even if all convergence flags are `false`. This means that the user has to be
a bit careful when using the output from the solvers. It is advised to include
checks for convergence if the minimizer or minimum is used to carry out further
calculations.

Overrides from `abstol` and `reltol` last for one solve on built-in metrics, with
`reltol` used only for single-objective solves and adding a `RelDiff` when needed.
An `abstol` override on a custom metric persists after the solve.
Give each concurrent call to `optimize` its own optimizer instance and convergence metrics.

## Convergence Metrics

Use `Never()` to disable metric-based convergence and use an iteration limit or
another stopping condition.

```julia
method = CMAES(metrics = ConvergenceMetric[Evolutionary.Never()])
Evolutionary.optimize(f, x0, method, Evolutionary.Options(iterations = 100))
```

```@docs
Evolutionary.AbsDiff
Evolutionary.RelDiff
Evolutionary.GD
Evolutionary.Never
```

## Auxiliary Functions

```@docs
Evolutionary.gd
Evolutionary.igd
Evolutionary.spread
```

