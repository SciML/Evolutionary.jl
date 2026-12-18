# Optimization interface

"""
    optimize(f[, F], indiv, algo[, opts])
    optimize(f[, F], constr, algo[, opts])
    optimize(f[, F], constr, indiv, algo[, opts])
    optimize(f[, F], constr, algo, poplt[, opts])

Perform optimization of the function `f` using the algorithm `algo` with the population, composed of
the initial population `poplt`, or individuals similar to the original individual `indiv`,
or generated from the constraints `constr`, with the options `opts`.
- For multi-objective optimization, the objective value `F` *must* be provided.
"""
optimize(
    f::TC, individual::Individual, method::M,
    opts::Options = Options(; default_options(method)...)
) where {TC, M <: AbstractOptimizer} =
    optimize(f::TC, NoConstraints(), individual, method, opts)
optimize(
    f, F::AbstractVector, individual::Individual, method::M,
    opts::Options = Options(; default_options(method)...)
) where {M <: AbstractOptimizer} =
    optimize(f, F, NoConstraints(), individual, method, opts)
optimize(
    f::TC, bounds::ConstraintBounds, method::M,
    opts::Options = Options(; default_options(method)...)
) where {TC, M <: AbstractOptimizer} =
    optimize(f, BoxConstraints(bounds), method, opts)
optimize(
    f::TC, F::AbstractVector, bounds::ConstraintBounds, method::M,
    opts::Options = Options(; default_options(method)...)
) where {TC, M <: AbstractOptimizer} =
    optimize(f, F, BoxConstraints(bounds), method, opts)
function optimize(
        f::TC, constraints::C, method::M,
        opts::Options = Options(; default_options(method)...)
    ) where {TC, M <: AbstractOptimizer, C <: AbstractConstraints}
    population = initial_population(method, bounds(constraints), rng = opts.rng)
    return optimize(f, constraints, method, population, opts)
end
function optimize(
        f::TC, F::AbstractVector, constraints::C, method::M,
        opts::Options = Options(; default_options(method)...)
    ) where {TC, M <: AbstractOptimizer, C <: AbstractConstraints}
    population = initial_population(method, bounds(constraints), rng = opts.rng)
    return optimize(f, F, constraints, method, population, opts)
end
function optimize(
        f::TC, constraints::C, individual::Individual, method::M,
        opts::Options = Options(; default_options(method)...)
    ) where {TC, M <: AbstractOptimizer, C <: AbstractConstraints}
    population = initial_population(method, individual, rng = opts.rng)
    return optimize(f, constraints, method, population, opts)
end
function optimize(
        f::TC, F::AbstractVector, constraints::C, individual::Individual, method::M,
        opts::Options = Options(; default_options(method)...)
    ) where {TC, M <: AbstractOptimizer, C <: AbstractConstraints}
    population = initial_population(method, individual, rng = opts.rng)
    return optimize(f, F, constraints, method, population, opts)
end
function optimize(
        f::TC, constraints::C, method::M, population,
        opts::Options = Options(; default_options(method)...)
    ) where {TC, M <: AbstractOptimizer, C <: AbstractConstraints}
    @assert length(population) > 0 "Population is empty"
    objfun = EvolutionaryObjective(f, first(population); eval = opts.parallelization)
    return optimize(objfun, constraints, method, population, opts)
end
function optimize(
        f::TC, F::AbstractVector, constraints::C, method::M, population,
        opts::Options = Options(; default_options(method)...)
    ) where {TC, M <: AbstractOptimizer, C <: AbstractConstraints}
    @assert length(population) > 0 "Population is empty"
    objfun = EvolutionaryObjective(f, first(population), F; eval = opts.parallelization)
    return optimize(objfun, constraints, method, population, opts)
end

function optimize(
        objfun::D, constraints::C, method::M, population::AbstractArray,
        options::Options = Options(; default_options(method)...),
        state = initial_state(method, options, objfun, population)
    )::OptimizationResults where {D <: AbstractObjective, C <: AbstractConstraints, M <: AbstractOptimizer}
    # setup trace
    tr = OptimizationTrace{typeof(value(state)), typeof(method)}()
    tracing = options.store_trace || options.show_trace || options.callback !== nothing

    # prepare iteration counter (used to make "initial state" trace entry)
    iteration = 0
    t0 = time()
    stopped, stopped_by_callback = false, false
    converged, counter_tol = false, 0 # tolerance convergence
    is_moo = ismultiobjective(objfun)

    configured_metrics = metrics(method)
    saved_tolerances = Tuple{ConvergenceMetric, Any}[]
    added_relative = nothing
    overrides_pending = has_never_metric(configured_metrics)
    try
        if !overrides_pending
            added_relative = apply_tolerance_overrides!(configured_metrics, saved_tolerances, options, is_moo)
        end

        options.show_trace && print_header(method)
        trace!(tr, iteration, objfun, state, population, method, options, time() - t0)

        _time = time()
        while !converged && !stopped && iteration < options.iterations
            iteration += 1

            # perform state update
            update_state!(objfun, constraints, state, population, method, options, iteration) && break

            # evaluate convergence
            active_metrics = metrics(method)
            converged = false
            if has_never_metric(active_metrics)
                # Keep consecutive observations current while convergence is disabled.
                for metric in active_metrics
                    assess!(metric, state)
                end
            else
                if overrides_pending
                    configured_metrics = active_metrics
                    added_relative = apply_tolerance_overrides!(configured_metrics, saved_tolerances, options, is_moo)
                    overrides_pending = false
                end
                converged = assess_convergence(state, method)
            end

            # check convergence persistence
            counter_tol = converged ? counter_tol + 1 : 0
            metric_converged = converged && (counter_tol > options.successive_f_tol)

            # custom state-based termination
            converged = metric_converged || terminate(state)

            if tracing
                # update trace; callbacks can stop routine early by returning true
                stopped_by_callback = trace!(tr, iteration, objfun, state, population, method, options, time() - t0)
                # A callback may disable the metric convergence just detected.
                if metric_converged && has_never_metric(metrics(method))
                    counter_tol = 0
                    converged = terminate(state)
                end
            end

            _time = time()
            stopped_by_time_limit = _time - t0 > options.time_limit

            if stopped_by_callback || stopped_by_time_limit
                stopped = true
            end
        end

        after_while!(objfun, state, method, options)

        result_metrics = ConvergenceMetric[result_metric(metric, saved_tolerances) for metric in metrics(method)]
        return EvolutionaryOptimizationResults(
            method,
            minimizer(state),
            is_moo ? NaN : value(state),
            iteration,
            iteration == options.iterations,
            converged,
            result_metrics,
            tr,
            f_calls(objfun),
            options.time_limit,
            _time - t0,
            is_moo,
        )
    finally
        # An existing RelDiff can receive both overrides, so unwind in reverse order.
        for (metric, tol) in Iterators.reverse(saved_tolerances)
            metric.tol = tol
        end
        if added_relative !== nothing
            filter!(metric -> metric !== added_relative, configured_metrics)
        end
    end
end

function apply_tolerance_overrides!(configured_metrics, saved_tolerances, options, is_moo)
    if !isinf(options.abstol)
        for metric in configured_metrics
            override_tolerance!(metric, options.abstol, saved_tolerances)
        end
    end
    if !(isinf(options.reltol) || is_moo)
        idx = findfirst(m -> m isa RelDiff, configured_metrics)
        if idx === nothing
            metric = RelDiff(options.reltol)
            push!(configured_metrics, metric)
            return metric
        end
        override_tolerance!(configured_metrics[idx], options.reltol, saved_tolerances)
    end
    return nothing
end

function override_tolerance!(metric::ConvergenceMetric, tol, saved_tolerances)
    metric.tol = tol
    return nothing
end

function override_tolerance!(metric::Union{AbsDiff, RelDiff, GD}, tol, saved_tolerances)
    previous_tol = metric.tol
    metric.tol = tol
    push!(saved_tolerances, (metric, previous_tol))
    return nothing
end

after_while!(objfun, state, method, options) = nothing
