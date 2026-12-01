using Evolutionary
using NLSolversBase: f_calls, value, value!, value!!
using Test
include("types.jl")

@testset "API" begin

    #########
    # SETUP #
    #########

    using Evolutionary: BoxConstraints, PenaltyConstraints,
        EvolutionaryObjective

    # objective function
    dimension = 5
    individual = ones(dimension)
    minval = 1.0
    func = x -> sum(x) + 1
    objfun = EvolutionaryObjective(func, individual)
    st = TestOptimizerState(individual, minval)
    mthd = TestOptimizer()
    cnstr = Evolutionary.NoConstraints()

    # options
    opts = Evolutionary.Options(store_trace = true; default_options(mthd)...)
    show(IOBuffer(), opts)

    # population
    ppl_size = 7
    ppl = [rand(dimension) for i in 1:ppl_size]

    #########
    # TRACE #
    #########
    @test value(st) == minval
    val = value!(objfun, rand(dimension))

    tr = Evolutionary.OptimizationTrace{typeof(value(objfun)), typeof(mthd)}()
    @test !Evolutionary.trace!(tr, 1, objfun, st, ppl, mthd, opts)
    @test tr[1].iteration == 1
    @test tr[1].value == value(st)
    @test tr[1].metadata["time"] <= time()
    @test !update_state!(objfun, cnstr, st, ppl, mthd, opts, 10)
    @test !Evolutionary.trace!(tr, 2, objfun, st, ppl, mthd, opts)
    @test tr[2].iteration == 2
    @test tr[2].value >= 1
    @test tr[2].metadata["time"] >= tr[1].metadata["time"]
    show(IOBuffer(), tr)

    # callback on state
    opts = Evolutionary.Options(store_trace = false, callback = (s -> s.iteration == 2))
    tr = Evolutionary.OptimizationTrace{typeof(value(objfun)), typeof(mthd)}()
    @test Evolutionary.trace!(tr, 1, objfun, st, ppl, mthd, opts) == false
    @test Evolutionary.trace!(tr, 2, objfun, st, ppl, mthd, opts) == true

    # callback on trace
    opts = Evolutionary.Options(store_trace = true, callback = (tr -> length(tr) > 1))
    tr = Evolutionary.OptimizationTrace{typeof(value(objfun)), typeof(mthd)}()
    @test Evolutionary.trace!(tr, 1, objfun, st, ppl, mthd, opts) == false
    @test Evolutionary.trace!(tr, 2, objfun, st, ppl, mthd, opts) == true

    # custom trace
    function Evolutionary.trace!(record::Dict{String, Any}, objfun, state::TestOptimizerState, population, method, options)
        record["ppl_size"] = length(population)
    end
    tr = Evolutionary.OptimizationTrace{typeof(value(objfun)), typeof(mthd)}()
    @test !Evolutionary.trace!(tr, 1, objfun, st, ppl, mthd, opts)
    @test tr[1].iteration == 1
    @test tr[1].metadata["ppl_size"] == length(ppl)


    ##########
    # RESULT #
    ##########
    opts = Evolutionary.Options(store_trace = true)
    res = Evolutionary.EvolutionaryOptimizationResults(
        mthd, individual, value(st),
        opts.iterations, opts.show_trace, opts.store_trace,
        Evolutionary.metrics(mthd), tr, f_calls(objfun),
        1.0, 1.0, opts.show_trace,
    )
    @test summary(res) == summary(mthd)
    @test Evolutionary.minimizer(res) == individual
    @test minimum(res) == value(st)
    @test Evolutionary.iterations(res) == opts.iterations
    @test Evolutionary.iteration_limit_reached(res) == opts.show_trace
    @test Evolutionary.converged(res) == opts.store_trace
    @test f_calls(res) == f_calls(objfun)
    @test Evolutionary.time_run(res) == 1.0
    @test Evolutionary.time_limit(res) == 1.0
    @test Evolutionary.is_moo(res) == opts.show_trace
    @test length(Evolutionary.trace(res)) >= 1
    @test !Evolutionary.converged(res.metrics[1])
    show(IOBuffer(), res)


    ##############
    # POPULATION #
    ##############
    pop = Evolutionary.initial_population(mthd, BitVector(ones(dimension)))
    @test length(pop) == population_size(mthd)
    @test size(first(pop)) == (dimension,)

    @test_throws AssertionError Evolutionary.initial_population(mthd, fill(BitVector(ones(dimension)), 4))
    pop = Evolutionary.initial_population(mthd, fill(BitVector(ones(dimension)), 5))
    @test length(pop) == population_size(mthd)
    @test size(first(pop)) == (dimension,)

    pop = Evolutionary.initial_population(mthd, BitMatrix(ones(dimension, 6)))
    @test length(pop) == population_size(mthd)
    @test size(first(pop)) == (dimension, 6)

    pop = Evolutionary.initial_population(mthd, (() -> rand(Bool, dimension)))
    @test length(pop) == population_size(mthd)
    @test size(first(pop)) == (dimension,)

    lb = [0, 1, 2, -1]
    ub = [0, 3, 2, 1]
    cb = Evolutionary.ConstraintBounds(lb, ub, [], [])
    pop = Evolutionary.initial_population(mthd, cb)
    @test length(pop) == population_size(mthd)
    @test map(i -> i[1], pop) == fill(ub[1], population_size(mthd))
    @test all(map(i -> lb[2] <= i[2] <= ub[2], pop))
    @test map(i -> i[3], pop) == fill(ub[3], population_size(mthd))
    @test all(map(i -> lb[4] <= i[4] <= ub[4], pop))


    ###########
    # OPTIONS #
    ###########
    opts = Evolutionary.Options(; store_trace = true, iterations = 7)
    @test opts.store_trace
    @test opts.iterations == 7


    ###############
    # CONVERGENCE #
    ###############
    cm = Evolutionary.AbsDiff()
    @test !Evolutionary.converged(cm)
    st.fitness = 1.0
    @test !Evolutionary.assess!(cm, st)
    @test !Evolutionary.converged(cm)
    @test Evolutionary.assess!(cm, st)
    @test Evolutionary.converged(cm)


    ###############
    # CONSTRAINTS #
    ###############
    c = Evolutionary.NoConstraints()
    @test isfeasible(c, 1)
    @test isa(c.bounds, Evolutionary.ConstraintBounds)
    @test constraint_values(c, 1) === nothing
    @test apply!(c, 1) == 1
    @test penalty(c, 1) == 0

    c = BoxConstraints(lb, ub)
    @test isfeasible(c, [0, 1, 2, 0])
    @test constraint_values(c, [1, 4, 2, -2]) === nothing
    @test apply!(c, [1, 4, 2, -2]) == [0, 3, 2, -1]
    @test penalty(c, [1, 4, 2, -2]) == 0

    con_c!(x) = [sum(x)]
    cb = Evolutionary.ConstraintBounds(fill(0, 3), fill(1, 3), [1], [1])
    c = PenaltyConstraints(1, cb, con_c!)
    objfun = EvolutionaryObjective(sum, zeros(3))
    x, y = [0, 1, 0], [0, -1, 3]
    @test isfeasible(c, x)    # feasible
    @test !isfeasible(c, y) # not feasible
    @test apply!(c, x) == x
    @test apply!(c, y) == y
    @test constraint_values(c, x) == [sum(x)]
    @test constraint_values(c, y) == [sum(y)]
    @test penalty(c, x) == 0.0 # c penalty
    @test penalty(c, y) == 1 + 2^2 + 1.0 # c penalty
    @test penalty!([1, 2], c, [x, y]) == [1, 2 + penalty(c, y)]

    struct GenericConstraint <: Evolutionary.AbstractConstraints
        constraint_bounds::Evolutionary.ConstraintBounds{Float64}
    end
    Evolutionary.bounds(c::GenericConstraint) = c.constraint_bounds
    Evolutionary.constraint_values(::GenericConstraint, x) = [sum(x)]

    generic_constraint = GenericConstraint(
        Evolutionary.ConstraintBounds(Float64[], Float64[], [1.0], [1.0])
    )
    @test Evolutionary.constraint_values(generic_constraint, [1.0, 0.0]) == [1.0]
    @test Evolutionary.isfeasible(generic_constraint, [1.0, 0.0])
    @test !Evolutionary.isfeasible(generic_constraint, [0.0, 0.0])


    ############
    # OPTIMIZE #
    ############
    res = Evolutionary.optimize(sum, (() -> BitVector(rand(Bool, dimension))), mthd, opts)
    @test Evolutionary.minimum(res) <= dimension
    @test length(Evolutionary.minimizer(res)) == dimension
    @test Evolutionary.iterations(res) == 7
    @test !Evolutionary.converged(res)
    @test length(Evolutionary.trace(res)) > 1
    @test length(res.metrics) == 1
    @test res.metrics[1].tol == 1.0e-10

    o = Evolutionary.Options(abstol = 1.0e-3)
    res = Evolutionary.optimize(sum, (() -> BitVector(rand(Bool, dimension))), mthd, o)
    @test length(res.metrics) == 1
    @test res.metrics[1].tol == 1.0e-3

    o = Evolutionary.Options(abstol = 1.0e-3, reltol = 1.0e-4)
    res = Evolutionary.optimize(sum, (() -> BitVector(rand(Bool, dimension))), mthd, o)
    @test length(res.metrics) == 2
    @test res.metrics[1].tol == 1.0e-3
    @test res.metrics[2].tol == 1.0e-4
    @test length(mthd.metrics) == 1
    @test mthd.metrics[1].tol == 1.0e-10
    @test isfinite(Evolutionary.diff(mthd.metrics[1]))
    @test res.metrics[1] !== mthd.metrics[1]
    lines = split(sprint(show, res), '\n')
    @test any(line -> occursin("|f(x) - f(x')|", line) && endswith(line, " 0.001"), lines)

end

@testset "Results retain effective convergence metrics" begin
    metric = Evolutionary.AbsDiff(0.125)
    increment!(x; rng) = (x .+= 1.0)
    method = GA(
        populationSize = 4, crossoverRate = 0.0, mutationRate = 1.0,
        mutation = increment!, metrics = [metric]
    )
    opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, abstol = 2.0)
    result = Evolutionary.optimize(only, [0.0], method, opts)
    output = sprint(show, result)

    @test Evolutionary.iterations(result) == 1
    @test Evolutionary.converged(result)
    @test Evolutionary.tolerance(metric) == 0.125
    @test Evolutionary.tolerance(only(result.metrics)) == 2.0
    @test occursin("|f(x) - f(x')| = 1.0 ≤ 2.0", output)

    metric.tol = 3.0
    metric.Δ = 7.0
    empty!(method.metrics)
    @test Evolutionary.diff(only(result.metrics)) == 1.0
    @test Evolutionary.tolerance(only(result.metrics)) == 2.0
    @test sprint(show, result) == output
end

@testset "Never convergence" begin
    objective(x) = 1.0
    x0 = [0.0]

    @testset "Relative tolerance and reuse" begin
        never = Evolutionary.Never()
        method = GA(populationSize = 4, metrics = [never])
        for reltol in (1.0e-3, Inf)
            opts = Evolutionary.Options(iterations = 4, reltol = reltol, successive_f_tol = 0)
            result = Evolutionary.optimize(objective, x0, method, opts)
            @test Evolutionary.iterations(result) == 4
            @test !Evolutionary.converged(result)
            @test method.metrics == [never]
        end
    end

    abs_metric = Evolutionary.AbsDiff()
    @testset "Finite tolerances with $label" for (label, configured) in (
            ("Never", [Evolutionary.Never()]),
            ("mixed metrics", ConvergenceMetric[Evolutionary.Never(), abs_metric]),
        )
        method = GA(populationSize = 4, metrics = configured)
        original_metrics = copy(method.metrics)
        for cap in (4, 5)
            opts = Evolutionary.Options(iterations = cap, abstol = 1.0e-3, reltol = 1.0e-3, successive_f_tol = 0)
            result = Evolutionary.optimize(objective, x0, method, opts)
            @test Evolutionary.iterations(result) == cap
            @test !Evolutionary.converged(result)
            @test method.metrics == original_metrics
            @test length(result.metrics) == length(original_metrics)
        end
    end
    @test Evolutionary.tolerance(abs_metric) == 1.0e-12
    @test Evolutionary.diff(abs_metric) == 0.0

    @testset "Disabled metrics skip tolerance conversion" begin
        metric = Evolutionary.AbsDiff(1, Inf, 0)
        method = GA(populationSize = 4, metrics = ConvergenceMetric[Evolutionary.Never(), metric])
        opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, abstol = 0.125, reltol = 0.1)
        result = Evolutionary.optimize(objective, x0, method, opts)
        @test Evolutionary.iterations(result) == 4
        @test !Evolutionary.converged(result)
        @test metric.tol === 1
        @test metric.Δ == 0.0
    end

    @testset "Callbacks add or remove Never" begin
        never = Evolutionary.Never()
        for at_iteration in (0, 2)
            method = GA(populationSize = 4)
            function insert_never(record)
                record.iteration == at_iteration && push!(method.metrics, never)
                return false
            end
            opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, callback = insert_never)
            result = Evolutionary.optimize(objective, x0, method, opts)
            @test Evolutionary.iterations(result) == 4
            @test !Evolutionary.converged(result)
            @test occursin("Metric-based convergence was disabled", sprint(show, result))
        end

        method = GA(populationSize = 4, metrics = ConvergenceMetric[never])
        function remove_never(record)
            if record.iteration == 0
                @test method.metrics == [never]
                popfirst!(method.metrics)
            end
            return false
        end
        opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, reltol = 0.1, callback = remove_never)
        result = Evolutionary.optimize(objective, x0, method, opts)
        @test Evolutionary.iterations(result) == 2
        @test Evolutionary.converged(result)
        @test isempty(method.metrics)
        @test occursin("Convergence measures", sprint(show, result))
        @test !occursin("Metric-based convergence was disabled", sprint(show, result))
    end

    @testset "Re-enabled metrics compare consecutive iterations" begin
        metric = Evolutionary.AbsDiff(0.125)
        increment!(x; rng) = (x .+= 1.0)
        method = GA(
            populationSize = 4, crossoverRate = 0.0, mutationRate = 1.0,
            mutation = increment!, metrics = [metric]
        )
        values = (0.0, 1.0, 2.0, 3.0, 1.0, 5.0)
        fitness(x) = values[Int(only(x)) + 1]
        function toggle_never(record)
            if record.iteration == 1
                push!(method.metrics, Evolutionary.Never())
            elseif record.iteration == 3
                pop!(method.metrics)
            end
            return false
        end
        opts = Evolutionary.Options(iterations = 5, successive_f_tol = 0, callback = toggle_never)
        result = Evolutionary.optimize(fitness, x0, method, opts)

        @test Evolutionary.iterations(result) == 5
        @test !Evolutionary.converged(result)
        @test minimum(result) == 5.0
    end

    @testset "Independent stopping conditions" begin
        method = GA(populationSize = 4, metrics = [Evolutionary.Never()])
        opts = Evolutionary.Options(iterations = 4, callback = state -> state.iteration == 1)
        result = Evolutionary.optimize(objective, x0, method, opts)
        @test Evolutionary.iterations(result) == 1
        @test !Evolutionary.converged(result)

        function slow_objective(x)
            sleep(0.01)
            return objective(x)
        end
        opts = Evolutionary.Options(iterations = 4, time_limit = 0.001)
        result = Evolutionary.optimize(slow_objective, x0, method, opts)
        @test Evolutionary.iterations(result) == 1
        @test !Evolutionary.converged(result)
    end

    @testset "Metric accessors and result display" begin
        never = Evolutionary.Never()
        @test isnan(Evolutionary.diff(never))
        @test isnan(Evolutionary.tolerance(never))
        @test !Evolutionary.converged(never)

        satisfied = Evolutionary.AbsDiff(1.0, 0.0, 1.0)
        @test Evolutionary.converged(satisfied)
        for configured in ([never], ConvergenceMetric[satisfied, never])
            method = GA(populationSize = 4, metrics = configured)
            opts = Evolutionary.Options(iterations = 1, successive_f_tol = 0)
            result = Evolutionary.optimize(objective, x0, method, opts)
            output = sprint(show, result)
            @test occursin("Metric-based convergence was disabled", output)
            @test !occursin("Convergence measures", output)
            @test !occursin("|f(x) - f(x')|", output)
            empty!(method.metrics)
            @test sprint(show, result) == output
        end
    end
end

mutable struct ConfiguredConvergenceMetric <: ConvergenceMetric
    config::Module
    tol::Float64
    Δ::Float64
    history::Vector{Float64}
end

struct HistoryMetric <: ConvergenceMetric
    history::Vector{Float64}
end

HistoryMetric() = HistoryMetric(Float64[])
Evolutionary.diff(metric::HistoryMetric) = metric.history[1]
Evolutionary.tolerance(::HistoryMetric) = 0.1
Evolutionary.description(::HistoryMetric) = "History metric"

function Evolutionary.assess!(metric::HistoryMetric, state::Evolutionary.AbstractOptimizerState)
    push!(metric.history, value(state))
    return Evolutionary.converged(metric)
end

@testset "Skipped custom metric remains live in the result" begin
    abs_metric = Evolutionary.AbsDiff(2.0)
    history_metric = HistoryMetric()
    method = GA(populationSize = 4, metrics = ConvergenceMetric[abs_metric, history_metric])
    opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0)
    result = Evolutionary.optimize(_ -> 1.0, [0.0], method, opts)

    @test Evolutionary.iterations(result) == 1
    @test Evolutionary.converged(result)
    @test result.metrics[1] === abs_metric
    @test result.metrics[2] === history_metric
    @test isempty(history_metric.history)
end

Evolutionary.description(::ConfiguredConvergenceMetric) = "Configured convergence metric"

function Evolutionary.assess!(metric::ConfiguredConvergenceMetric, state::Evolutionary.AbstractOptimizerState)
    metric.Δ = metric.config.abs(value(state))
    push!(metric.history, metric.Δ)
    return Evolutionary.converged(metric)
end

@testset "Caller-held convergence metric" begin
    metric = ConfiguredConvergenceMetric(Base, 0.1, Inf, Float64[])
    method = GA(populationSize = 4, metrics = [metric])
    opts = Evolutionary.Options(iterations = 2, abstol = 1.0e-3)
    result = Evolutionary.optimize(_ -> -1.0, [0.0], method, opts)

    @test Evolutionary.iterations(result) == 2
    @test !Evolutionary.converged(result)
    @test only(method.metrics) === metric
    @test metric.tol == 1.0e-3
    @test metric.history == [1.0, 1.0]
    @test only(result.metrics) === metric
    metric.Δ = 2.0
    @test Evolutionary.diff(only(result.metrics)) == 2.0
end

@testset "A custom metric keeps its applied tolerance" begin
    metric = ConfiguredConvergenceMetric(Base, 0.125, Inf, Float64[])
    method = GA(populationSize = 4, metrics = [metric])
    opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, abstol = 2.0)
    result = Evolutionary.optimize(_ -> 1.0, [0.0], method, opts)

    @test Evolutionary.iterations(result) == 1
    @test Evolutionary.converged(result)
    @test only(result.metrics) === metric
    @test metric.tol == 2.0
    @test occursin("Configured convergence metric = 1.0 ≤ 2.0", sprint(show, result))
end

@testset "Temporary option tolerances" begin
    objective(x) = 1.0
    x0 = [0.0]
    metric = Evolutionary.AbsDiff(-1.0)
    method = GA(populationSize = 4, metrics = [metric])
    for tolerances in ((abstol = 0.1,), (reltol = 0.1,))
        opts = Evolutionary.Options(; iterations = 4, successive_f_tol = 0, tolerances...)
        result = Evolutionary.optimize(objective, x0, method, opts)
        @test Evolutionary.iterations(result) == 2
        @test Evolutionary.converged(result)
        @test method.metrics == [metric]
        @test Evolutionary.tolerance(metric) == -1.0
    end

    opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0)
    result = Evolutionary.optimize(objective, x0, method, opts)
    @test Evolutionary.iterations(result) == 4
    @test !Evolutionary.converged(result)
    @test result.metrics !== method.metrics

    gd = Evolutionary.GD(-1.0, true)
    method = NSGA2(populationSize = 4, metrics = [gd])
    opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, abstol = 0.1, reltol = 0.1)
    result = Evolutionary.optimize(_ -> [1.0, 2.0], [0.0, 0.0], x0, method, opts)
    @test Evolutionary.iterations(result) == 2
    @test Evolutionary.converged(result)
    @test only(method.metrics) === gd
    @test Evolutionary.tolerance(gd) == -1.0
    @test only(result.metrics).inverted
    @test Evolutionary.tolerance(only(result.metrics)) == opts.abstol
end

@testset "Callback updates a live tolerance" begin
    increment!(x; rng) = (x .+= 1.0)
    for abstol in (Inf, 0.1)
        method = GA(populationSize = 4, crossoverRate = 0.0, mutationRate = 1.0, mutation = increment!)
        function update_tolerance(record)
            if record.iteration == 1
                method.metrics[1].tol = 2.0
            end
            return false
        end
        opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, abstol = abstol, callback = update_tolerance)
        result = Evolutionary.optimize(only, [0.0], method, opts)

        @test Evolutionary.iterations(result) == 2
        @test Evolutionary.converged(result)
        @test minimum(result) == 2.0
        @test only(result.metrics).tol == 2.0
        @test only(method.metrics).tol == (isinf(abstol) ? 2.0 : 1.0e-12)
    end
end

@testset "Explicit tolerances override configured tolerances" begin
    increment!(x; rng) = (x .+= 1.0)
    for (metric, tolerances) in (
            (Evolutionary.AbsDiff(2.0), (abstol = 0.1,)),
            (Evolutionary.RelDiff(2.0), (reltol = 0.1,)),
            (Evolutionary.RelDiff(2.0), (abstol = 0.05, reltol = 0.1)),
        )
        method = GA(
            populationSize = 4, crossoverRate = 0.0, mutationRate = 1.0,
            mutation = increment!, metrics = [metric]
        )
        function inspect_tolerance(record)
            record.iteration == 0 && @test metric.tol == 0.1
            return false
        end
        opts = Evolutionary.Options(; iterations = 4, successive_f_tol = 0, callback = inspect_tolerance, tolerances...)
        result = Evolutionary.optimize(only, [0.0], method, opts)
        @test Evolutionary.iterations(result) == 4
        @test !Evolutionary.converged(result)
        @test minimum(result) == 4.0
        @test only(method.metrics) === metric
        @test Evolutionary.tolerance(metric) == 2.0
    end
end

@testset "Tolerance cleanup when a callback throws" begin
    metric = Evolutionary.AbsDiff(2.0)
    other_metric = Evolutionary.AbsDiff(3.0)
    method = GA(populationSize = 4, metrics = [metric])
    function stop_with_error(record)
        @test metric.tol == 0.1
        @test method.metrics[2] isa Evolutionary.RelDiff
        push!(method.metrics, other_metric)
        error("callback failed")
    end
    opts = Evolutionary.Options(abstol = 0.1, reltol = 0.2, callback = stop_with_error)
    @test_throws ErrorException("callback failed") Evolutionary.optimize(_ -> 1.0, [0.0], method, opts)
    @test method.metrics == [metric, other_metric]
    @test metric.tol == 2.0
end

struct FixedToleranceMetric <: ConvergenceMetric
    tol::Float64
end

@testset "Tolerance cleanup after a failed assignment" begin
    for (fixed_metric, error_type) in (
            (FixedToleranceMetric(0.125), ErrorException),
            (Evolutionary.AbsDiff(1, Inf, 0), InexactError),
        )
        metric = Evolutionary.AbsDiff(0.125)
        method = GA(populationSize = 4, metrics = ConvergenceMetric[metric, fixed_metric])
        opts = Evolutionary.Options(abstol = 0.5)

        @test_throws error_type Evolutionary.optimize(_ -> 1.0, [0.0], method, opts)
        @test metric.tol == 0.125
    end
end

mutable struct VectorConvergenceMetric <: ConvergenceMetric
    tol::Float64
    Δ::Float64
end

Evolutionary.description(::VectorConvergenceMetric) = "Maximum absolute objective"

function Evolutionary.assess!(metric::VectorConvergenceMetric, state::Evolutionary.AbstractOptimizerState)
    metric.Δ = maximum(abs, value(state))
    return Evolutionary.converged(metric)
end

@testset "Custom vector-valued optimizer with absolute tolerance" begin
    metric = VectorConvergenceMetric(0.05, Inf)
    method = TestOptimizer(metrics = ConvergenceMetric[metric])
    opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, abstol = 0.1)
    result = Evolutionary.optimize(_ -> [1.0, 2.0], [0.0, 0.0], [0.0], method, opts)
    @test Evolutionary.iterations(result) == 4
    @test !Evolutionary.converged(result)
    @test only(method.metrics) === metric
    @test only(result.metrics) === metric
    @test Evolutionary.diff(metric) == 2.0
    @test Evolutionary.tolerance(metric) == 0.1
end

@testset "Absolute tolerance preserves objective precision" begin
    metric = Evolutionary.AbsDiff(big"-1.0")
    method = GA(populationSize = 4, metrics = [metric])
    opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, abstol = 0.1)
    result = Evolutionary.optimize(_ -> big"1e400", [0.0], method, opts)
    @test Evolutionary.iterations(result) == 2
    @test Evolutionary.converged(result)
    @test metric.value == big"1e400"
    @test Evolutionary.tolerance(metric) == big"-1.0"
end

Evolutionary.assess_convergence(::TestOptimizerState, ::TestOptimizer) = true

@testset "Optimizer-specific convergence assessment" begin
    opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0)
    result = Evolutionary.optimize(_ -> 1.0, [0.0], TestOptimizer(), opts)
    @test Evolutionary.iterations(result) == 1
    @test Evolutionary.converged(result)

    method = TestOptimizer(metrics = ConvergenceMetric[Evolutionary.Never()])
    opts = Evolutionary.Options(iterations = 4, successive_f_tol = 0, abstol = 1.0e-3, reltol = 1.0e-3)
    result = Evolutionary.optimize(_ -> 1.0, [0.0], method, opts)
    @test Evolutionary.iterations(result) == 4
    @test !Evolutionary.converged(result)
end

@testset "Never permits state-based termination" begin
    Evolutionary.terminate(::TestOptimizerState) = true
    method = TestOptimizer(metrics = ConvergenceMetric[Evolutionary.Never()])
    opts = Evolutionary.Options(iterations = 4)
    result = Evolutionary.optimize(_ -> 1.0, [0.0], method, opts)
    @test Evolutionary.iterations(result) == 1
    @test Evolutionary.converged(result)
    @test occursin("Metric-based convergence was disabled", sprint(show, result))
end
