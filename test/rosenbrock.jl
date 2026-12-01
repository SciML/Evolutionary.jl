using Evolutionary
using LinearAlgebra: eigen, isposdef, Symmetric
using Test
using Random
using StableRNGs

@testset "Rosenbrock" begin

    rng = StableRNG(42)

    function test_result(result::Evolutionary.EvolutionaryOptimizationResults, N::Int, tol::Float64)
        fitness = minimum(result)
        extremum = Evolutionary.minimizer(result)
        @test sum(abs2, extremum .- ones(N)) ≈ 0.0 atol = tol
        @test fitness ≈ 0.0 atol = tol
    end

    # Objective function
    rosenbrock(x::AbstractVector) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2

    # Parameters
    N = 2

    # Testing: (15,3/(+,)100)-ES
    settings = [
        :isotropic => (gaussian, gaussian, IsotropicStrategy(N)),
        :isotropic => (cauchy, gaussian, IsotropicStrategy(N)),
        :anisotropic => (gaussian, gaussian, AnisotropicStrategy(N)),
    ]
    selections = [:plus, :comma]
    opts = Evolutionary.Options(iterations = 1000, successive_f_tol = 25, rng = rng)
    @testset "ES settings" for (sn, ss) in settings, sel in selections
        Random.seed!(rng, 42)
        m = ES(
            initStrategy = ss[3],
            recombination = average, srecombination = average,
            mutation = ss[1], smutation = ss[2],
            μ = 15, ρ = 3, λ = 100, selection = sel
        )
        result = Evolutionary.optimize(rosenbrock, (() -> rand(rng, N)), m, opts)
        println("$(summary(m)):$(sn) => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
        test_result(result, N, sel == :plus ? 0.1 : 0.5)
    end
    Random.seed!(rng, 42)
    m = ES(
        initStrategy = IsotropicStrategy(N),
        recombination = average, srecombination = average,
        mutation = gaussian, smutation = gaussian,
        μ = 15, ρ = 3, λ = 100
    )
    result = Evolutionary.optimize(rosenbrock, BoxConstraints(0.0, 0.5, N), (() -> rand(rng, N)), m, opts)
    println("$(summary(m)) [box] => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    @test Evolutionary.minimizer(result) ≈ [0.5, 0.25] atol = 1.0e-1

    # Testing: CMA-ES
    opts = Evolutionary.Options(rng = rng, iterations = 1500)
    Random.seed!(rng, 42)
    result = Evolutionary.optimize(rosenbrock, (() -> rand(rng, Float32, N)), CMAES(lambda = 100), opts)
    println("(50,100)-CMA-ES => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    test_result(result, N, 1.0e-2)

    Random.seed!(rng, 42)
    bc = BoxConstraints(fill(0.25, N), fill(0.5, N))
    result = Evolutionary.optimize(rosenbrock, bc, (() -> rand(rng, N)), CMAES(lambda = 100), opts)
    println("(50,100)-CMA-ES [box] => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    @test Evolutionary.minimizer(result) ≈ [0.5, 0.25] atol = 1.0e-5

    Random.seed!(rng, 42)
    con_c!(x) = [sum(x)]
    c = PenaltyConstraints(100.0, fill(0.0, 5N), Float64[], [1.0], [1.0], con_c!)
    result = Evolutionary.optimize(rosenbrock, c, (() -> rand(rng, 5N)), CMAES(lambda = 100), opts)
    println("(50,100)-CMA-ES [penalty] => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    @test Evolutionary.minimizer(result) |> sum ≈ 1.0 atol = 0.1

    Random.seed!(rng, 42)
    c = PenaltyConstraints(100.0, fill(0.25, 2N), fill(0.5, 2N), [1.0], [1.0], con_c!)
    result = Evolutionary.optimize(rosenbrock, c, (() -> rand(rng, 2N)), CMAES(lambda = 100), opts)
    println("(50,100)-CMA-ES [penalty] => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    @test Evolutionary.minimizer(result) |> sum ≈ 1.0 atol = 0.1
    @test all(0.0 <= x + 0.01 && x - 0.01 <= 0.5 for x in abs.(Evolutionary.minimizer(result)))

    # CMA-ES in a 10-D box. The 10-D Rosenbrock function has a local minimum near
    # (-1, 1, …, 1) that the default (5,10) population reaches in ~9% of runs, so
    # the population is large enough to reach the global minimum reliably.
    rosenbrock10(x::AbstractVector) = sum(100 * (x[i + 1] - x[i]^2)^2 + (1 - x[i])^2 for i in 1:(length(x) - 1))
    Random.seed!(rng, 42)
    opts = Evolutionary.Options(rng = rng, iterations = 3000)
    result = Evolutionary.optimize(rosenbrock10, BoxConstraints(-5.0, 10.0, 10), CMAES(mu = 30, lambda = 60, sigma0 = 4.5), opts)
    println("(30,60)-CMA-ES [10 dimensions] => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    test_result(result, 10, 1.0e-6)

    # CMA-ES with a step size larger than the box: the clipped offspring shrink it
    Random.seed!(rng, 42)
    m = CMAES(mu = 5, lambda = 10, sigma0 = 100.0)
    opts = Evolutionary.Options(rng = rng)
    objfun = Evolutionary.EvolutionaryObjective(rosenbrock10, zeros(10))
    population = [rand(rng, 10) for _ in 1:m.μ]
    state = Evolutionary.initial_state(m, opts, objfun, population)
    for itr in 1:100
        Evolutionary.update_state!(objfun, BoxConstraints(-5.0, 10.0, 10), state, population, m, opts, itr)
    end
    @test state.σ < 15

    # CMA-ES offspring repaired onto the parent keep the covariance matrix finite
    for (initial, upper) in (
            (zeros(1), ones(1)),
            (fill(0.3, 3), fill(0.3, 3)),
        )
        Random.seed!(rng, 42)
        m = CMAES(mu = 5, lambda = 10)
        opts = Evolutionary.Options(rng = rng)
        constraints = BoxConstraints(initial, upper)
        objfun = Evolutionary.EvolutionaryObjective(x -> sum(abs2, x .- 0.5), zero(initial))
        population = [copy(initial) for _ in 1:m.μ]
        state = Evolutionary.initial_state(m, opts, objfun, population)
        initial_covariance = copy(state.C)
        decay = 1 - state.c_1 - state.c_μ * sum(state.wᵢ)
        for itr in 1:2
            @test !Evolutionary.update_state!(objfun, constraints, state, population, m, opts, itr)
            @test all(isfinite, state.C)
            if initial == upper
                @test all(iszero, state.z)
                @test all(iszero, state.s)
                @test all(iszero, state.s_σ)
                @test state.C ≈ decay^itr * initial_covariance
            end
        end
    end

    @testset "CMA-ES tiny nonzero repairs ($upper, $initial_covariance)" for (upper, initial_covariance) in (
            (1.0e-200, 1.0), (1.0f-25, 1.0f0), (1.0e-180, 1.0e-160),
        )
        T = typeof(upper)
        initial = zeros(T, 1)
        constraints = BoxConstraints(zero(T), upper, 1)
        m = CMAES()
        opts = Evolutionary.Options(rng = StableRNG(42))
        reference_rng = copy(opts.rng)
        objfun = Evolutionary.EvolutionaryObjective(x -> x[1], initial)
        population = [copy(initial) for _ in 1:m.μ]
        state = Evolutionary.initial_state(m, opts, objfun, population)
        state.C .= initial_covariance
        expected_covariance = initial_covariance
        decay = 1 - state.c_1 - state.c_μ * sum(state.wᵢ)
        draws = similar(state.z)
        for itr in 1:2
            parent = only(state.parent)
            sample_scale = state.σ * sqrt(expected_covariance)
            randn!(reference_rng, draws)
            repaired_steps = clamp.(parent .+ sample_scale .* draws, zero(T), upper) .- parent
            ranked_steps = sort(vec(repaired_steps))

            # The positive and rank-one updates underflow for these bounds. In
            # one dimension each nonzero active step contributes its full weight.
            active_weight = sum((w for (w, step) in zip(state.wᵢ, ranked_steps) if w < 0 && !iszero(step)); init = zero(T))
            expected_covariance *= decay + state.c_μ * active_weight

            @test !Evolutionary.update_state!(objfun, constraints, state, population, m, opts, itr)
            @test state.z ≈ repaired_steps ./ sample_scale
            @test isfinite(only(state.C))
            @test only(state.C) ≈ expected_covariance
        end
    end

    @testset "CMA-ES subnormal fixed repair" begin
        m = CMAES(lambda = 2, weights = [1.0, -1.0], c_mu = 0.1, c_1 = 0.2, c_c = 0.2, c_sigma = 0.2)
        opts = Evolutionary.Options(rng = StableRNG(42))
        initial = zeros(2)
        objfun = Evolutionary.EvolutionaryObjective(x -> sum(abs2, x), initial)
        population = [copy(initial)]
        state = Evolutionary.initial_state(m, opts, objfun, population)
        state.C .= [1.0 0.0; 0.0 4.0]
        δ = nextfloat(0.0)
        fixed = [δ, 2δ]
        constraints = BoxConstraints(fixed, fixed)

        @test !Evolutionary.update_state!(objfun, constraints, state, population, m, opts, 1)
        @test abs.(state.z) == fill(2δ, 2, 2)
        # The whitened unit direction has equal components. Its outer product
        # in search coordinates is [0.5 1; 1 2], with covariance weight -0.2.
        @test state.C ≈ [0.7 -0.2; -0.2 2.8]
    end

    @testset "CMA-ES subnormal covariance ($case)" for (case, variances, fixed, learning_rate) in (
            ("case A", [nextfloat(0.0), 1.0], [0.5 * sqrt(nextfloat(0.0)), 0.0], 0.4),
            ("case B", [1.0, 1.96], fill(nextfloat(0.0), 2), 0.25),
            ("cancellation", [nextfloat(0.0), 1.0], [0.5 * sqrt(nextfloat(0.0)), 0.5], 1.0),
        )
        m = CMAES(lambda = 2, weights = [1.0, -1.0], c_mu = learning_rate, c_1 = 0.0, c_c = 0.2, c_sigma = 0.2)
        opts = Evolutionary.Options(rng = StableRNG(42))
        population = [zeros(2)]
        objfun = Evolutionary.EvolutionaryObjective(x -> sum(abs2, x), first(population))
        state = Evolutionary.initial_state(m, opts, objfun, population)
        state.C[1, 1], state.C[2, 2] = variances
        constraints = BoxConstraints(fixed, fixed)

        # Both offspring repair to the same point. Use the rounded whitened
        # coordinates, then evaluate the covariance formula in higher precision.
        deviations = sqrt.(variances)
        whitened_step = BigFloat.((fixed ./ state.σ) .* inv.(deviations))
        step = BigFloat.(deviations) .* whitened_step
        expected = BigFloat.(state.C) +
            (BigFloat(learning_rate) * (1 - 2 / sum(abs2, whitened_step))) .* (step * step')
        @test !Evolutionary.update_state!(objfun, constraints, state, population, m, opts, 1)
        @test state.C ≈ Float64.(expected)
        @test state.C[1, 1] == Float64(expected[1, 1])
        if case != "case B"
            @test state.C[1, 1] == nextfloat(0.0)
        end
    end

    @testset "CMA-ES covariance fallback precision" begin
        function repaired_covariance(weights, c_mu)
            m = CMAES(lambda = 2, weights = weights, c_mu = c_mu, c_1 = 0.0, c_c = 0.2, c_sigma = 0.2)
            opts = Evolutionary.Options(rng = StableRNG(42))
            population = [zeros(2)]
            objfun = Evolutionary.EvolutionaryObjective(x -> sum(abs2, x), first(population))
            state = Evolutionary.initial_state(m, opts, objfun, population)
            fixed = [0.5, 2.0^-521]
            constraints = BoxConstraints(fixed, fixed)

            @test !Evolutionary.update_state!(objfun, constraints, state, population, m, opts, 1)
            return state.C
        end

        covariance = repaired_covariance([1.0, -1.0], 1.0)
        @test covariance[1, 1] == 2.0^-1039
        @test isposdef(Symmetric(covariance))

        covariance = repaired_covariance([1.0, 0.0], 0.1)
        @test covariance[2, 2] == 0.9
        low_precision_covariance = setprecision(BigFloat, 8) do
            repaired_covariance([1.0, 0.0], 0.1)
        end
        @test low_precision_covariance == covariance
    end

    @testset "CMA-ES preserves amplified repaired components" begin
        m = CMAES(lambda = 2, weights = [1.0, -1.0], c_mu = 1.0, c_1 = 0.0, c_c = 0.2, c_sigma = 0.2)
        opts = Evolutionary.Options(rng = StableRNG(42))
        population = [zeros(2)]
        objfun = Evolutionary.EvolutionaryObjective(x -> sum(abs2, x), first(population))
        state = Evolutionary.initial_state(m, opts, objfun, population)
        state.C .= [2.0^1000 0.0; 0.0 1.0]
        fixed = [2.0^-575, 1.0]
        constraints = BoxConstraints(fixed, fixed)

        @test !Evolutionary.update_state!(objfun, constraints, state, population, m, opts, 1)
        @test state.C[1, 2] == state.C[2, 1] == 2.0^-574
    end

    @testset "CMA-ES large negative weight" begin
        m = CMAES(lambda = 2, weights = [1.0, -1.0e308], c_mu = 1.0e-309, c_1 = 0.1, c_c = 0.2, c_sigma = 0.2)
        opts = Evolutionary.Options(iterations = 2, rng = StableRNG(42))
        result = Evolutionary.optimize(x -> sum(abs2, x), zeros(2), m, opts)
        @test Evolutionary.f_calls(result) == 4

        Random.seed!(opts.rng, 42)
        population = [zeros(2)]
        objfun = Evolutionary.EvolutionaryObjective(x -> sum(abs2, x), first(population))
        state = Evolutionary.initial_state(m, opts, objfun, population)

        # For the first update C is the identity and both paths start at zero.
        basis = eigen(Symmetric(state.C)).vectors
        draws = BigFloat.(basis * randn!(copy(opts.rng), similar(state.z)))
        best, worst = eachcol(draws[:, sortperm(vec(sum(abs2, draws; dims = 1)))])
        w_best, w_worst = BigFloat.(state.wᵢ)
        c_1, c_c, c_μ = BigFloat.((state.c_1, state.c_c, state.c_μ))
        path_rate = c_c * (2 - c_c)
        h_σ = sum(abs2, best) / 2 < 2 + 4 // 3
        decay = 1 - c_1 * (1 - (1 - h_σ) * path_rate) - c_μ * (w_best + w_worst)
        expected = decay .* [1 0; 0 1] +
            (c_1 * h_σ * path_rate + c_μ * w_best) .* (best * best') +
            (2 * c_μ * w_worst / sum(abs2, worst)) .* (worst * worst')
        for itr in 1:2
            @test !Evolutionary.update_state!(objfun, Evolutionary.NoConstraints(), state, population, m, opts, itr)
            @test all(isfinite, state.C)
            if itr == 1
                @test state.C ≈ Float64.(expected)
            end
        end
    end

    # CMA-ES under random selection: the step size neither collapses nor explodes,
    # and the covariance matrix stays symmetric
    Random.seed!(rng, 42)
    m = CMAES(mu = 5, lambda = 10, sigma0 = 1.0)
    opts = Evolutionary.Options(rng = rng)
    objfun = Evolutionary.EvolutionaryObjective(x -> 0.0, zeros(10))
    population = [zeros(10) for _ in 1:m.μ]
    state = Evolutionary.initial_state(m, opts, objfun, population)
    for itr in 1:100
        Evolutionary.update_state!(objfun, Evolutionary.NoConstraints(), state, population, m, opts, itr)
    end
    @test 0.01 < state.σ < 100
    @test state.C ≈ state.C'

    # Testing: GA
    Random.seed!(rng, 42)
    opts = Evolutionary.Options(rng = rng)
    m = GA(
        populationSize = 100,
        ɛ = 0.1,
        selection = rouletteinv,
        crossover = IC(0.2),
        mutation = BGA(fill(0.5, N))
    )
    result = Evolutionary.optimize(rosenbrock, (() -> rand(rng, N)), m, opts)
    println("GA(p=100,x=0.8,μ=0.1,ɛ=0.1) => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    test_result(result, N, 0.1)
    result = Evolutionary.optimize(rosenbrock, BoxConstraints(0.0, 0.5, N), (() -> rand(N)), m, opts)
    println("GA(p=100,x=0.8,μ=0.1,ɛ=0.1)[box] => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    @test Evolutionary.minimizer(result) ≈ [0.5, 0.25] atol = 0.1

    # Testing: DE
    Random.seed!(rng, 42)
    opts = Evolutionary.Options(rng = rng)
    result = Evolutionary.optimize(rosenbrock, (() -> rand(rng, N)), DE(populationSize = 100), opts)
    println("DE/rand/1/bin(F=1.0,Cr=0.5) => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    test_result(result, N, 1.0e-1)
    result = Evolutionary.optimize(rosenbrock, BoxConstraints(0.0, 0.5, N), (() -> rand(rng, Float32, N)), DE(populationSize = 100), opts)
    println("DE/rand/1/bin(F=1.0,Cr=0.5)[box] => F: $(minimum(result)), C: $(Evolutionary.iterations(result))")
    @test Evolutionary.minimizer(result) ≈ [0.5, 0.25] atol = 1.0e-1

end
