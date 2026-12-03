using Evolutionary
using Random
using Test

@testset "Issues" begin
    # issue #105
    res = Evolutionary.optimize(sum, ones(5), ES(μ = 40, λ = 100))
    @test minimum(res) == 5

end

@testset "ES plus selection preserves the best parent" begin
    best = [0.0]
    population = [[2.0], best]
    evaluated = Float64[]
    function sphere(x)
        push!(evaluated, only(x))
        return sum(abs2, x)
    end
    method = ES(μ = 2, ρ = 2, λ = 1, initStrategy = IsotropicStrategy(1))
    options = Evolutionary.Options(iterations = 1, rng = MersenneTwister(42))
    objfun = Evolutionary.EvolutionaryObjective(sphere, first(population))
    state = Evolutionary.initial_state(method, options, objfun, population)
    state.strategies[1].σ = 4.0
    state.strategies[2].σ = 2.0
    empty!(evaluated)

    result = Evolutionary.optimize(
        objfun, Evolutionary.NoConstraints(), method, population, options, state
    )
    @test evaluated == [1.0]
    @test population == [[0.0], [1.0]]
    @test first(population) === best
    @test state.fitness == [0.0, 1.0]
    @test [s.σ for s in state.strategies] == [2.0, 3.0]
    @test Evolutionary.minimizer(result) == [0.0]
    @test minimum(result) == 0.0
end

@testset "Strategy averaging accepts an RNG" begin
    parents = [IsotropicStrategy(2), IsotropicStrategy(2)]
    parents[1].σ = 2.0
    parents[2].σ = 6.0
    expected = (parents[1].σ + parents[2].σ) / 2
    @test average(parents; rng = MersenneTwister(42)).σ == expected
end

@testset "ES recombination keeps large finite parents finite" begin
    large = 1.0e308
    population = [[large], [large]]
    evaluated = Float64[]
    function magnitude(x)
        push!(evaluated, only(x))
        return abs(only(x))
    end
    method = ES(μ = 2, ρ = 2, λ = 3, selection = :comma)
    options = Evolutionary.Options(iterations = 1, rng = MersenneTwister(42))
    objfun = Evolutionary.EvolutionaryObjective(magnitude, first(population))
    state = Evolutionary.initial_state(method, options, objfun, population)
    empty!(evaluated)

    result = Evolutionary.optimize(
        objfun, Evolutionary.NoConstraints(), method, population, options, state
    )
    @test evaluated == fill(large, 3)
    @test minimum(result) == large
    @test average(fill([floatmax(Float64)], 3)) == [floatmax(Float64)]
end
