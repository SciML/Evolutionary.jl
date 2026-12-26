using Evolutionary
using Test
using Random
using Statistics
using StableRNGs

struct FixedRankRNG <: AbstractRNG
    draw::Float64
end

Random.rand(rng::FixedRankRNG) = rng.draw

@testset "Selections" begin

    rng = StableRNG(42)

    @testset "Rank" begin
        fitness = [5, 1, 3, 4, 2.0]

        s = ranklinear(1.0)
        Random.seed!(rng, 2)
        @test s(fitness, 2, rng = rng) == [5, 1]

        s = ranklinear(2.0)
        Random.seed!(rng, 2)
        @test s([1, 2], 2, rng = rng) == [2, 2]
    end

    @testset "Uniform" begin
        s = uniformranking(2)
        Random.seed!(rng, 2)
        @test sort(unique(s([1.0, 2.0, 3.0], 10, rng = rng))) == [1, 2]
        Random.seed!(rng, 2)
        @test sort(unique(s([5, 2, 3], 5, rng = rng))) == [2, 3]
        @test_throws AssertionError s([1.0], 4)
    end

    @testset "Roulette" begin
        Random.seed!(rng, 2)
        @test roulette([30.0, -0.1, -0.2, -30.0], 2, rng = rng) == [4, 1]
        Random.seed!(rng, 2)
        @test roulette([0.0, 0.0, 3.0], 2, rng = rng) == [3, 3]
        Random.seed!(rng, 2)
        @test roulette([0, 2, 0], 2, rng = rng) == [2, 2]
        Random.seed!(rng, 2)
        @test rouletteinv([0.0, 0.0, 3.0], 2, rng = rng) == [1, 1]
        Random.seed!(rng, 2)
        @test rouletteinv([1, 2, 0], 2, rng = rng) == [3, 3]
    end

    @testset "Rank regressions" begin
        @testset "Shuffled linear ranks" begin
            fitness = [4, 1, 3, 2, 5]
            selected = ranklinear(2.0)(fitness, 120_000; rng = StableRNG(42))
            frequencies = [count(==(i), selected) / length(selected) for i in eachindex(fitness)]
            expected = [0.3, 0.0, 0.2, 0.1, 0.4]
            @test maximum(abs, frequencies - expected) < 0.01
            @test 2 ∉ selected
        end

        @testset "Singleton linear rank" begin
            rng = StableRNG(42)
            @test ranklinear(1.5)([4], 3; rng = rng) == [1, 1, 1]
            reference = StableRNG(42)
            for _ in 1:3
                rand(reference)
            end
            @test rand(rng) == rand(reference)
            @test ranklinear(3 // 2)([4], 1; rng = StableRNG(42)) == [1]
        end

        @testset "Float16 pressure on a large population" begin
            n = 40_000
            fitness = collect(1:n)
            select = ranklinear(Float16(2))
            for draw in (0.25, 0.5, 0.75)
                # At pressure 2 the cumulative weight through rank k is k(k-1)/(n(n-1)).
                expected = findfirst(k -> (k * (k - 1)) // (n * (n - 1)) > draw, fitness)
                @test select(fitness, 1; rng = FixedRankRNG(draw)) == [expected]
            end
        end

        @testset "Rational pressure near 2" begin
            cases = (
                (199999999999999999 // 100000000000000000, 1.0e-18),
                (2 - 1 // (Int64(1) << 54), 2.0^-56),
            )
            for (pressure, draw) in cases
                first_weight = (2 - pressure) / 2
                expected = draw < first_weight ? 1 : 2
                @test ranklinear(pressure)([1, 2], 1; rng = FixedRankRNG(draw)) == [expected]
            end
        end

        @testset "Rank draw boundaries" begin
            upper = FixedRankRNG(prevfloat(1.0))
            @test ranklinear(2.0)([2, 1, 6, 7, 8, 5, 4, 3], 1; rng = upper) == [8]
            @test ranklinear(1.5)([9, 8, 1, 5, 3, 6, 7, 2, 4], 1; rng = upper) == [9]
            @test ranklinear(2)([1, 2], 1; rng = FixedRankRNG(0.0)) == [2]
            @test ranklinear(2)([1, 2], 1; rng = FixedRankRNG(-0.0)) == [2]
        end

        @testset "Shuffled rank draw boundaries" begin
            rng = StableRNG(42)
            populations = [shuffle(rng, collect(1:n)) for n in (2, 3, 8, 9, 16, 33, 101) for _ in 1:32]
            for pressure in (1.5, 2.0), draw in (0.0, prevfloat(1.0))
                select = ranklinear(pressure)
                @test all(populations) do fitness
                    index = only(select(fitness, 1; rng = FixedRankRNG(draw)))
                    positive_weight = value -> pressure < 2 || value > 1
                    expected = iszero(draw) ? findfirst(positive_weight, fitness) : findlast(positive_weight, fitness)
                    return index == expected
                end
            end
        end

        @testset "Rank RNG advancement" begin
            rng = StableRNG(42)
            reference = StableRNG(42)
            ranklinear(2.0)([4, 1, 3, 2, 5], 5; rng = rng)
            for _ in 1:5
                rand(reference)
            end
            @test rand(rng) == rand(reference)
        end
    end

    @testset "Truncation" begin
        @test truncation([0.0, 2.0, 3.0], 2) == [1, 2]
        @test truncation([0, 2, 1], 1) == [1]
        @test_throws AssertionError truncation([1.0, 2.0], 5)
    end

    @testset "Tournament" begin
        @test_throws AssertionError tournament(0)
        t = tournament(3, select = argmax)
        Random.seed!(rng, 2)
        @test all(t([0, 2, 0], 100, rng = rng) .== 2)
        t = tournament(3)
        Random.seed!(rng, 2)
        @test all(i -> i ∈ [1, 3], t([0, 2, 0], 100, rng = rng))
        t = tournament(2)
        Random.seed!(rng, 2)
        @test all(t([0.0, 0.0, 1.0], 100, rng = rng) .< 3.0)
        fitness = [0 0 1 1; 0 1 0 1]
        t = tournament(2, select = Evolutionary.twowaycomp)
        Random.seed!(rng, 2)
        @test all(t(fitness, 100, rng = rng) .< 4)
        @test mean(t(fitness, 100, rng = rng)) < 2
    end

    @testset "SUS" begin
        Random.seed!(rng, 2)
        @test sort(unique(sus([1.0, 0.0, 2.0], 5, rng = rng))) == [1, 3]
        Random.seed!(rng, 2)
        @test sort(unique(sus([0, 1, 2], 5, rng = rng))) == [2, 3]
    end

    @testset "DE" begin
        N = 5
        col = collect(1:10)

        Random.seed!(rng, 1)
        idxs = random(col, N, rng = rng)
        @test length(idxs) == N
        @test all(i -> i ∈ col, idxs)
        @test !all(length(unique(random(col, N, rng = rng))) == N for i in 1:100)

        Random.seed!(rng, 1)
        idxs = randomoffset(col, N, rng = rng)
        @test length(idxs) == N
        @test all(i -> i ∈ col, idxs)
        @test all(
            let idxs = randomoffset(col, N, rng = rng)
                let l = (idxs[1] - 1 + N) % 10
                    idxs[N] == (l == 0 ? 10 : l)
                end
            end for i in 1:100
        )

        idxs = best(reverse(col), N)
        @test length(idxs) == N
        @test all(i -> i ∈ col, idxs)
        @test idxs == fill(10, N)

        Random.seed!(rng, 1)
        idxs = permutation(col, N, rng = rng)
        @test length(idxs) == N
        @test all(i -> i ∈ col, idxs)
        @test all(length(unique(permutation(col, N, rng = rng))) == N for i in 1:100)

        Random.seed!(rng, 1)
        @testset "Mutually Exclusive Indices" for i in idxs
            targets = Evolutionary.randexcl(rng, col, [i], 4)
            @test length(unique(push!(targets, i))) == N
        end
    end

end
