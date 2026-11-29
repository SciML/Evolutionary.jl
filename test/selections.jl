using Evolutionary
using Test
using Random
using Statistics
using StableRNGs

struct FixedSelectionRNG <: AbstractRNG
    draw::Float64
end

Random.rand(rng::FixedSelectionRNG) = rng.draw

function master_roulette(fitness, N; rng)
    absf = abs.(fitness)
    prob = absf ./ sum(absf)
    cp = cumsum(prob)
    selected = Vector{Int}(undef, N)
    for i in 1:N
        j = 1
        r = rand(rng)
        while cp[j] < r
            j += 1
        end
        selected[i] = j
    end
    return selected
end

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

    @testset "Selection regressions" begin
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
        end

        @testset "Float16 roulette" begin
            fitness = Float16.(1:5)
            @test last(cumsum(fitness ./ sum(fitness))) < 1
            selected = roulette(fitness, 100_000; rng = StableRNG(42))
            @test all(in(eachindex(fitness)), selected)
            frequencies = [count(==(i), selected) / length(selected) for i in eachindex(fitness)]
            expected = Float64.(fitness) ./ sum(fitness)
            @test maximum(abs, frequencies - expected) < 0.01

            overflowing = fill(Float16(100), 700)
            @test roulette(overflowing, 1; rng = FixedSelectionRNG(0.249)) == [175]
        end

        @testset "Rounded roulette tiny tail" begin
            fitness = [ones(Float16, 10_000); Float16(2.0^-10)]
            draw = 0.995
            precise = cumsum(Float64.(fitness))
            expected = findfirst(>(draw * last(precise)), precise)
            @test expected == 9951
            @test roulette(fitness, 1; rng = FixedSelectionRNG(draw)) == [expected]
        end

        @testset "Rounded roulette endpoint" begin
            for fitness in (Float16.(1:5), [Float16.(1:5); Float16(0)])
                final_weight = last(cumsum(fitness ./ sum(fitness)))
                draw = prevfloat(1.0)
                @test draw > final_weight
                @test roulette(fitness, 1; rng = FixedSelectionRNG(draw)) == [5]
                tied_rng = FixedSelectionRNG(Float64(final_weight))
                @test roulette(fitness, 1; rng = tied_rng) == master_roulette(fitness, 1; rng = tied_rng)
            end
            @test roulette(Float64[], 0; rng = FixedSelectionRNG(0.5)) == Int[]
        end

        @testset "Master roulette compatibility" begin
            for (fitness, draw, expected) in ((ones(9), 0.33333333333333326, 3), ([0.0, 1.0, 0.0], 0.0, 1), ([1.0, 0.0, 1.0], 0.5, 1))
                fixed_rng = FixedSelectionRNG(draw)
                reference = master_roulette(fitness, 1; rng = fixed_rng)
                @test reference == [expected]
                @test roulette(fitness, 1; rng = fixed_rng) == reference
            end

            setprecision(BigFloat, 4) do
                weights_with_zeros = BigFloat[0, 1, 5, 1, 0]
                cases = ((BigFloat[1, 1], 0.49), (Real[BigFloat(1), BigFloat(1)], 0.49), (weights_with_zeros, 0.86), (weights_with_zeros, 0.0))
                for (weights, draw) in cases
                    fixed_rng = FixedSelectionRNG(draw)
                    @test roulette(weights, 1; rng = fixed_rng) == master_roulette(weights, 1; rng = fixed_rng)
                end
            end

            weights = [BigFloat(1), ldexp(BigFloat(1), -10_000_000)]
            fixed_rng = FixedSelectionRNG(0.49)
            @test roulette(weights, 7; rng = fixed_rng) == master_roulette(weights, 7; rng = fixed_rng)
            master_bytes = @allocated master_roulette(weights, 7; rng = fixed_rng)
            bytes = @allocated roulette(weights, 7; rng = fixed_rng)
            @test bytes <= 2 * master_bytes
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
