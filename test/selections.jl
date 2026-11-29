@testset "Selections" begin

    @testset "Rank" begin
        Random.seed!(2)
        fitness = [5, 1, 3, 4, 2.0]
        s = ranklinear(1.0)
        @test s(fitness, 2) == [2, 3]

        s = ranklinear(2.0)
        @test s([1, 2], 2) == [2, 2]
    end

    @testset "Uniform" begin
        @test sort(unique(rankuniform([1.0, 2.0, 3.0], 2))) == [2, 3]
        @test sort(unique(rankuniform([1, 2, 3], 2))) == [2, 3]
        @test_throws AssertionError rankuniform([1.0, 2.0], 3)
    end

    @testset "Roulette" begin
        @test roulette([0.0, 0.0, 3.0], 2) == [3, 3]
        @test roulette([0, 2, 0], 2) == [2, 2]
    end

    @testset "Truncation" begin
        @test truncation([0.0, 2.0, 3.0], 2) == [3, 2]
        @test truncation([0, 2, 1], 1) == [2]
        @test_throws AssertionError truncation([1.0, 2.0], 5)
    end

    @testset "Tournament" begin
        Random.seed!(2)
        @test_throws AssertionError tournament(0)
        t = tournament(2)
        @test t([0, 2, 0], 2) == [2, 2]
        @test t([0.0, 0.0, 1.0], 2) == [3, 3]
    end

    @testset "SUS" begin
        @test sort(unique(sus([1.0, 0.0, 2.0], 5))) == [1, 3]
        @test sort(unique(sus([0, 1, 2], 5))) == [2, 3]
    end

    @testset "Selection regressions" begin
        @testset "Shuffled linear ranks" begin
            Random.seed!(42)
            fitness = [4, 1, 3, 2, 5]
            selected = ranklinear(2.0)(fitness, 120_000)
            frequencies = [count(==(i), selected) / length(selected) for i in eachindex(fitness)]
            expected = [0.3, 0.0, 0.2, 0.1, 0.4]
            @test maximum(abs, frequencies - expected) < 0.01
            @test 2 ∉ selected
        end

        @testset "Singleton linear rank" begin
            @test ranklinear(1.5)([4], 3) == [1, 1, 1]
        end

        @testset "Float16 roulette" begin
            Random.seed!(42)
            fitness = Float16.(1:5)
            @test last(cumsum(fitness ./ sum(fitness))) < 1
            selected = roulette(fitness, 100_000)
            @test all(in(eachindex(fitness)), selected)
            frequencies = [count(==(i), selected) / length(selected) for i in eachindex(fitness)]
            expected = Float64.(fitness) ./ sum(fitness)
            @test maximum(abs, frequencies - expected) < 0.01
        end
    end

end
