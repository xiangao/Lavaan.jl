# ─── test/path_models.jl ──────────────────────────────────────────────────────
# Regressions among observed variables (path analysis), checked against R lavaan
# 0.6 on the same data. Reference values: test/reference/path_models.R.
#
# Before 2026-09-28 these regressions were silently dropped from the model
# matrices: the implied covariance matrix was singular, the objective sat at its
# 1e20 penalty with zero gradient, and sem() reported convergence at the starting
# values (every coefficient 0.1).
# ─────────────────────────────────────────────────────────────────────────────
using Test, Lavaan, DataFrames, DelimitedFiles, Random, Statistics

const REF = joinpath(@__DIR__, "reference")

function read_csv(path)
    m, h = readdlm(path, ','; header = true)
    DataFrame([Symbol(replace(c, "\"" => "")) => [x isa AbstractString ? replace(x, "\"" => "") : x for x in m[:, j]]
               for (j, c) in enumerate(vec(h))])
end

pathdata = read_csv(joinpath(REF, "path_data.csv"))
for c in names(pathdata)
    pathdata[!, c] = Float64.(pathdata[!, c])
end
ref_est = read_csv(joinpath(REF, "path_estimates.csv"))
ref_fit = read_csv(joinpath(REF, "path_fits.csv"))

cases = [
    ("mediation", "y2 ~ a*x1 + b*y1\n y1 ~ c*x1\n bc := b*c\n total := a + b*c", pathdata, false),
    ("overid",    "y1 ~ x1 + x2\n y2 ~ y1 + x1", pathdata, false),
    ("overid_ms", "y1 ~ x1 + x2\n y2 ~ y1 + x1", pathdata, true),
    ("latent_ov", "visual =~ x1 + x2 + x3\n textual =~ x4 + x5 + x6\n x7 ~ visual + textual\n x9 ~ x7",
                  holzinger_swineford(), false),
]

@testset "path models match R lavaan" begin
    for (name, model, data, ms) in cases
        @testset "$name" begin
            fit = sem(model, data; meanstructure = ms)
            @test fit.converged
            pe = parameterEstimates(fit)
            ref = ref_est[ref_est.model .== name, :]
            for r in eachrow(ref)
                # lavaan reports x ~~ x rows for fixed exogenous variables with se = NA
                # lavaan writes intercept rows with an empty rhs; Lavaan.jl uses "1"
                nospace(x) = (s = replace(string(x), " " => "", "(" => "", ")" => ""); s == "1" ? "" : s)
                hit = findfirst(i -> pe.lhs[i] == r.lhs && pe.op[i] == r.op && nospace(pe.rhs[i]) == nospace(r.rhs), 1:nrow(pe))
                if hit === nothing && r.op == "~~"
                    hit = findfirst(i -> pe.lhs[i] == r.rhs && pe.op[i] == r.op && pe.rhs[i] == r.lhs, 1:nrow(pe))
                end
                @test hit !== nothing
                hit === nothing && continue
                @test pe.est[hit] ≈ Float64(r.est) atol = 1e-4
                # lavaan reports SE 0 for fixed parameters, Lavaan.jl NaN
                if r.se isa Number && r.se != 0
                    @test pe.se[hit] ≈ Float64(r.se) rtol = 1e-3 atol = 1e-6
                end
            end
            fm = fitMeasures(fit)
            rf = ref_fit[ref_fit.model .== name, :][1, :]
            @test fm[:df] == Float64(rf.df)
            @test fm[:chisq] ≈ Float64(rf.chisq) atol = 1e-3 rtol = 1e-4
            if rf.df > 0
                @test fm[:cfi] ≈ Float64(rf.cfi) atol = 1e-4
                @test fm[:tli] ≈ Float64(rf.tli) atol = 1e-4
                @test fm[:rmsea] ≈ Float64(rf.rmsea) atol = 1e-4
            end
        end
    end
end

@testset "Standardized slope is invariant to outcome units" begin
    rng = MersenneTwister(73)
    x = randn(rng,300)
    y = 3x + 2randn(rng,300)
    for scale in (1.,10.)
        fit = sem("y ~ x",DataFrame(x=x,y=scale*y))
        table = standardizedSolution(fit)
        @test only(table.est_std[table.op .== "~"]) ≈ cor(x,y) atol=1e-5
    end
end
