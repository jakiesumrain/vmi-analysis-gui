# Adapter to the PBASEX estimators. The Python launcher validates inputs
# and publishes the CSV only after this process returns successfully.
using PBASEX
using PBASEX.ImageProcessing: rotated_grid
using Random: Xoshiro
using Statistics: mean
include("pes_julia_slice.jl")

function write_block_diagnostics(source, output, settings, windows; replicates, confidence, seed, window_batch)
    isdefined(PBASEX, :pbasex_shot_yields) &&
        hasmethod(PBASEX.pbasex_shot_yields, Tuple{typeof(source)}, (:project_shots,)) ||
        throw(ArgumentError("Update the selected PBASEX-Julia checkout to one supporting pbasex_shot_yields with project_shots."))
    println("Projecting fitted yields for the shot autocorrelation.")
    flush(stdout)
    shots = PBASEX.pbasex_shot_yields(source; settings..., windows, window_batch, project_shots=true)
    n = length(shots.shot_ids)
    n >= 2 || throw(ArgumentError("Block-length diagnostics require at least two recorded shots."))
    candidates = n >= 1280 ? [1, 24, 32, 48, 64, 96, 128] : [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96]
    lengths = filter(L -> L <= n ÷ 10 || L == 1, candidates)
    max_lag = min(128, max(1, n ÷ 4))
    open(output, "w") do io
        println(io, "kind,peak,order,step,value,shots")
        for (peak, values) in enumerate(eachcol(shots.yields))
            centered = values .- mean(values)
            denominator = sum(abs2, centered)
            for lag in 1:max_lag
                covariance = sum(centered[i] * centered[i+lag] for i in 1:n-lag)
                println(io, join(("acf", peak, 0, lag, covariance / denominator, n), ','))
            end
        end
        for (i, L) in enumerate(lengths)
            progress = 100 * (i - 1) ÷ length(lengths)
            println("$progress% | Bootstrap $i/$(length(lengths)), block length $L, $replicates replicates")
            flush(stdout)
            analysis = pbasex_shots(source; settings..., windows, replicates, confidence, block_length=L,
                                   rng=Xoshiro(seed), window_batch, project_shots=true)
            for (peak, result) in enumerate(analysis.windows)
                println(io, join(("se", peak, 0, L, result.yield_se, n), ','))
                for (order, se) in zip(analysis.legendre_orders[2:end], result.beta_se)
                    println(io, join(("se", peak, order, L, se, n), ','))
                end
            end
        end
    end
end

function csv_row(io, kind, quantity, low, high, coordinate, order, value, se;
                 ci=("", ""), valid="", invalid="", bin_width="")
    println(io, join((kind, quantity, low, high, coordinate, order, value, se, ci..., valid, invalid, bin_width), ','))
end

function write_windows(io, windows, orders; bootstrap=false)
    for w in windows
        low, high = w.window
        width = high - low
        center = low + width / 2
        diagnostics = bootstrap ? (; valid=w.valid_replicates, invalid=w.invalid_fraction) : (;)
        yield_ci = bootstrap ? w.yield_ci : ("", "")
        spectrum_ci = bootstrap ? yield_ci ./ width : ("", "")
        csv_row(io, "window", "yield", low, high, center, 0, w.yield, w.yield_se;
                ci=yield_ci, diagnostics...)
        csv_row(io, "window", "spectrum", low, high, center, 0, w.spectrum, w.spectrum_se;
                ci=spectrum_ci, diagnostics...)
        for (j, order) in enumerate(orders)
            ci = bootstrap ? w.beta_ci[j] : ("", "")
            csv_row(io, "window", "beta", low, high, center, order, w.betas[j], w.beta_se[j];
                    ci, diagnostics...)
        end
        if hasproperty(w, :angular)
            angular = w.angular
            for (i, angle) in enumerate(angular.angles)
                ci = bootstrap ? angular.ci[i] : ("", "")
                csv_row(io, "angular", "dN_dOmega", low, high, angle, "", angular.dN_dΩ[i], angular.se[i]; ci)
            end
        end
        if hasproperty(w, :direct)
            d = w.direct
            for i in eachindex(d.centers)
                ci = bootstrap ? d.ci[i] : ("", "")
                csv_row(io, "direct", "dN_dOmega", low, high, d.centers[i], "", d.value[i], d.se[i];
                        ci, bin_width=d.widths[i])
            end
        end
    end
end

function write_native(io, r, orders; spectrum_se=nothing, beta_se=nothing)
    for i in eachindex(r.E)
        csv_row(io, "native", "spectrum", "", "", r.E[i], 0, r.IE[i],
                isnothing(spectrum_se) ? "" : spectrum_se[i])
        for (j, order) in enumerate(orders)
            csv_row(io, "native", "beta", "", "", r.E[i], order, r.betas[i,j],
                    isnothing(beta_se) ? "" : beta_se[i,j])
        end
    end
end

function main(args)
    mode, source, basis, output, alpha, reg, rotation, x, y = args[1:9]
    center = isempty(x) ? nothing : (parse(Int, x), parse(Int, y))
    bootstrap = mode == "shots"
    filter_index = bootstrap ? 17 : 16
    quadrants = length(args) >= filter_index ? (; quadrant_filter=parse.(Int, split(args[filter_index], ','))) : (;)
    settings = (; basis, center, alpha=parse(Float64, alpha), reg=parse(Float64, reg),
                 rotation=parse(Int, rotation), quadrants...)
    kind = args[15]
    # Older checkouts can still return the original yield and beta tables.
    angular = (;)
    plan = first(splitext(args[14])) * ".h5"
    direct = false
    if kind == "peaks"
        if isdefined(PBASEX, :AngularDistributions)
            direct = isfile(plan)
            angular = (; angles=0:180)
        else
            @warn "Update PBASEX-Julia for angular distributions with uncertainties."
        end
    end
    windows = [Tuple(parse.(Float64, split(line))) for line in eachline(args[14])]
    analysis = if bootstrap
        hasmethod(pbasex_shots, Tuple{typeof(source)}, (:project_shots,)) ||
            throw(ArgumentError("Shot bootstrap requires a PBASEX-Julia checkout that supports project_shots."))
        window_batch = parse(Int, args[16])
        if kind == "block_diagnostics"
            write_block_diagnostics(source, output, settings, windows; window_batch,
                                    replicates=parse(Int, args[10]), confidence=parse(Float64, args[11]),
                                    seed=parse(Int, args[13]))
            return
        end
        batch_count = cld(length(windows), window_batch)
        batch_label = isone(batch_count) ? "batch" : "batches"
        println("Processing $(length(windows)) energy windows in $batch_count $batch_label with per-shot projection (up to $window_batch per batch).")
        flush(stdout)
        sampling = (; replicates=parse(Int, args[10]), confidence=parse(Float64, args[11]),
                     block_length=parse(Int, args[12]), rng=Xoshiro(parse(Int, args[13])), window_batch)
        if kind == "components"
            components = (; path=output, region=parse.(Float64, args[18:19]), max_order=parse(Int, args[20]))
            slice_shots(source, settings, windows, plan; sampling..., components)
            return
        elseif direct
            slice_shots(source, settings, windows, plan; sampling...)
        else
            pbasex_shots(source; settings..., angular..., windows, sampling..., project_shots=true)
        end
    else
        resolution = parse(Float64, args[10])
        counts = read!(source, Matrix{Float64}(undef, parse(Int, args[11]), parse(Int, args[12])))
        geometry = Symbol(args[13])
        scale = settings.alpha / resolution^2
        isfinite(scale) && scale > 0 || throw(ArgumentError("Invalid energy scale after count-image resolution"))
        if kind == "spectrum" || direct
            rows, cols = size(counts)
            origin = something(center, (cols ÷ 2 + 1, rows ÷ 2 + 1))
            turns = mod(settings.rotation ÷ 90, 4)
            grid = rotated_grid(size(counts), origin, turns)
            image = iszero(turns) ? counts : rotl90(counts, turns)
            options = (; center=grid.center, alpha=scale, reg=settings.reg, make_images=false, quadrants...)
            direct ? slice_counts(image, basis, geometry, options, windows, plan) :
                     pbasex(image; basis, geometry, options...)
        elseif kind == "peaks"
            pbasex_counts(counts; settings..., angular..., alpha=scale, geometry, windows, make_images=false, native_errors=false)
        else
            pbasex_counts(counts; settings..., alpha=scale, geometry, windows, make_images=false)
        end
    end
    bootstrap && println("Bootstrapped $(analysis.shots) shots with $(analysis.bootstrap_replicates) replicates.")
    orders = analysis.legendre_orders[2:end]
    open(output, "w") do io
        println(io, "kind,quantity,lower,upper,coordinate,order,value,se,ci_lower,ci_upper,valid_replicates,invalid_fraction,bin_width_deg")
        if kind == "spectrum"
            write_native(io, analysis, orders)
        else
            if !bootstrap && kind == "legacy"
                write_native(io, analysis.result, orders; analysis.spectrum_se, analysis.beta_se)
            end
            write_windows(io, analysis.windows, orders; bootstrap)
        end
    end
end

main(ARGS)
