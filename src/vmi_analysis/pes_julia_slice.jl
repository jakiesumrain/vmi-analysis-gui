# Fold the shared Python slice quadrature onto PBASEX's native pixel grid.
# Compose linear maps before applying them so neither shots nor Poisson
# responses need a stack of full reconstructed images.
using LinearAlgebra: mul!
using SparseArrays: sparse
using Statistics: std, quantile

function slice_grid(plan)
    widths, centers, areas = (read(plan, key) for key in ("widths", "centers", "areas"))
    bins = zeros(length(widths), 180)
    for i in eachindex(widths)
        start = round(Int, centers[i] - widths[i]/2)
        bins[i, start+1:start+widths[i]] .= 1 / areas[i]
    end
    return (; widths, centers, bins)
end

# Same pixel rows and column order as PBASEX.build_central_slice_basis.
# Some spectrum-only caches omit Ginv, which can be larger than the fitted basis.
function pixel_rows(file, geometry, height, orders, pixels)
    if haskey(file, "Ginv")
        stored = file["Ginv"]
        matlab = !haskey(file, "U") && haskey(file, "Up")
        span = first(pixels):last(pixels)
        rows = matlab ? transpose(stored[:,span]) : stored[span,:]
        values = rows[pixels .- first(span) .+ 1, :]
        geometry === :quadrant && (values ./= 4π)
        return values
    end
    k = vec(Float64.(read(file, "k")))
    params = vec(Float64.(read(file, "params")))
    family = haskey(file, "radial_basis") ? Symbol(read(file, "radial_basis")) : :gaussian
    radial, _ = PBASEX.PBASEXTypes.radial_functions(family)
    x = (pixels .- 1) .÷ height
    y = (pixels .- 1) .% height
    geometry === :half_plane && (y = height ÷ 2 .- y)
    radius = sqrt.(Float64.(x).^2 .+ Float64.(y).^2)
    cosine = y ./ radius
    profiles = radial.(radius, transpose(k), Ref(params))
    values = Matrix{Float64}(undef, length(pixels), length(k)*length(orders))
    for (j, order) in enumerate(orders)
        angular = PBASEX.leg(order, cosine)
        order != 0 && replace!(angular, NaN => 0.0)
        values[:, (j-1)*length(k)+1:j*length(k)] .= profiles .* angular ./ (4π)
    end
    return values
end

function slice_response(file, plan, index, geometry, orders)
    group = plan[string(index)]
    dy, dx, sector, weight = (read(group, key) for key in ("dy", "dx", "sector", "weight"))
    side = length(file["x"])
    height = geometry === :quadrant ? side : 2side - 1
    # Both geometries mirror left/right. Only quadrant folds top/bottom.
    rows = geometry === :quadrant ? abs.(dy) .+ 1 : side .+ dy
    ids = rows .+ height .* dx
    pixels = sort!(unique(ids))
    weights = sparse(sector .+ 1, searchsortedfirst.(Ref(pixels), ids), weight, 180, length(pixels))
    response = zeros(180, length(file["k"])*length(orders))
    start = 1
    while start <= length(pixels)
        # Bound both generated rows and HDF5 hyperslabs for stored matrices.
        stop = haskey(file, "Ginv") ? searchsortedlast(pixels, pixels[start]+1023) :
                                     min(length(pixels), start+1023)
        part = start:stop
        values = pixel_rows(file, geometry, height, orders, pixels[part])
        mul!(response, weights[:,part], values, 1.0, 1.0)
        start = stop+1
    end
    return response
end

function slice_counts(image, path, geometry, options, windows, plan_path)
    iv = PBASEX.Inversion
    input = iv.pre_process_image(image, path, options, geometry; counting=true)
    basis = iv.fit_basis(path, input)
    analysis = iv.fit_projection(image, basis, geometry, options, windows;
                                 native_errors=false, polar_angles=collect(0.0:180.0))
    h = iv.inverse_filter(basis.S, options.reg, size(basis.U,1), size(basis.V,1))
    variance = vec(input.count_variance)
    active = findall(>(0), variance)
    summaries = NamedTuple[]
    PBASEX.ShotUncertainties.h5open(plan_path, "r") do plan
        (; widths, centers, bins) = slice_grid(plan)
        PBASEX.ShotUncertainties.h5open(path, "r") do file
            for (i, window) in enumerate(analysis.windows)
                response = slice_response(file, plan, i, geometry, basis.l)
                value = bins * (response * vec(analysis.result.coefficients))
                # Each detector pixel contributes to many sectors. Propagate
                # the full covariance before taking the SE of a wider bin.
                projected = h .* (basis.V' * response')
                covariance = zeros(180, 180)
                for rows in Iterators.partition(active, 1024)
                    block = basis.U[rows,:] * projected
                    block .*= sqrt.(variance[rows])
                    mul!(covariance, block', block, 1.0, 1.0)
                end
                se = sqrt.(max.(0.0, vec(sum((bins * covariance) .* bins; dims=2))))
                push!(summaries, (; window..., direct=(; widths, centers, value, se)))
            end
        end
    end
    return (; windows=summaries, legendre_orders=basis.l)
end

# Project the *signed* radial coefficients before division by I0. The inverse is
# linear, so summing per-shot projections gives the inversion of each resample.
function component_draws(path, fit, projected, resample, windows, region, max_order)
    shots = PBASEX.ShotUncertainties
    selected = findall(l -> iseven(l) && l <= max_order, fit.orders)
    energy_rows = findall(e -> region[1] <= e <= region[2], fit.energy)
    length(selected) >= 2 && length(energy_rows) >= 3 ||
        throw(ArgumentError("Select a wider fit range and a basis with nonzero even orders."))
    nl = length(fit.orders)
    coords = shots.shot_window_coordinates(fit, windows, nl)
    totals = coords' * projected'
    reference = hcat(sum(totals; dims=2), resample(totals))
    samples = zeros(length(energy_rows), length(selected), size(reference,2))
    for (i,j) in enumerate(selected)
        rows = (j-1)*fit.nk+1:j*fit.nk
        response = (fit.radial[:,energy_rows]' * fit.V[rows,:]) .* fit.h'
        spectra = response * projected'
        samples[:,i,1] .= vec(sum(spectra; dims=2))
        samples[:,i,2:end] .= resample(spectra)
    end
    shots.h5open(path, "w") do out
        out["energy"] = fit.energy[energy_rows]
        out["orders"] = fit.orders[selected]
        out["samples"] = samples
        out["shots"] = size(projected,1)
        out["reference"] = reshape(reference, nl, length(windows), :)
        out["reference_orders"] = fit.orders
    end
end

function slice_shots(source, settings, windows, plan_path; replicates, confidence, block_length, rng, window_batch,
                     components=nothing)
    shots = PBASEX.ShotUncertainties
    _, filter, turns = shots.shot_analysis_settings(windows, settings.alpha, settings.reg,
        get(settings, :quadrant_filter, [1,1,1,1]), settings.rotation, nothing)
    seed = rand(rng, UInt64)
    tail = (1-confidence)/2
    shots.h5open(source, "r") do file
        layout = shots.checkpoint_layout(file, turns, settings.center)
        ids, index, weights = shots.shot_roster(file, nothing, 2)
        1 <= block_length < length(ids) || throw(ArgumentError("Block length must be shorter than the shot sequence"))
        # Replaying the same seed keeps the window and pixel estimates paired.
        resample(t) = shots.resample_totals(t, [1:length(ids)], block_length, replicates, seed)
        shots.h5open(settings.basis, "r") do basis
            fit = shots.shot_basis_setup(basis, layout, filter, turns, nothing, settings.alpha, settings.reg)
            columns = max(1, (64*1024^2) ÷ (8*fit.pixels))
            projected = shots.project_shot_coordinates(fit.U, columns, file, layout, ids, index,
                                                       weights, fit.lookup, fit.fraction, 65536)
            if !isnothing(components)
                return component_draws(components.path, fit, projected, resample, windows,
                                       components.region, components.max_order)
            end
            grid = shots.angular_grid(collect(0.0:180.0), fit.orders, Float64)
            nl = length(fit.orders)
            summaries = NamedTuple[]
            shots.h5open(plan_path, "r") do plan
                (; widths, centers, bins) = slice_grid(plan)
                for start in 1:window_batch:length(windows)
                    batch = windows[start:min(end, start+window_batch-1)]
                    coordinates = shots.shot_window_coordinates(fit, batch, nl)
                    totals = coordinates' * projected'
                    pooled = vec(sum(totals; dims=2))
                    samples = resample(totals)
                    for (i, w) in enumerate(batch)
                        rows = (i-1)*nl+1:i*nl
                        summary = shots.window_summary(w, view(pooled,rows), view(samples,rows,:),
                                                       confidence, false; grid)
                        response = slice_response(basis, plan, start+i-1, fit.geometry, fit.orders)
                        sectors = ((response * fit.V) .* fit.h') * projected'
                        value = bins * vec(sum(sectors; dims=2))
                        draws = bins * resample(sectors)
                        se = vec(std(draws; dims=2))
                        ci = [Tuple(quantile(row, [tail, 1-tail])) for row in eachrow(draws)]
                        push!(summaries, (; summary..., direct=(; widths, centers, value, se, ci)))
                    end
                end
            end
            return (; windows=summaries, legendre_orders=fit.orders, shots=length(ids),
                     bootstrap_replicates=replicates)
        end
    end
end
