# Invoked in a temporary folder by test_pes_slice.py.
using PBASEX
using Random: Xoshiro
include(ARGS[1])

shots = PBASEX.ShotUncertainties
write("draws.bin", shots.bootstrap_draws(4, [1:4], 2, 30, rand(Xoshiro(42), UInt64)))
for geometry in (:quadrant, :half_plane)
    path = "$geometry.h5"
    # Exercise a spectrum-only cache and a stored central slice matrix.
    BASISData(path; x=0:6, k=1.:2.:5., params=[1.], geometry, make_images=geometry === :half_plane)
    basis = BASISData(path; make_images=true)
    windows = [(1., 18.)]
    settings = (; basis=path, center=(7,7), alpha=1., reg=1., rotation=0)
    options = (; settings.center, settings.alpha, settings.reg, make_images=false)
    counts = zeros(13, 13)
    open("$geometry.bin", "w") do io
        for (x,y) in [(3,8), (9,10), (8,3), (7,6)]
            image = zeros(13,13)
            image[y,x] = 1
            counts .+= image
            write(io, pbasex(image; basis, geometry, options..., make_images=true).inverted_image)
        end
    end
    poisson = slice_counts(counts, path, geometry, options, windows, "plan.h5").windows[1].direct
    boot = slice_shots("shots.h5", settings, windows, "plan.h5"; replicates=30,
                       confidence=.9, block_length=2, rng=Xoshiro(42), window_batch=1).windows[1].direct
    write("$geometry-summary.bin", boot.value, boot.se, first.(boot.ci), last.(boot.ci), poisson.value, poisson.se)
    components = (; path="$geometry-components.h5", region=(1., 25.), max_order=4)
    slice_shots("shots.h5", settings, windows, nothing; replicates=30, confidence=.9, block_length=2,
                rng=Xoshiro(42), window_batch=1, components)
    shots.h5open(components.path, "r") do file
        selected = findall(iseven, basis.l)
        @assert read(file, "orders") == basis.l[selected]
        samples = read(file, "samples")
        draws = shots.bootstrap_draws(4, [1:4], 2, 30, rand(Xoshiro(42), UInt64))
        for (i, weights) in enumerate(eachcol(hcat(ones(4), draws)))
            image = zeros(13,13)
            for (j,(x,y)) in enumerate([(3,8), (9,10), (8,3), (7,6)])
                image[y,x] = weights[j]
            end
            fit = pbasex(image; basis, geometry, options...)
            spectra = (basis.x ./ 2) .* (basis.frk' * fit.coefficients)
            @assert isapprox(samples[:,:,i], spectra[2:6, selected]; atol=1e-12)
        end
    end
end
