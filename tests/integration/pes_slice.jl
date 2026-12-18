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
end
