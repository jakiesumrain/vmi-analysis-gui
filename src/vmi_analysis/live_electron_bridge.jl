# This worker reserves stdout for little-endian binary frame results.
pushfirst!(LOAD_PATH, ARGS[1])
using HGCM: Settings, Workspace, clipped_background!, foreach_detection!
using PBASEX

function process_frame!(frame, workspace, settings, accumulator, histogram, bin_width)
    fill!(histogram, 0)
    PBASEX.reset!(accumulator)
    background = clipped_background!(workspace, frame)
    foreach_detection!(workspace, frame, settings; background) do hit
        accumulator(hit)
        x = cld(floor(Int, hit.x), bin_width)
        y = cld(floor(Int, hit.y), bin_width)
        histogram[x, y] += 1
    end
    return PBASEX.spectrum(accumulator)
end

function run_frames(args)
    ENDIAN_BOM == 0x04030201 || error("Live frames require a little-endian Julia host.")
    basis_file, side, bin_width, center_x, center_y, rotation, alpha, reg,
        threshold, min_area, overlap_area, merge_radius = args
    side, bin_width = parse(Int, side), parse(Int, bin_width)
    fit = let basis = BASISData(basis_file; make_images=false)
        PrecomputedCentroidSpectrum(basis, (side, side);
            center=(parse(Int, center_x), parse(Int, center_y)), rotation=parse(Int, rotation),
            alpha=parse(Float64, alpha), reg=parse(Float64, reg))
    end
    workspace = Workspace(labeling=:tiled)
    settings = Settings(threshold=parse(Float64, threshold), min_area=parse(Int, min_area),
                        overlap_area=parse(Int, overlap_area), merge_radius=parse(Float64, merge_radius))
    accumulator = CentroidSpectrumAccumulator(fit)
    frame = zeros(UInt16, side, side)
    histogram = zeros(UInt32, cld(side, bin_width), cld(side, bin_width))

    # Warm the worker before it advertises that a sender can submit a frame.
    initial = process_frame!(frame, workspace, settings, accumulator, histogram, bin_width)
    write(stdout, UInt32(length(initial.E)), initial.E)
    flush(stdout)
    while !eof(stdin)
        read!(stdin, frame)
        result = process_frame!(frame, workspace, settings, accumulator, histogram, bin_width)
        write(stdout, histogram, result.IE)
        flush(stdout)
    end
end

run_frames(ARGS[2:end])
