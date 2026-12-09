# This worker reserves stdout for little-endian binary frame results.
pushfirst!(LOAD_PATH, ARGS[1])
using HGCM: Settings, FlashFit, ParallelWorkspace, clipped_background!, foreach_detection_parallel!
using PBASEX

struct FrameTally
    spectrum::CentroidSpectrumAccumulator
    histogram::Matrix{UInt32}
    bin_width::Int
end

function (tally::FrameTally)(hit)
    tally.spectrum(hit)
    x = cld(floor(Int, hit.x), tally.bin_width)
    y = cld(floor(Int, hit.y), tally.bin_width)
    tally.histogram[x, y] += 1
    return nothing
end

function process_frame!(frame, workspace, settings, tallies, spectra, histogram)
    for tally in tallies
        PBASEX.reset!(tally.spectrum)
        fill!(tally.histogram, 0)
    end
    background = clipped_background!(workspace, frame)
    foreach_detection_parallel!(tallies, workspace, frame, settings; background)
    fill!(histogram, 0)
    for tally in tallies
        histogram .+= tally.histogram
    end
    return PBASEX.spectrum(spectra)
end

function read_flash_fit(args)
    amplitude, separation, passes, saturation, subpixels, warm_start = args
    # The Python sender converts HDF5 rows/columns to Julia's x/y order via the byte layout.
    columns = Int(read(stdin, UInt32))
    rows = Int(read(stdin, UInt32))
    profile = read!(stdin, Matrix{Float64}(undef, columns, rows))
    options = (min_amplitude=parse(Float64, amplitude), min_separation=parse(Float64, separation),
               passes=parse(Int, passes), saturation=parse(Float64, saturation), subpixels=parse(Int, subpixels))
    gradient_warm_start = parse(Bool, warm_start)
    if :gradient_warm_start in fieldnames(FlashFit)
        return FlashFit(profile; options..., gradient_warm_start=gradient_warm_start)
    end
    gradient_warm_start && error("Gradient warm start requires an HGCM.jl checkout with PR #10 (7526bd0).")
    return FlashFit(profile; options...)
end

function run_frames(args)
    ENDIAN_BOM == 0x04030201 || error("Live frames require a little-endian Julia host.")
    basis_file, side, bin_width, center_x, center_y, rotation, alpha, reg,
        threshold, min_area, overlap_area, merge_radius, tiles, quadrants, overlap_method, flash_args... = args
    side, bin_width = parse(Int, side), parse(Int, bin_width)
    flash_fit = overlap_method == "profile" ? read_flash_fit(flash_args) : nothing
    fit = let basis = BASISData(basis_file; make_images=false)
        PrecomputedCentroidSpectrum(basis, (side, side);
            center=(parse(Int, center_x), parse(Int, center_y)), rotation=parse(Int, rotation),
            alpha=parse(Float64, alpha), reg=parse(Float64, reg), quadrant_filter=parse.(Int, split(quadrants, ',')))
    end
    workers = Threads.nthreads()
    workspace = ParallelWorkspace(; workers, tiles=parse(Int, tiles))
    settings = Settings(threshold=parse(Float64, threshold), min_area=parse(Int, min_area),
                        overlap_area=parse(Int, overlap_area), merge_radius=parse(Float64, merge_radius),
                        overlap_method=Symbol(overlap_method), flash_fit=flash_fit)
    spectra = [CentroidSpectrumAccumulator(fit) for _ in 1:workers]
    frame = zeros(UInt16, side, side)
    histogram = zeros(UInt32, cld(side, bin_width), cld(side, bin_width))
    tallies = [FrameTally(spectrum, similar(histogram), bin_width) for spectrum in spectra]

    # Warm the worker before it advertises that a sender can submit a frame.
    initial = process_frame!(frame, workspace, settings, tallies, spectra, histogram)
    write(stdout, UInt32(length(initial.E)), initial.E)
    flush(stdout)
    while !eof(stdin)
        read!(stdin, frame)
        result = process_frame!(frame, workspace, settings, tallies, spectra, histogram)
        write(stdout, histogram, result.IE)
        flush(stdout)
    end
end

run_frames(ARGS[2:end])
