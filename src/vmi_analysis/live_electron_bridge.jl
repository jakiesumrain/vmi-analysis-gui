# This worker reserves stdout for little-endian binary frame results.
pushfirst!(LOAD_PATH, ARGS[1])
using HGCM: HGCM, Settings, FlashFit, ParallelWorkspace, clipped_background!, foreach_detection_parallel!
using PBASEX
using Mmap

struct FrameTally{T}
    spectrum::CentroidSpectrumAccumulator
    histogram::Matrix{UInt32}
    bin_width::Int
    quadrant_histogram::T
    regions::Matrix{Bool}
    center::Tuple{Int,Int}
end

function (tally::FrameTally)(hit)
    tally.spectrum(hit)
    column, row = floor(Int, hit.x), floor(Int, hit.y)
    x, y = cld(column, tally.bin_width), cld(row, tally.bin_width)
    tally.histogram[x, y] += 1
    if tally.quadrant_histogram !== nothing
        row_region = cmp(row, tally.center[2]) + 2
        col_region = cmp(column, tally.center[1]) + 2
        if tally.regions[row_region, col_region]
            tally.quadrant_histogram[x, y] += 1
        end
    end
    return nothing
end

function detector_regions(filter, rotation)
    upper_right, upper_left, lower_left, lower_right = isone.(filter)
    # The center row and column belong to every selected quadrant they touch.
    rotated = Bool[upper_left (upper_left | upper_right) upper_right;
                   (upper_left | lower_left) true (upper_right | lower_right);
                   lower_left (lower_left | lower_right) lower_right]
    return rotr90(rotated, rotation ÷ 90)
end

function process_frame!(frame, workspace, settings, tallies, spectra, histogram, quadrant_histogram, dark_frame=nothing)
    for tally in tallies
        PBASEX.reset!(tally.spectrum)
        fill!(tally.histogram, 0)
        if tally.quadrant_histogram !== nothing
            fill!(tally.quadrant_histogram, 0)
        end
    end
    background = isnothing(dark_frame) ? clipped_background!(workspace, frame) : dark_frame
    foreach_detection_parallel!(tallies, workspace, frame, settings; background)
    fill!(histogram, 0)
    for tally in tallies
        histogram .+= tally.histogram
    end
    if quadrant_histogram !== nothing
        fill!(quadrant_histogram, 0)
        for tally in tallies
            quadrant_histogram .+= tally.quadrant_histogram
        end
    end
    return PBASEX.spectrum(spectra)
end

function read_flash_fit(input, args)
    amplitude, separation, passes, saturation, subpixels, warm_start = args
    # The Python sender converts HDF5 rows/columns to Julia's x/y order via the byte layout.
    columns = Int(read(input, UInt32))
    rows = Int(read(input, UInt32))
    profile = read!(input, Matrix{Float64}(undef, columns, rows))
    options = (min_amplitude=parse(Float64, amplitude), min_separation=parse(Float64, separation),
               passes=parse(Int, passes), saturation=parse(Float64, saturation), subpixels=parse(Int, subpixels))
    fit_fields = fieldnames(FlashFit)
    if :early_seed_cutoff in fit_fields
        options = (; options..., early_seed_cutoff=true)
    end
    gradient_warm_start = parse(Bool, warm_start)
    if :gradient_warm_start in fit_fields
        return FlashFit(profile; options..., gradient_warm_start=gradient_warm_start)
    end
    gradient_warm_start && error("Gradient warm start requires an HGCM.jl checkout with PR #10 (7526bd0).")
    return FlashFit(profile; options...)
end

function run_frames(args)
    ENDIAN_BOM == 0x04030201 || error("Live frames require a little-endian Julia host.")
    calibration = startswith(last(args), "--calibration-fd=") ? split(pop!(args), "="; limit=2)[2] : nothing
    frame_fd = startswith(last(args), "--frame-fd=") ? split(pop!(args), "="; limit=2)[2] : nothing
    frame_name = startswith(last(args), "--frame-name=") ? split(pop!(args), "="; limit=2)[2] : nothing
    # Workbenches already running may still request the original reply format.
    report_quadrants = last(args) == "--quadrant-histograms"
    report_quadrants && pop!(args)
    use_dark_frame = last(args) == "--dark-frame"
    use_dark_frame && pop!(args)
    if use_dark_frame && !isdefined(HGCM, :CorrectedFrame)
        error("Dark frame subtraction requires an HGCM.jl checkout with PR #15 (2ce33e6).")
    end
    basis_file, side, bin_width, center_x, center_y, rotation, alpha, reg,
        threshold, min_area, overlap_area, merge_radius, tiles, quadrants, overlap_method, flash_args... = args
    side, bin_width = parse(Int, side), parse(Int, bin_width)
    center = (parse(Int, center_x), parse(Int, center_y))
    rotation = parse(Int, rotation)
    quadrant_filter = parse.(Int, split(quadrants, ','))
    function read_calibration(input)
        flash_fit = overlap_method == "profile" ? read_flash_fit(input, flash_args) : nothing
        dark_frame = use_dark_frame ? read!(input, Matrix{Float64}(undef, side, side)) : nothing
        return flash_fit, dark_frame
    end
    flash_fit, dark_frame = isnothing(calibration) ? read_calibration(stdin) :
                            open(read_calibration, "/proc/self/fd/" * calibration)
    fit = let basis = BASISData(basis_file; make_images=false)
        PrecomputedCentroidSpectrum(basis, (side, side);
            center, rotation, alpha=parse(Float64, alpha), reg=parse(Float64, reg), quadrant_filter)
    end
    workers = Threads.nthreads()
    workspace = ParallelWorkspace(; workers, tiles=parse(Int, tiles))
    settings = Settings(threshold=parse(Float64, threshold), min_area=parse(Int, min_area),
                        overlap_area=parse(Int, overlap_area), merge_radius=parse(Float64, merge_radius),
                        overlap_method=Symbol(overlap_method), flash_fit=flash_fit)
    spectra = [CentroidSpectrumAccumulator(fit) for _ in 1:workers]
    frame = zeros(UInt16, side, side)
    histogram = zeros(UInt32, cld(side, bin_width), cld(side, bin_width))
    quadrant_histogram = report_quadrants && !all(isone, quadrant_filter) ? similar(histogram) : nothing
    regions = detector_regions(quadrant_filter, rotation)
    tallies = [FrameTally(spectrum, similar(histogram), bin_width,
                quadrant_histogram === nothing ? nothing : similar(histogram), regions, center) for spectrum in spectra]

    # Warm the worker before it advertises that a sender can submit a frame.
    if side >= 64
        for y in 14:32:side-14, x in 14:32:side-14
            for dy in -5:5, dx in -5:5
                frame[x+dx,y+dy] = round(UInt16, 900*exp(-(dx^2+dy^2)/5)+500*exp(-((dx-3)^2+dy^2)/4))
            end
        end
    end
    initial = process_frame!(frame, workspace, settings, tallies, spectra, histogram, quadrant_histogram, dark_frame)
    write(stdout, UInt32(length(initial.E)), initial.E)
    flush(stdout)
    if frame_name !== nothing
        frame = Mmap.mmap(Mmap.Anonymous(frame_name, true, false), Matrix{UInt16}, (side, side), 0)
    elseif frame_fd !== nothing
        frame = open("/proc/self/fd/" * frame_fd, "r") do io
            Mmap.mmap(io, Matrix{UInt16}, (side, side); grow=false)
        end
    end
    while !eof(stdin)
        if frame_fd === nothing && frame_name === nothing
            read!(stdin, frame)
        else
            read(stdin, UInt8) == 1 || error("Invalid frame signal")
        end
        result = process_frame!(frame, workspace, settings, tallies, spectra, histogram, quadrant_histogram, dark_frame)
        write(stdout, histogram, result.IE)
        if quadrant_histogram !== nothing
            write(stdout, quadrant_histogram)
        end
        flush(stdout)
    end
end

run_frames(ARGS[2:end])
