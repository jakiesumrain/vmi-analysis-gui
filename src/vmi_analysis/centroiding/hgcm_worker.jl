# Raw UInt16 frames and numeric spot records use little-endian detector order.
using HGCM

function read_flash_fit(args)
    amplitude, separation, passes, saturation, subpixels, warm_start, split_gain = args
    width, height = Int(read(stdin, UInt32)), Int(read(stdin, UInt32))
    profile = read!(stdin, Matrix{Float64}(undef, width, height))
    options = (min_amplitude=parse(Float64, amplitude), min_separation=parse(Float64, separation),
               passes=parse(Int, passes), saturation=parse(Float64, saturation), subpixels=parse(Int, subpixels))
    split_min_rms_gain = parse(Float64, split_gain)
    gradient_warm_start = parse(Bool, warm_start)
    if isfinite(split_min_rms_gain)
        :split_min_rms_gain in fieldnames(FlashFit) ||
            error("The one-versus-two profile fit requires an HGCM.jl checkout with split_min_rms_gain (f7fbacf or newer).")
        options = (; options..., split_min_rms_gain)
    end
    if :gradient_warm_start in fieldnames(FlashFit)
        return FlashFit(profile; options..., gradient_warm_start=gradient_warm_start)
    end
    gradient_warm_start && error("Gradient warm start requires an HGCM.jl checkout with PR #10 (7526bd0).")
    return FlashFit(profile; options...)
end

function main(args)
    ENDIAN_BOM == 0x04030201 || error("HGCM requires a little-endian Julia host.")
    columns, rows = parse.(Int, args[1:2])
    threshold, merge_radius = parse.(Float64, args[[3, 6]])
    min_area, overlap_area, tiles = parse.(Int, args[[4, 5, 7]])
    method, background_mode = Symbol.(args[8:9])
    has_profile = method === :profile
    fit = has_profile ? read_flash_fit(args[10:16]) : nothing
    recovery_start = has_profile ? 17 : 10
    recovery = if length(args) >= recovery_start
        isdefined(HGCM, :CentralRecovery) ||
            error("Central flash recovery requires HGCM.jl PR #16 or newer.")
        x, y, radius = parse.(Float64, args[recovery_start:end])
        HGCM.CentralRecovery(; center=(x, y), radius)
    else
        nothing
    end
    dark = if background_mode === :dark
        isdefined(HGCM, :CorrectedFrame) || error("Dark subtraction requires HGCM.jl PR #15 or newer.")
        read!(stdin, Matrix{Float64}(undef, columns, rows))
    else
        nothing
    end
    settings = Settings(; threshold, min_area, overlap_area, merge_radius, overlap_method=method, flash_fit=fit)
    workspace = ParallelWorkspace(; tiles)
    recovery_workspace = recovery === nothing ? nothing : Workspace(; labeling=:tiled, tiles)
    buffers = [Detection[] for _ in 1:(recovery === nothing ? length(workspace.workers) : 1)]
    emitters = [hit -> push!(buffer, hit) for buffer in buffers]
    frame = Matrix{UInt16}(undef, columns, rows)
    reply = Float64[]
    write(stdout, UInt8(1))
    flush(stdout)

    while !eof(stdin)
        read!(stdin, frame)
        background = if dark !== nothing
            dark
        elseif background_mode === :median
            clipped_background!(workspace, frame)
        else
            0.0
        end
        if recovery === nothing
            foreach(empty!, buffers)
            foreach_detection_parallel!(emitters, workspace, frame, settings; background)
        else
            centroid!(only(buffers), recovery_workspace, frame, settings; background, central_recovery=recovery)
        end
        n_hits = sum(length, buffers)
        resize!(reply, 5n_hits)
        offset = 0
        for buffer in buffers, hit in buffer
            kind = hit.method === :moment ? 0 : hit.method === :gradient ? 1 : 2
            reply[offset + 1] = hit.x
            reply[offset + 2] = hit.y
            reply[offset + 3] = hit.weight
            reply[offset + 4] = hit.area
            reply[offset + 5] = kind
            offset += 5
        end
        write(stdout, background isa Real ? Float64(background) : 0.0, UInt32(n_hits), reply)
        flush(stdout)
    end
end

main(ARGS)
