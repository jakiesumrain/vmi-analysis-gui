using PBASEX

checkpoint, basis, output, alpha, rotation, reg, quadrants, window_file = ARGS
windows = [Tuple(parse.(Float64, split(line))) for line in eachline(window_file)]
result = pbasex_shot_yields(checkpoint; basis, windows, alpha=parse(Float64, alpha),
    rotation=parse(Int, rotation), reg=parse(Float64, reg),
    quadrant_filter=parse.(Int, split(quadrants, ',')), project_shots=true)
open(output, "w") do io
    for (s, id) in enumerate(result.shot_ids)
        println(io, join((id, result.yields[s, :]...), ','))
    end
end
