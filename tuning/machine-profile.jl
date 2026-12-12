# Machine profiles (11 December 2026): per GPU, which of phase 3's options are worth trying,
# learnt from a training run (phase 3 with all of them, GK_PHASE3_LOG, and
# tuning/phase3opts.py's summary). A profile is a set of the tuner's environment variables:
#
#     GK_MACHINE_PROFILE=auto    the section of tuning/machine-profiles.txt for this GPU
#     GK_MACHINE_PROFILE=<file>  the section of that file for this GPU
#     GK_MACHINE_PROFILE=none    (or unset, the default) none
#
# A variable that is already set wins over the profile's. machine-profiles.txt has a section per
# GPU, named as CUDA.name gives it ([NVIDIA GeForce RTX 4070]), with lines VARIABLE = value;
# # starts a comment. Each process that loads wmma-contraction.jl applies it, before the
# variables are read; the processes it starts inherit them.

const MACHINE_PROFILES = joinpath(@__DIR__, "machine-profiles.txt")

# this process's GPU, as the profiles name it (GK_GPU_NAME where CUDA cannot tell)
function profile_gpu_name()
    haskey(ENV, "GK_GPU_NAME") && return ENV["GK_GPU_NAME"]
    try
        return CUDA.name(CUDA.device())
    catch
        return ""
    end
end

# the settings of a profile for a GPU: a Dict of variables to values (empty if none)
function machine_profile(source::AbstractString = get(ENV, "GK_MACHINE_PROFILE", "none"),
                         gpu::AbstractString = profile_gpu_name())
    settings = Dict{String, String}()
    source in ("", "none") && return settings
    file = source == "auto" ? MACHINE_PROFILES : source
    isfile(file) || error("GK_MACHINE_PROFILE: no file $file")
    section = nothing
    for line in eachline(file)
        line = strip(first(split(line, '#'; limit = 2)))
        isempty(line) && continue
        if startswith(line, '[') && endswith(line, ']')
            section = strip(line[2:end-1])
        elseif section == gpu
            k, v = strip.(split(line, '='; limit = 2))
            settings[k] = v
        end
    end
    return settings
end

# apply a profile: its variables that are not set yet
function apply_machine_profile!()
    source = get(ENV, "GK_MACHINE_PROFILE", "none")
    source in ("", "none") && return
    gpu = profile_gpu_name()
    settings = machine_profile(source, gpu)
    isempty(settings) && @warn "GK_MACHINE_PROFILE=$source: no profile for $(repr(gpu))"
    applied = String[]
    for (k, v) in sort!(collect(settings))
        haskey(ENV, k) && continue
        ENV[k] = v
        push!(applied, "$k=$v")
    end
    # (said once, by the process that is not a worker of another)
    isempty(get(ENV, "GEMMKERNELS_WORKER_TAG", "")) && !isempty(applied) &&
        println("Machine profile for $gpu ($source): ", join(applied, " "))
    return
end

# whether a profile allows a phase 3 variant (its SHARED, DIRECT and MAXREGS, as the
# configuration of the variant has them): its values of the options, the defaults where it
# says nothing (default, off, none) (for tune.jl's GK_PHASE3_CONFIRM)
function profile_allows(settings::Dict, config)
    get_(k, default) = get(settings, k, default)
    shared = get_("GK_SHARED_PADDING", "default")
    allowed_shared = shared == "tunable" ?
        union([get_("GK_SHARED_PADDING_SWEEP", "default")], split(get_("GK_SHARED_PADDING_TUNE", "default,swizzle"), ',')) :
        [shared]
    direct = get_("GK_DIRECT_POINTERS", "off")
    direct = direct == "1" ? "on" : direct == "0" ? "off" : direct
    allowed_direct = direct == "tunable" ? ["off", "on"] : [direct]
    caps = filter(!isempty, strip.(split(get_("GK_MAXREGS_TUNE", ""), ',')))
    kernels = filter(!isempty, strip.(split(get_("GK_MAXREGS_KERNELS", ""), ',')))
    r = maxregs_of(config)
    cap_ok = r === nothing || (string(r) in caps &&
                              (isempty(kernels) || any(k -> startswith(config.kernel_str, k), kernels)))
    return effective_shared(config) in allowed_shared && effective_direct(config) in allowed_direct && cap_ok
end
