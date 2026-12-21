# Dump the PTX and SASS of the GEMM kernels of some configurations, as this machine's toolchain
# compiles them (9 December 2026: whether the loops of the kernels are unrolled).
#
#   julia --project=tuning tuning/dump-kernels.jl CONFIGS.arrow TC[,TC...] OUTDIR
#
# Per TC, its fastest configuration in CONFIGS (a sweep's configs.arrow); with GK_DUMP_BK
# (e.g. "16,32,64") that configuration with each of those BLOCK_K, and with GK_DUMP_KERNELS each
# of those kernels instead of its own. A TC beyond the TCCG ones takes its configurations from its
# "source" in GK_SUITE (e.g. tuning/bk-suite.jl's GEMMs), with that entry's "layout". Writes
# <label>.ptx, <label>.sass and <label>.ptxas (ptxas's report: registers, spills) per kernel,
# compiled for this machine's GPU. Uses the GPU only to allocate the operands.

using CUDA, GemmKernels, DataFrames, JSON
import Arrow
const GPUCompiler = GemmKernels.CUDA_INTERNALS.GPUCompiler
include(joinpath(@__DIR__, "wmma-contraction.jl"))

const CONFIGS, TCS, OUT = ARGS[1], parse.(Int, split(ARGS[2], ',')), mkpath(ARGS[3])
const BKS = parse.(Int, split(get(ENV, "GK_DUMP_BK", ""), ','; keepempty = false))
const KERNELS = String.(split(get(ENV, "GK_DUMP_KERNELS", ""), ','; keepempty = false))

# ptxas and nvdisasm of the CUDA toolkit CUDA.jl uses
function cuda_tool(name)
    for m in (:CUDA_Compiler, :CUDA_Compiler_jll, :CUDA_SDK_jll)
        isdefined(CUDA, m) || continue
        mod = getfield(CUDA, m)
        isdefined(mod, Symbol(name)) && return getfield(mod, Symbol(name))()
    end
    p = Sys.which(name)
    p === nothing && error("$name not found")
    return p
end
const PTXAS, NVDISASM = cuda_tool("ptxas"), cuda_tool("nvdisasm")
const CAP = capability(device())
GemmKernels.OVERRIDE_cap[] = CAP
const ARCH = "sm_$(CAP.major)$(CAP.minor)"

const SUITE = haskey(ENV, "GK_SUITE") ? JSON.parsefile(ENV["GK_SUITE"]) : nothing
source_entry(tc) = (SUITE !== nothing && tc <= length(SUITE) && haskey(SUITE[tc], "source")) ? SUITE[tc] : nothing

# a command's output and errors together
function run_log(cmd)
    out = Pipe()
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out); wait = false)
    close(out.in)
    log = read(out, String)
    wait(proc)
    return log
end

function dump_job(label, job)
    asm = GPUCompiler.JuliaContext() do ctx
        first(GPUCompiler.compile(:asm, job))
    end
    prefix = joinpath(OUT, label)
    write("$prefix.ptx", asm)
    log = run_log(`$PTXAS --verbose --gpu-name $ARCH --output-file $prefix.cubin $prefix.ptx`)
    write("$prefix.ptxas", log)
    write("$prefix.sass", read(`$NVDISASM -c $prefix.cubin`, String))
    rm("$prefix.cubin"; force = true)
    regs = match(r"Used (\d+) registers", log)
    spill = match(r"(\d+) bytes spill stores", log)
    println("$label: $(regs === nothing ? "?" : regs[1]) registers, $(spill === nothing ? "?" : spill[1]) bytes spilled")
end

function main()
    configs = DataFrame(Arrow.Table(CONFIGS))
    delete!(ENV, "GK_PROBLEMS")
    problems = generate_problems()
    for tc in TCS
        problem = problems[tc]
        entry = source_entry(tc)
        sel = filter(:name => ==(entry === nothing ? problem.name : problems[entry["source"]].name), configs)
        "status" in names(sel) && (sel = filter(:status => ==("success"), sel))
        nrow(sel) == 0 && (println("TC$tc: no configurations"); continue)
        thesis = NamedTuple(sel[argmin(sel.time), :])
        if entry !== nothing
            # (PERM_M, PERM_N, PERM_K and, since 11 December 2026, the column-major choices and PERMUTE)
            thesis = merge(thesis, (; (Symbol(k) => (v isa AbstractVector ? Int.(v) : v) for (k, v) in entry["layout"])...))
        end
        rows = Any[]
        for bk in (isempty(BKS) ? [thesis.BLOCK_K] : BKS), k in (isempty(KERNELS) ? [String(thesis.kernel_str)] : KERNELS)
            push!(rows, (; label = "tc$(tc)-bk$(bk)-$(k)", row = merge(thesis, (; BLOCK_K = bk, kernel_str = k))))
        end
        data = allocate_data(problem)
        for (; label, row) in rows
            GemmKernels.KERNEL_CACHE_DIR[] = mktempdir()   # compile, never load
            jobs = []
            try
                # (GPUCompiler 2, for CUDA.jl 6: the hook is installed for a block)
                if isdefined(GPUCompiler, :with_compile_hook)
                    GPUCompiler.with_compile_hook(job -> push!(jobs, job)) do
                        prepare(problem, data...; create_params(row)...)
                    end
                else
                    GPUCompiler.compile_hook[] = job -> push!(jobs, job)
                    prepare(problem, data...; create_params(row)...)
                end
            catch err
                println("$label: ", first(sprint(showerror, err), 160))
            finally
                isdefined(GPUCompiler, :with_compile_hook) || (GPUCompiler.compile_hook[] = nothing)
                GemmKernels.Tensors.OVERRIDE_do_override = false
            end
            gemm = unique(j -> hash(j), filter(j -> occursin("atmul", string(j.source.specTypes)), jobs))
            isempty(gemm) && continue
            dump_job(label, first(gemm))
        end
        foreach(x -> x isa CuArray && CUDA.unsafe_free!(x), data)
    end
end

main()
