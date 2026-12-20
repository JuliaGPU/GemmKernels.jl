# The three throughputs per SM and clock cycle that the cost model (model-order.jl, GPUInfo)
# uses, measured on this GPU instead of taken as an Ada SM's (256, 128 and 14):
#   tensor: FP16 multiply-adds with FP32 accumulation (WMMA 16x16x16, as our kernels' operators);
#   shared: bytes read from shared memory (conflict-free 32-bit loads);
#   global: bytes read from the L2 (16-byte loads that bypass the L1, ld.global.cg, from a buffer
#           that fits in the L2).
# Each kernel runs on all SMs at once with 2 blocks of 8 warps per SM; every block reads the SM's
# cycle counter at its start and end, and per SM the rate is its blocks' work over the span from
# the first start to the last end (the SM's own clock, whatever it ran at); the median over the
# SMs is printed, with the spread. Also the GPU's properties as the tuner's model_gpu() reads them.
#
#     julia --project=tuning tuning/gpu-throughputs.jl [out.txt]
#
# The last line, `GK_MODEL_THROUGHPUTS=tensor,shared,global`, is what the tuner takes (see
# model_gpu() in wmma-contraction.jl). About a minute.

using CUDA, Printf, Statistics
# (CUDA.jl 6 moved the core into CUDACore; 5.11 has it all in CUDA)
const CI = isdefined(CUDA, :CUDACore) ? getfield(CUDA, :CUDACore) : CUDA
const WMMA = isdefined(CUDA, :WMMA) ? CUDA.WMMA : CI.WMMA

@inline clock64() = Base.llvmcall("""
    %t = call i64 asm sideeffect "mov.u64 \$0, %clock64;", "=l"()
    ret i64 %t""", Int64, Tuple{})
@inline smid() = Base.llvmcall("""
    %s = call i32 asm sideeffect "mov.u32 \$0, %smid;", "=r"()
    ret i32 %s""", Int32, Tuple{})
# a 16-byte load that is cached in the L2 only
@inline ld_cg(p::UInt64) = Base.llvmcall("""
    %v = call { float, float, float, float } asm sideeffect "ld.global.cg.v4.f32 {\$0, \$1, \$2, \$3}, [\$4];", "=f,=f,=f,=f,l"(i64 %0)
    %a = extractvalue { float, float, float, float } %v, 0
    %b = extractvalue { float, float, float, float } %v, 1
    %c = extractvalue { float, float, float, float } %v, 2
    %d = extractvalue { float, float, float, float } %v, 3
    %r0 = insertvalue [4 x float] undef, float %a, 0
    %r1 = insertvalue [4 x float] %r0, float %b, 1
    %r2 = insertvalue [4 x float] %r1, float %c, 2
    %r3 = insertvalue [4 x float] %r2, float %d, 3
    ret [4 x float] %r3""", NTuple{4, Float32}, Tuple{UInt64}, p)

@inline function record!(times)
    if threadIdx().x == 1
        @inbounds times[1, blockIdx().x] = smid()
    end
    return
end

function tensor_kernel(a, b, out, times, iters)
    conf = WMMA.Config{16, 16, 16, Float32}
    af = WMMA.load_a(pointer(a), 16, WMMA.ColMajor, conf)
    bf = WMMA.load_b(pointer(b), 16, WMMA.ColMajor, conf)
    c1 = WMMA.fill_c(0f0, conf); c2 = WMMA.fill_c(1f0, conf); c3 = WMMA.fill_c(2f0, conf); c4 = WMMA.fill_c(3f0, conf)
    sync_threads()
    t0 = clock64()
    for _ in 1:iters
        c1 = WMMA.mma(af, bf, c1, conf)
        c2 = WMMA.mma(af, bf, c2, conf)
        c3 = WMMA.mma(af, bf, c3, conf)
        c4 = WMMA.mma(af, bf, c4, conf)
    end
    s = sum(c1.x) + sum(c2.x) + sum(c3.x) + sum(c4.x)
    @inbounds out[(blockIdx().x - 1) * blockDim().x + threadIdx().x] = s
    sync_threads()
    t1 = clock64()
    record!(times)
    if threadIdx().x == 1
        @inbounds times[2, blockIdx().x] = t0; @inbounds times[3, blockIdx().x] = t1
    end
    return
end

const SHARED_N = 4096
function shared_kernel(out, times, iters)
    s = CuStaticSharedArray(Float32, SHARED_N)
    tid = threadIdx().x
    for j in tid:blockDim().x:SHARED_N
        @inbounds s[j] = j
    end
    sync_threads()
    a1 = a2 = a3 = a4 = a5 = a6 = a7 = a8 = 0f0
    t0 = clock64()
    for i in 0:iters-1
        # (each warp reads 32 consecutive words: no bank conflicts; the base moves every iteration)
        base = ((i * 256 + tid - 1) & (SHARED_N ÷ 2 - 1)) + 1
        @inbounds begin
            a1 += s[base]; a2 += s[base + 64]; a3 += s[base + 128]; a4 += s[base + 192]
            a5 += s[base + 256]; a6 += s[base + 320]; a7 += s[base + 384]; a8 += s[base + 448]
        end
    end
    @inbounds out[(blockIdx().x - 1) * blockDim().x + tid] = a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8
    sync_threads()
    t1 = clock64()
    record!(times)
    if tid == 1
        @inbounds times[2, blockIdx().x] = t0; @inbounds times[3, blockIdx().x] = t1
    end
    return
end

function global_kernel(buf, out, times, passes, n)
    g = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    total = gridDim().x * blockDim().x
    base = reinterpret(UInt64, pointer(buf))
    a1 = a2 = a3 = a4 = 0f0
    sync_threads()
    t0 = clock64()
    for p in 0:passes-1
        # (the grid reads consecutive 16-byte elements; each pass a window further, wrapping
        # around the buffer)
        i1 = (g - 1 + p * total) % n
        i2 = (i1 + total ÷ 2) % n
        v = ld_cg(base + UInt64(16 * i1)); w = ld_cg(base + UInt64(16 * i2))
        a1 += v[1] + w[1]; a2 += v[2] + w[2]; a3 += v[3] + w[3]; a4 += v[4] + w[4]
    end
    @inbounds out[g] = a1 + a2 + a3 + a4
    sync_threads()
    t1 = clock64()
    record!(times)
    if threadIdx().x == 1
        @inbounds times[2, blockIdx().x] = t0; @inbounds times[3, blockIdx().x] = t1
    end
    return
end

# per SM: the work of its blocks over the span of their counters
function rates(times, work_per_block)
    t = Array(times)
    spans = Dict{Int, Tuple{Int64, Int64, Int}}()
    for b in axes(t, 2)
        sm = Int(t[1, b]); t0 = t[2, b]; t1 = t[3, b]
        s = get(spans, sm, (typemax(Int64), typemin(Int64), 0))
        spans[sm] = (min(s[1], t0), max(s[2], t1), s[3] + 1)
    end
    [n * work_per_block / (t1 - t0) for (t0, t1, n) in values(spans)]
end
summary(r) = @sprintf("median %.1f (%.1f-%.1f over %d SMs)", median(r), minimum(r), maximum(r), length(r))

dev = device()
attr(a) = CI.attribute(dev, a)
const SMS = attr(CI.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
const BLOCKS = 2 * SMS
const THREADS = 256
out_lines = String[]
say(s) = (println(s); push!(out_lines, s))
say("device: $(CUDA.name(dev)), capability $(capability(dev)), $SMS SMs; max SM clock $(attr(CI.DEVICE_ATTRIBUTE_CLOCK_RATE) ÷ 1000) MHz; " *
    "L2 $(attr(CI.DEVICE_ATTRIBUTE_L2_CACHE_SIZE) ÷ 2^20) MiB; shared memory per SM $(attr(CI.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)), " *
    "per block (opt-in) $(attr(CI.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)); registers per SM " *
    "$(attr(CI.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)); max threads per SM $(attr(CI.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)), " *
    "max blocks per SM $(attr(CI.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR))")
out = CUDA.zeros(Float32, BLOCKS * THREADS)
times = CUDA.zeros(Int64, 3, BLOCKS)

# tensor cores
a = CUDA.rand(Float16, 16, 16); b = CUDA.rand(Float16, 16, 16)
iters = 4000
@cuda threads = THREADS blocks = BLOCKS tensor_kernel(a, b, out, times, 10); synchronize()
@cuda threads = THREADS blocks = BLOCKS tensor_kernel(a, b, out, times, iters); synchronize()
rt = rates(times, iters * 4 * 16^3 * (THREADS ÷ 32))
say("tensor (FP16 multiply-adds with FP32 accumulation per SM and cycle): " * summary(rt))

# shared memory
iters = 20000
@cuda threads = THREADS blocks = BLOCKS shared_kernel(out, times, 10); synchronize()
@cuda threads = THREADS blocks = BLOCKS shared_kernel(out, times, iters); synchronize()
rs = rates(times, iters * 8 * 4 * THREADS)
say("shared (bytes per SM and cycle): " * summary(rs))

# the L2
l2 = attr(CI.DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
n = (min(l2 ÷ 2, 8 * 2^20) ÷ 16 ÷ (BLOCKS * THREADS)) * BLOCKS * THREADS
buf = CUDA.rand(Float32, 4 * n)
passes = 2000
@cuda threads = THREADS blocks = BLOCKS global_kernel(buf, out, times, 10, n); synchronize()
@cuda threads = THREADS blocks = BLOCKS global_kernel(buf, out, times, passes, n); synchronize()
rg = rates(times, passes * 2 * 16 * THREADS)
say("global (bytes from the L2 per SM and cycle; a buffer of $(16 * n ÷ 2^20) MiB): " * summary(rg))

say(@sprintf("GK_MODEL_THROUGHPUTS=%.0f,%.0f,%.1f", median(rt), median(rs), median(rg)))
length(ARGS) >= 1 && write(ARGS[1], join(out_lines, '\n') * '\n')
