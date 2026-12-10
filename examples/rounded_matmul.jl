using CUDA, GemmKernels

# Verified matrix product enclosure (in the style of Rump–Oishi's MMul4), running
# entirely on the GPU through GemmKernels' directed-rounding FPU kernels.
#
# Given A, B ∈ Float64ⁿˣⁿ, we compute the floating-point GEMM twice — once
# rounded toward +∞ and once toward −∞ — to bracket the true product
# elementwise. Midpoint mC = (C1+C2)/2 and radius rC = mC - C1 then enclose
# A*B in the matrix ball (mC, rC).
#
# Requires a CUDA.jl version that exposes the PTX directed-rounding scalar
# intrinsics (CUDA.fma_rm / fma_rp / fma_rn / fma_rz). With a CUDA.jl that also has
# rounded Float64 WMMA (JuliaGPU/CUDA.jl#3143) the same enclosure is computed a second
# time with `Operator.WMMAOpRounded`.

function rounded_gemm!(D::CuMatrix{T}, A::CuMatrix{T}, B::CuMatrix{T},
                       R::RoundingMode; tensorcore::Bool = false) where {T<:Union{Float32,Float64}}
    M, K = size(A)
    K2, N = size(B)
    @assert K == K2 && size(D) == (M, N)

    block_shape = (M = 64, N = 64, K = 32)
    @assert M % block_shape.M == 0
    @assert N % block_shape.N == 0
    @assert K % block_shape.K == 0

    conf = GemmKernels.get_config(;
        gemm_shape = (; M, N, K), block_shape,
        # tensorcore: Float64 only, see Operator.WMMAOpRounded
        operator = tensorcore ? Operator.WMMAOpRounded{8, 8, 4, T, T, R} :
                                Operator.FPUOpRounded{8, 16, 2, 4, 8, 1, T, T, R},

        global_a_layout = Layout.UnsafeAlignedColMajor{T},
        global_b_layout = Layout.UnsafeAlignedColMajor{T},
        global_c_layout = Layout.Zero{T},
        global_d_layout = Layout.UnsafeAlignedColMajor{T},

        # FPU has no load_c for Layout.Zero — keep shared C/D as concrete layouts.
        shared_c_layout = Layout.UnsafeAlignedColMajor{T},
        shared_d_layout = Layout.UnsafeAlignedColMajor{T},

        is_a_col_major = true,
        is_b_col_major = true,
    )
    GemmKernels.matmul(conf, A, B, D, D; kernel = Kernel.matmul_pipelined)
    return D
end

# MMul4 for AbstractMatrix × AbstractMatrix (no input radius). Mirrors
# MMul4 from BallArithmetic.jl (no input radius): two rounded GEMMs
# bracket the product, then mid/rad are formed in RoundUp.
function mmul4_gpu(A::CuMatrix{T}, B::CuMatrix{T}; tensorcore::Bool = false) where {T<:Union{Float32,Float64}}
    M = size(A, 1); N = size(B, 2)
    C1 = CuArray{T}(undef, M, N)
    C2 = CuArray{T}(undef, M, N)
    rounded_gemm!(C2, A, B, RoundUp; tensorcore)
    rounded_gemm!(C1, A, B, RoundDown; tensorcore)

    half = T(0.5)
    # Write the broadcasts in place: the allocating form fails GPU broadcast type inference.
    mC = similar(C1)
    rC = similar(C1)
    mC .= CUDA.mul_rp.(CUDA.add_rp.(C1, C2), half)
    rC .= CUDA.sub_rp.(mC, C1)
    return mC, rC
end

function main(N::Int = 128; tensorcore::Bool = false)
    T = Float64
    A_cpu = rand(T, N, N)
    B_cpu = rand(T, N, N)
    mC, rC = Array.(mmul4_gpu(CuArray(A_cpu), CuArray(B_cpu); tensorcore))
    @assert all(rC .>= 0) "negative radius detected on GPU"

    # Check the enclosure against the exact product (BigFloat).
    exact = setprecision(BigFloat, 512) do
        BigFloat.(A_cpu) * BigFloat.(B_cpu)
    end
    lo = BigFloat.(mC) .- BigFloat.(rC)
    hi = BigFloat.(mC) .+ BigFloat.(rC)
    @assert all(lo .<= exact .<= hi) "enclosure does not contain the exact product"

    println(tensorcore ? "WMMA" : "FPU", ", N = $N: enclosure contains the exact product; max radius = ",
            maximum(rC), ", mean radius = ", sum(rC) / length(rC))
    return nothing
end

if !isinteractive()
    main()
    if GemmKernels.Operator.HAS_ROUNDED_WMMA && CUDA.capability(CUDA.device()) >= v"8.0"
        main(tensorcore = true)
    end
end
