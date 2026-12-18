# Runs the tests added by the fix and prototype branches with the standard Test library,
# without XUnit (which does not work on Julia 1.13 and later), e.g.
#
#     julia --project=tuning test/run-new-tests.jl
#     julia --project=tuning test/run-new-tests.jl async-copy.jl
#
# With GK_TEST_JOBS=n (n > 1) and several files, the files run in up to n Julia processes at
# once, each file on its own (their output one file after the other, once all are done; the exit
# status is 1 if any of them failed). Compiling the kernels takes most of the time and runs on one
# CPU core per process; the GPU work of the tests is small.
const TEST_FILES = isempty(ARGS) ? ["cta-swizzle.jl", "gett-layout.jl", "async-copy.jl",
                                    "contraction.jl", "contraction-configs.jl"] : ARGS
const TEST_JOBS = parse(Int, get(ENV, "GK_TEST_JOBS", "1"))
if TEST_JOBS > 1 && length(TEST_FILES) > 1
    julia = Base.julia_cmd()
    project = Base.active_project()
    logs = [tempname() for _ in TEST_FILES]
    ok = fill(false, length(TEST_FILES))
    sem = Base.Semaphore(TEST_JOBS)
    t = @elapsed @sync for (i, f) in enumerate(TEST_FILES)
        @async Base.acquire(sem) do
            cmd = addenv(`$julia --project=$project $(@__FILE__) $f`, "GK_TEST_JOBS" => "1")
            ok[i] = success(pipeline(cmd; stdout = logs[i], stderr = logs[i]))
        end
    end
    for (i, f) in enumerate(TEST_FILES)
        println("==== $f: ", ok[i] ? "passed" : "FAILED")
        print(read(logs[i], String)); rm(logs[i]; force = true)
    end
    println("==== $(count(ok)) of $(length(TEST_FILES)) files passed, $(TEST_JOBS) at once, in $(round(t / 60; digits = 1)) minutes")
    exit(all(ok) ? 0 : 1)
end

using Test, CUDA, GemmKernels

# XUnit's @testcase takes the same arguments as Test.@testset
macro testcase(args...)
    esc(Expr(:macrocall, GlobalRef(Test, Symbol("@testset")), __source__, args...))
end

files = TEST_FILES
@testset "GemmKernels (new tests)" begin
    for f in files
        include(joinpath(@__DIR__, f))
    end
end
