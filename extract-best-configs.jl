#!/usr/bin/env julia

using DataFrames
using Serialization

function main()
    df = open("tuning/best-configs.bin") do io
        deserialize(io)
    end

    # baseline_times: cuTENSOR with GETT forced; baseline_own_times: cuTENSOR with its own
    # choice of algorithm (only in results of tune.jl from 30 November 2026 on)
    own = hasproperty(df, :baseline_own_times)
    println("gemmkernels_times,baseline_times", own ? ",baseline_own_times" : "")
    for (i, row) in enumerate(eachrow(df))
        println("$(join(row.gemmkernels_times, ";")),$(join(row.baseline_times,";"))",
                own ? ",$(join(row.baseline_own_times, ";"))" : "")
    end
end

isinteractive() || main()
