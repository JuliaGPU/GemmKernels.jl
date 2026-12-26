# Times count only at the GPU's normal clock (24 December 2026). On an A100 whose clock is 1275 MHz in
# 99% of the measurements, it jumps to 1410 MHz for a moment in the others; a kernel timed then looks
# up to 10% faster, and as the fastest time counts, those moments won: after p249's sweep, the best
# kernel of 12 of 26 TCs had been timed at the high clock, and refinement had gone on from it. So a
# measurement counts if the SM clock read right after it is within GK_CLOCK_TOLERANCE (default
# 0.02, i.e. 2%; 0: every one counts, as before) of the normal clock: GK_NORMAL_CLOCK (MHz), or else
# the median of this process's last 101 readings (if there are 5). Otherwise the same is measured again, at
# most GK_CLOCK_ATTEMPTS (default 8) times in all; if the clock is still another one, the last time counts:
# as it is if the clock was lower, scaled to the normal clock if it was higher (so that it does not win for
# its clock). Without GK_NORMAL_CLOCK, a clock that changes for good becomes the normal one, as the
# rejected readings count for the median. Best given where the clocks cannot be locked and it is known.
const CLOCK_TOLERANCE = parse(Float64, get(ENV, "GK_CLOCK_TOLERANCE", "0.02"))
const CLOCK_ATTEMPTS = parse(Int, get(ENV, "GK_CLOCK_ATTEMPTS", "8"))
const FIXED_CLOCK = parse(Float64, get(ENV, "GK_NORMAL_CLOCK", "NaN"))
const CLOCK_READINGS = Float64[]        # this process's last ones
const CLOCK_REPEATS = Ref(0)            # measurements repeated by this process, for the logs
const CLOCK_GIVEN_UP = Ref(0)           # and those that never got the normal clock

function note_clock(c)
    isnan(c) && return c
    push!(CLOCK_READINGS, c)
    length(CLOCK_READINGS) > 101 && popfirst!(CLOCK_READINGS)
    return c
end
function normal_clock()
    isnan(FIXED_CLOCK) || return FIXED_CLOCK
    length(CLOCK_READINGS) < 5 && return NaN
    return sort(CLOCK_READINGS)[cld(length(CLOCK_READINGS), 2)]
end
clock_is_off(c, normal = normal_clock()) = CLOCK_TOLERANCE > 0 && !isnan(c) && !isnan(normal) && abs(c - normal) > CLOCK_TOLERANCE * normal

# What never gets the normal clock (`who`: a kernel, e.g. one that runs at the power cap): measured once
# each time from then on. And if CLOCK_STRANGERS different ones in a row never got it, the normal
# clock given is probably not this GPU's: a warning, and 2 attempts until something gets it again.
const CLOCK_NEVER = Set{UInt}()
const CLOCK_IN_A_ROW = Ref(0)
const CLOCK_STRANGERS = 20
function clock_attempts(who)
    who !== nothing && hash(who) in CLOCK_NEVER && return 1
    return CLOCK_IN_A_ROW[] >= CLOCK_STRANGERS ? min(2, CLOCK_ATTEMPTS) : CLOCK_ATTEMPTS
end
# `measure()` returns a time and the clock after it; `again()` comes before every repetition
function at_normal_clock(measure; again = () -> nothing, who = nothing)
    attempts = max(clock_attempts(who), 1)
    for attempt in 1:attempts
        t, c = measure()
        note_clock(c)
        if !clock_is_off(c)
            CLOCK_IN_A_ROW[] = 0
            return t, c
        end
        if attempt == attempts
            if attempts > 1
                CLOCK_GIVEN_UP[] += 1
                who === nothing || push!(CLOCK_NEVER, hash(who))
                (CLOCK_IN_A_ROW[] += 1) == CLOCK_STRANGERS &&
                    @warn "The last $CLOCK_STRANGERS kernels never ran at the normal SM clock of $(normal_clock()) MHz (now $c MHz): is GK_NORMAL_CLOCK right for this GPU?"
            end
            # a lower clock (e.g. at the power cap): the time it really takes; a higher one: scaled
            return (c > normal_clock() ? t * c / normal_clock() : t), c
        end
        CLOCK_REPEATS[] += 1
        again()
    end
end
