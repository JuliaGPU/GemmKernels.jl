#!/usr/bin/env bash
set -Eeuo pipefail

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd $DIR

GPU_ID=0
GPU_CLOCK=-1
MEM_CLOCK=-1
UNPRIVILEGED=0
SUDO_CLOCKS=0
DISABLE_SYSTEMD=0
PERPETUAL=0

usage()
{
    cat <<EOF >&2
Usage: $0 [OPTIONS]

Tune WMMA Parameters.

Options:
-h, --help                 Show this help.
-i id                      Specify which GPU to target.
-gc, --gpu-clock speed     Change the frequency the GPU core clock is locked to
                           before benchmarking, in MHz (default the max frequency).
-mc, --memory-clock speed  Change the frequency the GPU memory clock is locked to
                           before benchmarking, in MHz (default the max frequency).
-u, --unprivileged         Skip the setup.sh script, which requires root privileges.
-s, --sudo-clocks          Instead of setup.sh, lock the clocks with sudo nvidia-smi
                           commands, and reset them when this script exits (also
                           when the sweep fails or is interrupted). For an account
                           that sudo allows only those commands, e.g. with this
                           line in /etc/sudoers.d/ (use the GPU id and clocks that
                           -i/-gc/-mc give, by default the maximum ones; sudo
                           only accepts the commands exactly as written there):
                             <user> ALL=(root) NOPASSWD: /usr/bin/nvidia-smi -i 0 -pm 1, /usr/bin/nvidia-smi -i 0 --lock-gpu-clocks=3105, /usr/bin/nvidia-smi -i 0 --lock-memory-clocks=9501, /usr/bin/nvidia-smi -i 0 --reset-gpu-clocks, /usr/bin/nvidia-smi -i 0 --reset-memory-clocks
                           Without a lock on the GPU clock, it stops; a memory clock
                           that cannot be locked (not every GPU supports it) only
                           gives a warning.
--no-systemd               Do not use systemd.
-p, --perpetual            Restart sweep when it is finished.
EOF
}

positional=()
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            usage; exit 0
            ;;
        -i)
            shift
            GPU_ID=$1
            shift
            ;;
        -gc|--gpu-clock)
            shift
            GPU_CLOCK=$1
            shift
            ;;
        -mc|--memory-clock)
            shift
            MEM_CLOCK=$1
            shift
            ;;
        -u|--unprivileged)
            shift
            UNPRIVILEGED=1
            ;;
        -s|--sudo-clocks)
            shift
            SUDO_CLOCKS=1
            ;;
        --no-systemd)
            shift
            DISABLE_SYSTEMD=1
            ;;
        -p|--perpetual)
            shift
            PERPETUAL=1
            ;;
        -*)
            echo "Unknown command-line option '$1'."
            echo "Try '$0 --help' for more information."
            exit 1
            ;;
        *)
            positional+=("$1")
            shift
            ;;
    esac
done
set -- "${positional[@]}"

if [[ $# -ne 0 ]]; then
    echo "Expected 0 positional arguments, but got $#."
    echo "Try '$0 --help' for more information."
    exit 1
fi

# set-up GPUs
if [[ "$SUDO_CLOCKS" == "1" ]]; then
    # as setup.sh, with the clocks chosen and checked without root (reading nvidia-smi's lists
    # to the end: with pipefail, a reader that stops early, like grep -q or head, makes
    # nvidia-smi or sort fail on writing the rest)
    max_clock() {
        nvidia-smi -i $GPU_ID --query-supported-clocks=$1 --format=csv,noheader,nounits | sort -rn | awk 'NR == 1' | tr -d ' '
    }
    if [[ "$GPU_CLOCK" == "-1" ]]; then GPU_CLOCK=$(max_clock graphics); fi
    if [[ "$MEM_CLOCK" == "-1" ]]; then MEM_CLOCK=$(max_clock memory); fi
    if ! nvidia-smi -i $GPU_ID --query-supported-clocks=graphics,memory --format=csv | grep -F "$GPU_CLOCK MHz, $MEM_CLOCK MHz" >/dev/null; then
        echo "Unsupported combination of clock speeds: $GPU_CLOCK MHz (GPU) / $MEM_CLOCK MHz (memory)."
        exit 1
    fi
    echo "Locking GPU $GPU_ID clock speeds to $GPU_CLOCK MHz (GPU) / $MEM_CLOCK MHz (memory), with sudo nvidia-smi..."
    sudo -n nvidia-smi -i $GPU_ID -pm 1 || echo "Warning: could not enable persistence mode."
    if ! sudo -n nvidia-smi -i $GPU_ID --lock-gpu-clocks=$GPU_CLOCK; then
        echo "Could not lock the GPU clock. sudo must allow exactly 'nvidia-smi -i $GPU_ID --lock-gpu-clocks=$GPU_CLOCK'"
        echo "(see '$0 --help'); or run with -u, with unlocked clocks."
        exit 1
    fi
    # reset the clocks however this script ends: an interrupt or termination becomes an exit
    # (bash runs these traps once the tuner in the foreground has stopped)
    reset_clocks() {
        echo "Unlocking GPU $GPU_ID clock speeds..."
        sudo -n nvidia-smi -i $GPU_ID --reset-gpu-clocks || true
        sudo -n nvidia-smi -i $GPU_ID --reset-memory-clocks || true
    }
    trap reset_clocks EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
    if ! sudo -n nvidia-smi -i $GPU_ID --lock-memory-clocks=$MEM_CLOCK; then
        echo "Warning: could not lock the memory clock (not every GPU supports this); the GPU clock is locked."
    fi
elif [[ "$UNPRIVILEGED" != "1" ]]; then
    sudo -b ./setup.sh $GPU_ID $GPU_CLOCK $MEM_CLOCK $$
fi
export CUDA_VISIBLE_DEVICES=$GPU_ID

if [[ "$DISABLE_SYSTEMD" == "1" ]]; then
    export GK_NO_SYSTEMD=1
fi

# The tuner's own process ranks the configurations with the cost model on several threads
# (GK_STRATEGY=model): up to 8, or GK_THREADS. Its workers stay single-threaded.
THREADS=${GK_THREADS:-$(nproc 2>/dev/null || echo 1)}
[ "$THREADS" -gt 8 ] && [ -z "${GK_THREADS:-}" ] && THREADS=8

echo "+++ :julia: Instantiating project"
julia --project -e 'using Pkg; Pkg.develop(path=dirname(@__DIR__)); Pkg.instantiate(); Pkg.precompile()'

if [[ "$PERPETUAL" == "1" ]]; then
    while true; do
        julia --project --threads=$THREADS --heap-size-hint=5G tune.jl "$@"

        echo "Sweep finished at $(date). Restarting sweep after 10 seconds..."
        sleep 10
    done
elif [[ -n "${GK_SCRIPT:-}" ]]; then
    # another script of this folder instead of the tuner, with the same set-up of the GPU (e.g.
    # GK_SCRIPT=elementwise-tests.jl)
    julia --project --heap-size-hint=5G "$GK_SCRIPT" "$@"
else
    julia --project --threads=$THREADS --heap-size-hint=5G tune.jl "$@"
fi
