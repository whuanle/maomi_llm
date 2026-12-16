#!/bin/sh
set -eu
export DOTNET_ROOT=/opt/dotnet
export PATH=$DOTNET_ROOT:$PATH
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
test "$(nproc)" -eq 4
test "$#" -gt 0 || { echo 'Pass at least one catalog ID.' >&2; exit 2; }
test "$(awk '/^SwapTotal:/ { print $2 }' /proc/meminfo)" = 0 || { echo 'Benchmark requires swap off.' >&2; exit 2; }
mkdir -p results
failed=0
for id in "$@"; do
    case "$id" in ''|*[!a-zA-Z0-9_.-]*) exit 2 ;; esac
    if test -s "results/$id.json"; then continue; fi
    echo "$(date -u +%FT%T) $id"
    # Only run this on the dedicated benchmark guest.
    sync
    echo 3 > /proc/sys/vm/drop_caches
    if MODEL_ID="$id" dotnet Maomi.LLM.Catalog.Benchmarks.dll > "results/$id.tmp" 2> "results/$id.log"; then
        mv "results/$id.tmp" "results/$id.json"
    else
        echo "Failed $id" >&2
        tail -10 "results/$id.log" >&2
        failed=1
    fi
done
echo "Complete $(date -u +%FT%T)"
exit "$failed"
