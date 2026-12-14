#!/bin/sh
# Dedicated-guest cgroup v2 runner. The monitor stays outside the workload group.
set -eu
if [ "$#" -lt 5 ]; then echo 'Usage: run-linux-cgroup.sh NAME EVIDENCE_DIR COLD(0|1) -- COMMAND...' >&2; exit 2; fi
name=$1; evidence=$2; cold=$3; shift 3
[ "$1" = -- ] || exit 2; shift
case "$name" in ''|*[!a-zA-Z0-9_-]*) exit 2;; esac
case "$cold" in 0|1) ;; *) exit 2;; esac
parent=/sys/fs/cgroup/maomi-validation
[ -d "$parent" ] && [ -f "$parent/cgroup.controllers" ] && [ -z "$(cat "$parent/cgroup.procs")" ] || { echo 'Dedicated parent missing/nonempty' >&2; exit 125; }
grep -qw memory "$parent/cgroup.controllers"; grep -qw cpu "$parent/cgroup.controllers"
for controller in memory cpu; do
    if ! grep -qw "$controller" "$parent/cgroup.subtree_control"; then printf '+%s\n' "$controller" > "$parent/cgroup.subtree_control"; fi
done
mkdir "$evidence"
group=$parent/$name
mkdir "$group"
printf '268435456\n' > "$group/memory.max"
printf '0\n' > "$group/memory.swap.max"
printf '100000 100000\n' > "$group/cpu.max"
[ "$(cat "$group/memory.max")" = 268435456 ] && [ "$(cat "$group/memory.swap.max")" = 0 ] && [ "$(cat "$group/cpu.max")" = '100000 100000' ] || { echo 'Gate mismatch' >&2; exit 125; }
log=$evidence/cgroup.log
capture() {
    { printf '\nEVENT %s UTC %s UPTIME %s PID %s\n' "$1" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(cut -d ' ' -f 1 /proc/uptime)" "${child:-none}"
      for file in memory.max memory.swap.max cpu.max memory.current memory.peak memory.stat memory.swap.current memory.events memory.events.local memory.swap.events cpu.stat cgroup.procs; do printf 'FILE %s\n' "$file"; cat "$group/$file"; done
      if [ -n "${child:-}" ] && [ -r "/proc/$child/status" ]; then
          for procfile in status smaps_rollup cgroup; do
              printf 'PROC_%s\n' "$procfile"
              if ! cat "/proc/$child/$procfile"; then
                  if [ ! -d "/proc/$child" ] || grep -q '^State:.*Z' "/proc/$child/status" 2>/dev/null; then
                      printf 'PROC_READ_UNAVAILABLE_AFTER_EXIT %s\n' "$procfile"
                  else
                      echo 'Unexpected live process telemetry read failure' >&2; exit 125
                  fi
              fi
          done
      fi
    } >> "$log"
}
capture gate_verified_before_exec
if [ "$cold" = 1 ]; then
    # No workload anywhere in this dedicated subtree may be active at cache reset.
    for procs in "$parent"/cgroup.procs "$parent"/*/cgroup.procs; do
        [ ! -f "$procs" ] || [ -z "$(cat "$procs")" ] || { echo 'Another workload active; cache reset refused' >&2; exit 125; }
    done
    sync
    printf '3\n' > /proc/sys/vm/drop_caches
    printf 'CACHE guest-page-cache-cold; no physical-disk/host-cache claim UTC %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"
fi
sh -c 'group=$1; shift; printf "%s\n" "$$" > "$group/cgroup.procs"; [ "$(cat "$group/memory.max")" = 268435456 ] && [ "$(cat "$group/memory.swap.max")" = 0 ] && [ "$(cat "$group/cpu.max")" = "100000 100000" ] || exit 125; exec "$@"' sh "$group" "$@" > "$evidence/stdout.log" 2>&1 &
child=$!
printf '%s\n' "$child" > "$evidence/pid"
capture running_initial
count=0
while kill -0 "$child" 2>/dev/null; do
    sleep 1; count=$((count+1)); if [ "$count" -eq 60 ]; then capture minute; count=0; fi
done
set +e
wait "$child"; result=$?
set -e
capture final
printf 'EXIT %s UTC %s\n' "$result" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$log"
printf '%s\n' "$result" > "$evidence/exit-code"
[ -z "$(cat "$group/cgroup.procs")" ] || { echo 'Leaked child process' >> "$log"; exit 125; }
# Keep the empty group and raw kernel counters available for audit.
exit "$result"
