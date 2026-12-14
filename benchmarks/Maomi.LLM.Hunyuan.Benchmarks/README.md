# Hunyuan standalone benchmark

The default command takes two arguments, the pinned real BF16 export
directory and an integer warm-iteration count **at least 3**. It uses a 6 GiB
controlled budget and the full expected model SHA, explicitly registers the
Hunyuan adapter, measures load/integrity, runtime/session creation, one first
request and the requested warm requests, then drains/disposes and requires
reserved/session/active CPU/queued CPU ledgers zero.

Two additional commands measure BF16 projection and request scaling（本地资料）.

- `--kernels workers samples mask` compares a streaming read with independent
  column shards of the translation projection. Requires AVX2 and FMA. Each
  output shard is compared bit for bit with the original mapped kernel.
- `--scaling workers samples mask exportDirectory [sessions [projectionThreads [retainedKvBlocks]]]` uses one shared
  model with dedicated runtime workers. The session count defaults to the worker
  count. Set it to 1 to isolate the effect of changing the CPU budget on a
  single request. The projection thread limit defaults to 4. Pass 1 to force
  serial projections. Every translation must match the pinned IDs, text and KV length.
  The final optional argument caps the number of zeroed KV blocks reused by
  the same session on reset. The default is 0. The reported allocated bytes
  cover the whole process for one batch. See allocation measurements（本地资料）.

Use a decimal CPU affinity mask for the benchmark process on Windows or Linux.
Pass 0 to inherit the current affinity. Check the local topology before selecting
cores. On 64-bit Windows with one processor group, `performance` selects one
allowed logical processor per highest-class core, `efficiency` uses the lowest
class and `physical` uses all classes without SMT siblings. A homogeneous CPU
has a single class. Selection only affects this benchmark process.
Each command writes CSV to stdout and exits with an error if validation fails.
See single-request and concurrent results（本地资料）.

Run from the repository root in PowerShell:

```powershell
$hunyuan = 'artifacts/marian-inference-migration/20261209-01a25999/community-native/hunyuan'
$build = Join-Path $hunyuan ('benchmark-build-' + [guid]::NewGuid().ToString('N'))
dotnet build benchmarks/Maomi.LLM.Hunyuan.Benchmarks/Maomi.LLM.Hunyuan.Benchmarks.csproj -c Release --artifacts-path $build
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
dotnet "$build/bin/Maomi.LLM.Hunyuan.Benchmarks/release/Maomi.LLM.Hunyuan.Benchmarks.dll" G:/models/maomi-bench/hy-mt3-1.8b/maomi-hunyuan-bf16 3
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
```

Every request must produce `你好，世界！`, generated IDs
`[17687,270,3042,2853,120020]`, 28 prompt IDs, five generated IDs including EOS,
and 32 actual KV inputs. Printed `generated_tokens_per_s` divides that generated
count by complete request latency, including prefill; it is not decoder-only
throughput. `process_managed_allocated` uses process-wide GC allocation counters
and includes this process's worker activity. Controlled current/high-water values
are accounting figures, not measured RSS. Load includes complete weight SHA-256;
the filesystem cache was already warmed in the accepted run.

Actual Task 4 `acceptance/benchmark-build-v3` / `benchmark-v1` used Intel
i5-13600KF with shared CPU load and AVX2/FMA. Load=2186.912 ms, runtime/session=9.433
ms; first=12564.423 ms, warms=11718.850/11384.241/11596.256 ms. Generated tokens/s
were 0.397949 first and 0.426663/0.439204/0.431174 warm. Allocations were
73,216,672 load, 89,936 creation, 57,893,072 first and
4,236,224/4,236,104/4,236,104 warm bytes. Controlled high-water=3,888,856,809 bytes;
all final ledgers zero. Complete output/current/peak snapshots and actual command
receipts remain in `hunyuan/acceptance/benchmark-v1.log` and `COMMANDS.md`.

Three warm samples on a shared CPU do not establish isolated capacity or stable
speedup. There is no premigration native Hunyuan baseline. Source Torch widens
weights to F32; native maps BF16 and computes F32 activations, so these observations
are not a controlled source/native performance comparison. Task 5 documentation
does not rerun or broaden this benchmark. See
migration documentation（本地资料）.
