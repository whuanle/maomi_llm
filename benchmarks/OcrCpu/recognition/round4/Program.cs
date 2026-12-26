using System.Diagnostics;
using System.Runtime.CompilerServices;

// No runtime or model dependency. Measure whether the current-thread byte
// counter moves during arithmetic alone while large arrays are reclaimed.
int rounds = args.Length == 0 ? 500 : int.Parse(args[0]);
int changes = 0, completed = 0, starts = 0;
long largest = 0;
long ticks = Stopwatch.Frequency / 500;
Spin(ticks);
var live = new byte[6][];
for (int i = 0; i < rounds; i++)
{
    live[i % live.Length] = new byte[2 * 1024 * 1024];
    var small = new byte[200 + i % 1024];
    long bg = GC.GetGCMemoryInfo(GCKind.Background).Index;
    int count = GC.CollectionCount(0);
    long before = GC.GetAllocatedBytesForCurrentThread();
    Spin(ticks);
    long delta = GC.GetAllocatedBytesForCurrentThread() - before;
    int collections = GC.CollectionCount(0) - count;
    long next = GC.GetGCMemoryInfo(GCKind.Background).Index;
    GC.KeepAlive(small);
    if (next != bg) completed++;
    if (collections != 0) starts++;
    if (delta == 0) continue;
    changes++;
    largest = Math.Max(largest, delta);
}
GC.KeepAlive(live);
Console.WriteLine($"rounds={rounds} countersChanged={changes} maxDelta={largest} collectionStarts={starts} backgroundCompletions={completed}");

[MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
static void Spin(long ticks)
{
    long start = Stopwatch.GetTimestamp();
    while (Stopwatch.GetTimestamp() - start < ticks) { }
}
