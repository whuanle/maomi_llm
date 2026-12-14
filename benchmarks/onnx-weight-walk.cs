#:property PublishAot=false
// Isolate the address traversal of 12 encoder layers. No FMA or model execution.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

if (!Vector256.IsHardwareAccelerated) throw new PlatformNotSupportedException("Requires Vector256.");
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("ONNX_BENCH_AFFINITY") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);

const int hidden = 384, layers = 12;
int bytes = layers * 12 * hidden * hidden * sizeof(int);
byte[] storage = new byte[bytes + 64];
new Random(17).NextBytes(storage);
(int K, int N)[] shapes = [(384, 384), (384, 384), (384, 384), (384, 384), (384, 1536), (1536, 384)];
Console.WriteLine("offset,depth,round,ms,bytes");
foreach (int offset in new[] { 0, 13, 32 })
{
    var data = MemoryMarshal.Cast<byte, int>(storage.AsSpan(offset, bytes));
    var expected = Scan(data, shapes, 1536);
    int[] depths = [1536, 128, 64, 32];
    for (int round = -2; round < 12; round++)
    {
        foreach (int depth in depths)
        {
            long start = Stopwatch.GetTimestamp();
            var result = Scan(data, shapes, depth);
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            if (result != expected) throw new InvalidDataException("Weight checksum mismatch.");
            if (round >= 0)
                Console.WriteLine(FormattableString.Invariant($"{offset},{depth},{round},{ms:F4},{bytes}"));
        }
        Array.Reverse(depths);
    }
}

[MethodImpl(MethodImplOptions.NoInlining)]
static Vector256<int> Scan(ReadOnlySpan<int> data, (int K, int N)[] shapes, int depth)
{
    var lo = Vector256<int>.Zero;
    var hi = Vector256<int>.Zero;
    for (int layer = 0; layer < layers; layer++)
    foreach (var (k, n) in shapes)
    {
        ref int weights = ref MemoryMarshal.GetReference(data[..(k * n)]);
        for (int start = 0; start < k; start += depth)
        {
            int end = Math.Min(k, start + depth) * n;
            for (int col = 0; col < n; col += 16)
            for (nuint i = (nuint)(start * n + col); i < (nuint)end; i += (nuint)n)
            {
                lo ^= Vector256.LoadUnsafe(ref weights, i);
                hi ^= Vector256.LoadUnsafe(ref weights, i + 8);
            }
        }
        data = data[(k * n)..];
    }
    if (!data.IsEmpty) throw new InvalidDataException("Unvisited weights.");
    return lo ^ hi;
}
