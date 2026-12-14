using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.JevOS.Tests;

internal static class Q8Tests
{
    internal static void Run()
    {
        var cpu = CpuKernelDispatch.Prepare();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        const int blocks = 65536;
        byte[] src = new byte[34 * blocks];
        for (int i = 0; i < blocks; i++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(src.AsSpan(34 * i), (ushort)i);
            for (int k = 0; k < 32; k++) src[34 * i + 2 + k] = (byte)(i + k * 17);
        }
        var expected = new float[blocks * 32];
        var actual = new float[blocks * 32];
        foreach (var mode in new[] { cpu, scalar })
        {
            CpuWeightTiles.DecodeQ8(mode, src, expected);
            Array.Fill(actual, float.NaN);
            JevOsQ8.Decode(mode, src, actual, default);
            if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
                throw new InvalidDataException($"Q8 mismatch for {mode.Mode}.");
            try { JevOsQ8.Decode(mode, src, actual, new(true)); throw new InvalidDataException("Missing cancellation."); }
            catch (OperationCanceledException) { }
            try { JevOsQ8.Decode(mode, src.AsSpan(1), actual, default); throw new InvalidDataException("Invalid length."); }
            catch (ArgumentException) { }
            try { JevOsQ8.Decode(mode, src.AsSpan(0, 34), MemoryMarshal.Cast<byte, float>(src.AsSpan(0, 128)), default); throw new InvalidDataException("Invalid alias."); }
            catch (ArgumentException) { }
            foreach (int width in new[] { 1536, 2048, 4608 })
            {
                int elements = width * 4;
                long before = GC.GetAllocatedBytesForCurrentThread();
                JevOsQ8.Decode(mode, src.AsSpan(0, elements / 32 * 34), actual.AsSpan(0, elements), default);
                if (GC.GetAllocatedBytesForCurrentThread() != before)
                    throw new InvalidDataException("Unexpected Q8 allocation.");
            }
        }
        Console.WriteLine($"PASS {blocks} Q8 scales, auto and scalar, panel allocation, layout and cancellation.");
        var program = new JevOsInferenceProgram(cpu);
        foreach (int n in new[] { 1, 17, 102, 512 })
        {
            int bytes = program.GetWorkspaceBytes(JevOsRequest.RunTokens(new int[n]));
            if (bytes != ((8192 + 1) * n + 4 * 4608) * sizeof(float) || bytes > program.WorkspaceBytes)
                throw new InvalidDataException($"Invalid JevOS worker budget at {n} tokens.");
        }
        Console.WriteLine("PASS JevOS workspace including 512-token limit.");
    }
}
