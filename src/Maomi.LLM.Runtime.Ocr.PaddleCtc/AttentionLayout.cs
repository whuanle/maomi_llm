using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// PP-OCRv5 Mobile keeps 15 contiguous features per attention head.
// Move each head as a unit without changing the intermediate graph slots.
internal static class AttentionLayout
{
    internal static bool TryTranspose(CpuKernelDispatch cpu, ReadOnlySpan<float> source,
        ReadOnlySpan<int> shape, Span<float> destination, ReadOnlySpan<int> result,
        ReadOnlySpan<int> permutation, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Vector256.IsHardwareAccelerated) return false;
        bool split = shape is [1, 40, 3, 8, 15] && result is [3, 1, 8, 40, 15]
            && permutation is [2, 0, 3, 1, 4];
        if (!split && !(shape is [1, 8, 40, 15] && result is [1, 40, 8, 15]
            && permutation is [0, 2, 1, 3])) return false;
        int rows = split ? 40 : 8;
        int columns = split ? 24 : 40;
        if (source.Length != rows * columns * 15 || destination.Length != source.Length ||
            source.Overlaps(destination)) return false;

        for (int i = 0; i < rows; i++)
        {
            ct.ThrowIfCancellationRequested();
            for (int j = 0; j < columns; j++)
            {
                var input = source.Slice((i * columns + j) * 15, 15);
                var output = destination.Slice((j * rows + i) * 15, 15);
                // The two stores agree on element 7. Neither touches the next head.
                Vector256.Create(input[..8]).CopyTo(output);
                Vector256.Create(input[7..]).CopyTo(output[7..]);
            }
        }
        return true;
    }
}
