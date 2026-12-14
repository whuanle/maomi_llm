using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Kernels.X86;

/// <summary>Requires prepared AVX2 support. Signed widening preserves -128; no saturating multiply is used.</summary>
public static class Avx2IntegerKernels
{
    public static int Dot(ReadOnlySpan<sbyte> left, ReadOnlySpan<sbyte> right)
    {
        if (left.Length != right.Length) throw new ArgumentException("Dot length mismatch.");
        Vector256<int> sums = Vector256<int>.Zero; int i = 0;
        ref sbyte a = ref MemoryMarshal.GetReference(left), b = ref MemoryMarshal.GetReference(right);
        for (; i <= left.Length - 16; i += 16)
        {
            Vector256<short> av = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref a, (nuint)i));
            Vector256<short> bv = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref b, (nuint)i));
            sums = Avx2.Add(sums, Avx2.MultiplyAddAdjacent(av, bv));
        }
        int sum = 0;
        for (int lane = 0; lane < 8; lane++) sum = unchecked(sum + sums.GetElement(lane));
        for (; i < left.Length; i++) sum = unchecked(sum + left[i] * right[i]);
        return sum;
    }
}
