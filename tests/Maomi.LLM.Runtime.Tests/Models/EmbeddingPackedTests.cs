using System.Buffers.Binary;
using Maomi.LLM.Runtime.Kernels.Scalar;
namespace Maomi.LLM.Runtime.Tests.Models;

internal static class EmbeddingPackedTests
{
    internal static IReadOnlyList<TestCase> All { get; } = [new("minilm-f16-selected-row-block-decode", HalfRows), new("minilm-q8-selected-row-block-decode", Q8Rows)];
    private static void HalfRows(TestContext _)
    {
        // Three 384-wide rows. Distinct values expose wrong row/block addressing.
        byte[] bytes = new byte[3 * 384 * 2];
        for (int row=0;row<3;row++) for (int col=0;col<384;col++)
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan((row*384+col)*2),BitConverter.HalfToUInt16Bits((Half)(row*512+col)));
        Span<float> scratch=stackalloc float[32];
        foreach (int row in new[] { 2,0,1 }) for (int block=0;block<12;block++)
        {
            QuantizedKernels.Decode(bytes.AsSpan(row*768,768),WeightEncoding.F16,block*32,scratch);
            for (int i=0;i<32;i++) AssertEx.Equal((float)(row*512+block*32+i),scratch[i]);
        }
    }
    private static void Q8Rows(TestContext _)
    {
        byte[] bytes=new byte[3*12*34];
        for(int row=0;row<3;row++) for(int block=0;block<12;block++)
        {
            int offset=(row*12+block)*34;
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(offset),BitConverter.HalfToUInt16Bits((Half)(row+1)));
            for(int i=0;i<32;i++) bytes[offset+2+i]=unchecked((byte)(sbyte)(block*4+i-40));
        }
        Span<float> scratch=stackalloc float[32];
        foreach(int row in new[]{2,0,1}) for(int block=0;block<12;block++)
        {
            QuantizedKernels.Decode(bytes.AsSpan(row*408,408),WeightEncoding.Q8_0,block*32,scratch);
            for(int i=0;i<32;i++) AssertEx.Equal((float)((row+1)*(block*4+i-40)),scratch[i]);
        }
    }
}
