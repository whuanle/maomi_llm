using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Tests;

internal static class CommunityPrimitiveTests
{
    internal static IReadOnlyList<TestCase> All =>
    [
        new("segment-state-isolation-reset-and-local-window",Attention),
        new("bf16-bounded-tiled-projection-and-cancel",BFloat16),
        new("q8-bf16-weight-tiles-parity-guards-cancel", WeightTiles),
        new("integrity-full-file-mismatch-cancel-and-mutation",Integrity),
    ];
    private static void WeightTiles(TestContext _)
    {
        var random = new Random(179);
        byte[] blocks = new byte[34 * 37], bf16 = new byte[2 * 1031];
        random.NextBytes(blocks);
        random.NextBytes(bf16);
        var expected = new float[32 * 37];
        for (int j = 0; j < 37; j++)
        {
            blocks[34 * j + 1] = (byte)(j % 2 == 0 ? 0x3b : 0x88);
            QuantizedKernels.DecodeBlock(blocks.AsSpan(j * 34, 34), WeightEncoding.Q8_0, expected.AsSpan(j * 32, 32));
        }
        var expectedBf = new float[1031];
        BFloat16Kernels.Decode(bf16, expectedBf);
        foreach (var mode in new[] { CpuKernelMode.Scalar, CpuKernelMode.Auto })
        {
            var cpu = CpuKernelDispatch.Prepare(new() { Mode = mode });
            var actual = new float[expected.Length];
            CpuWeightTiles.DecodeQ8(cpu, blocks, actual);
            AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
            CpuWeightTiles.DecodeBFloat16(cpu, bf16, actual.AsSpan(0, expectedBf.Length));
            AssertEx.True(MemoryMarshal.AsBytes(expectedBf.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan(0, expectedBf.Length))));
            Array.Fill(actual, -33f);
            AssertEx.Throws<ArgumentException>(() => CpuWeightTiles.DecodeQ8(cpu, blocks.AsSpan(1), actual));
            AssertEx.Throws<ArgumentException>(() => CpuWeightTiles.DecodeQ8(cpu, MemoryMarshal.AsBytes(actual.AsSpan())[..blocks.Length], actual));
            AssertEx.Throws<ArgumentException>(() => CpuWeightTiles.DecodeBFloat16(cpu, MemoryMarshal.AsBytes(actual.AsSpan())[..bf16.Length], actual.AsSpan(0, expectedBf.Length)));
            AssertEx.Throws<OperationCanceledException>(() => CpuWeightTiles.DecodeQ8(cpu, blocks, actual, new(true)));
            AssertEx.Throws<OperationCanceledException>(() => CpuWeightTiles.DecodeBFloat16(cpu, bf16, actual.AsSpan(0, expectedBf.Length), new(true)));
            AssertEx.True(actual.All(v => v == -33f));
        }
    }
    private static void Attention(TestContext _)
    {
        float[] q = new float[5], k = new float[5], v = [1,3,10,20,1000], output = new float[5], scratch = new float[5];
        int[] positions = [0,1,2,3,2], segments = [0,0,1,1,2];
        SegmentAttention.Execute(q,1,k,1,v,1,output,scratch,5,1,1,positions,segments,false,default);
        AssertEx.Equal(2f,output[0]); AssertEx.Equal(2f,output[1]); AssertEx.Equal(8.5f,output[2]); AssertEx.Equal(1004f/3,output[4]);
        v[4] = -999; SegmentAttention.Execute(q,1,k,1,v,1,output,scratch,5,1,1,positions,segments,false,default);
        AssertEx.Equal(8.5f,output[2]); AssertEx.Equal(2f,output[0]);
        positions = [0,64,65,129,2]; segments = [0,0,0,0,1]; v = [1,3,9,27,1000];
        SegmentAttention.Execute(q,1,k,1,v,1,output,scratch,5,1,1,positions,segments,true,default);
        AssertEx.Equal(2f,output[0]); AssertEx.Equal(18f,output[3]);
        SegmentAttention.Execute(q,1,k,1,v,1,output,scratch,5,1,1,positions,segments,true,default,windowRadius: 0);
        AssertEx.Equal(1f,output[0]); AssertEx.Equal(27f,output[3]);
        AssertEx.Throws<ArgumentException>(() => SegmentAttention.Execute(q,0,k,1,v,1,output,scratch,5,1,1,positions,segments,true,default));
        using var cancel = new CancellationTokenSource(); cancel.Cancel();
        AssertEx.Throws<OperationCanceledException>(() => SegmentAttention.Execute(q,1,k,1,v,1,output,scratch,5,1,1,positions,segments,true,cancel.Token));
    }
    private static void BFloat16(TestContext _)
    {
        byte[] weights = [128,63,0,64,64,64,128,64]; float[] input = [2,3], output = new float[2], scratch = new float[2];
        BFloat16Kernels.Gemm(CpuKernelDispatch.Prepare(),weights,new(input,1,2,2),new(output,1,2,2),scratch);
        AssertEx.Equal(8f,output[0]); AssertEx.Equal(18f,output[1]);
        BFloat16Kernels.Gemm(CpuKernelDispatch.Prepare(),weights,new(Array.Empty<float>(),0,2,2),new(Array.Empty<float>(),0,2,2),scratch);
        AssertEx.Throws<ArgumentException>(() => BFloat16Kernels.Decode([0],output));
        using var cancel = new CancellationTokenSource(); cancel.Cancel();
        AssertEx.Throws<OperationCanceledException>(() => BFloat16Kernels.Decode(weights.AsSpan(0,4),output,cancel.Token));
    }
    private static void Integrity(TestContext context)
    {
        using var directory = context.CreateTemporaryDirectory(); string path = Path.Combine(directory.DirectoryPath,"bytes");
        if (OperatingSystem.IsWindows())
        {
            using var device = File.OpenRead("NUL");
            AssertEx.Equal(EngineError.IoError,AssertEx.Throws<EngineException>(() => ModelIntegrity.Verify(device,new string('0',64),default)).Code);
        }
        File.WriteAllBytes(path,[1,2,3,4]); string expected = Convert.ToHexStringLower(SHA256.HashData(new byte[]{1,2,3,4}));
        using (var stream = File.OpenRead(path))
        {
            if (OperatingSystem.IsWindows()) AssertEx.Throws<IOException>(() => File.WriteAllBytes(path,[9,9,9,9]));
            AssertEx.Equal(expected,ModelIntegrity.Verify(stream,expected,default).Sha256);
            byte[] copy = new byte[4];
            AssertEx.Equal(expected,ModelIntegrity.Copy(stream,copy,expected,default)!.Sha256);
            AssertEx.True(copy.SequenceEqual(new byte[]{1,2,3,4}));
            AssertEx.True(ModelIntegrity.Copy(stream,new byte[4],null,default) is null);
            AssertEx.Throws<EngineException>(() => ModelIntegrity.Copy(stream,new byte[3],expected,default));
            AssertEx.Throws<EngineException>(() => ModelIntegrity.Copy(stream,copy,new string('0',64),default));
            AssertEx.Throws<EngineException>(() => ModelIntegrity.Verify(stream,new string('0',64),default));
            using var cancel = new CancellationTokenSource(); cancel.Cancel();
            AssertEx.Throws<OperationCanceledException>(() => ModelIntegrity.Verify(stream,expected,cancel.Token));
            AssertEx.Throws<OperationCanceledException>(() => ModelIntegrity.Copy(stream,copy,expected,cancel.Token));
        }
        File.WriteAllBytes(path,[1,2,3,5]);
        using var changed = File.OpenRead(path); AssertEx.Throws<EngineException>(() => ModelIntegrity.Verify(changed,expected,default));
        using var during = new CancellationTokenSource();
        using var cancelling = new CancellingFileStream(path,during);
        AssertEx.Throws<OperationCanceledException>(() => ModelIntegrity.Verify(cancelling,expected,during.Token));
        using var copyCancel = new CancellationTokenSource();
        using var copyCancelling = new CancellingFileStream(path,copyCancel);
        AssertEx.Throws<OperationCanceledException>(() => ModelIntegrity.Copy(copyCancelling,new byte[4],expected,copyCancel.Token));
    }
    private sealed class CancellingFileStream(string path,CancellationTokenSource stop) : FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read)
    {
        public override int Read(Span<byte> buffer) { int count = base.Read(buffer); stop.Cancel(); return count; }
    }
}
