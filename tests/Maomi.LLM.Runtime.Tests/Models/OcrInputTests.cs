using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using System.Security.Cryptography;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class OcrInputTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [new("opencv-byte-oracle-and-poisoned-stride-subviews", Oracle), new("image-effective-extent-and-input-limits", Guards),
     new("ctc-time-ids-blanks-spaces-ties-confidence", Decode), new("ctc-empty-nonfinite-shape-cancellation", InvalidCtc),
     new("preprocess-warm-allocation-and-cancellation", Allocation),
     new("paddle-attention-layout-and-fallback", Attention)];
    private static void Require(bool b, string message) => AssertEx.True(b, message);
    private static void Attention(TestContext context)
    {
        var cpu = CpuKernelDispatch.Prepare();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        void Check(int[] input, int[] axes)
        {
            int[] output = axes.Select(i => input[i]).ToArray();
            var x = Enumerable.Range(0, input.Aggregate(1, (a, b) => a * b)).Select(i => (float)i).ToArray();
            float[] reference = new float[x.Length], y = new float[x.Length];
            TensorTransformKernels.Transpose(x, input, reference, output, axes);
            Require(!AttentionLayout.TryTranspose(scalar, x, input, y, output, axes, default), "Scalar fallback");
            Require(!AttentionLayout.TryTranspose(cpu, x, input, x, output, axes, default), "Overlap refused");
            Require(!AttentionLayout.TryTranspose(cpu, x, input, y, output, [], default), "Unknown permutation");
            Require(!AttentionLayout.TryTranspose(cpu, x, input, y.AsSpan(1), output, axes, default), "Short output");
            Require(y.All(v => v == 0), "Fallback must leave output untouched");
            if (cpu.Mode != CpuKernelMode.Avx2) return;
            AssertEx.Throws<OperationCanceledException>(() =>
                AttentionLayout.TryTranspose(cpu, x, input, y, output, axes, new(true)));
            Require(AttentionLayout.TryTranspose(cpu, x, input, y, output, axes, default), "Head permutation");
            Require(y.SequenceEqual(reference), "Attention head order");
            long before = GC.GetAllocatedBytesForCurrentThread();
            AttentionLayout.TryTranspose(cpu, x, input, y, output, axes, default);
            AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
        }
        Check([1, 40, 3, 8, 15], [2, 0, 3, 1, 4]);
        Check([1, 8, 40, 15], [0, 2, 1, 3]);
    }
    private static void Oracle(TestContext context)
    {
        string root = context.GetFixturePath("real-models/ocr");
        byte[] manifest = File.ReadAllBytes(Path.Combine(root,"manifest.json"));
        Require(Convert.ToHexStringLower(SHA256.HashData(manifest)) == "790c1d345f788b1fe964c48f41db0781af95bbb6711581450e7e788411174b15", "Independent resize oracle manifest changed.");
        using var doc = JsonDocument.Parse(manifest);
        foreach (var e in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            string name = e.GetProperty("key").GetString()!;
            byte[] Read(string key, string hashKey) { string relative = e.GetProperty(key).GetString()!; Require(!Path.IsPathRooted(relative) && !relative.Contains("..",StringComparison.Ordinal) && !relative.Contains(':') && !relative.Contains('\\'),"Safe fixture path."); var data = File.ReadAllBytes(Path.Combine(root,relative)); Require(Convert.ToHexStringLower(SHA256.HashData(data)) == e.GetProperty(hashKey).GetString(),"Fixture SHA."); return data; }
            byte[] raw = Read("path","sha256"), expected = Read("resized_path","resized_sha256");
            int w = e.GetProperty("width").GetInt32(), h = e.GetProperty("height").GetInt32(), stride = e.GetProperty("stride_bytes").GetInt32();
            int rw = e.GetProperty("resize_width").GetInt32(), rh = e.GetProperty("resize_height").GetInt32();
            ImagePixelFormat format = e.GetProperty("pixel_format").GetString() == "Gray8" ? ImagePixelFormat.Gray8 : ImagePixelFormat.Rgb24;
            int row = w * (int)format, extent = (h-1)*stride+row;
            byte[] output = new byte[expected.Length];
            for (int variant = 0; variant < 3; variant++)
            {
                // Full backing, omitted last padding, and offset subview with poison padding.
                byte[] backing = new byte[(variant == 0 ? raw.Length : extent) + (variant == 2 ? 11 : 0)];
                int start = variant == 2 ? 7 : 0; raw.AsSpan(0,variant == 0 ? raw.Length : extent).CopyTo(backing.AsSpan(start));
                if (variant == 2) for (int y=0; y<h-1; y++) backing.AsSpan(start+y*stride+row,stride-row).Fill(0x36);
                var image = new ImageView(backing.AsSpan(start,variant == 0 ? raw.Length : extent),w,h,stride,format);
                ImagePreprocessor.ResizeBgr(in image,rw,rh,output);
                int mismatch = output.AsSpan().SequenceEqual(expected) ? -1 : Enumerable.Range(0,output.Length).First(i=>output[i]!=expected[i]);
                Require(mismatch < 0,$"OpenCV byte mismatch {name}/{format}/variant{variant} at {mismatch}: actual={(mismatch<0?0:output[mismatch])}, expected={(mismatch<0?0:expected[mismatch])}");
                if ((long)w * 48 <= (long)h * 320)
                {
                    var snapshot = PpOcrV4ImageSnapshot.CopyFrom(in image);
                    Require(snapshot.PixelBytes == row * h, "Packed snapshot length includes padding/tail.");
                    var packed = snapshot.View;
                    ImagePreprocessor.ResizeBgr(in packed, rw, rh, output);
                    Require(output.AsSpan().SequenceEqual(expected), $"Packed snapshot changed OpenCV oracle {name}/{format}/variant{variant}.");
                }
            }
        }
    }
    private static void Guards(TestContext context)
    {
        byte[] data = new byte[32];
        AssertEx.Throws<ArgumentOutOfRangeException>(() => { ImageView image = default; _ = PpOcrV4ImageSnapshot.CopyFrom(in image); });
        AssertEx.Throws<EngineException>(() => { var image = new ImageView(data, 2, 2, 30, ImagePixelFormat.Gray8); _ = PpOcrV4ImageSnapshot.CopyFrom(in image, maxPixelBytes: 3); });
        AssertEx.Throws<OperationCanceledException>(() => { var image = new ImageView(data, 2, 2, 30, ImagePixelFormat.Gray8); _ = PpOcrV4ImageSnapshot.CopyFrom(in image, cancellationToken: new(true)); });
        byte[] backing = Enumerable.Repeat((byte)0xCC, 1024 * 1024).ToArray();
        backing[0] = 1; backing[1] = 2; backing[30] = 3; backing[31] = 4;
        var padded = new ImageView(backing, 2, 2, 30, ImagePixelFormat.Gray8);
        var snapshot = PpOcrV4ImageSnapshot.CopyFrom(in padded);
        Array.Fill(backing, (byte)0);
        Require(snapshot.PixelBytes == 4 && snapshot.RetainedBytes == 132 && snapshot.View.StrideBytes == 2 && snapshot.View.Pixels.SequenceEqual(new byte[] { 1, 2, 3, 4 }), "Snapshot retained padding, trailing memory or mutable source.");
        AssertEx.Throws<ArgumentOutOfRangeException>(()=>{ _ = new ImageView(data,0,1,1,ImagePixelFormat.Gray8); });
        AssertEx.Throws<ArgumentOutOfRangeException>(()=>{ _ = new ImageView(data,1,4097,1,ImagePixelFormat.Gray8); });
        AssertEx.Throws<ArgumentOutOfRangeException>(()=>{ _ = new ImageView(data,1,1,3,(ImagePixelFormat)2); });
        AssertEx.Throws<ArgumentOutOfRangeException>(()=>{ _ = new ImageView(data,2,2,5,ImagePixelFormat.Rgb24); });
        AssertEx.Throws<ArgumentException>(()=>{ _ = new ImageView(data,10,2,30,ImagePixelFormat.Rgb24); });
        AssertEx.Throws<EngineException>(()=>{ _ = new ImageView(data,1,4096,int.MaxValue,ImagePixelFormat.Gray8); });
        AssertEx.Throws<EngineException>(()=>{ var im = new ImageView(data,7,1,7,ImagePixelFormat.Gray8); ImagePreprocessor.RecognitionWidth(in im); });
        AssertEx.Throws<ArgumentOutOfRangeException>(()=>{ ImageView im = default; ImagePreprocessor.RecognitionWidth(in im); });
        var valid = new ImageView(data,2,2,30,ImagePixelFormat.Gray8); AssertEx.Equal(48, ImagePreprocessor.RecognitionWidth(in valid));
    }
    private static void Decode(TestContext _)
    {
        string[] chars = ["blank","A"," "];
        float[] p = [.1f,.8f,.1f, .1f,.7f,.2f, .8f,.1f,.1f, .1f,.6f,.3f, .1f,.1f,.8f];
        var result = CtcDecoder.Decode(p,5,chars);
        int[] ids = [1,1,0,1,2];
        float[] scores = [.8f,.7f,0,.6f,.8f];
        var top = CtcDecoder.DecodeTop1(ids,scores,chars);
        AssertEx.Equal(result.Text,top.Text);
        AssertEx.Equal(result.MeanConfidence,top.MeanConfidence);
        Require(ids[2] == 0 && scores[2] == 0 && result.CharacterIds.SequenceEqual(top.CharacterIds)
            && result.Probabilities.SequenceEqual(top.Probabilities), "Top1 output and input ownership.");
        AssertEx.Equal("AA ",result.Text); AssertEx.Equal(3,result.CharacterIds.Count);
        Require(Math.Abs(result.MeanConfidence-(.8f+.6f+.8f)/3)<1e-7,"Selected confidence.");
        AssertEx.Equal("A",CtcDecoder.Decode([.1f,.45f,.45f],1,chars).Text);
        AssertEx.Equal("",CtcDecoder.Decode([.5f,.5f,0],1,chars).Text);
        AssertEx.Throws<NotSupportedException>(()=>((IList<int>)result.CharacterIds)[0]=0);
        p.AsSpan().Clear(); AssertEx.Equal("AA ",result.Text); AssertEx.Equal(.8f,result.Probabilities[0]);
    }
    private static void InvalidCtc(TestContext _)
    {
        string[] chars = ["blank","A"];
        AssertEx.Throws<ArgumentException>(()=>CtcDecoder.DecodeTop1([2],[1],chars));
        AssertEx.Throws<ArgumentException>(()=>CtcDecoder.DecodeTop1([0],[],chars));
        AssertEx.Throws<ArgumentOutOfRangeException>(()=>CtcDecoder.DecodeTop1([0],[float.NaN],chars));
        AssertEx.Throws<OperationCanceledException>(()=>CtcDecoder.DecodeTop1([0],[0],chars,new(true)));
        var empty=CtcDecoder.Decode([1,0,1,0],2,chars); AssertEx.Equal("",empty.Text); AssertEx.Equal(0f,empty.MeanConfidence);
        foreach (float bad in new[]{float.NaN,float.PositiveInfinity,float.NegativeInfinity,-.1f,1.1f}) AssertEx.Throws<InvalidDataException>(()=>CtcDecoder.Decode([1,0,1,bad],2,chars));
        AssertEx.Throws<ArgumentException>(()=>CtcDecoder.Decode([1],1,chars));
        AssertEx.Throws<OperationCanceledException>(()=>CtcDecoder.Decode([1,0],1,chars,new CancellationToken(true)));
    }
    private static void Allocation(TestContext _)
    {
        byte[] raw = [0,80,160,240], scratch = new byte[48*320*3]; float[] input=new float[3*48*320];
        var image=new ImageView(raw,2,2,2,ImagePixelFormat.Gray8);
        ImagePreprocessor.Recognition(in image,scratch,input,default);
        var expected = input.ToArray();
        input.AsSpan().Fill(42);
        PaddleCtcPreprocessor.Prepare48x320(in image, scratch, input);
        Require(input.SequenceEqual(expected), "Public preprocessor parity.");
        long before=GC.GetAllocatedBytesForCurrentThread(); PaddleCtcPreprocessor.Prepare48x320(in image,scratch,input);
        AssertEx.Equal(0L,GC.GetAllocatedBytesForCurrentThread()-before);
        AssertEx.Throws<ArgumentException>(() =>
            PaddleCtcPreprocessor.Prepare48x320(new ImageView(scratch, 2, 2, 2, ImagePixelFormat.Gray8), scratch, input));
        input.AsSpan().Fill(23); bool cancelled=false;
        try { PaddleCtcPreprocessor.Prepare48x320(in image,scratch,input,new CancellationToken(true)); } catch(OperationCanceledException) { cancelled=true; }
        Require(cancelled&&input.All(v=>v==23),"Precancel must not write input.");
    }
}



