using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using S = Sdcb.SimdPaddleOCR;

internal sealed class LineBuffers
{
    public readonly float[] Input = new float[3 * 48 * 320];
    public readonly int[] Ids = new int[40];
    public readonly float[] Scores = new float[40];
    private readonly byte[] _scratch = new byte[3 * 48 * 320];

    public void Prepare(Row p, SimdInput.Rec? same)
    {
        if (same != null)
            same(p.Pixels, p.W, p.H, p.W * 3, 320, Input, false, S.ImagePixelFormat.Rgb24);
        else
        {
            var view = new ImageView(p.Pixels, p.W, p.H, p.W * 3, ImagePixelFormat.Rgb24);
            PaddleCtcPreprocessor.Prepare48x320(in view, _scratch, Input);
        }
    }
}

// The controlled comparison invokes the pinned recognizer's own resize routine.
// Bind the delegate once. No reflection or audit work runs in the timed loop.
internal static class SimdInput
{
    internal delegate int Rec(ReadOnlySpan<byte> pixels, int w, int h, int stride, int width,
        Span<float> output, bool nhwc, S.ImagePixelFormat format);

    internal static Rec Bind() => typeof(S.PaddleOcrRecognizer).Assembly
        .GetType("Sdcb.SimdPaddleOCR.PPOCRPreprocess", throwOnError: true)!
        .GetMethods(BindingFlags.NonPublic | BindingFlags.Static)
        .Single(m => m.Name == "Rec" && m.GetParameters().Length == 8).CreateDelegate<Rec>();

    internal static void Audit(Row[] rows, string file)
    {
        var prepare = Bind();
        var native = new LineBuffers();
        var aligned = new LineBuffers();
        var nhwc = new float[aligned.Input.Length];
        using var a = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var b = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        using var csv = new StreamWriter(file);
        csv.WriteLine("id,different_floats,maximum_delta");
        foreach (var p in rows)
        {
            native.Prepare(p, null);
            aligned.Prepare(p, prepare);
            prepare(p.Pixels, p.W, p.H, p.W * 3, 320, nhwc, true, S.ImagePixelFormat.Rgb24);
            int count = 0;
            float max = 0;
            for (int i = 0; i < nhwc.Length; i++)
            {
                int offset = i % (48 * 320) * 3 + i / (48 * 320);
                if (BitConverter.SingleToInt32Bits(aligned.Input[i]) != BitConverter.SingleToInt32Bits(nhwc[offset]))
                    throw new InvalidDataException("Reference layout conversion failed.");
                float delta = MathF.Abs(native.Input[i] - aligned.Input[i]);
                if (!float.IsFinite(delta)) throw new InvalidDataException(p.Id);
                if (delta != 0) count++;
                max = MathF.Max(max, delta);
            }
            a.AppendData(MemoryMarshal.AsBytes(native.Input.AsSpan()));
            b.AppendData(MemoryMarshal.AsBytes(aligned.Input.AsSpan()));
            csv.WriteLine(FormattableString.Invariant($"{p.Id},{count},{max:R}"));
        }
        File.WriteAllLines(file + ".sha256", [
            $"onnx {Convert.ToHexStringLower(a.GetHashAndReset())}",
            $"aligned {Convert.ToHexStringLower(b.GetHashAndReset())}"]);
    }
}
