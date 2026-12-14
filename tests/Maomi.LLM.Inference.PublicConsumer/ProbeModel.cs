using System.Buffers.Binary;
using System.Text;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Inference.PublicConsumer;

// This assembly is deliberately not a Core friend. The model file is data only.
internal sealed class ProbeProfile(IEnumerable<GgufTensorInfo> tensors) : ValidatedModelProfile(tensors, 256, 1024);
internal sealed class ProbeConstants(float sum, Action onDispose) : LoadedModelConstants
{
    internal float Sum { get; } = sum;
    public override void Dispose() => onDispose();
}
internal sealed class ProbeAdapter() : ModelAdapter<ProbeProfile, ProbeConstants>("inferenceprobe", 65536, 4)
{
    internal int Disposals;
    protected override ProbeProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var tensors = context.Document.Tensors;
        return tensors.Count == 1 && tensors[0].Name == "weight" && tensors[0].Type == 0 &&
            tensors[0].Dimensions.SequenceEqual(new ulong[] { 8 }) ? new(tensors) : null;
    }
    protected override ProbeConstants BuildConstants(ProbeProfile profile, ModelLoadContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        float sum = 0;
        context.WithTensorBytes(0, 0, 32, static (bytes, state) =>
        {
            for (int i = 0; i < 8; i++) state.Value += BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice(i * 4, 4));
        }, new SumState(ref sum));
        return new(sum, () => Interlocked.Increment(ref Disposals));
    }
    private readonly ref struct SumState(ref float value) { internal readonly ref float Value = ref value; }
}

internal static class ProbeModel
{
    internal static void Write(string path)
    {
        using var file = File.Create(path);
        using var writer = new BinaryWriter(file, Encoding.UTF8);
        void Text(string value) { byte[] bytes = Encoding.UTF8.GetBytes(value); writer.Write((ulong)bytes.Length); writer.Write(bytes); }
        writer.Write("GGUF"u8); writer.Write(3U); writer.Write(1UL); writer.Write(1UL);
        Text("general.architecture"); writer.Write(8U); Text("inferenceprobe");
        Text("weight"); writer.Write(1U); writer.Write(8UL); writer.Write(0U); writer.Write(0UL);
        while (file.Position % 32 != 0) writer.Write((byte)0);
        for (int i = 1; i <= 8; i++) writer.Write((float)i);
    }
}
