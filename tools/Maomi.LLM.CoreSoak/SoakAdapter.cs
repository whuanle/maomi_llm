using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.CoreSoak;

// This is a trusted synthetic protocol consumer. It implements no model algorithm.
internal sealed class SoakProfile(IEnumerable<GgufTensorInfo> tensors) : ValidatedModelProfile(tensors, 256, 2048);
internal sealed class SoakConstants : LoadedModelConstants
{
    private int _disposals;
    internal int Disposals => Volatile.Read(ref _disposals);
    internal float Scale => Disposals == 0 ? 0.5f : throw new InvalidOperationException("Disposed constants borrowed.");
    public override void Dispose() => Interlocked.Increment(ref _disposals);
}
internal sealed class SoakAdapter() : ModelAdapter<SoakProfile, SoakConstants>("maomijev", 262144, 8)
{
    internal long Builds, DisposedProducts;
    internal SoakConstants? Product;
    protected override SoakProfile Validate(ModelValidationContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new(context.Document.Tensors);
    }
    protected override SoakConstants BuildConstants(SoakProfile profile, ModelLoadContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        context.WithTensorBytes(0, 0, 16, static (bytes, _) => SoakProtocol.Require(bytes.Length == 16, "Builder tensor bound."), 0);
        Builds++;
        return Product = new();
    }
    internal void CheckDisposed()
    {
        SoakProtocol.Require(Product is { Disposals: 1 }, "Constants disposal must occur exactly once.");
        DisposedProducts++; Product = null;
        SoakProtocol.Require(Builds == DisposedProducts, "Constants lifetime count.");
    }
}
