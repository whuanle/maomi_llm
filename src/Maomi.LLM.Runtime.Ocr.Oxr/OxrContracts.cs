namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

public enum OxrTask { Text, WholePage, Formula, Table, Code, ChemicalStructure }
public enum OxrTerminationReason { EndOfSequence, TokenLimit }

/// <summary>Caller-owned packed image snapshot and bounded generation request. Creation borrows the source synchronously.</summary>
public sealed class OxrRequest
{
    private readonly byte[] _pixels;
    private OxrRequest(byte[] pixels, int width, int height, ImagePixelFormat format, OxrTask task,
        int maxNewTokens, int minPixels, int maxPixels)
    { _pixels = pixels; Width = width; Height = height; Format = format; Task = task; MaxNewTokens = maxNewTokens; MinPixels = minPixels; MaxPixels = maxPixels; }
    public int Width { get; }
    public int Height { get; }
    public ImagePixelFormat Format { get; }
    public OxrTask Task { get; }
    public int MaxNewTokens { get; }
    public int MinPixels { get; }
    public int MaxPixels { get; }
    public int PixelBytes => _pixels.Length;
    public long RetainedBytes => (long)PixelBytes + 256;
    internal ImageView Image => new(_pixels, Width, Height, Width * (int)Format, Format);
    internal string Prompt => Task switch
    {
        OxrTask.Text => "Recognize the content of the image.",
        OxrTask.WholePage => "Recognize the whole page content of the image.",
        OxrTask.Formula => "Recognize the formula of the image into KaTex format.",
        OxrTask.Table => "Recognize the table of the image into html format.",
        OxrTask.Code => "Recognize the code of the image into markdown code format.",
        _ => "Recognize the chemical structure of the image into SMILES."
    };
    /// <remarks>The source must remain valid and unchanged until return. Afterwards it can be changed, disposed or pooled.
    /// The private immutable copy excludes every row's padding and unrelated tail. Snapshot construction is caller-owned;
    /// Core charges retained bytes for each admitted task, not snapshots retained outside task lifetime.</remarks>
    public static OxrRequest CopyFrom(in ImageView image, OxrTask task = OxrTask.Text, int maxNewTokens = 128,
        int minPixels = 200704, int maxPixels = 262144, int maxSnapshotBytes = 16 * 1024 * 1024, CancellationToken cancellationToken = default)
    {
        image.Validate();
        if (!Enum.IsDefined(task)) throw new ArgumentOutOfRangeException(nameof(task));
        if (maxNewTokens is < 1 or > 512) throw new ArgumentOutOfRangeException(nameof(maxNewTokens));
        if (minPixels < 1024 || maxPixels < minPixels || maxPixels > 1048576) throw new ArgumentOutOfRangeException(nameof(maxPixels));
        ArgumentOutOfRangeException.ThrowIfNegative(maxSnapshotBytes);
        _ = OxrImageProcessing.ResizeShape(image.Height, image.Width, minPixels, maxPixels);
        byte[] owned = image.CopyPackedPixels(maxSnapshotBytes, cancellationToken);
        return new(owned, image.Width, image.Height, image.Format, task, maxNewTokens, minPixels, maxPixels);
    }
}

/// <summary>Limits for one image sequence. A subsequent independent image requires Core ResetSession.</summary>
public sealed record OxrSessionOptions
{
    public int MaxImagePixels { get; init; } = 262144;
    public int MaxContextTokens { get; init; } = 1024;
    public int MaxGeneratedTokens { get; init; } = 256;
    internal void Validate()
    {
        if (MaxImagePixels is < 1024 or > 1048576 || MaxImagePixels % 1024 != 0 || MaxContextTokens is < 16 or > 4096 || MaxGeneratedTokens is < 1 or > 512 || MaxGeneratedTokens >= MaxContextTokens)
            throw new ArgumentOutOfRangeException(nameof(OxrSessionOptions));
    }
    internal int MaxPatches => MaxImagePixels / 256;
    internal int MaxAtoms => MaxImagePixels / 1024;
    internal long OperationBytes => checked(16L * 1024 * 1024 + (long)MaxContextTokens * 1024 * 4);
}

/// <summary>Independent generated content snapshot. No fabricated CTC confidence, layout boxes or detection claims.</summary>
public sealed class OxrDocumentResult
{
    internal OxrDocumentResult(string content, int[] ids, OxrTask task, OxrTerminationReason termination, int inputTokens, int computedTokens, int width, int height)
    { Content = content; GeneratedTokenIds = Array.AsReadOnly(ids.ToArray()); Task = task; Termination = termination; InputTokenCount = inputTokens; ComputedTokenCount = computedTokens; ResizedWidth = width; ResizedHeight = height; }
    public string Content { get; }
    public IReadOnlyList<int> GeneratedTokenIds { get; }
    public OxrTask Task { get; }
    public OxrTerminationReason Termination { get; }
    public int InputTokenCount { get; }
    public int ComputedTokenCount { get; }
    public int ResizedWidth { get; }
    public int ResizedHeight { get; }
}

/// <summary>Optional synchronous diagnostics. Spans expire with each callback; retained copies are caller-owned.
/// Callbacks must not wait for nested tasks on this session or scheduler.</summary>
public abstract class OxrObserver
{
    public virtual void PreprocessRow(int resizedRow) { }
    public virtual void Patches(ReadOnlySpan<float> values, int gridHeight, int gridWidth) { }
    public virtual void VisionProjection(ReadOnlySpan<float> values) { }
    public virtual void VisionPosition(ReadOnlySpan<float> values) { }
    public virtual void InputTokenIds(ReadOnlySpan<int> values) { }
    public virtual void VisionHidden(int layer, ReadOnlySpan<float> values) { }
    public virtual void VisualProbabilities(ReadOnlySpan<float> values) { }
    public virtual void VisualEmbeddings(ReadOnlySpan<float> values) { }
    public virtual void MultimodalEmbeddings(ReadOnlySpan<float> values) { }
    public virtual void TextHidden(int generatedStep, int layer, ReadOnlySpan<float> values) { }
    public virtual void Logits(int generatedStep, ReadOnlySpan<float> values) { }
    public virtual void BeforePublish() { }
}
