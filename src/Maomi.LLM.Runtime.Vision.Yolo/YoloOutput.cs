namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal enum YoloOutputLayout
{
    ChannelMajor,
    ProposalMajor,
    ChannelMajorWithObjectness,
    ProposalMajorWithObjectness,
}

internal readonly ref struct YoloOutput
{
    /// <summary>Bounds the largest legal YOLO output dimension and proposal axis.</summary>
    internal const int MaximumProposals = YoloMeta.MaximumClassNames + 5;
    private const int Rank = 3;
    private readonly ReadOnlySpan<float> _values;
    private readonly ReadOnlySpan<int> _shape;

    internal YoloOutput(ReadOnlySpan<float> values, ReadOnlySpan<int> shape)
    {
        Validate(values, shape);
        _values = values;
        _shape = shape;
    }

    internal ReadOnlySpan<float> Values => _values;

    internal ReadOnlySpan<int> Shape => _shape;

    /// <summary>
    /// Selects only layouts whose class axis matches the label count. A shape such as
    /// [1,84,6] is valid channel-major output for 80 labels, and an end-to-end interpretation
    /// with 84 detections is indistinguishable without separate model metadata.
    /// </summary>
    internal YoloOutputLayout SelectLayout(int classCount) => SelectLayout(_shape, classCount);

    internal static YoloOutputLayout SelectLayout(ReadOnlySpan<int> shape, int classCount)
    {
        ValidateShape(shape);
        if (classCount is <= 0 or > YoloMeta.MaximumClassNames)
            throw new InvalidDataException($"YOLO class count must be in 1..{YoloMeta.MaximumClassNames}.");

        int firstDimension = shape[1];
        int secondDimension = shape[2];
        int noObjectnessFeatures = checked(classCount + 4);
        int objectnessFeatures = checked(classCount + 5);
        YoloOutputLayout layout = default;
        int matches = 0;

        if (firstDimension == noObjectnessFeatures)
        {
            layout = YoloOutputLayout.ChannelMajor;
            matches++;
        }
        if (secondDimension == noObjectnessFeatures)
        {
            layout = YoloOutputLayout.ProposalMajor;
            matches++;
        }
        if (firstDimension == objectnessFeatures)
        {
            layout = YoloOutputLayout.ChannelMajorWithObjectness;
            matches++;
        }
        if (secondDimension == objectnessFeatures)
        {
            layout = YoloOutputLayout.ProposalMajorWithObjectness;
            matches++;
        }

        if (matches == 0)
        {
            if (secondDimension == 6)
                throw new NotSupportedException(
                    $"YOLOv10 end-to-end output shape {FormatShape(shape)} is not supported.");
            throw new InvalidDataException(
                $"YOLO output shape {FormatShape(shape)} does not match {classCount} class names.");
        }
        if (matches > 1)
            throw new InvalidDataException(
                $"YOLO output shape {FormatShape(shape)} is ambiguous for {classCount} class names.");
        if ((layout is YoloOutputLayout.ProposalMajor or YoloOutputLayout.ProposalMajorWithObjectness) &&
            secondDimension == 6)
            throw new NotSupportedException(
                $"YOLO proposal-major output shape {FormatShape(shape)} is ambiguous with unsupported end-to-end output.");

        int proposals = layout is YoloOutputLayout.ChannelMajor or YoloOutputLayout.ChannelMajorWithObjectness
            ? secondDimension
            : firstDimension;
        if (proposals > MaximumProposals)
            throw new InvalidDataException(
                $"YOLO output shape {FormatShape(shape)} exceeds the proposal limit of {MaximumProposals}.");
        return layout;
    }

    internal int ProposalCount(YoloOutputLayout layout) =>
        layout is YoloOutputLayout.ChannelMajor or YoloOutputLayout.ChannelMajorWithObjectness
            ? _shape[2]
            : _shape[1];

    internal int FeatureCount(YoloOutputLayout layout) =>
        layout is YoloOutputLayout.ChannelMajor or YoloOutputLayout.ChannelMajorWithObjectness
            ? _shape[1]
            : _shape[2];

    internal string ShapeText() => FormatShape(_shape);

    private static void Validate(ReadOnlySpan<float> values, ReadOnlySpan<int> shape)
    {
        int elementCount = ValidateShape(shape);
        if (values.Length != elementCount)
            throw new InvalidDataException(
                $"YOLO output value count must be exactly {elementCount}, got {values.Length}.");
    }

    private static int ValidateShape(ReadOnlySpan<int> shape)
    {
        if (shape.Length != Rank)
            throw new InvalidDataException($"YOLO output rank must be exactly {Rank}.");
        if (shape[0] != 1)
            throw new InvalidDataException($"YOLO output batch must be 1, got {shape[0]}.");

        int elementCount = 1;
        for (int dimensionIndex = 0; dimensionIndex < shape.Length; dimensionIndex++)
        {
            int dimension = shape[dimensionIndex];
            if (dimension <= 0)
                throw new InvalidDataException("YOLO output shape dimensions must be positive.");
            if (dimension > MaximumProposals)
                throw new InvalidDataException(
                    $"YOLO output dimension {dimension} exceeds the practical proposal limit of {MaximumProposals}.");
            if (elementCount > int.MaxValue / dimension)
                throw new InvalidDataException("YOLO output element product overflows Int32.");
            elementCount *= dimension;
        }
        return elementCount;
    }

    private static string FormatShape(ReadOnlySpan<int> shape) =>
        $"[{shape[0]},{shape[1]},{shape[2]}]";
}
