using System.Buffers;
using System.Numerics;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal interface IYoloPostprocessCheckpoint
{
    void Decode(int proposal);

    void Nms(int selected, int candidate);

    void Result(int index);
}

internal sealed class YoloPostProcessor
{
    /// <summary>
    /// Bounds worst-case NMS pair work while admitting the 8400 proposal by 300 detection default.
    /// </summary>
    internal const long MaximumNmsComparisons = 10_000_000;

    private struct Candidate
    {
        internal float X;
        internal float Y;
        internal float Width;
        internal float Height;
        internal float Confidence;
        internal int ClassId;
        internal int OriginalOrder;
        internal bool Suppressed;
    }

    private readonly IYoloPostprocessCheckpoint? _checkpoint;

    internal YoloPostProcessor(IYoloPostprocessCheckpoint? checkpoint = null) =>
        _checkpoint = checkpoint;

    public YoloBox[] Process(ReadOnlySpan<float> values, ReadOnlySpan<int> shape,
        IReadOnlyList<string> names, YoloOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Process(new YoloOutput(values, shape), names, options, cancellationToken);
    }

    public YoloBox[] Process(YoloOutput output, IReadOnlyList<string> names,
        YoloOptions? options = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(names);
        options ??= new YoloOptions();
        options.Validate();
        ValidateNames(names, cancellationToken);
        YoloOutputLayout layout = output.SelectLayout(names.Count);
        int proposalCount = output.ProposalCount(layout);
        int featureCount = output.FeatureCount(layout);

        Candidate[] rentedCandidates = ArrayPool<Candidate>.Shared.Rent(proposalCount);
        try
        {
            Span<Candidate> storage = rentedCandidates.AsSpan(0, proposalCount);
            int candidateCount = Decode(output, layout, proposalCount, featureCount, names.Count,
                options.ConfidenceThreshold, storage, _checkpoint, cancellationToken);
            ValidateNmsWork(candidateCount, options.MaxDetections);
            Span<Candidate> candidates = storage[..candidateCount];
            Sort(candidates, cancellationToken);
            int resultCount = Suppress(candidates, options.IouThreshold, options.MaxDetections,
                _checkpoint, cancellationToken);
            var boxes = new YoloBox[resultCount];
            for (int index = 0; index < resultCount; index++)
            {
                _checkpoint?.Result(index);
                cancellationToken.ThrowIfCancellationRequested();
                Candidate candidate = candidates[index];
                if ((uint)candidate.ClassId >= (uint)names.Count)
                    throw new InvalidDataException("Decoded YOLO class id is outside the label range.");
                boxes[index] = new YoloBox(
                    candidate.X,
                    candidate.Y,
                    candidate.Width,
                    candidate.Height,
                    candidate.ClassId,
                    names[candidate.ClassId],
                    candidate.Confidence);
            }
            cancellationToken.ThrowIfCancellationRequested();
            return boxes;
        }
        finally
        {
            ArrayPool<Candidate>.Shared.Return(rentedCandidates);
        }
    }

    private static void ValidateNames(IReadOnlyList<string> names,
        CancellationToken cancellationToken)
    {
        if (names.Count is <= 0 or > YoloMeta.MaximumClassNames)
            throw new InvalidDataException($"YOLO class names must contain 1..{YoloMeta.MaximumClassNames} entries.");
        for (int index = 0; index < names.Count; index++)
        {
            if ((index & 255) == 0)
                cancellationToken.ThrowIfCancellationRequested();
            if (string.IsNullOrWhiteSpace(names[index]))
                throw new InvalidDataException("YOLO class names must be nonblank strings.");
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    private static int Decode(YoloOutput output, YoloOutputLayout layout, int proposalCount,
        int featureCount, int classCount, float confidenceThreshold,
        Span<Candidate> candidates, IYoloPostprocessCheckpoint? checkpoint,
        CancellationToken cancellationToken)
    {
        bool hasObjectness = layout is YoloOutputLayout.ChannelMajorWithObjectness
            or YoloOutputLayout.ProposalMajorWithObjectness;
        bool channelMajor = layout is YoloOutputLayout.ChannelMajor
            or YoloOutputLayout.ChannelMajorWithObjectness;
        int classOffset = hasObjectness ? 5 : 4;
        int candidateCount = 0;

        // Scores in [1,4+C,N] are contiguous across proposals. Scan them in tiles
        // that fit in L1. Keep the ordinary ordered scan for the few survivors.
        const int tileSize = 256;
        bool filter = checkpoint is null && layout == YoloOutputLayout.ChannelMajor &&
            Vector.IsHardwareAccelerated && proposalCount >= tileSize && classCount >= 8;
        Span<float> maxima = stackalloc float[tileSize];
        for (int proposal = 0; proposal < proposalCount; proposal++)
        {
            checkpoint?.Decode(proposal);
            cancellationToken.ThrowIfCancellationRequested();
            float centerX = Read(output, channelMajor, proposalCount, featureCount, proposal, 0);
            float centerY = Read(output, channelMajor, proposalCount, featureCount, proposal, 1);
            float width = Read(output, channelMajor, proposalCount, featureCount, proposal, 2);
            float height = Read(output, channelMajor, proposalCount, featureCount, proposal, 3);
            if (!float.IsFinite(centerX) || !float.IsFinite(centerY) ||
                !float.IsFinite(width) || !float.IsFinite(height))
                throw InvalidValue(proposal, "coordinate or size");
            if (width <= 0 || height <= 0)
                throw new InvalidDataException(
                    $"YOLO proposal {proposal} has nonpositive width or height.");

            float halfWidth = width * 0.5f;
            float halfHeight = height * 0.5f;
            float x = centerX - halfWidth;
            float y = centerY - halfHeight;
            if (filter)
            {
                int lane = proposal % tileSize;
                if (lane == 0)
                {
                    int count = Math.Min(tileSize, proposalCount - proposal);
                    filter = TryGetMaxima(output.Values, proposal, proposalCount, classCount,
                        maxima[..count], cancellationToken);
                }
                if (filter && maxima[lane] < confidenceThreshold)
                {
                    if (!float.IsFinite(x) || !float.IsFinite(y))
                        throw InvalidValue(proposal, "decoded top-left coordinate");
                    continue;
                }
            }

            float objectness = 1;
            if (hasObjectness)
            {
                objectness = Read(output, channelMajor, proposalCount, featureCount, proposal, 4);
                if (!float.IsFinite(objectness))
                    throw InvalidValue(proposal, "objectness score");
            }

            float bestClassScore = float.NegativeInfinity;
            int bestClassId = -1;
            for (int classId = 0; classId < classCount; classId++)
            {
                if ((classId & 255) == 0)
                    cancellationToken.ThrowIfCancellationRequested();
                float classScore = Read(output, channelMajor, proposalCount, featureCount,
                    proposal, classOffset + classId);
                if (!float.IsFinite(classScore))
                    throw InvalidValue(proposal, $"class score at class {classId}");
                if (classScore > bestClassScore)
                {
                    bestClassScore = classScore;
                    bestClassId = classId;
                }
            }

            float confidence = hasObjectness ? objectness * bestClassScore : bestClassScore;
            if (!float.IsFinite(confidence))
                throw InvalidValue(proposal, "confidence");
            if (!float.IsFinite(x) || !float.IsFinite(y))
                throw InvalidValue(proposal, "decoded top-left coordinate");

            if ((uint)bestClassId >= (uint)classCount)
                throw new InvalidDataException($"YOLO proposal {proposal} decoded an invalid class id.");
            if (confidence < confidenceThreshold)
                continue;

            candidates[candidateCount] = new Candidate
            {
                X = x,
                Y = y,
                Width = width,
                Height = height,
                Confidence = confidence,
                ClassId = bestClassId,
                OriginalOrder = proposal,
            };
            candidateCount++;
        }
        cancellationToken.ThrowIfCancellationRequested();
        return candidateCount;
    }

    // A non-finite score disables filtering for this and later tiles. The scalar
    // decoder then reports the first invalid proposal and class in original order.
    private static bool TryGetMaxima(ReadOnlySpan<float> values, int start, int stride,
        int classes, Span<float> maxima, CancellationToken cancellationToken)
    {
        maxima.Fill(float.NegativeInfinity);
        var valid = new Vector<int>(-1);
        for (int category = 0; category < classes; category++)
        {
            if ((category & 63) == 0)
                cancellationToken.ThrowIfCancellationRequested();
            var scores = values.Slice((category + 4) * stride + start, maxima.Length);
            int i = 0;
            for (; i <= scores.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                var score = new Vector<float>(scores[i..]);
                valid &= Vector.LessThanOrEqual(Vector.Abs(score), new Vector<float>(float.MaxValue));
                Vector.Max(score, new Vector<float>(maxima[i..])).CopyTo(maxima[i..]);
            }
            for (; i < scores.Length; i++)
            {
                if (!float.IsFinite(scores[i]))
                    return false;
                maxima[i] = MathF.Max(maxima[i], scores[i]);
            }
        }
        return valid == new Vector<int>(-1);
    }

    private static void ValidateNmsWork(int candidateCount, int maxDetections)
    {
        long retainedLimit = Math.Min(maxDetections, candidateCount);
        long comparisons = checked(
            candidateCount * retainedLimit - retainedLimit * (retainedLimit + 1) / 2);
        if (comparisons > MaximumNmsComparisons)
            throw new InvalidDataException(
                $"YOLO NMS work estimate {comparisons} for {candidateCount} candidates and " +
                $"MaxDetections {maxDetections} exceeds the maximum of {MaximumNmsComparisons} comparisons.");
    }

    private static float Read(YoloOutput output, bool channelMajor, int proposalCount,
        int featureCount, int proposal, int feature)
    {
        int offset = channelMajor
            ? feature * proposalCount + proposal
            : proposal * featureCount + feature;
        return output.Values[offset];
    }

    private static InvalidDataException InvalidValue(int proposal, string valueName) =>
        new($"YOLO proposal {proposal} has a nonfinite {valueName}.");

    private static void Sort(Span<Candidate> candidates, CancellationToken cancellationToken)
    {
        for (int root = candidates.Length / 2 - 1; root >= 0; root--)
        {
            cancellationToken.ThrowIfCancellationRequested();
            SiftDown(candidates, root, candidates.Length, cancellationToken);
            if (root == 0)
                break;
        }

        for (int end = candidates.Length - 1; end > 0; end--)
        {
            cancellationToken.ThrowIfCancellationRequested();
            (candidates[0], candidates[end]) = (candidates[end], candidates[0]);
            SiftDown(candidates, 0, end, cancellationToken);
        }

        for (int left = 0, right = candidates.Length - 1; left < right; left++, right--)
        {
            if ((left & 255) == 0)
                cancellationToken.ThrowIfCancellationRequested();
            (candidates[left], candidates[right]) = (candidates[right], candidates[left]);
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    private static void SiftDown(Span<Candidate> candidates, int root, int count,
        CancellationToken cancellationToken)
    {
        int current = root;
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int left = current * 2 + 1;
            if (left >= count)
                return;
            int best = left;
            int right = left + 1;
            if (right < count && ComesBefore(candidates[right], candidates[left]))
                best = right;
            if (!ComesBefore(candidates[best], candidates[current]))
                return;
            (candidates[current], candidates[best]) = (candidates[best], candidates[current]);
            current = best;
        }
    }

    private static bool ComesBefore(in Candidate left, in Candidate right) =>
        left.Confidence > right.Confidence ||
        (left.Confidence == right.Confidence && left.OriginalOrder < right.OriginalOrder);

    private static int Suppress(Span<Candidate> candidates, float iouThreshold,
        int maxDetections, IYoloPostprocessCheckpoint? checkpoint,
        CancellationToken cancellationToken)
    {
        int keptCount = 0;
        for (int index = 0; index < candidates.Length; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (candidates[index].Suppressed)
                continue;

            Candidate selected = candidates[index];
            for (int comparison = index + 1; comparison < candidates.Length; comparison++)
            {
                checkpoint?.Nms(index, comparison);
                cancellationToken.ThrowIfCancellationRequested();
                if ((comparison & 255) == 0)
                    cancellationToken.ThrowIfCancellationRequested();
                if (candidates[comparison].Suppressed ||
                    candidates[comparison].ClassId != selected.ClassId)
                    continue;
                if (IntersectionOverUnion(in selected, in candidates[comparison]) > iouThreshold)
                    candidates[comparison].Suppressed = true;
            }

            candidates[keptCount] = selected;
            keptCount++;
            if (keptCount == maxDetections)
                break;
        }
        cancellationToken.ThrowIfCancellationRequested();
        return keptCount;
    }

    private static double IntersectionOverUnion(in Candidate left, in Candidate right)
    {
        double intersectionWidth = IntersectionLength(
            left.X, left.Width, right.X, right.Width);
        double intersectionHeight = IntersectionLength(
            left.Y, left.Height, right.Y, right.Height);
        double intersection = intersectionWidth * intersectionHeight;
        double union = (double)left.Width * left.Height +
            (double)right.Width * right.Height - intersection;
        return union > 0 ? intersection / union : 0;
    }

    private static double IntersectionLength(double firstStart, double firstLength,
        double secondStart, double secondLength)
    {
        if (firstStart <= secondStart)
        {
            double offset = secondStart - firstStart;
            if (offset >= firstLength)
                return 0;
            return Math.Min(firstLength - offset, secondLength);
        }

        double firstOffset = firstStart - secondStart;
        if (firstOffset >= secondLength)
            return 0;
        return Math.Min(secondLength - firstOffset, firstLength);
    }
}
