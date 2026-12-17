namespace Maomi.LLM.Runtime.Models.Ocr.Indra;

internal sealed class Detector(Weights weights)
{
    internal List<Region> Detect(GrayImage image, CancellationToken ct)
    {
        using var work = new Workspace(ct);
        var page = image.Page(work, out double scale);
        var stem = weights.Conv(work, page, 451, stride: 2);
        work.Release(page);
        var a = Stage(work, stem, 454, 1);
        var b = Stage(work, a, 469, 2);
        var c = Stage(work, b, 493, 2);
        var d = Stage(work, c, 517, 2);

        // Feature pyramid: nearest-neighbour upsampling and lateral 1x1 projections.
        var pyramid = weights.Conv(work, d, 541);
        work.Release(d);
        pyramid = Merge(work, c, pyramid, 544);
        pyramid = Merge(work, b, pyramid, 547);
        pyramid = Merge(work, a, pyramid, 550);
        var coarse = weights.Conv(work, pyramid, 553, depthwise: true);
        work.Release(pyramid);
        var fine = weights.Conv(work, stem, 556);
        work.Release(stem);
        var fused = work.Map(40, coarse.Height, coarse.Width);
        coarse.Data.CopyTo(fused.Data);
        work.Release(coarse);
        // Pixel unshuffle (CRD) preserves the four subpixels of each stem channel.
        for (int channel = 0; channel < 16; channel++)
        {
            var src = fine.Plane(channel / 4);
            var dst = fused.Plane(24 + channel);
            for (int y = 0; y < fused.Height; y++)
            for (int x = 0; x < fused.Width; x++)
                dst[y * fused.Width + x] = src[(2*y + channel / 2 % 2) * fine.Width + 2*x + channel % 2];
        }
        work.Release(fine);
        var mixed = weights.Conv(work, fused, 559);
        work.Release(fused);
        var features = weights.Conv(work, mixed, 562, depthwise: true);
        work.Release(mixed);
        var head = work.Map(12, features.Height, features.Width);
        Weights.Cpu.Conv2D(features.Data, [1,24,head.Height,head.Width], weights["head.2.weight"],
            [12,24,1,1], weights["head.2.bias"], head.Data, [1,12,head.Height,head.Width],
            [1,1], [0,0,0,0], [1,1], 1, ct);
        return Decode(head, scale, image.Width, image.Height, ct);
    }

    private Map Stage(Workspace work, Map input, int id, int blocks)
    {
        var down = weights.Conv(work, input, id, stride: 2, depthwise: true);
        var state = weights.Conv(work, down, id + 3);
        work.Release(down);
        id += 6;
        for (int i = 0; i < blocks; i++, id += 9)
        {
            var expanded = weights.Conv(work, state, id);
            var filtered = weights.Conv(work, expanded, id + 3, depthwise: true);
            work.Release(expanded);
            var residual = weights.Conv(work, filtered, id + 6, activate: false);
            work.Release(filtered);
            var dst = state.Data;
            var src = residual.Data;
            for (int j = 0; j < dst.Length; j++) dst[j] += src[j];
            work.Release(residual);
        }
        return state;
    }

    private Map Merge(Workspace work, Map lateral, Map coarse, int id)
    {
        var result = weights.Conv(work, lateral, id);
        work.Release(lateral);
        for (int c = 0; c < result.Channels; c++)
        {
            var dst = result.Plane(c);
            var src = coarse.Plane(c);
            for (int y = 0; y < result.Height; y++)
            for (int x = 0; x < result.Width; x++)
                dst[y * result.Width + x] += src[y / 2 * coarse.Width + x / 2];
        }
        work.Release(coarse);
        return result;
    }

    private static float Distance(float logit) =>
        8 * (Math.Max(0, logit) + MathF.Log(1 + MathF.Exp(-MathF.Abs(logit))));

    private static List<Region> Decode(Map head, double scale, int width, int height, CancellationToken ct)
    {
        int w = head.Width * 2, h = head.Height * 2;
        var foreground = new bool[w * h];
        var queue = new int[w * h];
        var boxes = new List<Region>();
        float Value(int x, int y, int channel) =>
            head.Plane(4 * channel + 2 * (y % 2) + x % 2)[y / 2 * head.Width + x / 2];

        for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            foreground[y * w + x] = Value(x, y, 0) > 0;

        // Four-connected components of the core mask. Distances are measured from
        // half-resolution pixel centres, in resized input pixels.
        int count = 0;
        void Visit(int p)
        {
            if (!foreground[p]) return;
            foreground[p] = false;
            queue[count++] = p;
        }

        for (int index = 0; index < foreground.Length; index++)
        {
            if ((index & 4095) == 0) ct.ThrowIfCancellationRequested();
            if (!foreground[index]) continue;
            int left = w, right = 0;
            double top = 0, bottom = 0, score = 0;
            count = 0;
            Visit(index);
            for (int j = 0; j < count; j++)
            {
                int p = queue[j], x = p % w, y = p / w;
                left = Math.Min(left, x);
                right = Math.Max(right, x + 1);
                top += 2*y + 1 - Distance(Value(x, y, 1));
                bottom += 2*y + 1 + Distance(Value(x, y, 2));
                score += 1 / (1 + MathF.Exp(-Value(x, y, 0)));
                if (x > 0) Visit(p - 1);
                if (x + 1 < w) Visit(p + 1);
                if (y > 0) Visit(p - w);
                if (y + 1 < h) Visit(p + w);
            }
            if (count < 2) continue;
            double extra = .15 * Math.Max(1, (bottom - top) / count);
            var box = new Region((float)Math.Max(0, (2 * left - extra) / scale),
                (float)Math.Max(0, top / count / scale), (float)Math.Min(width, (2 * right + extra) / scale),
                (float)Math.Min(height, bottom / count / scale), (float)(score / count));
            if (box.Right <= box.Left || box.Bottom <= box.Top) continue;
            if (boxes.Count >= 512) throw new EngineException(EngineError.InputLimitExceeded, "Indra page exceeds 512 lines.", "image");
            boxes.Add(box);
        }
        boxes.Sort((a, b) => a.Top == b.Top ? a.Left.CompareTo(b.Left) : a.Top.CompareTo(b.Top));
        return boxes;
    }
}
