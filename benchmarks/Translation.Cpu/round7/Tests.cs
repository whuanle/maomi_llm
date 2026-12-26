using System.Threading.Channels;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using static Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateTranslationProgram;

internal static class Tests
{
    internal static async Task Check(IndexTranslateTranslationInferenceSession single,
        IndexTranslateTranslationBatchSession batch, InferenceSession<ChannelReader<Job>, int> stream, string source)
    {
        var expected = (await single.Submit(new(source)).Completion).Output!;
        using var cancelled = new CancellationTokenSource();
        var queue = Channel.CreateBounded<Job>(6);
        Job[] jobs = [new(new(source)), new(new(" ")), new(new("test"), cancelled.Token)
            { AfterPrefill = cancelled.Cancel }, new(new(source)), new(new("other"), new CancellationToken(true)), new(new(source))];
        foreach (var job in jobs) await queue.Writer.WriteAsync(job);
        queue.Writer.Complete();
        var done = await stream.Submit(queue.Reader).Completion;
        if (done.Status != InferenceTaskStatus.Completed || done.Output != jobs.Length)
            throw new InvalidOperationException(done.Error?.Message);
        foreach (int i in new[] { 0, 3, 5 })
        {
            var answer = await jobs[i].Reply.Task;
            if (!expected.TokenIds.SequenceEqual(answer.TokenIds) || expected.Text != answer.Text)
                throw new InvalidDataException("Cross-row contamination.");
        }
        if (!jobs[2].Reply.Task.IsCanceled || !jobs[4].Reply.Task.IsCanceled ||
            jobs[1].Reply.Task.Exception?.InnerException is not ArgumentException)
            throw new InvalidDataException("Invalid cancellation or rejection.");
        var failure = await batch.Submit([new(source), new(" ")]).Completion;
        if (failure.Status != InferenceTaskStatus.Failed || failure.Output != null || batch.Snapshot.CachedTokenCount != 0)
            throw new InvalidDataException("Atomic rollback failed.");
        Console.WriteLine("PASS row cancellation, invalid input, slot reuse, atomic rollback");
    }
}
