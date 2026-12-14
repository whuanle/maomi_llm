using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;

internal static class SliceChecks
{
    private static void Check(bool ok)
    {
        if (!ok) throw new InvalidOperationException("Slice check failed.");
    }

    private static Task Start(Action action) => Task.Factory.StartNew(action, CancellationToken.None,
        TaskCreationOptions.LongRunning, TaskScheduler.Default);

    private static void Until(Func<bool> condition) => Check(SpinWait.SpinUntil(condition, 5000));

    public static void Run()
    {
        foreach (var mode in new[] { "normal", "full", "nested", "cancel", "close" })
        {
            using var s = new CpuScheduler(1, mode == "full" ? 1 : 3);
            using var cts = new CancellationTokenSource();
            using var entered = new ManualResetEventSlim();
            using var release = new ManualResetEventSlim();
            bool rotate = mode is "normal" or "cancel" or "close";
            var order = new List<int>();
            void Work() => s.ExecuteSliced(0, (_, slice, ct) =>
            {
                Check(!slice.Checkpoint(ct));
                entered.Set();
                Until(() => s.QueuedOperations == (mode == "normal" ? 2 : 1));
                Check(slice.Checkpoint(ct) == rotate);
                Check(s.IsExecutingOnCurrentThread);
                order.Add(3);
            }, cts.Token);

            Task first = Start(() =>
            {
                if (mode == "nested") s.Execute(_ => Work());
                else Work();
            });
            Check(entered.Wait(5000));
            Task second = Start(() => s.Execute(_ =>
            {
                order.Add(1);
                if (mode is "cancel" or "close") Check(release.Wait(10000));
            }));
            if (mode == "normal") Until(() => s.QueuedOperations == 1);
            Task third = mode == "normal" ? Start(() => s.Execute(_ => order.Add(2))) : Task.CompletedTask;
            if (mode is "cancel" or "close")
            {
                Until(() => s.Handoffs == 1 && s.ActiveCompute == 1 && s.QueuedOperations == 1);
                if (mode == "cancel")
                {
                    cts.Cancel();
                    Until(() => first.IsCompleted);
                    try { first.GetAwaiter().GetResult(); throw new InvalidOperationException("Cancellation missed."); }
                    catch (OperationCanceledException ex) when (ex.CancellationToken == cts.Token) { }
                    Check(s.QueuedOperations == 0);
                }
                else
                {
                    var close = Start(s.Dispose);
                    Until(() => s.IsClosing);
                    Check(!close.IsCompleted);
                    try { s.Execute(_ => { }); throw new InvalidOperationException("Accepted after close."); }
                    catch (EngineException e) when (e.Code == EngineError.Disposed) { }
                    release.Set();
                    Check(close.Wait(5000));
                }
                release.Set();
            }
            if (mode != "cancel") Check(first.Wait(5000));
            Check(Task.WaitAll([second, third], 5000));
            Check(s.Handoffs == (rotate ? 1 : 0));
            Check(s.QueuedOperations == 0 && s.ActiveCompute == 0 && s.HighWaterCompute == 1);
            Check(string.Join(",", order) == (mode switch
            {
                "normal" => "1,2,3", "cancel" => "1", "close" => "1,3", _ => "3,1"
            }));
            if (mode != "close") s.Execute(_ => Check(s.ActiveCompute == 1));
            Console.WriteLine(mode + " OK");
        }
    }
}
