using System.Text;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

/// <summary>Synchronous compatibility facade over one Core inference session. No persistent KV.</summary>
public sealed partial class JevOsSession : IDisposable, IAsyncDisposable
{
    private readonly InferenceRuntime _runtime;
    private readonly bool _ownsRuntime;
    private readonly CpuScheduler _cpu;
    private JevOsSession(LoadedModel model, InferenceRuntime runtime, bool ownsRuntime, bool int8 = false)
    {
        _runtime = runtime; _ownsRuntime = ownsRuntime; _cpu = model.CpuScheduler;
        try
        {
            InferenceSession = int8
                ? model.CreateJevOsInt8InferenceSession(runtime)
                : model.CreateJevOsInferenceSession(runtime);
        }
        catch { if (ownsRuntime) runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); throw; }
    }
    internal static JevOsSession Create(LoadedModel model, bool int8 = false)
    {
        ArgumentNullException.ThrowIfNull(model);
        return new(model, model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 0, MaxSessions = 1, MaxTerminalRecords = 0 }), true, int8);
    }
    internal static JevOsSession Create(LoadedModel model, InferenceRuntime runtime)
    { ArgumentNullException.ThrowIfNull(model); ArgumentNullException.ThrowIfNull(runtime); return new(model, runtime, false); }
    /// <summary>The sole Core session behind all sync and task entries. Caller must not submit another task until Completion.</summary>
    public InferenceSession<JevOsRequest, JevOsOutput> InferenceSession { get; }
    public InferenceTask<JevOsOutput> Submit(JevOsRequest request, InferenceSubmissionOptions? options = null, CancellationToken cancellationToken = default)
        => InferenceSession.Submit(request, options, cancellationToken);
    public JevOsResult Run(string evidence, string question, CancellationToken cancellationToken = default)
    {
        CheckOpen(); cancellationToken.ThrowIfCancellationRequested();
        return Execute(JevOsRequest.Run(evidence, question), cancellationToken).Binary!;
    }
    public JevOsResult RunPrompt(string prompt, bool captureDiagnostics = false, CancellationToken cancellationToken = default)
        => Execute(PreparePrompt(prompt, captureDiagnostics, cancellationToken), cancellationToken).Binary!;
    public IReadOnlyList<JevOsResult> RunBatch(ReadOnlySpan<(string Evidence, string Question)> items, CancellationToken cancellationToken = default)
    {
        CheckOpen(); cancellationToken.ThrowIfCancellationRequested();
        return Execute(JevOsRequest.RunBatch(items), cancellationToken).Batch!;
    }
    public JevOsResult RunTokens(ReadOnlySpan<int> promptTokens, bool captureDiagnostics = false, CancellationToken cancellationToken = default)
    {
        CheckOpen(); cancellationToken.ThrowIfCancellationRequested();
        return Execute(JevOsRequest.RunTokens(promptTokens, captureDiagnostics), cancellationToken).Binary!;
    }
    public int[] TokenizePrompt(string text, bool addBos = false, int maxTokens = JevOsRuntime.MaximumPromptTokens, CancellationToken cancellationToken = default)
    {
        CheckOpen(); cancellationToken.ThrowIfCancellationRequested();
        return Execute(JevOsRequest.TokenizePrompt(text, addBos, maxTokens), cancellationToken).Tokens!.ToArray();
    }
    private JevOsRequest PreparePrompt(string prompt, bool diagnostics, CancellationToken token)
    { CheckOpen(); token.ThrowIfCancellationRequested(); return JevOsRequest.RunPrompt(prompt, diagnostics); }
    private void CheckOpen()
    { if (InferenceSession.Snapshot.Closing) throw new EngineException(EngineError.Disposed, "Session is disposed or closing.", "session"); }
    private JevOsOutput Execute(JevOsRequest input, CancellationToken token)
    {
        CheckOpen(); token.ThrowIfCancellationRequested();
        if (_cpu.IsExecutingOnCurrentThread)
            throw new InvalidOperationException("A synchronous JevOS call cannot wait for a Core task while holding the shared CPU permit. Submit and await outside the compute callback.");
        // This wait is on the host caller, never from inside an operation or an occupied CPU permit.
        var result = Submit(input, cancellationToken: token).Completion.GetAwaiter().GetResult();
        if (result.Status == InferenceTaskStatus.Completed) return result.Output!;
        if (result.Status == InferenceTaskStatus.Cancelled) throw new OperationCanceledException(result.Error?.Message, token);
        if (result.Status == InferenceTaskStatus.TimedOut) throw new TimeoutException(result.Error?.Message);
        throw InferenceCompatibility.CreateException(result.Error);
    }
    public void Dispose() => DisposeAsync().AsTask().GetAwaiter().GetResult();
    public async ValueTask DisposeAsync()
    {
        try { await InferenceSession.DisposeAsync().ConfigureAwait(false); }
        finally { if (_ownsRuntime) await _runtime.DisposeAsync().ConfigureAwait(false); }
    }
    private static readonly UTF8Encoding Utf8 = new(false, true);
    internal const string EvidenceHeader = "<s><evidence>\n";
    public static string BuildPrompt(string evidence, string question)
    {
        ArgumentNullException.ThrowIfNull(evidence); ArgumentNullException.ThrowIfNull(question);
        if (evidence.Length > JevOsRuntime.MaximumInputUtf8Bytes || question.Length > JevOsRuntime.MaximumInputUtf8Bytes)
            throw new EngineException(EngineError.InputLimitExceeded, "Input exceeds JevOS byte limit.", "input");
        if (evidence.Contains("</evidence>", StringComparison.OrdinalIgnoreCase)) throw new ArgumentException("Evidence must not contain a closing evidence tag.", nameof(evidence));
        const string first = EvidenceHeader, middle = "\n</evidence>\n\nQuestion: ", last = "\nAnswer:";
        int bytes;
        try { bytes = checked(Utf8.GetByteCount(evidence) + Utf8.GetByteCount(question) + first.Length + middle.Length + last.Length); }
        catch (EncoderFallbackException error) { throw new ArgumentException("Input contains invalid UTF-16.", nameof(evidence), error); }
        catch (OverflowException) { throw new EngineException(EngineError.InputLimitExceeded, "Input exceeds JevOS byte limit.", "input"); }
        if (bytes > JevOsRuntime.MaximumInputUtf8Bytes) throw new EngineException(EngineError.InputLimitExceeded, "Input exceeds 32768 UTF-8 bytes including prompt.", "input");
        return string.Concat(first, Strip(evidence), middle, Strip(question), last);
    }
    private static string Strip(string text)
    {
        static bool Space(char c) => char.IsWhiteSpace(c) || c is >= '\u001c' and <= '\u001f';
        int b = 0, e = text.Length; while (b < e && Space(text[b])) b++; while (e > b && Space(text[e - 1])) e--;
        return text[b..e];
    }
}
