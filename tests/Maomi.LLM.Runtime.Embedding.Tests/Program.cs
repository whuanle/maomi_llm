using Maomi.LLM.Runtime.Models.Embedding;

(string Name, Action Run)[] tests =
[
    ("caller-source-is-copied-once-and-snapshotted", Ownership),
    ("vector-is-readonly", Readonly),
    ("span-source-outlives-stack", StackSource),
    ("empty-vector-rejected", () => Throws<ArgumentException>(() => new EmbeddingResult([], 0, false))),
    ("nonfinite-vector-rejected", Nonfinite),
    ("negative-token-count-rejected", () => Throws<ArgumentOutOfRangeException>(() => new EmbeddingResult([1], -1, false))),
    ("public-interface-and-options", PublicContract),
    ("contracts-have-no-core-or-model-dependency", Dependencies),
];
int failed = 0;
foreach (var test in tests)
{
    try { test.Run(); Console.WriteLine($"PASS {test.Name}"); }
    catch (Exception ex) { failed++; Console.Error.WriteLine($"FAIL {test.Name}: {ex}"); }
}
Console.WriteLine($"Tests: {tests.Length}, passed: {tests.Length - failed}, failed: {failed}");
return failed == 0 ? 0 : 1;

static void Require(bool condition) { if (!condition) throw new InvalidOperationException("Contract assertion failed."); }
static void Throws<T>(Action run) where T : Exception
{
    try { run(); }
    catch (T) { return; }
    throw new InvalidOperationException($"Expected {typeof(T).Name}.");
}
static void Ownership()
{
    float[] source = [1, -2, 0];
    var result = new EmbeddingResult(source, 0, true);
    source[0] = 99;
    Array.Clear(source);
    Require(result.Vector.SequenceEqual(new float[] { 1, -2, 0 }));
    Require(result.TokenCount == 0 && result.Truncated);
}
static void Readonly()
{
    var result = new EmbeddingResult([1, 2], 3, false);
    Require(result.Vector is not float[]);
    var list = (IList<float>)result.Vector;
    Require(list.IsReadOnly);
    Throws<NotSupportedException>(() => list[0] = 99);
    Throws<NotSupportedException>(() => list.Add(3));
    Require(result.Vector[0] == 1 && result.Vector.Count == 2);
}
static EmbeddingResult FromStack()
{
    Span<float> source = stackalloc float[] { 1, 2, 3 };
    var result = new EmbeddingResult(source, 7, false);
    source.Fill(-1);
    return result;
}
static void StackSource() => Require(FromStack().Vector.SequenceEqual(new float[] { 1, 2, 3 }));
static void Nonfinite()
{
    foreach (float value in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        Throws<ArgumentException>(() => new EmbeddingResult([1, value], 1, false));
    var finite = new EmbeddingResult([float.MaxValue, float.MinValue, -0f], 0, false);
    Require(finite.Vector.Count == 3);
}
static void PublicContract()
{
    Require(!new EmbeddingSessionOptions().RejectTruncation);
    Require((new EmbeddingSessionOptions { RejectTruncation = true } with { }).RejectTruncation);
    using IEmbeddingSession session = new ContractSession();
    Require(session.Run("sample").TokenCount == 1);
    using var cancellation = new CancellationTokenSource();
    cancellation.Cancel();
    Throws<OperationCanceledException>(() => session.Run("sample", cancellation.Token));
}
static void Dependencies()
{
    var references = typeof(EmbeddingResult).Assembly.GetReferencedAssemblies();
    Require(references.Length > 0);
    Require(references.All(reference => reference.Name is not null && (reference.Name == "mscorlib" || reference.Name == "netstandard" || reference.Name.StartsWith("System.", StringComparison.Ordinal))));
    Require(typeof(IEmbeddingSession).Assembly == typeof(EmbeddingResult).Assembly);
    Require(typeof(EmbeddingSessionOptions).Assembly == typeof(EmbeddingResult).Assembly);
}

sealed class ContractSession : IEmbeddingSession
{
    public EmbeddingResult Run(string input, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(input);
        cancellationToken.ThrowIfCancellationRequested();
        return new([1], 1, false);
    }
    public void Dispose() { }
}
