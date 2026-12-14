using Maomi.LLM.Runtime;
static class Check
{
    internal static void True(bool valid, string label) { if (!valid) throw new InvalidOperationException(label); }
    internal static void Equal<T>(T wanted, T actual, string label)
    {
        if (!EqualityComparer<T>.Default.Equals(wanted, actual)) throw new InvalidOperationException($"{label}: expected {wanted}, actual {actual}");
    }
    internal static void Sequence<T>(IEnumerable<T> wanted, IEnumerable<T> actual, string label)
    {
        using var a = wanted.GetEnumerator(); using var b = actual.GetEnumerator(); int index = 0;
        while (a.MoveNext()) { True(b.MoveNext(), label + " missing at " + index); Equal(a.Current, b.Current, label + " at " + index++); }
        True(!b.MoveNext(), label + " has extra elements");
    }
    internal static T Throws<T>(Action action, string label) where T : Exception
    {
        try { action(); } catch (T error) { return error; }
        throw new InvalidOperationException(label + ": expected " + typeof(T).Name);
    }
    internal static void ThrowsEngine(EngineError code, Action action, string label) => Equal(code, Throws<EngineException>(action, label).Code, label);
}

