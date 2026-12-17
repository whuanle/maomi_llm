namespace Maomi.LLM.Web;

public sealed record ModelStatus(string Id, string Task, string Format, long Bytes, string State,
    long Received = 0, string? Error = null, bool AutoStart = false);
