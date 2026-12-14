using Maomi.LLM.Runtime.Models.Jev;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;

namespace Maomi.LLM.Cli;

internal static class RunJevCommand
{
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);

    internal static async Task<int> RunAsync(string modelPath, string eventsPath, CancellationToken ct)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        ModelDescriptor descriptor = loader.Inspect(modelPath, ct);
        int status = ExitCodes.For(descriptor.Capability);
        if (status != 0)
        {
            foreach (var issue in descriptor.Capability.Issues)
                Console.Error.WriteLine(JsonSerializer.Serialize(new ErrorOutput(issue.Code.ToString(), issue.Message), CliJsonContext.Default.ErrorOutput));
            return status;
        }
        using LoadedModel loaded = loader.Load(modelPath, ct);
        using JevSession session = loaded.CreateJevSession();
        using FileStream stream = new(eventsPath, FileMode.Open, FileAccess.Read, FileShare.Read,
            bufferSize: 1, FileOptions.Asynchronous | FileOptions.SequentialScan);
        BoundedEventReader reader = new(stream);
        int line = 0;
        while (await reader.ReadAsync(ct) is { } bytes)
        {
            line++;
            (sbyte[] features, string name) = Parse(bytes, line);
            JevResult result = session.Run(features, name, ct);
            // Successful Run committed this event; a later failure cannot retract earlier output.
            Console.WriteLine(JsonSerializer.Serialize(new EventOutput(line, result.Logits.Select(v => (int)v).ToArray(),
                result.Scores.Select(v => (int)v).ToArray(), result.NextState.Select(v => (int)v).ToArray()), CliJsonContext.Default.EventOutput));
        }
        return 0;
    }

    private static (sbyte[], string) Parse(ReadOnlyMemory<byte> bytes, int line)
    {
        try
        {
            string text = StrictUtf8.GetString(bytes.Span);
            using JsonDocument document = JsonDocument.Parse(text, new JsonDocumentOptions { MaxDepth = 16 });
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object) throw Invalid(line, "Expected an event object.");
            JsonElement features = default, name = default;
            int seenFeatures = 0, seenName = 0;
            foreach (JsonProperty property in root.EnumerateObject())
            {
                if (property.NameEquals("features")) { features = property.Value; seenFeatures++; }
                else if (property.NameEquals("name")) { name = property.Value; seenName++; }
                else throw Invalid(line, "Unknown event field.");
            }
            if (seenFeatures != 1 || seenName != 1) throw Invalid(line, "Exactly one features and name field are required.");
            if (features.ValueKind != JsonValueKind.Array) throw Invalid(line, "features must be an array.");
            if (features.GetArrayLength() != 16) throw new CliInputException("InputLimitExceeded", $"Line {line}: features must contain exactly 16 integers.", 4);
            sbyte[] values = new sbyte[16];
            int i = 0;
            foreach (JsonElement item in features.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.Number) throw Invalid(line, "Each feature must be an integer.");
                if (!item.TryGetInt32(out int value))
                {
                    string raw = item.GetRawText();
                    if (raw.Contains('.') || raw.Contains('e') || raw.Contains('E')) throw Invalid(line, "Each feature must be an integer.");
                    throw new CliInputException("InputLimitExceeded", $"Line {line}: feature outside [-128,127].", 4);
                }
                if (value is < -128 or > 127) throw new CliInputException("InputLimitExceeded", $"Line {line}: feature outside [-128,127].", 4);
                values[i++] = (sbyte)value;
            }
            if (name.ValueKind != JsonValueKind.String) throw Invalid(line, "name must be a string.");
            string filename = name.GetString()!;
            for (i = 0; i < filename.Length; i++)
                if (char.IsSurrogate(filename[i]) && (!char.IsHighSurrogate(filename[i]) ||
                    ++i == filename.Length || !char.IsLowSurrogate(filename[i]))) throw Invalid(line, "Invalid Unicode in name.");
            return (values, filename);
        }
        catch (Exception e) when (e is JsonException or DecoderFallbackException or InvalidOperationException)
        { throw Invalid(line, "Invalid JSON, UTF-8 or Unicode string."); }
    }

    private static CliInputException Invalid(int line, string message) => new("InvalidEvent", $"Line {line}: {message}", 1);
}
