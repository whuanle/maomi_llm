using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

static partial class Suite
{
    internal static void RunCorpus(string modelsRoot, string referenceRoot, string profile, string output)
    {
        string sha = profile switch
        {
            "m2m100-418m" => LargeSha256, "small100" => SmallSha256,
            _ => throw new ArgumentOutOfRangeException(nameof(profile))
        };
        byte[] indexBytes = File.ReadAllBytes(Path.Combine(referenceRoot, "index.json"));
        Check.Equal(IndexSha256, Digest(indexBytes), "frozen index");
        using var index = JsonDocument.Parse(indexBytes);
        string predictions = VerifyReference(index.RootElement.GetProperty("files"), referenceRoot, profile + "/predictions.json");
        using var reference = JsonDocument.Parse(File.ReadAllBytes(predictions));
        var loader = CreateLoader(sha);
        using var model = loader.Load(Path.Combine(modelsRoot, profile, "maomi-m2m100-f32", "model.safetensors"));
        using var session = model.CreateM2M100TranslationSession(new() { MaxNewTokens = 160 });
        using var writer = new StreamWriter(new FileStream(output, FileMode.CreateNew, FileAccess.Write, FileShare.Read)) { AutoFlush = true };
        int matched = 0, total = 0;
        foreach (var section in new[] { "translations", "multilingual" })
        {
            var rows = reference.RootElement.GetProperty(section);
            Check.Equal(section == "translations" ? 56 : 4, rows.GetArrayLength(), section + " row count");
            foreach (var row in rows.EnumerateArray())
            {
                var request = new M2M100TranslationRequest(Text(row, "text"), Text(row, "source_language"), Text(row, "target_language"));
                string id = row.TryGetProperty("id", out var identity) ? identity.GetString()! : $"multi-{request.SourceLanguage}-{request.TargetLanguage}";
                var previous = session.Snapshot;
                var actual = session.Run(request);
                var snapshot = session.Snapshot;
                int[] ids = Ids(row, "output_ids");
                bool limit = ids.Length == 161;
                bool parity = actual.TokenIds.SequenceEqual(ids) && actual.GeneratedTokenIds.SequenceEqual(ids.Skip(1)) &&
                    actual.Text == Text(row, "output") && actual.SourceTokenCount == row.GetProperty("input_ids").GetArrayLength() &&
                    actual.GeneratedTokenCount == ids.Length - 1 && actual.TokenIds[^1] == 2 &&
                    actual.ForcedEos == limit && actual.ReachedTokenLimit == limit &&
                    snapshot.CachedTokenCount == actual.GeneratedTokenCount && snapshot.SequenceId != previous.SequenceId;
                total++;
                if (parity) matched++;
                writer.WriteLine(JsonSerializer.Serialize(new CorpusRow(profile, section, id, request.Source, request.SourceLanguage,
                    request.TargetLanguage, actual.Text, actual.TokenIds, actual.GeneratedTokenIds, actual.SourceTokenCount,
                    actual.GeneratedTokenCount, actual.ReachedTokenLimit, actual.ForcedEos, snapshot.CachedTokenCount,
                    snapshot.SequenceId.ToString(), parity), CorpusJson.Default.CorpusRow));
                Console.WriteLine($"{profile} {total}/60 {id} generated={actual.GeneratedTokenCount} parity={parity}");
            }
        }
        session.Dispose();
        model.Dispose();
        Check.Equal(0L, loader.Budget.ReservedBytes, "all owners closed");
        Check.Equal(60, matched, "complete sequence and text matches");
    }
}
internal record CorpusRow(string profile, string section, string id, string Source, string SourceLanguage, string TargetLanguage,
    string Text, IReadOnlyList<int> TokenIds, IReadOnlyList<int> GeneratedTokenIds, int SourceTokenCount, int GeneratedTokenCount,
    bool ReachedTokenLimit, bool ForcedEos, int CachedTokenCount, string sequence, bool parity);

[System.Text.Json.Serialization.JsonSerializable(typeof(CorpusRow))]
internal partial class CorpusJson : System.Text.Json.Serialization.JsonSerializerContext;