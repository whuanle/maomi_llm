using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;

internal static partial class Program
{
    private static ModelAdapter Adapter(string model) => model == "verdict-small" ? VerdictSmallRuntime.Adapter : WattFlashRuntime.Adapter;
    private static string ModelHash(string model) => model == "verdict-small" ? VerdictSmallRuntime.ModelSha256 : WattFlashRuntime.ModelSha256;
    private static string ModelPath(string model) => $"G:/models/maomi-bench/{model}/{model}-maomi-f32.gguf";
    private static InferenceProgram<DecisionWork, DecisionOutput> NativeProgram(string model, LoadedModel loaded)
        => model == "verdict-small" ? new VerdictSmallProgram(loaded.Kernels) : new WattFlashProgram(loaded.Kernels);
    private static DecisionRequest ParseRequest(JsonElement request, bool diagnostics)
    {
        List<DecisionQuestion> questions = new();
        foreach (var p in request.GetProperty("questions").EnumerateObject())
        {
            var q = p.Value; string instruction = q.TryGetProperty("instructions", out var ins) && ins.ValueKind == JsonValueKind.String ? ins.GetString()! : "";
            string kind = q.GetProperty("type").GetString()!;
            if (kind == "choice") questions.Add(DecisionQuestion.Choose(p.Name, instruction,
                q.GetProperty("criteria").EnumerateObject().Select(x => new DecisionOption(x.Name, x.Value.ValueKind == JsonValueKind.Null ? null : x.Value.GetString())).ToArray()));
            else if (kind == "score") questions.Add(DecisionQuestion.Score(p.Name, instruction, q.GetProperty("criteria").EnumerateArray().Select(x => x.GetString()!).ToArray()));
            else
            {
                string? no = null, yes = null;
                if (q.TryGetProperty("criteria", out var criteria))
                { if (criteria.TryGetProperty("false", out var f) && f.ValueKind == JsonValueKind.String) no = f.GetString(); if (criteria.TryGetProperty("true", out var t) && t.ValueKind == JsonValueKind.String) yes = t.GetString(); }
                questions.Add(DecisionQuestion.Noul(p.Name, instruction, no, yes));
            }
        }
        return new(request.GetProperty("state").GetString()!, questions, diagnostics);
    }
    private static void Native(string name)
    {
        string path = ModelPath(name); Check(Hash(path) == ModelHash(name), name + " derived model SHA");
        var loader = new ModelLoader(new EngineOptions { MaxControlledBytes = 2L * 1024 * 1024 * 1024, MaxSessions = 4, MaxCpuConcurrency = 2 }, adapters: new ModelAdapterRegistry(Adapter(name)));
        using var cpu = loader.CpuScheduler;
        string qualifier = System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported ? "jit" : "aot";
        using var output = new Utf8JsonWriter(File.Create($"{OutputRoot}/{name}-csharp-{qualifier}.json"), new() { Indented = true });
        output.WriteStartObject(); output.WriteString("model", name); output.WriteString("modelSha256", ModelHash(name)); output.WritePropertyName("cases"); output.WriteStartArray();
        double maxLogit = 0, maxProbability = 0, maxHidden = 0; int count = 0;
        using (var model = loader.Load(path))
        {
            Console.WriteLine($"NATIVE {name} loaded; ISA={model.Kernels.Mode}/FMA={model.Kernels.UsesFma}; controlled={model.ControlledBytes}");
            using var sync = new DecisionSession(model, Adapter(name), NativeProgram(name, model));
            using var reference = JsonDocument.Parse(File.ReadAllBytes($"{Evidence}/{name}-reference.json"));
            Check(Hash($"G:/models/maomi-bench/{name}/model.safetensors") == reference.RootElement.GetProperty("sourceSha256").GetString(), "Original source weight identity");
            foreach (var row in reference.RootElement.GetProperty("cases").EnumerateArray())
            {
                string id = row.GetProperty("id").GetString()!; var input = ParseRequest(row.GetProperty("request"), true);
                long started = Stopwatch.GetTimestamp(); var completed = sync.Submit(DecisionWork.Run(input)).Completion.GetAwaiter().GetResult();
                Check(completed.Status == InferenceTaskStatus.Completed, name + "/" + id + ": " + completed.Error?.Message);
                var value = completed.Output!; double caseHidden = 0, caseLogit = 0, caseP = 0;
                if (name == "verdict-small")
                {
                    var expectedSequences = row.GetProperty("sequences").EnumerateArray().ToArray();
                    Check(value.Sequences!.Count == expectedSequences.Length, "Verdict sequence count");
                    Dictionary<string, int> roleIndices = new(StringComparer.Ordinal);
                    for (int i = 0; i < expectedSequences.Length; i++)
                    {
                        var expected = expectedSequences[i]; var actual = value.Sequences[i];
                        string role = expected.GetProperty("role").GetString()!;
                        int occurrence = roleIndices.GetValueOrDefault(role); roleIndices[role] = occurrence + 1;
                        string actualRole = role == "state" ? role : role + "/" + occurrence;
                        Check(actual.Role == actualRole && actual.Ids.SequenceEqual(expected.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32())), "Verdict rendered token IDs: " + id + "/" + actualRole);
                        var gold = expected.GetProperty("embedding").EnumerateArray().Select(x => x.GetSingle()).ToArray();
                        CompareVector(gold, value.Result!.Diagnostics!["sequence/" + actual.Role], .003, ref caseHidden, id + " normalized embedding");
                    }
                }
                else
                {
                    Check(value.Layout!.Ids.SequenceEqual(row.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32())), "Watt packed IDs: " + id);
                    Check(value.Layout.Positions.SequenceEqual(row.GetProperty("positions").EnumerateArray().Select(x => x.GetInt32())), "Watt reset positions: " + id);
                    Check(value.Layout.Segments.SequenceEqual(row.GetProperty("segments").EnumerateArray().Select(x => x.GetInt32())), "Watt segments: " + id);
                    var markers = row.GetProperty("markers").EnumerateArray().ToArray(); Check(value.Layout.Markers.Count == markers.Length, "Watt marker question count");
                    for (int i = 0; i < markers.Length; i++) Check(value.Layout.Markers[i].SequenceEqual(markers[i].EnumerateArray().Select(x => x.GetInt32())), "Watt markers: " + id);
                }
                foreach (var trace in row.GetProperty("traces").EnumerateObject())
                    CompareVector(trace.Value.EnumerateArray().Select(x => x.GetSingle()).ToArray(), value.Result!.Diagnostics![trace.Name], .003, ref caseHidden, id + "/" + trace.Name);
                var expectedAnswers = row.GetProperty("answers").EnumerateArray().ToArray(); Check(expectedAnswers.Length == value.Result!.Answers.Count, "Native answer count");
                output.WriteStartObject(); output.WriteString("id", id); output.WritePropertyName("answers"); output.WriteStartArray();
                for (int i = 0; i < expectedAnswers.Length; i++)
                {
                    var expected = expectedAnswers[i]; var actual = value.Result.Answers[i];
                    float[] gold = expected.GetProperty("logits").EnumerateArray().Select(x => x.GetSingle()).ToArray();
                    double[] ps = expected.GetProperty("probabilities").EnumerateArray().Select(x => x.GetDouble()).ToArray();
                    Check(actual.Id == expected.GetProperty("id").GetString() && actual.Logits.Count == gold.Length, "Native result attribution");
                    for (int j = 0; j < gold.Length; j++) { caseLogit = Math.Max(caseLogit, Math.Abs(actual.Logits[j] - gold[j])); caseP = Math.Max(caseP, Math.Abs(actual.Probabilities[j] - ps[j])); }
                    Check(actual.BestIndex == Array.IndexOf(ps, ps.Max()), "Independent argmax: " + id);
                    output.WriteStartObject(); output.WriteString("id", actual.Id); output.WriteString("label", actual.Label); output.WriteNumber("bestIndex", actual.BestIndex);
                    output.WriteNumber("confidence", actual.Confidence); if (actual.ExpectedLevel is { } level) output.WriteNumber("expectedLevel", level); if (actual.YesProbability is { } yes) output.WriteNumber("yesProbability", yes);
                    output.WritePropertyName("logits"); output.WriteStartArray(); foreach (var z in actual.Logits) output.WriteNumberValue(z); output.WriteEndArray();
                    output.WritePropertyName("probabilities"); output.WriteStartArray(); foreach (var p in actual.Probabilities) output.WriteNumberValue(p); output.WriteEndArray(); output.WriteEndObject();
                }
                output.WriteEndArray(); output.WriteNumber("maxLogitError", caseLogit); output.WriteNumber("maxProbabilityError", caseP); output.WriteNumber("maxHiddenError", caseHidden); output.WriteNumber("elapsedMs", Stopwatch.GetElapsedTime(started).TotalMilliseconds); output.WriteEndObject(); output.Flush();
                Console.WriteLine($"NATIVE {name}/{id}: logits delta={caseLogit:G6}; P delta={caseP:G6}; hidden delta={caseHidden:G6}");
                Check(caseLogit <= .01 && caseP <= .002, name + "/" + id + " fixed independent numeric gates");
                maxLogit = Math.Max(maxLogit, caseLogit); maxProbability = Math.Max(maxProbability, caseP); maxHidden = Math.Max(maxHidden, caseHidden); count++;
            }
        }
        output.WriteEndArray(); output.WriteNumber("caseCount", count); output.WriteNumber("maxLogitError", maxLogit); output.WriteNumber("maxProbabilityError", maxProbability); output.WriteNumber("maxHiddenError", maxHidden);
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "Native final four counters zero");
        output.WriteBoolean("fourCountersZero", true); output.WriteEndObject(); output.Flush();
        Console.WriteLine($"NATIVE {name}: {count} cases PASS; maxLogit={maxLogit:R}; maxP={maxProbability:R}; resources zero");
    }
    private static void CompareVector(float[] expected, IReadOnlyList<float> actual, double threshold, ref double maximum, string name)
    {
        Check(expected.Length == actual.Count, name + " length"); double abs = 0, dot = 0, aa = 0, bb = 0;
        for (int i = 0; i < expected.Length; i++) { abs = Math.Max(abs, Math.Abs(expected[i] - actual[i])); dot += (double)expected[i] * actual[i]; aa += (double)expected[i] * expected[i]; bb += (double)actual[i] * actual[i]; }
        maximum = Math.Max(maximum, abs); double cosine = aa == 0 || bb == 0 ? 1 : dot / Math.Sqrt(aa * bb);
        Check(abs <= threshold && cosine >= .99999, $"{name} independent hidden gate: abs={abs:R}, cosine={cosine:R}");
    }
}
