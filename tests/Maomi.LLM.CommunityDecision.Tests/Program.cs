using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal static partial class Program
{
    private const string Evidence = "artifacts/jevos-inference-migration/20261209-model-expansion-01a25920";
    private static readonly string OutputRoot = CreateOutputRoot();
    private static string CreateOutputRoot()
    {
        string path = Environment.GetEnvironmentVariable("MAOMI_DECISION_OUTPUT") ?? Path.Combine("artifacts", "community-decision-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path); return path;
    }
    private static int _checks;
    internal static void Check(bool condition, string message) { if (!condition) throw new InvalidDataException(message); _checks++; }
    private static string Hash(string file) { using var stream = File.OpenRead(file); return Convert.ToHexStringLower(SHA256.HashData(stream)); }
    public static int Main(string[] args)
    {
        try
        {
            string suite = args.Length == 2 && args[0] == "--suite" ? args[1] : args.Length == 0 ? "all" : throw new ArgumentException("Use --suite tokenizer|v5|all");
            if (suite is not ("tokenizer" or "v5" or "all" or "native" or "verdict" or "watt" or "resources" or "native-resources" or "edges" or "facades" or "extended" or "watt-gguf" or "watt-native" or "native-cpu" or "parallel")) throw new ArgumentException("Unknown suite.");
            if (suite is "parallel" or "all") ParallelDecisions();
            if (suite == "native-cpu") NativeCpu();
            if (suite is "watt-gguf" or "watt-native")
            {
                if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("DECISION_CPU_MASK") is string mask)
                    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
                WattExtensions(suite == "watt-native");
            }
            if (suite is "extended" or "all") Extensions();
            if (suite is "tokenizer" or "all") Tokenizers();
            if (suite is "v5" or "all") V5();
            if (suite is "verdict" or "native" or "all") Native("verdict-small");
            if (suite is "watt" or "native" or "all") Native("watt-flash-0.1");
            if (suite is "edges" or "all") WattEdges();
            if (suite is "facades" or "all") NativeFacades();
            if (suite is "resources" or "native-resources" or "all")
                NativeResources().GetAwaiter().GetResult();
            if (suite is "resources" or "all")
                _checks += Maomi.LLM.JevOS.Tests.InferenceTests.Run("G:/models/maomi-bench/jevos-v5/jevos-v5-q8_0.gguf").GetAwaiter().GetResult();
            Console.WriteLine($"PASS {_checks} community decision checks; DynamicCode={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported}");
            return 0;
        }
        catch (Exception error) { Console.Error.WriteLine("FAIL " + error); return 1; }
    }
    private static void Tokenizers()
    {
        foreach (var (model, file) in new[] { ("verdict-small", "tokenizer.json"), ("watt-flash-0.1", "tokenizer/tokenizer.json") })
        {
            string path = $"G:/models/maomi-bench/{model}/{file}";
            using var fixture = JsonDocument.Parse(File.ReadAllBytes($"{Evidence}/{model}-tokenizer-reference.json"));
            Check(Hash(path) == fixture.RootElement.GetProperty("tokenizerSha256").GetString(), model + " tokenizer bytes");
            using var tokenizer = new DecisionTokenizer(File.ReadAllBytes(path));
            TokenizerBoundaries(tokenizer);
            int count = 0;
            foreach (var row in fixture.RootElement.GetProperty("cases").EnumerateArray())
            {
                string text = row.GetProperty("text").GetString()!; bool special = row.GetProperty("addSpecial").GetBoolean();
                int[] expected = row.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                int[] actual = tokenizer.Encode(text, special, 32768);
                Check(actual.SequenceEqual(expected), $"{model} tokenizer case {count}: {row.GetProperty("text").GetRawText()}; expected [{string.Join(' ', expected)}], actual [{string.Join(' ', actual)}]"); count++;
            }
            foreach (string text in new[] { "\ud800", "a\udfff", "\udc00\ud800" })
            { try { tokenizer.Encode(text); throw new InvalidDataException("Malformed Unicode accepted"); } catch (ArgumentException) { _checks++; } }
            using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
            try { tokenizer.Encode("hello", cancellationToken: cancelled.Token); throw new InvalidDataException("Cancellation ignored"); }
            catch (OperationCanceledException error) { Check(error.CancellationToken == cancelled.Token, "Original tokenizer cancel token"); }
            try { tokenizer.Encode(new string('中', 10923)); throw new InvalidDataException("UTF-8 limit ignored"); }
            catch (EngineException error) when (error.Code == EngineError.InputLimitExceeded) { _checks++; }
            if (model == "verdict-small")
            {
                Check(Maomi.LLM.Runtime.Models.Decision.VerdictSmall.VerdictSmallState.Render("\u001c{\"x\":1}\u001f") == "x: 1", "Pinned Python JSON-object whitespace protocol");
                using var decoded = JsonDocument.Parse(File.ReadAllBytes(ExtensionReference + "/verdict-decode-reference.json"));
                foreach (var row in decoded.RootElement.GetProperty("cases").EnumerateArray())
                    Check(tokenizer.DecodeUnigram(row.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32()).ToArray()) == row.GetProperty("text").GetString(), "Pinned HF chunk decoder cleanup");
            }
            Console.WriteLine($"TOKENIZER {model}: {count} independent cases PASS");
        }
    }
    private static void TokenizerBoundaries(DecisionTokenizer tokenizer)
    {
        // Independent IDs from tokenizers 0.22.2 with the same frozen JSON and add_special_tokens=False.
        const string unicode = "\ufb03Ａ 123\n\t4 abc\U0010fffd\U0010fffd漢\U0010fffd";
        int[] expected = tokenizer.IsUnigram
            ? [6, 24500, 284, 37638, 201, 1563, 238, 3, 39353, 3]
            : [235248, 243094, 238801, 235248, 235274, 235284, 235304, 108, 235248, 226, 235310, 20079,
                461, 360, 408, 406, 461, 360, 408, 406, 238293, 461, 360, 408, 406];
        int[] snapshot = tokenizer.Encode(unicode, false, expected.Length);
        Check(snapshot.SequenceEqual(expected), "Normalization, adjacent unknowns and supplementary byte fallback");
        try { tokenizer.Encode(unicode, false, expected.Length - 1); throw new InvalidDataException("Token bound ignored"); }
        catch (EngineException error) when (error.Code == EngineError.InputLimitExceeded) { _checks++; }

        int[] longWord = tokenizer.IsUnigram ? [6, 110777, .. Enumerable.Repeat(83151, 25)] : [476, .. Enumerable.Repeat(84377, 16)];
        string repeated = new string('a', 129);
        int[] sequence = [tokenizer.BosId, .. longWord, .. expected, .. longWord, tokenizer.EosId];
        Check(tokenizer.Encode($"{repeated} {unicode} {repeated}", true, sequence.Length).SequenceEqual(sequence),
            "Long and short words preserve boundaries, merge order and token limits");
        Check(snapshot.SequenceEqual(expected), "Token IDs survive rejection and reuse");
    }
    private static void V5()
    {
        string path = "G:/models/maomi-bench/jevos-v5/jevos-v5-q8_0.gguf";
        Check(Hash(path) == JevOsRuntime.ModelSha256, "V5 source SHA");
        var loader = new ModelLoader(JevOsRuntime.CreateEngineOptions(), adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
        using var cpu = loader.CpuScheduler;
        var wrong = loader.Inspect("G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf");
        Check(wrong.Capability.Compute != Maomi.LLM.Runtime.Formats.Gguf.SupportStatus.Supported && loader.Budget.ReservedBytes == 0, "V5 package rejects v4 without leaks");
        using (var model = loader.Load(path))
        using (var session = model.CreateJevOsSession())
        {
            string qualifier = System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported ? "jit" : "aot";
            using var output = new Utf8JsonWriter(File.Create($"{OutputRoot}/jevos-v5-csharp-{qualifier}.json"), new() { Indented = true });
            output.WriteStartObject(); output.WriteString("modelSha256", JevOsRuntime.ModelSha256); output.WritePropertyName("cases"); output.WriteStartArray();
            using var reference = JsonDocument.Parse(File.ReadAllBytes(Evidence + "/jevos-v5-reference.json"));
            Check(reference.RootElement.GetProperty("modelSha256").GetString() == JevOsRuntime.ModelSha256, "V5 independent reference source");
            int cases = 0; double maxLogit = 0, maxP = 0;
            foreach (var row in reference.RootElement.GetProperty("cases").EnumerateArray())
            {
                string name = row.GetProperty("id").GetString()!, prompt = row.GetProperty("prompt").GetString()!;
                Check(session.TokenizePrompt(prompt).SequenceEqual(row.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32())), "V5 IDs: " + name);
                bool trace = row.GetProperty("traces").EnumerateObject().Any();
                var actual = session.RunPrompt(prompt, trace);
                float[] logits = row.GetProperty("logits").EnumerateArray().Select(x => x.GetSingle()).ToArray();
                double error = Math.Max(Math.Abs(actual.NoLogit - logits[0]), Math.Abs(actual.YesLogit - logits[1]));
                double pError = Math.Abs(actual.YesProbability - row.GetProperty("yesProbability").GetDouble());
                Check(error <= .01 && pError <= .002 && actual.Answer == (row.GetProperty("yesProbability").GetDouble() >= .5), "V5 fixed logit/P/class gate: " + name); maxLogit = Math.Max(maxLogit, error); maxP = Math.Max(maxP, pError);
                foreach (var tensor in row.GetProperty("traces").EnumerateObject())
                {
                    var gold = tensor.Value.EnumerateArray().Select(x => x.GetSingle()).ToArray(); var found = actual.Diagnostics![tensor.Name];
                    Check(gold.Length == found.Count, "V5 trace length"); double abs = 0, dot = 0, aa = 0, bb = 0;
                    for (int i = 0; i < gold.Length; i++) { abs = Math.Max(abs, Math.Abs(gold[i] - found[i])); dot += (double)gold[i] * found[i]; aa += (double)gold[i] * gold[i]; bb += (double)found[i] * found[i]; }
                    Check(abs <= (tensor.Name.StartsWith("embedding", StringComparison.Ordinal) ? 1e-6 : .003) && dot / Math.Sqrt(aa * bb) >= .99999, "V5 fixed hidden gate: " + tensor.Name);
                }
                output.WriteStartObject(); output.WriteString("id", name); output.WriteNumber("noLogit", actual.NoLogit); output.WriteNumber("yesLogit", actual.YesLogit); output.WriteNumber("yesProbability", actual.YesProbability); output.WriteNumber("promptTokens", actual.PromptTokens); output.WriteEndObject(); output.Flush();
                cases++; Console.WriteLine($"V5 REFERENCE {name}: delta={error:G5}, deltaP={pError:G5}");
            }
            output.WriteEndArray(); output.WriteNumber("caseCount", cases); output.WriteNumber("maxLogitError", maxLogit); output.WriteNumber("maxProbabilityError", maxP); output.WriteEndObject(); output.Flush();
            Console.WriteLine($"V5 NUMERIC {cases} cases PASS; maxLogit={maxLogit:R}; maxP={maxP:R}");
        }
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "V5 four counters zero");
    }
}
