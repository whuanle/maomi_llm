using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using V4 = Maomi.LLM.Runtime.Models.Jev.JevOS;
using Q4 = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;
using V5 = Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

namespace Maomi.LLM.Cli;

internal static class DecisionCommand
{
    internal static async Task<int> RunAsync(string[] args, CancellationToken token)
    {
        Dictionary<string, string> options = new(StringComparer.Ordinal);
        if (args.Length % 2 != 0) throw new ArgumentException("Decision options need values.");
        for (int i = 0; i < args.Length; i += 2)
            if (args[i] is not ("--profile" or "--model" or "--input" or "--request-id" or "--timeout-ms" or "--cancel-after-ms" or "--sha256" or "--int8-activations") || !options.TryAdd(args[i], args[i + 1]))
                throw new ArgumentException("Unknown or duplicate decision option.");
        string Required(string key) => options.TryGetValue(key, out string? value) ? value : throw new ArgumentException("Missing " + key);
        string profile = Required("--profile"), path = Required("--model");
        bool jev = profile is "jevos-v4" or "jevos-v4-q4" or "jevos-v5";
        if (!jev && profile is not ("verdict-small" or "watt-flash"))
            throw new CliInputException("UnsupportedProfile", "Use an explicit supported decision profile.", 2);
        bool int8 = false;
        if (options.TryGetValue("--int8-activations", out var activationMode))
        {
            if (!jev)
                throw new CliInputException("UnsupportedProfile", "--int8-activations requires a JevOS profile.", 2);
            if (!bool.TryParse(activationMode, out int8))
                throw new CliInputException("InvalidArgument", "--int8-activations expects true or false.", 2);
        }
        using var input = ReadInput(Required("--input"));
        var root = input.RootElement;
        string operation = root.GetProperty("operation").GetString() ?? throw new ArgumentException("Operation is required.");
        if (jev ? operation is not ("choose" or "score" or "noul" or "run" or "run-batch" or "run-prompt" or "run-tokens" or "tokenize") : operation is not ("choose" or "score" or "noul" or "run" or "tokenize"))
            throw new CliInputException("UnsupportedOperation", "Operation is unsupported for the selected profile.", 2);
        var submission = new InferenceSubmissionOptions
        {
            RequestId = options.GetValueOrDefault("--request-id"),
            Timeout = options.TryGetValue("--timeout-ms", out var ms) ? TimeSpan.FromMilliseconds(long.Parse(ms, CultureInfo.InvariantCulture)) : Timeout.InfiniteTimeSpan
        };
        using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(token);
        string Text(string key) => root.GetProperty(key).GetString() ?? throw new ArgumentException("Expected string " + key);
        string[] Strings(string key) => root.GetProperty(key).EnumerateArray().Select(x => x.GetString() ?? throw new ArgumentException("Expected string array.")).ToArray();
        string instructions = root.TryGetProperty("instructions", out var ins) ? ins.GetString() ?? "" : "";
        (string Evidence, string Question)[] BatchItems()
        {
            if (!root.TryGetProperty("items", out var items) || items.ValueKind != JsonValueKind.Array ||
                items.GetArrayLength() is < 2 or > 3)
                throw new ArgumentException("run-batch requires two or three items.");
            var pairs = new (string, string)[items.GetArrayLength()];
            int i = 0;
            foreach (var item in items.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.Object || !item.TryGetProperty("state", out var state) ||
                    state.ValueKind != JsonValueKind.String || !item.TryGetProperty("instructions", out var question) ||
                    question.ValueKind != JsonValueKind.String)
                    throw new ArgumentException("Each batch item requires state and instructions strings.");
                pairs[i++] = (state.GetString()!, question.GetString()!);
            }
            return pairs;
        }
        if (profile == "jevos-v4")
        {
            var request = operation switch
            {
                "tokenize" => V4.JevOsRequest.TokenizePrompt(Text("text")),
                "run-batch" => V4.JevOsRequest.RunBatch(BatchItems()),
                "run-prompt" => V4.JevOsRequest.RunPrompt(Text("prompt")),
                "run-tokens" => V4.JevOsRequest.RunTokens(root.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32()).ToArray()),
                "choose" => V4.JevOsRequest.Choose(Text("state"), instructions, Strings("candidates")),
                "score" => V4.JevOsRequest.Score(Text("state"), instructions, Strings("levels")),
                _ => V4.JevOsRequest.Run(Text("state"), instructions)
            };
            return await Execute(path, V4.JevOsRuntime.CreateEngineOptions(),
                int8 ? V4.JevOsRuntime.Int8Adapter : V4.JevOsRuntime.Adapter, request,
                static (m,r) => V4.JevOsRuntime.CreateJevOsInferenceSession(m,r), static (w,v) => JsonSerializer.Serialize(w,v,CliJsonContext.Default.JevV4Output), submission, options, cancellation.Token);
        }
        if (profile == "jevos-v4-q4")
        {
            var request = operation switch
            {
                "tokenize" => Q4.JevOsRequest.TokenizePrompt(Text("text")),
                "run-batch" => Q4.JevOsRequest.RunBatch(BatchItems()),
                "run-prompt" => Q4.JevOsRequest.RunPrompt(Text("prompt")),
                "run-tokens" => Q4.JevOsRequest.RunTokens(root.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32()).ToArray()),
                "choose" => Q4.JevOsRequest.Choose(Text("state"), instructions, Strings("candidates")),
                "score" => Q4.JevOsRequest.Score(Text("state"), instructions, Strings("levels")),
                _ => Q4.JevOsRequest.Run(Text("state"), instructions)
            };
            InferenceSession<Q4.JevOsRequest, Q4.JevOsOutput> CreateSession(LoadedModel model, InferenceRuntime runtime)
            {
                if (!int8) return Q4.JevOsRuntime.CreateJevOsInferenceSession(model, runtime);
                try { return Q4.JevOsRuntime.CreateJevOsInt8InferenceSession(model, runtime, null); }
                catch (PlatformNotSupportedException error)
                {
                    throw new CliInputException(nameof(EngineError.UnsupportedInstructionSet), error.Message,
                        ExitCodes.For(EngineError.UnsupportedInstructionSet));
                }
            }
            return await Execute(path, Q4.JevOsRuntime.CreateEngineOptions(), Q4.JevOsRuntime.Adapter, request, CreateSession,
                static (writer, value) => JsonSerializer.Serialize(writer, value, CliJsonContext.Default.JevV4Q4Output),
                submission, options, cancellation.Token);
        }
        if (profile == "jevos-v5")
        {
            var request = operation switch
            {
                "tokenize" => V5.JevOsRequest.TokenizePrompt(Text("text")),
                "run-batch" => V5.JevOsRequest.RunBatch(BatchItems()),
                "run-prompt" => V5.JevOsRequest.RunPrompt(Text("prompt")),
                "run-tokens" => V5.JevOsRequest.RunTokens(root.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32()).ToArray()),
                "choose" => V5.JevOsRequest.Choose(Text("state"), instructions, Strings("candidates")),
                "score" => V5.JevOsRequest.Score(Text("state"), instructions, Strings("levels")),
                _ => V5.JevOsRequest.Run(Text("state"), instructions)
            };
            return await Execute(path, V5.JevOsRuntime.CreateEngineOptions(),
                int8 ? V5.JevOsRuntime.Int8Adapter : V5.JevOsRuntime.Adapter, request,
                static (m,r) => V5.JevOsRuntime.CreateJevOsInferenceSession(m,r), static (w,v) => JsonSerializer.Serialize(w,v,CliJsonContext.Default.JevV5Output), submission, options, cancellation.Token);
        }
        DecisionWork work;
        if (operation == "tokenize") work = DecisionWork.Tokenize(Text("text"));
        else
        {
            string state = profile == "verdict-small" ? VerdictSmallState.Render(root.GetProperty("state")) : Text("state");
            DecisionQuestion Question(string id, JsonElement q, string kind, string instruction) => kind switch
            {
                "choose" => DecisionQuestion.Choose(id, instruction, q.GetProperty("options").EnumerateArray().Select(x => new DecisionOption(x.GetProperty("label").GetString()!, x.TryGetProperty("description", out var d) ? d.GetString() : null)).ToArray()),
                "score" => DecisionQuestion.Score(id, instruction, q.GetProperty("levels").EnumerateArray().Select(x => x.GetString()!).ToArray()),
                "noul" => DecisionQuestion.Noul(id, instruction),
                _ => throw new CliInputException("UnsupportedOperation", "Unsupported question operation.", 2)
            };
            var questions = operation == "run" ? root.GetProperty("questions").EnumerateArray().Select(q => Question(q.GetProperty("id").GetString()!, q, q.GetProperty("operation").GetString()!, q.TryGetProperty("instructions", out var t) ? t.GetString() ?? "" : "")).ToArray()
                : [Question("answer", root, operation, instructions)];
            work = DecisionWork.Run(new DecisionRequest(state, questions));
        }
        return profile == "verdict-small"
            ? await Execute(path, VerdictSmallRuntime.CreateEngineOptions(), VerdictSmallRuntime.Adapter, work, static (m,r) => m.CreateVerdictSmallInferenceSession(r), WriteDecision, submission, options, cancellation.Token)
            : await Execute(path, WattFlashRuntime.CreateEngineOptions(), WattFlashRuntime.Adapter, work, static (m,r) => m.CreateWattFlashInferenceSession(r), WriteDecision, submission, options, cancellation.Token);
    }
    private static void WriteDecision(Utf8JsonWriter writer, DecisionOutput output)
    {
        var result = output.Result;
        var value = new DecisionCliOutput(result is null ? null : new(result.Answers.Select(a => new DecisionCliAnswer(a.Id,a.Kind.ToString(),a.BestIndex,a.Label,a.Confidence,a.Entropy,a.ExpectedLevel,a.YesProbability,a.Logits.ToArray(),a.Probabilities.ToArray())).ToArray(),result.ComputedTokens,result.Diagnostics),
            output.Tokens?.ToArray(),output.Sequences,output.Layout,output.TruncatedFields);
        JsonSerializer.Serialize(writer,value,CliJsonContext.Default.DecisionCliOutput);
    }
    private static JsonDocument ReadInput(string path)
    {
        using FileStream stream = new(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (!stream.CanRead || !stream.CanSeek) throw new CliInputException("IoError", "Decision input must be a readable seekable JSON file.", 1);
        if (stream.Length > 256 * 1024) throw new CliInputException("InputLimitExceeded", "Decision JSON exceeds 256 KiB.", 2);
        byte[] bytes = new byte[checked((int)stream.Length)]; stream.ReadExactly(bytes);
        try { return JsonDocument.Parse(bytes, new() { MaxDepth = 32 }); }
        catch (JsonException) { throw new CliInputException("InvalidJson", "Invalid decision JSON.", 2); }
    }
    private static async Task<int> Execute<TInput,TOutput>(string path, EngineOptions options, ModelAdapter adapter, TInput input,
        Func<LoadedModel,InferenceRuntime,InferenceSession<TInput,TOutput>> create, Action<Utf8JsonWriter,TOutput> write,
        InferenceSubmissionOptions submission, Dictionary<string,string> command, CancellationToken token)
    {
        options = options with { ExpectedModelSha256 = command.GetValueOrDefault("--sha256") };
        var loader = new ModelLoader(options, adapters: new ModelAdapterRegistry(adapter));
        using var scheduler = loader.CpuScheduler;
        using var model = loader.Load(path, token);
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxSessions = 1, MaxQueuedTasks = 0, MaxWorkspaceBytes = CpuDecisionBuffers.BytesFor(8192), MaxTerminalRecords = 0 });
        await using var session = create(model,runtime);
        using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(token);
        if (command.TryGetValue("--cancel-after-ms",out var cancel)) cancellation.CancelAfter(TimeSpan.FromMilliseconds(long.Parse(cancel,CultureInfo.InvariantCulture)));
        var task = session.Submit(input, submission, cancellation.Token);
        var result = await task.Completion;
        using var writer = new Utf8JsonWriter(Console.OpenStandardOutput());
        writer.WriteStartObject(); writer.WriteString("taskId",task.TaskId.Value); writer.WriteString("sessionId",session.SessionId.Value);
        writer.WriteString("modelInstanceId",model.InstanceId.Value); writer.WriteString("requestId",task.Snapshot.RequestId);
        writer.WriteString("status",result.Status.ToString()); writer.WritePropertyName("output"); if (result.Output is { } output) write(writer,output); else writer.WriteNullValue();
        writer.WritePropertyName("error");
        if (result.Error is { } error) JsonSerializer.Serialize(writer, error, CliJsonContext.Default.InferenceFailure);
        else writer.WriteNullValue();
        writer.WriteEndObject(); writer.Flush(); Console.WriteLine();
        return result.Status switch { InferenceTaskStatus.Completed => 0, InferenceTaskStatus.Cancelled => 5, InferenceTaskStatus.TimedOut => 6, _ => 1 };
    }
}
