using System.Runtime.InteropServices;
using Maomi.LLM.Models;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

var info = ModelCatalog.Get("qingyi-mt-140m");
Check(info.Kind == ModelKind.Ready && info.Entry == "model.bin" && info.TotalBytes == 143847396);
Check(info.Files.Select(f => f.Path).ToHashSet().SetEquals(
    ["model.bin", "config.json", "shared_vocabulary.json", "spm.model"]));
CheckProjection(768);
CheckProjection(3072);
CheckPacked(768);
CheckPacked(3072);

var budget = new MemoryBudget(256L << 20, 1, 2);
var temp = Directory.CreateTempSubdirectory("maomi-qingyi-");
try
{
    var path = temp.FullName;
    Expect<OperationCanceledException>(() => QingYiTranslationRuntime.Load(path, new(true)));
    Check(Expect<EngineException>(() => QingYiTranslationRuntime.LoadWithBudget(path, new(1, 1))).Code
        == EngineError.BudgetExceeded);
    Expect<FileNotFoundException>(() => QingYiTranslationRuntime.LoadWithBudget(path, budget));
    // Reject both an incomplete file and a same-length file with the wrong digest.
    foreach (int size in new[] { 1, 222 })
    {
        File.WriteAllBytes(Path.Combine(path, "config.json"), new byte[size]);
        Check(Expect<EngineException>(() => QingYiTranslationRuntime.LoadWithBudget(path, budget)).Code
            == EngineError.InvalidModelSchema);
        Check(budget.ActiveSessions == 0 && budget.ReservedBytes == 0);
    }
}
finally { temp.Delete(true); }
Console.WriteLine("PASS catalog, INT8 projections, cancellation, corrupt files and budget rollback.");
if (args.Length == 0)
{
    Console.WriteLine("Pass the QingYi model directory to run inference tests.");
    return;
}

string folder = args[0];
var spm = File.ReadAllBytes(Path.Combine(folder, "spm.model"));
Check(Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(spm)).Equals(
    info.Files.Single(f => f.Path == "spm.model").Sha256, StringComparison.OrdinalIgnoreCase));
var tokenizer = new Tokenizer(spm, default);
// SentencePiece 0.2.0 goldens with the direction and final EOS inserted separately.
Check(tokenizer.Encode("Hello, world!", true, default).SequenceEqual([5, 7545, 262, 535, 329, 3]));
Check(tokenizer.Encode("请勿删除备份。", false, default).SequenceEqual([4, 10721, 3728, 13604, 266, 3]));
var normalized = tokenizer.Encode("  ＡＢＣ\t １２３\n 🪿", true, default);
Check(normalized.SequenceEqual([5, 28704, 263, 275, 276, 288, 263, 246, 165, 176, 197, 3]));
Check(tokenizer.Decode(normalized.AsSpan(1, normalized.Length - 2)) == "ABC 123 🪿");
Check(tokenizer.Encode("a<2en>b", true, default).SequenceEqual([5, 272, 4, 626, 3]));
Expect<ArgumentException>(() => tokenizer.Encode("\ud800", true, default));

using var translator = QingYiTranslationRuntime.LoadWithBudget(Path.Combine(folder, info.Entry), budget);
Check(budget.ActiveSessions == 1 && budget.ReservedBytes > 0);
const string port = "The server uses TCP port 8080.";
var result = translator.Run(port, "en", "zh");
Check(translator.CountInputTokens(port, "en", "zh-hans") == result.SourceTokenCount);
Check(translator.CountInputTokens("请勿删除备份。", "zh", "en") == 6);
Expect<OperationCanceledException>(() => translator.CountInputTokens(port, "en", "zh", new(true)));
Check(Expect<EngineException>(() => translator.CountInputTokens(new string('你', 600), "zh", "en")).Code
    == EngineError.InputLimitExceeded);
Check(!result.ReachedTokenLimit && result.SourceTokenCount == 13 && result.Text.Contains("TCP") && result.Text.Contains("8080"));
Check(translator.Translate("请勿删除备份。", "zh-hans", "en").Contains("not delete", StringComparison.OrdinalIgnoreCase));
Check(translator.Run(port, "en", "zh", new() { BeamSize = 1 }).Text.Contains("8080"));
foreach (var beam in new[] { 1, 2 })
    Check(translator.Run(port, "en", "zh", new() { BeamSize = beam, MaxNewTokens = 1 }) is
        { GeneratedTokenCount: 1, ReachedTokenLimit: true });
Expect<ArgumentException>(() => translator.Translate(" ", "en", "zh"));
Expect<ArgumentException>(() => translator.Translate(port, "en", "fr"));
Expect<ArgumentException>(() => translator.Translate(port, "en", "en"));
Expect<ArgumentOutOfRangeException>(() => translator.Run(port, "en", "zh", new() { BeamSize = 3 }));
Expect<ArgumentOutOfRangeException>(() => translator.Run(port, "en", "zh", new() { MaxNewTokens = 161 }));
Expect<OperationCanceledException>(() => translator.Translate(port, "en", "zh", new(true)));
Check(Expect<EngineException>(() => translator.Translate(new string('你', 600), "zh", "en")).Code
    == EngineError.InputLimitExceeded);
using (var stop = new CancellationTokenSource())
{
    stop.CancelAfter(TimeSpan.FromMilliseconds(10));
    Expect<OperationCanceledException>(() => translator.Translate(new string('你', 300), "zh", "en", stop.Token));
}
var outputs = await Task.WhenAll(Enumerable.Range(0, 3).Select(_ => Task.Run(() => translator.Translate(port, "en", "zh-hans"))));
Check(outputs.All(text => text == result.Text));
Check(translator.RunBatch([port, port], "en", "zh").All(x => x == result));
Check(budget.ActiveSessions == 1 && budget.ReservedBytes == 208L << 20);
translator.Dispose();
translator.Dispose();
Check(budget.ActiveSessions == 0 && budget.ReservedBytes == 0);
Expect<ObjectDisposedException>(() => translator.Translate(port, "en", "zh"));
Expect<ObjectDisposedException>(() => translator.CountInputTokens(port, "en", "zh"));
using var fromFolder = QingYiTranslationRuntime.Load(folder);
Check(fromFolder.Translate(port, "en", "zh") == result.Text);
var batchBudget = new MemoryBudget(236L << 20, 2, 2);
using (var batch = QingYiTranslationRuntime.LoadWithBudget(folder, batchBudget))
{
    string[] sentences = [port, "Hi!", "Keep order AB-20491 and port 8443.", "Stop.", "Five.", "Yes?"];
    Check(batch.RunBatch([port], "en", "zh").Single() == result);
    Check(batchBudget.ActiveSessions == 1);
    foreach (var options in new QingYiTranslationOptions[] { new(), new() { BeamSize = 1 }, new() { MaxNewTokens = 2 } })
    {
        var serial = sentences.Select(x => fromFolder.Run(x, "en", "zh", options)).ToArray();
        Check(batch.RunBatch(sentences, "en", "zh", options).SequenceEqual(serial));
        Check(batch.RunBatch(sentences.Reverse().ToArray(), "en", "zh", options).SequenceEqual(serial.Reverse()));
        Check(batchBudget.ActiveSessions == 2 && batchBudget.ReservedBytes == 236L << 20);
    }
    Expect<ArgumentException>(() => batch.RunBatch([], "en", "zh"));
    Expect<ArgumentException>(() => batch.RunBatch([port, " "], "en", "zh"));
    Expect<ArgumentOutOfRangeException>(() => batch.RunBatch(sentences, "en", "zh", new() { BeamSize = 3 }));
    Expect<EngineException>(() => batch.RunBatch(["取消", new string('你', 600)], "zh", "en"));
    using var abort = new CancellationTokenSource();
    var interruptedBatch = Task.Factory.StartNew(() => Expect<OperationCanceledException>(() =>
        batch.RunBatch(sentences, "en", "zh", cancellationToken: abort.Token)), TaskCreationOptions.LongRunning);
    Check(SpinWait.SpinUntil(() => batchBudget.CpuScheduler.ActiveCompute > 0, TimeSpan.FromSeconds(5)));
    abort.Cancel();
    await interruptedBatch;
    Check(batch.RunBatch(["请勿删除备份。", "你好！", "今天下午三点开会。"], "zh", "en")[0] ==
        fromFolder.Run("请勿删除备份。", "zh", "en"));
    Check(batch.Run(port, "en", "zh") == result);
}
Check(batchBudget.ReservedBytes == 0 && batchBudget.ActiveSessions == 0);
var shared = new MemoryBudget(292L << 20, 4, 4);
using (var concurrent = QingYiTranslationRuntime.LoadWithBudget(folder, shared))
{
    var requests = new[]
    {
        (port, "en", "zh", 2),
        ("Do not restart the server.", "en", "zh", 1),
        ("今天下午三点开会。", "zh", "en", 2),
        ("请勿删除备份。", "zh", "en", 1)
    };
    QingYiTranslationResult Translate(int i, CancellationToken token = default)
    {
        var (input, source, target, beam) = requests[i % requests.Length];
        return concurrent.Run(input, source, target, new() { BeamSize = beam }, token);
    }
    var expected = Enumerable.Range(0, 4).Select(i => Translate(i)).ToArray();
    using var ready = new Barrier(4);
    var tasks = Enumerable.Range(0, 4).Select(lane => Task.Factory.StartNew(() =>
    {
        ready.SignalAndWait();
        for (int i = 0; i < 4; i++)
            Check(Translate(lane + i) == expected[(lane + i) % requests.Length]);
    }, TaskCreationOptions.LongRunning)).ToArray();
    await Task.WhenAll(tasks);
    Check(shared.ActiveSessions is >= 2 and <= 4 && shared.ReservedBytes <= shared.CapacityBytes);
    using var cancelled = new CancellationTokenSource();
    var interrupted = Task.Factory.StartNew(() => Expect<OperationCanceledException>(() =>
        concurrent.Run(new string('你', 300), "zh", "en", cancellationToken: cancelled.Token)),
        TaskCreationOptions.LongRunning);
    Check(SpinWait.SpinUntil(() => shared.CpuScheduler.ActiveCompute > 0, TimeSpan.FromSeconds(5)));
    var survivor = Task.Run(() => Check(Translate(2) == expected[2]));
    cancelled.Cancel();
    await Task.WhenAll(interrupted, survivor);
    Check(Translate(0) == expected[0]);
}
Check(shared.ActiveSessions == 0 && shared.ReservedBytes == 0 && shared.CpuScheduler.ActiveCompute == 0);
Console.WriteLine($"PASS SentencePiece, both directions, both beam sizes, limits, concurrency and disposal. {result.Text}");

static void CheckPacked(int width)
{
    const int columns = 32;
    var random = new Random(752);
    var weights = new byte[width * columns];
    var original = new sbyte[weights.Length];
    for (int i = 0; i < original.Length; i++) original[i] = (sbyte)random.Next(-127, 128);
    Array.Fill(original, (sbyte)-127, 0, width);
    MemoryMarshal.AsBytes(original.AsSpan()).CopyTo(weights);
    var scales = Enumerable.Range(1, columns).Select(x => x + .125f).ToArray();
    var biases = scales.Select(x => x / -3).ToArray();
    var linear = new Linear(weights, scales, biases, width);
    var position = Enumerable.Range(0, width).Select(x => x * .01f).ToArray();
    var embedding = new float[width];
    foreach (int id in new[] { 0, 15, 16, 31 })
    {
        linear.Embed(id, position, embedding);
        for (int k = 0; k < width; k++)
            Check(embedding[k] == original[id * width + k] * (MathF.Sqrt(width) / scales[id]) + position[k]);
    }
    var input = new float[19 * width];
    Array.Fill(input, -127f, width, width);
    for (int i = 2 * width; i < input.Length; i++) input[i] = random.Next(-253, 254) / 2f;
    for (int row = 2; row < 19; row++) input[row * width] = 127;
    foreach (int rows in new[] { 1, 2, 3, 4, 5, 7, 16, 17, 18, 19 })
    {
        var output = new float[rows * columns];
        linear.Project(input, output, rows, default);
        for (int r = 0; r < rows; r++)
        for (int col = 0; col < columns; col++)
        {
            int dot = 0;
            for (int i = 0; i < width; i++)
                dot += (int)MathF.Round(input[r * width + i]) * original[col * width + i];
            Check(output[r * columns + col] == dot / scales[col] + biases[col]);
        }
    }
}

static void CheckProjection(int width)
{
    var random = new Random(42);
    const int columns = 5, rows = 7;
    byte[] weights = new byte[width * columns];
    var w = MemoryMarshal.Cast<byte, sbyte>(weights.AsSpan());
    for (int i = 0; i < w.Length; i++) w[i] = (sbyte)random.Next(-127, 128);
    var input = new float[rows * width];
    for (int i = width; i < input.Length; i++) input[i] = random.Next(-127, 128);
    for (int i = 1; i < rows; i++) input[i * width] = -127;
    float[] scales = [1, 2, 3, 4, 5], bias = [0, 1, 2, 3, 4];
    var linear = new Linear(weights, scales, bias, width);
    foreach (int count in new[] { 1, 2, 4, 7 })
    {
        var output = new float[count * columns];
        linear.Project(input, output, count, default);
        for (int r = 0; r < count; ++r)
            for (int c = 0; c < columns; ++c)
            {
                int sum = 0;
                for (int i = 0; i < width; ++i) sum += (int)input[r * width + i] * w[c * width + i];
                Check(output[r * columns + c] == sum / scales[c] + bias[c]);
            }
    }
}

static void Check(bool condition, [System.Runtime.CompilerServices.CallerLineNumber] int line = 0)
{
    if (!condition) throw new InvalidDataException($"QingYi assertion failed at line {line}.");
}

static T Expect<T>(Action action) where T : Exception
{
    try { action(); }
    catch (T ex) { return ex; }
    throw new InvalidDataException($"Expected {typeof(T).Name}.");
}
