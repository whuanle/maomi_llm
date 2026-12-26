using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.BM25;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (!BitConverter.IsLittleEndian || args.Length != 2)
    throw new ArgumentException("Requires a little-endian host. Downstream <lab> <results>");
const string modelId = "bge-small-zh-v1.5";
const int n = 1000, d = 512, k = 10;
var source = Path.Combine(args[0], "base-" + modelId + "-qa-zh-w4c8-r0");
var weights = Path.Combine(args[0], "models", modelId, "model.safetensors");
var corpus = Path.Combine(args[0], "qa-zh.json");
var output = Directory.CreateDirectory(args[1]).FullName;
static string Hash(string path)
{
    using var file = File.OpenRead(path);
    return Convert.ToHexStringLower(SHA256.HashData(file));
}
static double Ms(long from) => Stopwatch.GetElapsedTime(from).TotalMilliseconds;
static double Measure(Action work)
{
    long start = Stopwatch.GetTimestamp();
    work();
    return Ms(start);
}

using var json = JsonDocument.Parse(File.ReadAllBytes(corpus));
var rows = json.RootElement.EnumerateObject().ToArray();
var docs = rows.Take(n).Select(x => new Bm25Document(x.Name, x.Value.GetProperty("text").GetString()!)).ToArray();
var numbers = docs.Select((doc, index) => (doc, index)).ToDictionary(x => x.doc.Id, x => x.index, StringComparer.Ordinal);
var queries = rows.Skip(n).Select(x => (
    id: x.Name, lang: x.Value.GetProperty("lang").GetString()!, text: x.Value.GetProperty("text").GetString()!,
    rel: x.Value.GetProperty("rel").EnumerateObject().Where(r => r.Value.GetInt32() > 0)
        .Select(r => numbers[r.Name]).ToArray())).ToArray();
var metadata = File.ReadLines(source + ".csv").Skip(1).Select(s => s.Split(',')).ToArray();
var raw = File.ReadAllBytes(source + ".bin");
if (raw.Length != rows.Length * d * sizeof(float) || rows.Length != 1200 || queries.Any(x => x.rel.Length == 0) ||
    !docs.Select(x => x.Id).SequenceEqual(docs.Select(x => x.Id).Order(StringComparer.Ordinal)) ||
    !metadata.Select(x => x[0]).SequenceEqual(rows.Select(x => x.Name)) || metadata.Any(x => x[6] != "512") ||
    !rows.Take(n).All(x => x.Value.GetProperty("role").GetString() == "d"))
    throw new InvalidDataException("MLQA row order, labels or vector space mismatch.");

var loader = new ModelLoader(new()
{
    MaxControlledBytes = 512L << 20, MaxCpuConcurrency = 1,
    CpuKernels = new() { AllowFp32Accumulation = true }
}, adapters: new(BgeEmbeddingRuntime.PackedAdapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(weights);
using var session = model.CreateBgeEmbeddingSession(new() { Role = EmbeddingTextRole.Query, MaxProjectionThreads = 1 });
using var warm = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(args[0], "warm-zh.json")));
var warmups = warm.RootElement.EnumerateObject().Select(x => x.Value.GetProperty("text").GetString()!).ToArray();
foreach (var text in warmups) session.Run(text);
int[] Lexical(Bm25Index bm, string text) => bm.Search(text, k).Select(x => numbers[x.DocumentId]).ToArray();
int[] Fuse(int[] dense, int[] lexical)
{
    var scores = new Dictionary<int, double>();
    foreach (var list in new[] { dense, lexical })
        for (int rank = 0; rank < list.Length; rank++)
            scores[list[rank]] = scores.GetValueOrDefault(list[rank]) + 1d / (61 + rank);
    return scores.OrderByDescending(s => s.Value).ThenBy(s => s.Key).Take(k).Select(s => s.Key).ToArray();
}

// Include disk flush in each isolated temporary snapshot. No existing files are modified.
static (double ms, long bytes) Persist(Action<Stream> save)
{
    var start = Stopwatch.GetTimestamp();
    using var file = new FileStream(Path.Combine(Path.GetTempPath(), Path.GetRandomFileName()), FileMode.CreateNew,
        FileAccess.Write, FileShare.None, 65536, FileOptions.DeleteOnClose);
    save(file);
    file.Flush(flushToDisk: true);
    return (Ms(start), file.Length);
}

using var build = new StreamWriter(Path.Combine(output, "build.csv"));
using var detail = new StreamWriter(Path.Combine(output, "queries.csv"));
build.WriteLine("round,copy_flat_ms,save_flat_ms,flat_bytes,train_ivf_ms,build_bm25_ms,save_bm25_ms,bm25_bytes");
detail.WriteLine("round,query,lang,tokens,embed_ms,exact_ms,bm25_ms,rrf_ms,ivf_ms,candidates,ivf_overlap10,exact_recall10,bm25_recall10,rrf_recall10,ivf_recall10,exact_top10,bm25_top10,rrf_top10,ivf_top10");
string identity = $"{modelId}/{Hash(weights)}/raw_docs/query_instruction/v1/f32le/512/{Hash(corpus)}";
Console.WriteLine($"runtime={Environment.Version} model={identity} original={Hash(source + ".bin")}");
var all = Enumerable.Range(0, n).ToArray();
for (int round = 0; round < 3; round++)
{
    var started = Stopwatch.GetTimestamp();
    var index = MemoryMarshal.Cast<byte, float>(raw.AsSpan(0, n * d * sizeof(float))).ToArray();
    double copied = Ms(started);
    var flat = Persist(stream =>
    {
        using var w = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        w.Write(identity);
        w.Write(n);
        foreach (var doc in docs) w.Write(doc.Id);
        w.Write(MemoryMarshal.AsBytes(index.AsSpan()));
    });
    started = Stopwatch.GetTimestamp();
    var ivf = new IvfFlat(index);
    double trained = Ms(started);
    started = Stopwatch.GetTimestamp();
    var bm = new Bm25Index(new() { ChunkSize = 4096, ChunkOverlap = 0 });
    bm.AddDocuments(docs);
    double built = Ms(started);
    if (bm.ChunkCount != n) throw new InvalidDataException("BM25 must use one chunk per passage.");
    var snapshot = Persist(stream => bm.Save(stream));
    build.WriteLine($"{round},{copied:F6},{flat.ms:F6},{flat.bytes},{trained:F6},{built:F6},{snapshot.ms:F6},{snapshot.bytes}");
    Console.WriteLine($"round={round} tokenizer={bm.TokenizerConfigurationId}");
    foreach (var text in warmups)
    {
        var v = session.Run(text).Vector.ToArray();
        _ = Fuse(ivf.Top(v, all), Lexical(bm, text));
        _ = ivf.Search(v, 8, out _);
    }
    foreach (int i in round == 1 ? Enumerable.Range(0, queries.Length).Reverse() : Enumerable.Range(0, queries.Length))
    {
        var q = queries[i];
        started = Stopwatch.GetTimestamp();
        var result = session.Run(q.text);
        var vector = result.Vector.ToArray();
        double embed = Ms(started);
        if (result.TokenCount != int.Parse(metadata[n+i][1]) || result.Truncated != bool.Parse(metadata[n+i][2]))
            throw new InvalidDataException("Query role or truncation mismatch.");
        int[] dense = [], lexical = [], approx = [], hybrid = [];
        int candidates = 0;
        double exact, sparse, ann;
        if (round == 1)
        {
            ann = Measure(() => approx = ivf.Search(vector, 8, out candidates));
            sparse = Measure(() => lexical = Lexical(bm, q.text));
            exact = Measure(() => dense = ivf.Top(vector, all));
        }
        else
        {
            exact = Measure(() => dense = ivf.Top(vector, all));
            sparse = Measure(() => lexical = Lexical(bm, q.text));
            ann = Measure(() => approx = ivf.Search(vector, 8, out candidates));
        }
        double rrf = Measure(() => hybrid = Fuse(dense, lexical));
        if (!ivf.Search(vector, 32, out int count).SequenceEqual(dense) || count != n)
            throw new InvalidDataException("IVF full probe disagrees with exhaustive search.");
        double Recall(int[] found) => found.Intersect(q.rel).Count() / (double)q.rel.Length;
        double overlap = approx.Intersect(dense).Count() / (double)k;
        detail.WriteLine($"{round},{q.id},{q.lang},{result.TokenCount},{embed:F6},{exact:F6},{sparse:F6},{rrf:F6},{ann:F6},{candidates},{overlap:F6},{Recall(dense):F6},{Recall(lexical):F6},{Recall(hybrid):F6},{Recall(approx):F6},{string.Join(' ', dense)},{string.Join(' ', lexical)},{string.Join(' ', hybrid)},{string.Join(' ', approx)}");
    }
}

// Benchmark-only IVF-Flat. All rankings use identical FP64-accumulated inner
// products on original FP32 rows. Tie-break by the sorted ordinal document ID.
internal sealed class IvfFlat
{
    private const int Width = 512, Lists = 32;
    private readonly float[] _data, _centers = new float[Lists * Width];
    private readonly List<int>[] _buckets = Enumerable.Range(0, Lists).Select(_ => new List<int>()).ToArray();

    public IvfFlat(float[] data)
    {
        _data = data;
        int n = data.Length / Width;
        for (int c = 0; c < Lists; c++)
            Row(data, c * n / Lists).CopyTo(Row(_centers, c));
        for (int step = 0; step <= 5; step++)
        {
            foreach (var list in _buckets) list.Clear();
            for (int i = 0; i < n; i++)
            {
                int best = 0;
                double score = double.NegativeInfinity;
                for (int c = 0; c < Lists; c++)
                {
                    double dot = Dot(Row(data, i), Row(_centers, c));
                    if (dot > score) { score = dot; best = c; }
                }
                _buckets[best].Add(i);
            }
            if (step == 5) break;
            for (int c = 0; c < Lists; c++)
            {
                if (_buckets[c].Count == 0) continue;
                var center = Row(_centers, c);
                center.Clear();
                foreach (int i in _buckets[c])
                    for (int j = 0; j < Width; j++) center[j] += data[i * Width + j];
                double norm = Math.Sqrt(Dot(center, center));
                for (int j = 0; j < Width; j++) center[j] = (float)(center[j] / norm);
            }
        }
    }

    private static Span<float> Row(float[] data, int i) => data.AsSpan(i * Width, Width);

    private static double Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double total = 0;
        for (int i = 0; i < Width; i++) total += (double)a[i] * b[i];
        return total;
    }

    internal int[] Top(float[] query, int[] ids) => ids
        .Select(i => (i, score: Dot(query, Row(_data, i))))
        .OrderByDescending(row => row.score).ThenBy(row => row.i).Take(10).Select(row => row.i).ToArray();

    internal int[] Search(float[] query, int probes, out int count)
    {
        var candidates = Enumerable.Range(0, Lists).OrderByDescending(i => Dot(query, Row(_centers, i)))
            .Take(probes).SelectMany(i => _buckets[i]).ToArray();
        count = candidates.Length;
        return Top(query, candidates);
    }
}
