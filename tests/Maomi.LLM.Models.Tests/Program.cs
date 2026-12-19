using System.Net;
using System.Net.Http.Headers;
using Maomi.LLM.Models;

const string id = "maomi-jev-reference";
var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
foreach (var model in ModelCatalog.All)
{
    Check(ids.Add(model.Id) && SafePath(model.Id) && !model.Id.Contains('/'));
    Check(model.Repository.Scheme == "https" && model.Repository.AbsoluteUri.Contains(model.Revision));
    if (model.Id is "bge-small-en-v1.5" or "bge-small-zh-v1.5")
    {
        Check(model.ModelScopeRepository is not null);
        Check(model.ModelScopeRepository!.Host == "modelscope.cn");
    }
    Check(model.Files.Any(f => f.Path == model.Entry));
    var paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
    foreach (var file in model.Files)
    {
        Check(paths.Add(file.Path) && SafePath(file.Path));
        Check(file.Bytes > 0 && file.Url.Scheme == "https" && Convert.FromHexString(file.Sha256).Length == 32);
    }
}

var root = Directory.CreateTempSubdirectory("maomi-models-");
try
{
    var bytes = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "reference.gguf"));
    var handler = new TestHandler(bytes);
    using var client = new HttpClient(handler);
    using var downloader = new ModelDownloader(client);
    await Expect<ArgumentException>(() => downloader.DownloadAsync("../unknown", root.FullName));
    await Expect<OperationCanceledException>(() => downloader.DownloadAsync(id, root.FullName, cancellationToken: new(true)));
    Check(handler.Offsets.Count == 0);

    var sourceHandler = new TestHandler(bytes);
    using var sourceClient = new HttpClient(sourceHandler);
    using var modelScopeDownloader = new ModelDownloader(sourceClient, ModelDownloadSource.ModelScope);
    await Expect<InvalidDataException>(() => modelScopeDownloader.DownloadAsync("bge-small-zh-v1.5", root.FullName));
    Check(sourceHandler.Uris.Count == 1);
    Check(sourceHandler.Uris[0].AbsoluteUri.StartsWith(
        "https://modelscope.cn/models/AI-ModelScope/bge-small-zh-v1.5/resolve/master/",
        StringComparison.Ordinal));

    using var unsupportedScopeDownloader = new ModelDownloader(sourceClient, ModelDownloadSource.ModelScope);
    await Expect<NotSupportedException>(() => unsupportedScopeDownloader.DownloadAsync(id, root.FullName));

    string folder = Directory.CreateDirectory(Path.Combine(root.FullName, id)).FullName;
    string entry = Path.Combine(folder, ModelCatalog.Get(id).Entry);
    string part = entry + ".partial";
    File.WriteAllBytes(part, bytes[..50]);
    var result = await downloader.DownloadAsync(id.ToUpperInvariant(), root.FullName);
    Check(result.EntryPath == entry && !File.Exists(part) && bytes.SequenceEqual(File.ReadAllBytes(entry)));
    await downloader.DownloadAsync(id, root.FullName);
    Check(handler.Offsets.SequenceEqual(new long[] { 50 }));
    File.WriteAllBytes(entry, [0]);
    await Expect<InvalidDataException>(() => downloader.DownloadAsync(id, root.FullName));
    Check(File.ReadAllBytes(entry).Length == 1);
    File.Delete(entry);
    File.WriteAllBytes(part, new byte[50]);
    await downloader.DownloadAsync(id, root.FullName);
    Check(handler.Offsets.SequenceEqual(new long[] { 50, 50, 0 }));
    File.Delete(entry);
    handler.IgnoreRange = true;
    File.WriteAllBytes(part, bytes[..32]);
    await downloader.DownloadAsync(id, root.FullName);
    Check(bytes.SequenceEqual(File.ReadAllBytes(entry)));
    File.Delete(entry);
    handler.Corrupt = true;
    await Expect<InvalidDataException>(() => downloader.DownloadAsync(id, root.FullName));
    Check(!File.Exists(entry));
    Console.WriteLine($"PASS {ids.Count} models, range resume, cache, corruption, cancellation, conflicts.");
}
finally { root.Delete(recursive: true); }

static bool SafePath(string value) => !Path.IsPathRooted(value) && !value.Contains('\\')
    && value.Split('/').All(part => part is not ("" or "." or "..") && !part.Contains(':'));

static void Check(bool ok)
{
    if (!ok) throw new InvalidDataException("Model downloader assertion failed.");
}

static async Task Expect<T>(Func<Task> action) where T : Exception
{
    try { await action(); }
    catch (T) { return; }
    throw new Exception($"Expected {typeof(T).Name}");
}

sealed class TestHandler(byte[] bytes) : HttpMessageHandler
{
    public List<long> Offsets { get; } = [];
    public List<Uri> Uris { get; } = [];
    public bool IgnoreRange { get; set; }
    public bool Corrupt { get; set; }
    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        Uris.Add(request.RequestUri!);
        int offset = (int)(request.Headers.Range?.Ranges.Single().From ?? 0);
        Offsets.Add(offset);
        if (IgnoreRange) offset = 0;
        var content = new ByteArrayContent(Corrupt ? new byte[bytes.Length] : bytes[offset..]);
        if (offset > 0) content.Headers.ContentRange = new ContentRangeHeaderValue(offset, bytes.Length - 1, bytes.Length);
        return Task.FromResult(new HttpResponseMessage(offset > 0 ? HttpStatusCode.PartialContent : HttpStatusCode.OK)
            { Content = content });
    }
}
