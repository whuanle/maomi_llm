using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;

namespace Maomi.LLM.Models;

public sealed record DownloadedModel(ModelInfo Model, string DirectoryPath)
{
    /// <summary>Primary downloaded file. Only Ready entries are directly loadable.</summary>
    public string EntryPath => Path.Combine(DirectoryPath, Model.Entry);
}

public sealed record ModelDownloadProgress(string File, long DownloadedBytes, long TotalBytes);

public enum ModelDownloadSource
{
    HuggingFace,
    ModelScope,
    Auto
}

/// <summary>Downloads the files for one catalog entry, publishing each file only after validation.</summary>
public sealed class ModelDownloader : IDisposable
{
    private readonly HttpClient _client;
    private readonly bool _ownsClient;
    private readonly ModelDownloadSource _source;

    /// <summary>Uses the platform proxy settings by default. For Clash, pass the local HTTP or SOCKS5 listener URI.</summary>
    public ModelDownloader(string? proxy = null, ModelDownloadSource source = ModelDownloadSource.HuggingFace)
    {
        var handler = new SocketsHttpHandler { ConnectTimeout = TimeSpan.FromSeconds(30), UseCookies = false };
        if (proxy is not null)
        {
            if (!Uri.TryCreate(proxy, UriKind.Absolute, out var address) ||
                address.Scheme is not ("http" or "https" or "socks5") || address.Host.Length == 0)
                throw new ArgumentException("Use an HTTP, HTTPS or SOCKS5 proxy URI.", nameof(proxy));
            handler.Proxy = new WebProxy(address);
        }
        _client = new HttpClient(handler);
        _ownsClient = true;
        _source = source;
    }

    public ModelDownloader(ModelDownloadSource source) : this((string?)null, source) { }

    /// <summary>Uses a caller-owned HTTP client for custom networking and authentication.</summary>
    public ModelDownloader(HttpClient client, ModelDownloadSource source = ModelDownloadSource.HuggingFace)
    {
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _ownsClient = false;
        _source = source;
    }

    public async Task<DownloadedModel> DownloadAsync(string id, string directory = "models",
        IProgress<ModelDownloadProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        var model = ModelCatalog.Get(id);
        cancellationToken.ThrowIfCancellationRequested();
        string root = Path.GetFullPath(Path.Combine(directory, model.Id));
        long completed = 0, total = model.TotalBytes;
        // Consumers that watch for the primary weights see the companions first.
        foreach (var file in model.Files.OrderBy(f => f.Path == model.Entry))
        {
            cancellationToken.ThrowIfCancellationRequested();
            string path = Path.Combine(root, file.Path);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            if (File.Exists(path))
            {
                await using var local = File.OpenRead(path);
                bool mirrorMetadata = IsMirrorMetadata(file.Path) && _source != ModelDownloadSource.HuggingFace;
                if (!await MatchesAsync(local, file, cancellationToken).ConfigureAwait(false) &&
                    !(mirrorMetadata && local.Length > 0))
                    throw new InvalidDataException($"Existing file does not match the catalog. Move it or choose another directory: {path}");
            }
            else
            {
                await DownloadFileAsync(model, file, path, completed, total, progress, cancellationToken).ConfigureAwait(false);
            }
            completed += file.Bytes;
            progress?.Report(new(file.Path, completed, total));
        }
        return new(model, root);
    }

    private async Task DownloadFileAsync(ModelInfo model, ModelFile file, string destination, long completed, long total,
        IProgress<ModelDownloadProgress>? progress, CancellationToken token)
    {
        string partial = destination + ".partial";
        await using (var output = new FileStream(partial, FileMode.OpenOrCreate, FileAccess.ReadWrite,
            FileShare.None, 81920, FileOptions.Asynchronous | FileOptions.SequentialScan))
        {
            bool mirrorMetadata = IsMirrorMetadata(file.Path) && _source != ModelDownloadSource.HuggingFace;
            if (mirrorMetadata) output.SetLength(0);
            if (output.Length > file.Bytes && !mirrorMetadata) output.SetLength(0);
            bool resumed = output.Length > 0;
            while (true)
            {
                if (output.Length < file.Bytes)
                    await TransferAsync(model, file, output, completed, total, progress, token).ConfigureAwait(false);
                if (await MatchesAsync(output, file, token).ConfigureAwait(false) ||
                    (mirrorMetadata && output.Length > 0)) break;
                output.SetLength(0);
                if (!resumed) throw new InvalidDataException($"SHA-256 mismatch: {file.Path}");
                // A partial file from an interrupted or stale transfer may contain a bad prefix.
                resumed = false;
            }
        }
        token.ThrowIfCancellationRequested();
        File.Move(partial, destination);
    }

    private async Task TransferAsync(ModelInfo model, ModelFile file, FileStream output, long completed, long total,
        IProgress<ModelDownloadProgress>? progress, CancellationToken token)
    {
        foreach (var url in GetDownloadUrls(model, file))
        {
            try
            {
                await TransferAsync(url, file, output, completed, total, progress, token).ConfigureAwait(false);
                return;
            }
            catch (HttpRequestException) when (_source == ModelDownloadSource.Auto && !token.IsCancellationRequested)
            {
                if (output.Length > 0)
                    output.Position = output.Length;
            }
            catch (TaskCanceledException) when (_source == ModelDownloadSource.Auto && !token.IsCancellationRequested)
            {
                if (output.Length > 0)
                    output.Position = output.Length;
            }
        }

        throw new HttpRequestException($"Unable to download '{file.Path}' from the configured model sources.");
    }

    private async Task TransferAsync(Uri url, ModelFile file, FileStream output, long completed, long total,
        IProgress<ModelDownloadProgress>? progress, CancellationToken token)
    {
        long offset = output.Length;
        bool mirrorMetadata = IsMirrorMetadata(file.Path) && _source != ModelDownloadSource.HuggingFace;
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        request.Headers.TryAddWithoutValidation("User-Agent", "Maomi-LLM-Models/1.0");
        request.Headers.TryAddWithoutValidation("Accept", "*/*");
        if (offset > 0) request.Headers.Range = new RangeHeaderValue(offset, null);
        using var response = await _client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, token).ConfigureAwait(false);
        if (offset > 0 && response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable)
        {
            output.SetLength(0);
            response.Dispose();
            await TransferAsync(url, file, output, completed, total, progress, token).ConfigureAwait(false);
            return;
        }
        response.EnsureSuccessStatusCode();
        var headers = response.Content.Headers;
        if (response.StatusCode == HttpStatusCode.OK) offset = 0;
        else if (response.StatusCode != HttpStatusCode.PartialContent ||
            headers.ContentRange is not { Unit: "bytes" } range || range.From != offset ||
            range.To != file.Bytes - 1 || range.Length != file.Bytes)
            throw new InvalidDataException($"Unexpected response range: {file.Path}");
        if (!mirrorMetadata && headers.ContentLength is long length && length != file.Bytes - offset)
            throw new InvalidDataException($"Unexpected download size: {file.Path}");

        output.SetLength(offset);
        output.Position = offset;
        await using var input = await response.Content.ReadAsStreamAsync(token).ConfigureAwait(false);
        var buffer = new byte[81920];
        using var idle = CancellationTokenSource.CreateLinkedTokenSource(token);
        while (true)
        {
            idle.CancelAfter(TimeSpan.FromMinutes(2));
            int count = await input.ReadAsync(buffer, idle.Token).ConfigureAwait(false);
            if (count == 0) break;
            if (!mirrorMetadata && count > file.Bytes - output.Position)
                throw new InvalidDataException($"Oversized download: {file.Path}");
            await output.WriteAsync(buffer.AsMemory(0, count), token).ConfigureAwait(false);
            progress?.Report(new(file.Path, completed + output.Position, total));
        }
        if (!mirrorMetadata && output.Position != file.Bytes)
            throw new EndOfStreamException($"Incomplete download: {file.Path}");
        if (mirrorMetadata && output.Position == 0)
            throw new EndOfStreamException($"Empty mirror metadata: {file.Path}");
    }

    private IReadOnlyList<Uri> GetDownloadUrls(ModelInfo model, ModelFile file)
    {
        Uri? modelScopeUrl = GetModelScopeUrl(model, file);
        return _source switch
        {
            ModelDownloadSource.HuggingFace => [file.Url],
            ModelDownloadSource.ModelScope when modelScopeUrl is not null => [modelScopeUrl],
            ModelDownloadSource.ModelScope => throw new NotSupportedException(
                $"Model '{model.Id}' has no configured ModelScope repository. Use Hugging Face or add a ModelScope mirror."),
            ModelDownloadSource.Auto => modelScopeUrl is null ? [file.Url] : [file.Url, modelScopeUrl],
            _ => throw new ArgumentOutOfRangeException(nameof(_source))
        };
    }

    private static Uri? GetModelScopeUrl(ModelInfo model, ModelFile file)
    {
        Uri? repository = model.ModelScopeRepository;
        if (repository is null && model.Repository.Host.Equals("huggingface.co", StringComparison.OrdinalIgnoreCase))
        {
            var segments = model.Repository.AbsolutePath.Trim('/').Split('/', StringSplitOptions.RemoveEmptyEntries);
            if (segments.Length >= 2)
            {
                string owner = Uri.EscapeDataString(segments[0]);
                string name = Uri.EscapeDataString(segments[1]);
                repository = new Uri($"https://modelscope.cn/models/{owner}/{name}", UriKind.Absolute);
            }
        }
        if (repository is null) return null;

        string revision = Uri.EscapeDataString(model.ModelScopeRevision);
        string path = string.Join('/', file.Path.Split('/', StringSplitOptions.None).Select(Uri.EscapeDataString));
        return new Uri($"{repository.AbsoluteUri.TrimEnd('/')}/resolve/{revision}/{path}", UriKind.Absolute);
    }

    private static bool IsMirrorMetadata(string path)
    {
        string fileName = Path.GetFileName(path);
        return fileName.Equals("README.md", StringComparison.OrdinalIgnoreCase) ||
            fileName.StartsWith("LICENSE", StringComparison.OrdinalIgnoreCase) ||
            fileName.StartsWith("NOTICE", StringComparison.OrdinalIgnoreCase);
    }

    private static async Task<bool> MatchesAsync(FileStream stream, ModelFile file, CancellationToken token)
    {
        if (stream.Length != file.Bytes) return false;
        stream.Position = 0;
        byte[] digest = await SHA256.HashDataAsync(stream, token).ConfigureAwait(false);
        return Convert.ToHexString(digest).Equals(file.Sha256, StringComparison.OrdinalIgnoreCase);
    }

    public void Dispose()
    {
        if (_ownsClient) _client.Dispose();
    }
}
