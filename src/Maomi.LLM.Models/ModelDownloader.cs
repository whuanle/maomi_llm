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

/// <summary>Downloads the files for one catalog entry, publishing each file only after validation.</summary>
public sealed class ModelDownloader : IDisposable
{
    private readonly HttpClient _client;
    private readonly bool _ownsClient;

    /// <summary>Uses the platform proxy settings by default. For Clash, pass the local HTTP or SOCKS5 listener URI.</summary>
    public ModelDownloader(string? proxy = null)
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
    }

    /// <summary>Uses a caller-owned HTTP client for custom networking and authentication.</summary>
    public ModelDownloader(HttpClient client) => _client = client ?? throw new ArgumentNullException(nameof(client));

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
                if (!await MatchesAsync(local, file, cancellationToken).ConfigureAwait(false))
                    throw new InvalidDataException($"Existing file does not match the catalog. Move it or choose another directory: {path}");
            }
            else
            {
                await DownloadFileAsync(file, path, completed, total, progress, cancellationToken).ConfigureAwait(false);
            }
            completed += file.Bytes;
            progress?.Report(new(file.Path, completed, total));
        }
        return new(model, root);
    }

    private async Task DownloadFileAsync(ModelFile file, string destination, long completed, long total,
        IProgress<ModelDownloadProgress>? progress, CancellationToken token)
    {
        string partial = destination + ".partial";
        await using (var output = new FileStream(partial, FileMode.OpenOrCreate, FileAccess.ReadWrite,
            FileShare.None, 81920, FileOptions.Asynchronous | FileOptions.SequentialScan))
        {
            if (output.Length > file.Bytes) output.SetLength(0);
            bool resumed = output.Length > 0;
            while (true)
            {
                if (output.Length < file.Bytes)
                    await TransferAsync(file, output, completed, total, progress, token).ConfigureAwait(false);
                if (await MatchesAsync(output, file, token).ConfigureAwait(false)) break;
                output.SetLength(0);
                if (!resumed) throw new InvalidDataException($"SHA-256 mismatch: {file.Path}");
                // A partial file from an interrupted or stale transfer may contain a bad prefix.
                resumed = false;
            }
        }
        token.ThrowIfCancellationRequested();
        File.Move(partial, destination);
    }

    private async Task TransferAsync(ModelFile file, FileStream output, long completed, long total,
        IProgress<ModelDownloadProgress>? progress, CancellationToken token)
    {
        long offset = output.Length;
        using var request = new HttpRequestMessage(HttpMethod.Get, file.Url);
        if (offset > 0) request.Headers.Range = new RangeHeaderValue(offset, null);
        using var response = await _client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, token).ConfigureAwait(false);
        if (offset > 0 && response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable)
        {
            output.SetLength(0);
            response.Dispose();
            await TransferAsync(file, output, completed, total, progress, token).ConfigureAwait(false);
            return;
        }
        response.EnsureSuccessStatusCode();
        var headers = response.Content.Headers;
        if (response.StatusCode == HttpStatusCode.OK) offset = 0;
        else if (response.StatusCode != HttpStatusCode.PartialContent ||
            headers.ContentRange is not { Unit: "bytes" } range || range.From != offset ||
            range.To != file.Bytes - 1 || range.Length != file.Bytes)
            throw new InvalidDataException($"Unexpected response range: {file.Path}");
        if (headers.ContentLength is long length && length != file.Bytes - offset)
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
            if (count > file.Bytes - output.Position) throw new InvalidDataException($"Oversized download: {file.Path}");
            await output.WriteAsync(buffer.AsMemory(0, count), token).ConfigureAwait(false);
            progress?.Report(new(file.Path, completed + output.Position, total));
        }
        if (output.Position != file.Bytes) throw new EndOfStreamException($"Incomplete download: {file.Path}");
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
