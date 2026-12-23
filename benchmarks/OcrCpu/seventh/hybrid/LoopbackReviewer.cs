using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

// This test sends only the cropped PNG, never the label, page or model's first guess.
// No redirects, system proxies, remote hosts, automatic retry or concurrent requests.
internal sealed class LoopbackReviewer : IDisposable
{
    internal const float Threshold = 0.8f;
    private readonly HttpClient _client;

    public LoopbackReviewer(int port)
    {
        if (port is < 1 or > 65535) throw new ArgumentOutOfRangeException(nameof(port));
        _client = new HttpClient(new SocketsHttpHandler
        {
            UseProxy = false, AllowAutoRedirect = false, UseCookies = false,
            MaxConnectionsPerServer = 1, ConnectTimeout = TimeSpan.FromSeconds(3)
        })
        {
            BaseAddress = new Uri($"http://127.0.0.1:{port}/"),
            Timeout = TimeSpan.FromSeconds(180), MaxResponseContentBufferSize = 65536
        };
    }

    public async Task<Review> RunAsync(byte[] png, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            var image = new { type = "image_url", image_url = new { url = "data:image/png;base64," + Convert.ToBase64String(png) } };
            var prompt = new { type = "text", text = "OCR:" };
            var payload = new
            {
                model = "ocr", temperature = 0, max_tokens = 256, seed = 42, cache_prompt = false, stream = false,
                messages = new[] { new { role = "user", content = new object[] { image, prompt } } }
            };
            using var body = new ByteArrayContent(JsonSerializer.SerializeToUtf8Bytes(payload));
            body.Headers.ContentType = new MediaTypeHeaderValue("application/json");
            using var response = await _client.PostAsync("v1/chat/completions", body, cancellationToken);
            if (response.StatusCode != HttpStatusCode.OK) return new(Error: $"http-{(int)response.StatusCode}");
            var bytes = await response.Content.ReadAsByteArrayAsync(cancellationToken);
            return Parse(bytes);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return new(Error: "timeout");
        }
        catch (HttpRequestException e)
        {
            return new(Error: e.HttpRequestError.ToString());
        }
        catch (IOException)
        {
            return new(Error: "io");
        }
    }

    internal static Review Parse(byte[] bytes)
    {
        try
        {
            using var doc = JsonDocument.Parse(bytes);
            var root = doc.RootElement;
            var choices = root.GetProperty("choices");
            if (choices.GetArrayLength() != 1) return new(Error: "choice-count");
            var choice = choices[0];
            var message = choice.GetProperty("message");
            string? candidate = message.GetProperty("content").GetString();
            string? finish = choice.GetProperty("finish_reason").GetString();
            var usage = root.GetProperty("usage");
            int prompt = usage.GetProperty("prompt_tokens").GetInt32();
            int generated = usage.GetProperty("completion_tokens").GetInt32();
            int cache = root.GetProperty("timings").GetProperty("cache_n").GetInt32();
            int cached = usage.GetProperty("prompt_tokens_details").GetProperty("cached_tokens").GetInt32();
            string? error = null;
            if (finish != "stop") error = "incomplete";
            else if (cache != 0 || cached != 0) error = "cache-hit";
            else if (message.GetProperty("role").GetString() != "assistant" || prompt <= 0 || generated is <= 0 or > 256)
                error = "invalid-response";
            else if (string.IsNullOrWhiteSpace(candidate) || candidate.Length > 1024 ||
                     candidate.Any(char.IsControl) || candidate.Contains('\uFFFD') ||
                     candidate.Contains('\u2028') || candidate.Contains('\u2029'))
                error = "invalid-single-line";
            return new(candidate, error, finish, prompt, generated, cache);
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException or FormatException)
        {
            return new(Error: "invalid-json");
        }
    }

    public void Dispose() => _client.Dispose();
}

internal sealed record Review(string? Candidate = null, string? Error = null, string? Finish = null,
    int PromptTokens = 0, int GeneratedTokens = 0, int CachedTokens = 0);
