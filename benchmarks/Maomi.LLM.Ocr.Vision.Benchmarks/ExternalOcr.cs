using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text.Json;

// Independent reference measurement. llama-server always opens its own files.
internal static class ExternalOcr
{
    public static async Task Measure(Weight[] pair, string prompt, string directory, string executable, string mode)
    {
        if (mode is not ("standard" or "edge" or "edge4" or "page" or "page-standard"))
            throw new ArgumentException("Unknown mode", nameof(mode));
        bool page = mode is "page" or "page-standard";
        bool edge = mode is "edge" or "edge4" or "page";
        string threads = mode is "edge" or "page" ? "2" : "4";
        if (page)
            prompt = "Convert this page to Markdown. Preserve tables as HTML with all rows and columns. Use LaTeX for formulas. Output only the result.";
        using var cases = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "cases.json")));
        var inputs = cases.RootElement.EnumerateArray().Select(item =>
        {
            var name = item.GetProperty("image").GetString()!;
            if (Path.GetFileName(name) != name) throw new InvalidDataException(name);
            var bytes = File.ReadAllBytes(Path.Combine(directory, name));
            if (Convert.ToHexStringLower(SHA256.HashData(bytes)) != item.GetProperty("sha256").GetString())
                throw new InvalidDataException(name);
            var url = "data:image/png;base64," + Convert.ToBase64String(bytes);
            object[] content = [new { type = "image_url", image_url = new { url } }, new { type = "text", text = prompt }];
            return JsonSerializer.SerializeToUtf8Bytes(new
            {
                model = "ocr", temperature = 0, seed = 42, max_tokens = page ? 512 : 96, cache_prompt = false,
                messages = new[] { new { role = "user", content } }
            });
        }).ToArray();
        if (page ? inputs.Length == 0 : inputs.Length != 15) throw new InvalidDataException("Unexpected case count.");
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        var port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        var info = new ProcessStartInfo(Path.GetFullPath(executable)) { UseShellExecute = false };
        foreach (string arg in new[] { "-m", pair[0].Path, "--mmproj", pair[1].Path,
            "--host", "127.0.0.1", "--port", port.ToString(), "--alias", "ocr",
            "--offline", "--no-webui", "--no-cache-prompt", "-ngl", "0", "--device", "none",
            "--no-mmproj-offload", "-t", threads, "-tb", threads, "-c", !edge ? "4096" : page ? "2048" : "512", "-np", "1" })
            info.ArgumentList.Add(arg);
        if (edge)
            foreach (var arg in new[] { "-b", "128", "-ub", "128", "--threads-http", "1",
                "--poll", "0", "--poll-batch", "0", "--cache-ram", "0", "--no-repack",
                "--image-min-tokens", page ? "256" : "16", "--image-max-tokens", page ? "1024" : "128" })
                info.ArgumentList.Add(arg);
        using var client = new HttpClient(new HttpClientHandler { UseProxy = false })
        {
            BaseAddress = new Uri($"http://127.0.0.1:{port}"), Timeout = TimeSpan.FromMinutes(3)
        };
        var timer = Stopwatch.StartNew();
        using var server = Process.Start(info) ?? throw new InvalidOperationException("Cannot start server.");
        try
        {
            using var limit = new CancellationTokenSource(TimeSpan.FromMinutes(4));
            while (true)
            {
                if (server.HasExited) throw new InvalidOperationException($"Server exited: {server.ExitCode}");
                try
                {
                    using var response = await client.GetAsync("/health", limit.Token);
                    if (response.IsSuccessStatusCode) break;
                }
                catch (HttpRequestException) { }
                await Task.Delay(50, limit.Token);
            }
            var readyMs = timer.Elapsed.TotalMilliseconds;
            Console.WriteLine(JsonSerializer.Serialize(new { backend = "llama-server", mode, threads, readyMs, prompt }));
            var indices = Enumerable.Range(0, inputs.Length);
            if (!page) indices = new[] { 0, 0, 0, 0 }.Concat(indices);
            foreach (int index in indices)
            {
                using var body = new ByteArrayContent(inputs[index]);
                body.Headers.ContentType = new("application/json");
                server.Refresh();
                var cpu = server.TotalProcessorTime;
                timer.Restart();
                using var response = await client.PostAsync("/v1/chat/completions", body);
                var data = await response.Content.ReadAsByteArrayAsync();
                timer.Stop();
                server.Refresh();
                var cpuMs = (server.TotalProcessorTime - cpu).TotalMilliseconds;
                if (!response.IsSuccessStatusCode) throw new InvalidDataException(System.Text.Encoding.UTF8.GetString(data));
                using var result = JsonDocument.Parse(data);
                var choice = result.RootElement.GetProperty("choices")[0];
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    index, ms = timer.Elapsed.TotalMilliseconds, cpuMs,
                    peakMiB = server.PeakWorkingSet64 / 1048576.0,
                    finish = choice.GetProperty("finish_reason").GetString(),
                    text = choice.GetProperty("message").GetProperty("content").GetString(),
                    usage = result.RootElement.GetProperty("usage")
                }));
            }
        }
        finally
        {
            if (!server.HasExited) server.Kill(entireProcessTree: true);
            await server.WaitForExitAsync();
        }
    }
}
