using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Ocr.Pleias;

internal sealed class PleiasPythonWorker : IDisposable
{
    private const string WorkerScript = """
import json
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
    from pleias_ocr import PleiasOCR
except Exception as exc:
    print(json.dumps({"type": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
    sys.exit(2)

try:
    pipe = sys.stdin.buffer
    config = json.loads(pipe.readline())
    engine = PleiasOCR(
        Path(config["bundle"]),
        threads=int(config["threads"]),
        device="cpu",
        no_arena=bool(config["no_arena"]),
        use_hw_engram=bool(config["use_hw_engram"]),
    )
    import importlib.metadata
    try:
        version = importlib.metadata.version("pleias-ocr")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    print(json.dumps({
        "type": "ready",
        "runtime": "pleias-ocr",
        "version": version,
        "bundle": engine.manifest.get("name", "pleias-ocr"),
    }, ensure_ascii=False), flush=True)

    # A metadata line followed by exactly width*height*channels bytes.
    # Framing errors are fatal. Model errors can be reported and retried.
    for line in pipe:
        request = json.loads(line)
        width = int(request["width"])
        height = int(request["height"])
        channels = int(request["channels"])
        pixels = np.empty(width * height * channels, dtype=np.uint8)
        remaining = memoryview(pixels)
        while remaining:
            n = pipe.readinto(remaining)
            if not n:
                raise EOFError("incomplete Pleias image")
            remaining = remaining[n:]
        try:
            image = pixels.reshape((height, width, channels))
            if channels == 1:
                image = image[:, :, 0]
            elif channels == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            result = engine.predict_image(
                image,
                page_id=request["page_id"],
                include_furniture=bool(request["include_furniture"]),
                script=request["script"],
                handwriting=request["handwriting"],
                single_line=request["single_line"],
            )
            print(json.dumps({"type": "result", "id": request["id"], "result": result}, ensure_ascii=False), flush=True)
        except BaseException as exc:
            print(json.dumps({"type": "result", "id": request.get("id") if "request" in locals() else None,
                              "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
        finally:
            pixels = remaining = image = result = None
except BaseException as exc:
    print(json.dumps({"type": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
    sys.exit(3)
""";

    private readonly Process _process;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly PleiasRuntimeOptions _options;
    private readonly Task<string> _stderr;
    private long _nextRequest;
    private int _disposed;

    internal PleiasPythonWorker(string bundle, PleiasRuntimeOptions options, CancellationToken cancellationToken)
    {
        _options = options;
        var start = new ProcessStartInfo(options.PythonExecutable)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardInputEncoding = new UTF8Encoding(false),
            StandardOutputEncoding = new UTF8Encoding(false),
            StandardErrorEncoding = new UTF8Encoding(false),
            WorkingDirectory = bundle,
        };
        start.ArgumentList.Add("-u");
        start.ArgumentList.Add("-c");
        start.ArgumentList.Add(WorkerScript);
        if (!string.IsNullOrWhiteSpace(options.PythonModulePath))
        {
            string old = start.Environment.TryGetValue("PYTHONPATH", out string? current) ? current ?? "" : "";
            start.Environment["PYTHONPATH"] = string.IsNullOrEmpty(old)
                ? Path.GetFullPath(options.PythonModulePath)
                : Path.GetFullPath(options.PythonModulePath) + Path.PathSeparator + old;
        }
        Process? process = null;
        try
        {
            process = Process.Start(start) ?? throw new InvalidOperationException("Python process did not start.");
            _process = process;
            _stderr = process.StandardError.ReadToEndAsync();
            SendConfiguration(bundle, options, cancellationToken);
            using JsonDocument ready = ReadResponse(options.StartupTimeout, cancellationToken);
            JsonElement root = ready.RootElement;
            if (root.GetProperty("type").GetString() != "ready")
                throw new PleiasOcrException(ReadWorkerError(root));
            RuntimeName = ReadRequiredString(root, "runtime");
            RuntimeVersion = ReadRequiredString(root, "version");
            BundleName = ReadRequiredString(root, "bundle");
            process = null;
        }
        catch (Exception error)
        {
            process?.Kill(entireProcessTree: true);
            process?.Dispose();
            if (error is PleiasOcrException or OperationCanceledException) throw;
            throw new PleiasOcrException("Could not start the Pleias OCR Python worker. Install the official pleias-ocr package and verify the configured Python executable.", error);
        }
    }

    internal string RuntimeName { get; }
    internal string RuntimeVersion { get; }
    internal string BundleName { get; }

    internal PleiasOcrResult Recognize(int width, int height, int channels, byte[] pixels, string pageId,
        PleiasRecognitionOptions options, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(_options.RequestTimeout);
        _gate.Wait(timeout.Token);
        try
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            long id = checked(_nextRequest + 1);
            _nextRequest = id;
            using var stream = new MemoryStream();
            using (var writer = new Utf8JsonWriter(stream))
            {
                writer.WriteStartObject();
                writer.WriteNumber("id", id);
                writer.WriteNumber("width", width);
                writer.WriteNumber("height", height);
                writer.WriteNumber("channels", channels);
                writer.WriteString("page_id", pageId);
                writer.WriteBoolean("include_furniture", options.IncludeFurniture);
                writer.WriteString("script", options.Script.Trim().ToLowerInvariant());
                WriteAutoBoolean(writer, "handwriting", options.Handwriting);
                WriteAutoBoolean(writer, "single_line", options.SingleLine);
                writer.WriteEndObject();
            }
            // Configuration was flushed before the ready response. Keep the header and
            // raw payload under the same gate so concurrent requests cannot interleave.
            var pipe = _process.StandardInput.BaseStream;
            stream.WriteByte((byte)'\n');
            // Anonymous pipes can block synchronously when the child stops reading.
            // Close the reader on cancellation to release a pending OS write.
            using (timeout.Token.UnsafeRegister(static state => ((PleiasPythonWorker)state!).KillBrokenWorker(), this))
            {
                try
                {
                    stream.WriteTo(pipe);
                    pipe.Write(pixels);
                    pipe.Flush();
                }
                catch (IOException ex) when (timeout.IsCancellationRequested)
                {
                    throw new OperationCanceledException("Pleias frame transfer was cancelled.", ex, timeout.Token);
                }
            }
            timeout.Token.ThrowIfCancellationRequested();
            using JsonDocument response = ReadResponse(_options.RequestTimeout, timeout.Token);
            JsonElement root = response.RootElement;
            if (root.TryGetProperty("id", out JsonElement responseId) && responseId.GetInt64() != id)
                throw new PleiasOcrException("Pleias worker returned a response for a different request.");
            if (root.GetProperty("type").GetString() != "result")
                throw new PleiasOcrException(ReadWorkerError(root));
            if (root.TryGetProperty("error", out JsonElement error))
                throw new PleiasOcrException(error.GetString() ?? "Pleias worker failed.");

            JsonElement result = root.GetProperty("result");
            int[] sourceSize = result.GetProperty("sent_size").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            return new PleiasOcrResult(ReadRequiredString(result, "model"), ReadRequiredString(result, "page"),
                ReadRequiredString(result, "markdown"), result.GetProperty("latency_s").GetDouble(),
                sourceSize, result.GetProperty("json").Clone());
        }
        catch (OperationCanceledException)
        {
            KillBrokenWorker();
            throw;
        }
        finally
        {
            _gate.Release();
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _gate.Wait();
        try
        {
            _process.StandardInput.Close();
            if (!_process.WaitForExit(5000)) _process.Kill(entireProcessTree: true);
            _process.WaitForExit();
        }
        finally
        {
            _process.Dispose();
            _gate.Release();
            _gate.Dispose();
        }
    }

    private void SendConfiguration(string bundle, PleiasRuntimeOptions options, CancellationToken token)
    {
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            writer.WriteString("bundle", bundle);
            writer.WriteNumber("threads", options.Threads);
            writer.WriteBoolean("no_arena", options.NoArena);
            writer.WriteBoolean("use_hw_engram", options.UseHandwritingEngram);
            writer.WriteEndObject();
        }
        token.ThrowIfCancellationRequested();
        _process.StandardInput.WriteLine(Encoding.UTF8.GetString(stream.ToArray()));
        _process.StandardInput.Flush();
    }

    private JsonDocument ReadResponse(TimeSpan timeout, CancellationToken token)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(token);
        linked.CancelAfter(timeout);
        string? line;
        try
        {
            line = _process.StandardOutput.ReadLineAsync(linked.Token).AsTask().GetAwaiter().GetResult();
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested)
        {
            KillBrokenWorker();
            throw new TimeoutException("Pleias worker timed out.");
        }
        if (line is null)
        {
            string stderr = _stderr.IsCompletedSuccessfully ? _stderr.Result : "";
            throw new PleiasOcrException(string.IsNullOrWhiteSpace(stderr)
                ? "Pleias worker exited without returning a response."
                : $"Pleias worker exited: {stderr.Trim()}");
        }
        try { return JsonDocument.Parse(line); }
        catch (JsonException error)
        {
            throw new PleiasOcrException("Pleias worker returned invalid JSON.", error);
        }
    }

    private void KillBrokenWorker()
    {
        try
        {
            if (!_process.HasExited) _process.Kill(entireProcessTree: true);
        }
        catch (InvalidOperationException) { }
        catch (System.ComponentModel.Win32Exception) { }
    }

    private static void WriteAutoBoolean(Utf8JsonWriter writer, string name, bool? value)
    {
        if (value.HasValue) writer.WriteBoolean(name, value.Value);
        else writer.WriteString(name, "auto");
    }

    private static string ReadRequiredString(JsonElement value, string property) =>
        value.TryGetProperty(property, out JsonElement propertyValue) && propertyValue.ValueKind == JsonValueKind.String
            ? propertyValue.GetString()!
            : throw new PleiasOcrException($"Pleias worker response is missing '{property}'.");

    private static string ReadWorkerError(JsonElement value) =>
        value.TryGetProperty("message", out JsonElement message) && message.ValueKind == JsonValueKind.String
            ? message.GetString()!
            : "Pleias worker returned an unexpected response.";
}
