using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;
using Maomi.LLM.Web;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

internal static class YoloVideoUploadFailureTests
{
    internal static async Task RunAsync(string modelDirectory)
    {
        await VerifyPostHeaderFailureAsync(modelDirectory);
        await VerifyAdmissionAndCapacityAsync(modelDirectory);
        await VerifyTimeoutAndCancellationAsync(modelDirectory);
    }

    private static async Task VerifyPostHeaderFailureAsync(string modelDirectory)
    {
        await using WebVideoTestHost host = await WebVideoTestHost.StartAsync(modelDirectory);
        string malformedPath = Path.Combine(AppContext.BaseDirectory, "fixtures", "video", "malformed.bin");
        byte[] bytes = await File.ReadAllBytesAsync(malformedPath);
        using HttpClient client = host.CreateClient();
        using var request = new HttpRequestMessage(
            HttpMethod.Post,
            $"/v1/vision/video/detect?model={Uri.EscapeDataString(host.ModelId)}")
        {
            Content = new ByteArrayContent(bytes),
        };
        request.Content.Headers.ContentType = new MediaTypeHeaderValue("video/mp4");
        using HttpResponseMessage response = await client.SendAsync(request);
        Check(response.StatusCode == HttpStatusCode.OK, "post-header failure status");
        string body = await response.Content.ReadAsStringAsync();
        string[] lines = body.Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Check(lines.Length == 1, "single failure line");
        using JsonDocument document = JsonDocument.Parse(lines[0]);
        Check(document.RootElement.GetProperty("kind").GetString() == "error", "error kind");
        Check(!body.Contains("\"kind\":\"complete\"", StringComparison.Ordinal), "no complete after failure");
        Check(YoloVideoUploadTests.GetUploadFiles(host).Length == 0, "failure cleanup");
    }

    private static async Task VerifyAdmissionAndCapacityAsync(string modelDirectory)
    {
        await using (WebVideoTestHost host = await WebVideoTestHost.StartAsync(modelDirectory))
        {
            YoloVideoUploadService service = host.Services.GetRequiredService<YoloVideoUploadService>();
            using var unread = new ThrowingStream();
            DefaultHttpContext invalidQuery = host.CreateContext(unread, 1);
            invalidQuery.Request.QueryString = QueryString.Create("unknown", host.ModelId);
            await service.ExecuteAsync(invalidQuery);
            Check(invalidQuery.Response.StatusCode == StatusCodes.Status400BadRequest, "query rejection");
            Check(unread.ReadCount == 0, "query admission reads no body");

            DefaultHttpContext unsupported = host.CreateContext(new ThrowingStream(), 1, "text/plain");
            await service.ExecuteAsync(unsupported);
            Check(unsupported.Response.StatusCode == StatusCodes.Status415UnsupportedMediaType,
                "content type rejection");

            DefaultHttpContext oversized = host.CreateContext(new ThrowingStream(), YoloVideoUploadService.MaximumBodyBytes + 1);
            await service.ExecuteAsync(oversized);
            Check(oversized.Response.StatusCode == StatusCodes.Status413PayloadTooLarge, "body limit");

            DefaultHttpContext unknownModel = host.CreateContext(new ThrowingStream(), 1);
            unknownModel.Request.QueryString = QueryString.Create("model", "missing-model");
            await service.ExecuteAsync(unknownModel);
            Check(unknownModel.Response.StatusCode == StatusCodes.Status404NotFound, "model rejection");

            var content = new ByteArrayContent(new byte[32]);
            content.Headers.ContentType = new MediaTypeHeaderValue("video/mp4");
            using HttpClient unauthenticated = new() { BaseAddress = new Uri(host.BaseUrl) };
            using HttpResponseMessage unauthorized = await unauthenticated.PostAsync(
                $"/v1/vision/video/detect?model={host.ModelId}",
                content);
            Check(unauthorized.StatusCode == HttpStatusCode.Unauthorized, "authentication rejection");
        }

        await VerifyUploadSlotAsync(modelDirectory);
        await VerifySingleGateAsync(
            modelDirectory,
            new Dictionary<string, string?>
            {
                ["MAOMI_YOLO_VIDEO_MAX_GLOBAL_UPLOAD_BYTES"] = "1",
            },
            StatusCodes.Status429TooManyRequests);
        await VerifySingleGateAsync(
            modelDirectory,
            new Dictionary<string, string?>
            {
                ["MAOMI_YOLO_VIDEO_DISK_CAPACITY_BYTES"] = "1",
            },
            StatusCodes.Status507InsufficientStorage);
    }

    private static async Task VerifyUploadSlotAsync(string modelDirectory)
    {
        await using WebVideoTestHost host = await WebVideoTestHost.StartAsync(
            modelDirectory,
            new Dictionary<string, string?>
            {
                ["MAOMI_YOLO_VIDEO_MAX_CONCURRENT_UPLOADS"] = "1",
            });
        YoloVideoUploadService service = host.Services.GetRequiredService<YoloVideoUploadService>();
        using var cancellation = new CancellationTokenSource();
        var firstBody = new StalledStream();
        DefaultHttpContext first = host.CreateContext(firstBody, null);
        first.RequestAborted = cancellation.Token;
        Task firstRequest = service.ExecuteAsync(first);
        await firstBody.Entered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        var secondBody = new ThrowingStream();
        DefaultHttpContext second = host.CreateContext(secondBody, 2);
        await service.ExecuteAsync(second);
        Check(second.Response.StatusCode == StatusCodes.Status429TooManyRequests, "upload slot");
        Check(secondBody.ReadCount == 0, "upload slot reads no body");
        cancellation.Cancel();
        await firstRequest;
    }

    private static async Task VerifySingleGateAsync(
        string modelDirectory,
        IReadOnlyDictionary<string, string?> settings,
        int expectedStatus)
    {
        await using WebVideoTestHost host = await WebVideoTestHost.StartAsync(modelDirectory, settings);
        YoloVideoUploadService service = host.Services.GetRequiredService<YoloVideoUploadService>();
        var body = new ThrowingStream();
        DefaultHttpContext context = host.CreateContext(body, 2);
        await service.ExecuteAsync(context);
        Check(context.Response.StatusCode == expectedStatus, "forced capacity status");
        Check(body.ReadCount == 0, "capacity admission reads no body");
    }

    private static async Task VerifyTimeoutAndCancellationAsync(string modelDirectory)
    {
        await using WebVideoTestHost host = await WebVideoTestHost.StartAsync(
            modelDirectory,
            new Dictionary<string, string?>
            {
                ["MAOMI_YOLO_VIDEO_MAX_CONCURRENT_UPLOADS"] = "1",
                ["MAOMI_YOLO_VIDEO_NO_PROGRESS_TIMEOUT_SECONDS"] = "0.05",
                ["MAOMI_YOLO_VIDEO_COPY_TIMEOUT_SECONDS"] = "0.2",
            });
        YoloVideoUploadService service = host.Services.GetRequiredService<YoloVideoUploadService>();

        DefaultHttpContext stalled = host.CreateContext(new StalledStream(), null);
        await service.ExecuteAsync(stalled);
        Check(stalled.Response.StatusCode == StatusCodes.Status408RequestTimeout, "no-progress timeout");

        DefaultHttpContext slow = host.CreateContext(new SlowProgressStream(), null);
        await service.ExecuteAsync(slow);
        Check(slow.Response.StatusCode == StatusCodes.Status408RequestTimeout, "full-copy timeout");

        using var cancellation = new CancellationTokenSource();
        DefaultHttpContext cancelled = host.CreateContext(new StalledStream(), null);
        cancelled.RequestAborted = cancellation.Token;
        Task cancelledTask = service.ExecuteAsync(cancelled);
        cancellation.Cancel();
        await cancelledTask;
        MemoryStream response = (MemoryStream)cancelled.Response.Body;
        string terminal = System.Text.Encoding.UTF8.GetString(response.ToArray());
        Check(!terminal.Contains("\"kind\":\"complete\"", StringComparison.Ordinal) &&
            !terminal.Contains("\"kind\":\"error\"", StringComparison.Ordinal), "no synthetic cancellation terminal");
        Check(YoloVideoUploadTests.GetUploadFiles(host).Length == 0, "timeout and cancellation cleanup");

        var malformed = new TrackingStream(
            await File.ReadAllBytesAsync(Path.Combine(AppContext.BaseDirectory, "fixtures", "video", "malformed.bin")));
        DefaultHttpContext tracked = host.CreateContext(malformed, malformed.Length);
        await service.ExecuteAsync(tracked);
        Check(tracked.Response.StatusCode == StatusCodes.Status200OK, "cleanup releases capacity");
        Check(malformed.MaximumReadSize <= 64 * 1024, "64 KiB copy chunks");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Web video failure test failed: " + message + ".");
    }

    private sealed class ThrowingStream : Stream
    {
        internal int ReadCount { get; private set; }
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override int Read(byte[] buffer, int offset, int count)
        {
            ReadCount++;
            throw new InvalidOperationException("Request body was read during rejection.");
        }
        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            ReadCount++;
            throw new InvalidOperationException("Request body was read during rejection.");
        }
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class StalledStream : Stream
    {
        internal TaskCompletionSource Entered { get; } =
            new(TaskCreationOptions.RunContinuationsAsynchronously);
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override int Read(byte[] buffer, int offset, int count) =>
            throw new NotSupportedException();
        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            Entered.TrySetResult();
            await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
            return 0;
        }
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class SlowProgressStream : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override int Read(byte[] buffer, int offset, int count) => 1;
        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            await Task.Delay(TimeSpan.FromMilliseconds(20), cancellationToken);
            buffer.Span[0] = 1;
            return 1;
        }
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class TrackingStream(byte[] content) : MemoryStream(content)
    {
        internal int MaximumReadSize { get; private set; }

        public override int Read(byte[] buffer, int offset, int count)
        {
            MaximumReadSize = Math.Max(MaximumReadSize, count);
            return base.Read(buffer, offset, count);
        }

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            MaximumReadSize = Math.Max(MaximumReadSize, buffer.Length);
            return base.ReadAsync(buffer, cancellationToken);
        }
    }
}
