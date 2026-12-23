using System.Text.Json;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

// Loopback-only single-client benchmark. Accept the same image payload as llama-server.
using var reader = PpOcrV4Fp32Runtime.Load(args[0]);
var builder = WebApplication.CreateBuilder();
builder.Logging.ClearProviders();
var app = builder.Build();
app.MapGet("/health", () => new { status = "ok" });
app.MapPost("/v1/chat/completions", (JsonElement body) =>
{
    string data = body.GetProperty("messages")[0].GetProperty("content")[0]
        .GetProperty("image_url").GetProperty("url").GetString()!;
    var image = OcrImage.Load(Convert.FromBase64String(data[(data.IndexOf(',') + 1)..]));
    string text;
    lock (reader)
    {
        text = reader.Run(LineFit.Prepare(image)).Text;
    }
    return new { choices = new[] { new { message = new { content = text }, finish_reason = "stop" } } };
});
app.Run($"http://127.0.0.1:{int.Parse(args[1])}");
