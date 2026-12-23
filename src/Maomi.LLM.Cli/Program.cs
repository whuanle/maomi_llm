using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Cli;
using Maomi.LLM.Runtime;
using System.Text.Json;

using CancellationTokenSource cancellation = new();
ConsoleCancelEventHandler handler = (_, e) =>
{
    e.Cancel = true;
    try { cancellation.Cancel(); }
    catch (ObjectDisposedException) { /* An already-dispatched console callback may race shutdown. */ }
};
Console.CancelKeyPress += handler;
try
{
    if (args.Length is 2 or 3 && args[0] == "inspect" && (args.Length == 2 || args[2] == "--json"))
        return InspectCommand.Run(args[1], args.Length == 3, cancellation.Token);
    if (args.Length == 4 && args[0] == "run-jev" && args[2] == "--events")
        return await RunJevCommand.RunAsync(args[1], args[3], cancellation.Token);
    if (args.Length > 0 && args[0] == "decision") return await DecisionCommand.RunAsync(args[1..], cancellation.Token);
    Console.Error.WriteLine("Usage: maomi inspect <file> [--json] | run-jev <gguf> --events <jsonl> | decision --profile <jevos-v4|jevos-v4-q4|jevos-v5|verdict-small|watt-flash> --model <path> --input <json> [--int8-activations <true|false>] [--request-id <id>] [--timeout-ms <ms>] [--cancel-after-ms <ms>] [--sha256 <digest>]");
    Console.Error.WriteLine("  --int8-activations true enables approximate INT8 activations for jevos-v4, jevos-v4-q4 and jevos-v5 (default false). Requires .NET 10+, AVX-VNNI, AVX2 and FMA.");
    return 2;
}
catch (OperationCanceledException) { return Fail("Cancelled", "Operation cancelled.", 5); }
catch (EngineException e) { return Fail(e.Code.ToString(), e.Message, ExitCodes.For(e.Code)); }
catch (CliInputException e) { return Fail(e.Code, e.Message, e.ExitCode); }
catch (Exception e) when (e is IOException or UnauthorizedAccessException or System.Security.SecurityException)
{ return Fail("IoError", "I/O failure accessing input or output.", 1); }
catch (ArgumentException) { return Fail("InvalidArgument", "Invalid file path or argument.", 2); }
catch (Exception e) when (e is FormatException or OverflowException or KeyNotFoundException or JsonException or InvalidOperationException)
{ return Fail("InvalidArgument", "Invalid decision request or command argument.", 2); }
finally { Console.CancelKeyPress -= handler; }

static int Fail(string code, string message, int exit)
{
    Console.Error.WriteLine(JsonSerializer.Serialize(new ErrorOutput(code, message), CliJsonContext.Default.ErrorOutput));
    return exit;
}
