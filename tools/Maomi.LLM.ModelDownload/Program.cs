using Maomi.LLM.Models;

Console.OutputEncoding = System.Text.Encoding.UTF8;
if (args.Length == 0 || args[0] is "--list" or "--help")
{
    Console.WriteLine("dotnet run -- <模型 ID> [--output 目录] [--proxy http://127.0.0.1:7890]");
    foreach (var model in ModelCatalog.All)
        Console.WriteLine($"{model.Id,-40} {model.TotalBytes / 1048576d,8:F2} MiB  {Describe(model.Kind)}");
    return 0;
}

string? proxy = null;
string directory = "models";
for (int i = 1; i < args.Length; i += 2)
{
    if (i + 1 >= args.Length || args[i] is not ("--proxy" or "--output"))
    {
        Console.Error.WriteLine("参数有误。运行 dotnet run -- --help 查看用法。");
        return 2;
    }
    if (args[i] == "--proxy") proxy = args[i + 1];
    else directory = args[i + 1];
}

using var stop = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; stop.Cancel(); };
try
{
    var model = ModelCatalog.Get(args[0]);
    Console.WriteLine($"{model.Id}  {Describe(model.Kind)}  {model.Repository}");
    using var downloader = new ModelDownloader(proxy);
    var result = await downloader.DownloadAsync(model.Id, directory, new ConsoleProgress(), stop.Token);
    Console.WriteLine($"已校验 {model.Files.Count} 个文件，主文件为 {result.EntryPath}");
    return 0;
}
catch (OperationCanceledException)
{
    Console.Error.WriteLine("下载中断或超时。再次运行同一命令可继续下载。");
    return 130;
}
catch (Exception e) when (e is ArgumentException or InvalidDataException or IOException or HttpRequestException or UnauthorizedAccessException)
{
    Console.Error.WriteLine(e.Message);
    return 1;
}

static string Describe(ModelKind kind) => kind switch
{
    ModelKind.Ready => "可直接加载",
    ModelKind.Source => "需转换",
    _ => "仅供评测"
};

sealed class ConsoleProgress : IProgress<ModelDownloadProgress>
{
    private int _last = -1;
    public void Report(ModelDownloadProgress progress)
    {
        int percent = (int)(100 * progress.DownloadedBytes / progress.TotalBytes);
        if (percent == _last) return;
        Console.WriteLine($"{percent,3}%  {progress.File}");
        _last = percent;
    }
}
