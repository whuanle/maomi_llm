try
{
    if (args is ["--self-test"])
    {
        YoloVideoBenchmarkReportTests.Run();
        return;
    }

    if (args.Length == 7 && args[0] == "--soak")
    {
        string? model = null;
        string? report = null;
        int? durationSeconds = null;
        for (int index = 1; index < args.Length; index += 2)
        {
            string value = args[index + 1];
            switch (args[index])
            {
                case "--model" when model is null:
                    model = value;
                    break;
                case "--report" when report is null:
                    report = value;
                    break;
                case "--duration-seconds" when durationSeconds is null &&
                    int.TryParse(
                        value,
                        System.Globalization.NumberStyles.Integer,
                        System.Globalization.CultureInfo.InvariantCulture,
                        out int duration) && duration is 600 or 3600:
                    durationSeconds = duration;
                    break;
                default:
                    throw new ArgumentException("The --soak arguments are invalid.");
            }
        }
        if (model is null || report is null || durationSeconds is null)
            throw new ArgumentException("The --soak arguments are incomplete.");
        await YoloVideoSoakBenchmark.RunAsync(model, durationSeconds.Value, report);
        return;
    }

    if (args.Length == 5 && args[0] == "--paired-overhead" &&
        args[1] == "--model" && args[3] == "--report")
    {
        await YoloVideoPairedBenchmark.RunAsync(args[2], args[4]);
        return;
    }

    if (args.Length == 5 && args[0] == "--real-model-paired-overhead" &&
        args[1] == "--model" && args[3] == "--report")
    {
        await YoloVideoPairedBenchmark.RunRealModelDiagnosticAsync(args[2], args[4]);
        return;
    }

    if (args.Length is 5 or 7 && args[0] == "--real-model-first-frame" &&
        args[1] == "--model" && args[3] == "--report")
    {
        int maximumSeconds = 180;
        if (args.Length == 7 && (args[5] != "--max-seconds" ||
            !int.TryParse(
                args[6],
                System.Globalization.NumberStyles.Integer,
                System.Globalization.CultureInfo.InvariantCulture,
                out maximumSeconds) || maximumSeconds is <= 0 or > 180))
        {
            throw new ArgumentException("The --real-model-first-frame maximum is invalid.");
        }
        await YoloVideoFirstFrameBenchmark.RunAsync(
            args[2], args[4], maximumSeconds);
        return;
    }

    if (args.Length == 5 && args[0] == "--contention" &&
        args[1] == "--model" && args[3] == "--report")
    {
        await YoloVideoContentionBenchmark.RunAsync(args[2], args[4]);
        return;
    }

    throw new ArgumentException(
        "Expected --self-test, --soak --model <directory> --duration-seconds " +
        "<seconds> --report <path>, --paired-overhead or --real-model-paired-overhead " +
        "--model <directory> --report <path>, " +
        "--real-model-first-frame --model <directory> --report <path> " +
        "[--max-seconds <1-180>], " +
        "or --contention --model <directory> --report <path>.");
}
catch (Exception error)
{
    Console.Error.WriteLine(error.Message);
    Environment.ExitCode = 1;
}
