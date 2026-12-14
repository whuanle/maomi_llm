namespace Maomi.LLM.Runtime.Tests;

internal static class TestRunner
{
    internal static int Run(string[] args, IReadOnlyList<TestSuite> suites, TextWriter output, TextWriter error)
    {
        if (!TryParse(args, out string suiteName, out string fixturesArgument))
        {
            error.WriteLine("Usage: Maomi.LLM.Runtime.Tests --suite <name|all> --fixtures <directory>");
            return 2;
        }

        TestSuite[] selected = suites.Where(suite => suiteName == "all" || suite.Name == suiteName).ToArray();
        if (selected.Length == 0 && suiteName != "all")
        {
            error.WriteLine($"ERROR: Unknown suite '{suiteName}'.");
            return 2;
        }
        if (selected.Sum(suite => suite.Tests.Count) == 0)
        {
            error.WriteLine($"ERROR: Suite selection '{suiteName}' contains no tests.");
            return 1;
        }

        TestContext context;
        try
        {
            // Resolve exactly the caller's explicit path once; tests never search from their working directory.
            context = new TestContext(Path.GetFullPath(fixturesArgument));
        }
        catch (Exception exception) when (exception is ArgumentException or IOException or UnauthorizedAccessException)
        {
            error.WriteLine($"ERROR: {exception.Message}");
            return 2;
        }

        output.WriteLine($"Fixtures: {context.FixturesDirectory}");
        int passed = 0;
        int failed = 0;
        foreach (TestSuite suite in selected)
        {
            foreach (TestCase test in suite.Tests)
            {
                try
                {
                    test.Run(context);
                    passed++;
                    output.WriteLine($"PASS {suite.Name}/{test.Name}");
                }
                catch (Exception exception)
                {
                    failed++;
                    error.WriteLine($"FAIL {suite.Name}/{test.Name}: {exception.GetType().Name}: {exception.Message}");
                }
            }
        }

        output.WriteLine($"Tests: {passed + failed}, passed: {passed}, failed: {failed}");
        return failed == 0 ? 0 : 1;
    }

    private static bool TryParse(string[] args, out string suiteName, out string fixturesArgument)
    {
        suiteName = "";
        fixturesArgument = "";
        if (args.Length != 4)
            return false;

        for (int index = 0; index < args.Length; index += 2)
        {
            string value = args[index + 1];
            if (string.IsNullOrWhiteSpace(value))
                return false;
            switch (args[index])
            {
                case "--suite" when suiteName.Length == 0:
                    suiteName = value;
                    break;
                case "--fixtures" when fixturesArgument.Length == 0:
                    fixturesArgument = value;
                    break;
                default:
                    return false;
            }
        }
        return suiteName.Length > 0 && fixturesArgument.Length > 0;
    }
}
