namespace Maomi.LLM.Runtime.Tests;

internal static class HarnessTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("assertions", Assertions),
        new("fixture-paths", FixturePaths),
        new("temporary-directory-cleanup", TemporaryDirectoryCleanup),
        new("runner-rejects-invalid-selections", RunnerRejectsInvalidSelections),
        new("runner-runs-all-and-reports-failures", RunnerRunsAllAndReportsFailures),
    ];

    private static void Assertions(TestContext context)
    {
        AssertEx.Equal(42, 42);
        AssertEx.True(context.FixturesDirectory.Length > 0);
        AssertEx.Throws<TestFailureException>(() => AssertEx.Equal(1, 2));
        AssertEx.Throws<TestFailureException>(() => AssertEx.True(false));
        AssertEx.Throws<TestFailureException>(() => AssertEx.Throws<IOException>(() => { }));
        AssertEx.Throws<TestFailureException>(() => AssertEx.Throws<IOException>(
            () => throw new ArgumentException("Different exception.")));
        AssertEx.ThrowsWithCode<ArgumentException, string?>(
            () => throw new ArgumentException("Expected exception.", "fixture"), error => error.ParamName, "fixture");
        AssertEx.Throws<TestFailureException>(() => AssertEx.ThrowsWithCode<ArgumentException, string?>(
            () => throw new ArgumentException("Expected exception.", "actual"), error => error.ParamName, "expected"));
    }

    private static void FixturePaths(TestContext context)
    {
        AssertEx.True(Path.IsPathFullyQualified(context.FixturesDirectory));
        AssertEx.Equal(Path.Combine(context.FixturesDirectory, "jev", "SOURCE.md"),
            context.GetFixturePath(Path.Combine("jev", "SOURCE.md")));
        AssertEx.Throws<ArgumentException>(() => context.GetFixturePath(context.FixturesDirectory));
        AssertEx.Throws<ArgumentException>(() => context.GetFixturePath(Path.Combine("..", "outside")));
        AssertEx.Throws<ArgumentException>(() => new TestContext("relative-fixtures"));
    }

    private static void TemporaryDirectoryCleanup(TestContext context)
    {
        TemporaryDirectory temporary = context.CreateTemporaryDirectory();
        string directory = temporary.DirectoryPath;
        using (temporary)
        {
            AssertEx.True(Path.IsPathFullyQualified(directory));
            Directory.CreateDirectory(Path.Combine(directory, "nested"));
            string file = Path.Combine(directory, "nested", "sample.txt");
            File.WriteAllText(file, "temporary fixture");
            AssertEx.Equal("temporary fixture", File.ReadAllText(file));
        }
        AssertEx.True(!Directory.Exists(directory), "Temporary directory must be removed recursively.");
        temporary.Dispose();
    }

    private static void RunnerRejectsInvalidSelections(TestContext context)
    {
        TestSuite[] emptySuite = [new("empty", [])];
        using StringWriter output = new();
        using StringWriter error = new();
        AssertEx.Equal(2, TestRunner.Run([], emptySuite, output, error));
        AssertEx.Equal(2, TestRunner.Run(Arguments("unknown", context), emptySuite, output, error));
        AssertEx.Equal(1, TestRunner.Run(Arguments("empty", context), emptySuite, output, error));
        AssertEx.Equal(1, TestRunner.Run(Arguments("all", context), [], output, error));
        AssertEx.Equal(1, TestRunner.Run(Arguments("all", context), emptySuite, output, error));
        AssertEx.Equal(2, TestRunner.Run(["--suite", "empty", "--suite", "all"], emptySuite, output, error));
        TestSuite[] passingSuite = [new("passing", [new("pass", _ => { })])];
        using TemporaryDirectory temporary = context.CreateTemporaryDirectory();
        AssertEx.Equal(2, TestRunner.Run(
            ["--suite", "passing", "--fixtures", Path.Combine(temporary.DirectoryPath, "missing")],
            passingSuite, output, error));
    }

    private static void RunnerRunsAllAndReportsFailures(TestContext context)
    {
        List<string> calls = [];
        TestSuite[] passingSuites =
        [
            new("first", [new("one", _ => calls.Add("one"))]),
            new("second", [new("two", _ => calls.Add("two"))]),
        ];
        using StringWriter output = new();
        using StringWriter error = new();
        AssertEx.Equal(0, TestRunner.Run(Arguments("all", context), passingSuites, output, error));
        AssertEx.Equal("one,two", string.Join(',', calls));
        AssertEx.True(output.ToString().Contains("Tests: 2, passed: 2, failed: 0", StringComparison.Ordinal));
        calls.Clear();
        AssertEx.Equal(0, TestRunner.Run(Arguments("second", context), passingSuites, output, error));
        AssertEx.Equal("two", string.Join(',', calls));

        TestSuite[] failingSuite =
        [
            new("failure-check", [
                new("throws", _ => throw new TestFailureException("Expected synthetic failure.")),
                new("continues", _ => calls.Add("continues")),
            ]),
        ];
        output.GetStringBuilder().Clear();
        AssertEx.Equal(1, TestRunner.Run(Arguments("all", context), failingSuite, output, error));
        AssertEx.True(calls.Contains("continues"), "A failed test must not prevent remaining tests from running.");
        AssertEx.True(output.ToString().Contains("Tests: 2, passed: 1, failed: 1", StringComparison.Ordinal));
        AssertEx.True(error.ToString().Contains("FAIL failure-check/throws", StringComparison.Ordinal));
    }

    private static string[] Arguments(string suite, TestContext context) =>
        ["--suite", suite, "--fixtures", context.FixturesDirectory];
}
