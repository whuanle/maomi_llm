namespace Maomi.LLM.Runtime.Tests;

internal sealed class TestContext
{
    internal TestContext(string fixturesDirectory)
    {
        if (!Path.IsPathFullyQualified(fixturesDirectory))
            throw new ArgumentException("The fixtures directory must be absolute.", nameof(fixturesDirectory));
        if (!Directory.Exists(fixturesDirectory))
            throw new DirectoryNotFoundException($"Fixtures directory does not exist: {fixturesDirectory}");

        FixturesDirectory = Path.GetFullPath(fixturesDirectory);
    }

    internal string FixturesDirectory { get; }

    internal string GetFixturePath(string relativePath)
    {
        if (Path.IsPathRooted(relativePath))
            throw new ArgumentException("A fixture path must be relative.", nameof(relativePath));

        string path = Path.GetFullPath(relativePath, FixturesDirectory);
        string relative = Path.GetRelativePath(FixturesDirectory, path);
        if (relative == ".." || relative.StartsWith($"..{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
            throw new ArgumentException("A fixture path must stay inside the fixtures directory.", nameof(relativePath));
        return path;
    }

    internal TemporaryDirectory CreateTemporaryDirectory() => new();
}

internal sealed class TemporaryDirectory : IDisposable
{
    private bool _disposed;

    internal TemporaryDirectory()
    {
        DirectoryPath = Path.Combine(Path.GetTempPath(), $"maomi-tests-{Guid.NewGuid():N}");
        Directory.CreateDirectory(DirectoryPath);
    }

    internal string DirectoryPath { get; }

    public void Dispose()
    {
        if (_disposed)
            return;

        Directory.Delete(DirectoryPath, recursive: true);
        _disposed = true;
    }
}
