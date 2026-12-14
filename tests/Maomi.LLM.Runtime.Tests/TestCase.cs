namespace Maomi.LLM.Runtime.Tests;

internal sealed record TestCase(string Name, Action<TestContext> Run);

internal sealed record TestSuite(string Name, IReadOnlyList<TestCase> Tests);
