namespace Maomi.LLM.Runtime.Tests;

internal static class AssertEx
{
    internal static void True(bool condition, string message = "Expected true.")
    {
        if (!condition)
            throw new TestFailureException(message);
    }

    internal static void Equal<T>(T expected, T actual, string? message = null)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
            throw new TestFailureException(message ?? $"Expected <{expected}>, actual <{actual}>.");
    }

    internal static TException Throws<TException>(Action action) where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException exception)
        {
            return exception;
        }
        catch (Exception exception)
        {
            throw new TestFailureException($"Expected {typeof(TException).Name}, actual {exception.GetType().Name}.");
        }

        throw new TestFailureException($"Expected {typeof(TException).Name}, but no exception was thrown.");
    }

    // Once EngineException exists, pass a static selector such as error => error.Code.
    internal static TException ThrowsWithCode<TException, TCode>(
        Action action, Func<TException, TCode> getCode, TCode expectedCode)
        where TException : Exception
    {
        TException exception = Throws<TException>(action);
        Equal(expectedCode, getCode(exception));
        return exception;
    }
}

internal sealed class TestFailureException(string message) : Exception(message);
