using System.Numerics;
using System.Runtime.Intrinsics;

// Source-linked on older runtimes only. Keep the native BCL calls on newer targets.
internal static class FrameworkCompat
{
    extension(Vector256)
    {
        public static Vector256<float> IsFinite(Vector256<float> value) =>
            Vector256.LessThan(Vector256.Abs(value), Vector256.Create(float.PositiveInfinity));

#if NET8_0
        public static Vector256<float> Exp(Vector256<float> x) => Vector256.Create(
            MathF.Exp(x[0]), MathF.Exp(x[1]), MathF.Exp(x[2]), MathF.Exp(x[3]),
            MathF.Exp(x[4]), MathF.Exp(x[5]), MathF.Exp(x[6]), MathF.Exp(x[7]));

        public static Vector256<double> Exp(Vector256<double> x) =>
            Vector256.Create(Math.Exp(x[0]), Math.Exp(x[1]), Math.Exp(x[2]), Math.Exp(x[3]));

        public static Vector256<float> CopySign(Vector256<float> value, Vector256<float> sign) =>
            Vector256.Abs(value) | (sign & Vector256.Create(-0.0f));
#endif
    }

#if NET8_0
    extension(Vector128)
    {
        public static Vector128<float> CopySign(Vector128<float> value, Vector128<float> sign) =>
            Vector128.Abs(value) | (sign & Vector128.Create(-0.0f));
    }

    extension(Vector)
    {
        public static Vector<float> Clamp(Vector<float> value, Vector<float> min, Vector<float> max) =>
            Vector.Min(Vector.Max(value, min), max);
    }

    internal static int GetPropertyCount(this System.Text.Json.JsonElement value) =>
        value.EnumerateObject().Count();

    // .NET 8 dictionaries only accept string keys.
    internal static StringKeys<T> StringKeysFor<T>(this IReadOnlyDictionary<string, T> values) => new(values);

    internal readonly struct StringKeys<T>(IReadOnlyDictionary<string, T> values)
    {
        internal bool ContainsKey(ReadOnlySpan<char> key) => values.ContainsKey(key.ToString());
        internal bool TryGetValue(ReadOnlySpan<char> key, out T value) =>
            values.TryGetValue(key.ToString(), out value!);
        internal bool TryGetValue(ReadOnlySpan<char> key, out string? actual, out T value)
        {
            actual = key.ToString();
            if (values.TryGetValue(actual, out value!)) return true;
            actual = null;
            return false;
        }
    }

    extension(Convert)
    {
        public static string ToHexStringLower(ReadOnlySpan<byte> bytes) =>
            Convert.ToHexString(bytes).ToLowerInvariant();
    }
#endif
}
