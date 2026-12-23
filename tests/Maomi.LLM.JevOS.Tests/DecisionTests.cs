using System.Text.Json;
#if JEVOS_Q4
using Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

namespace Maomi.LLM.JevOS.Q4.Tests;
#else
using Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.JevOS.Tests;
#endif

internal static class DecisionTests
{
    internal static int LongPrefix(JevOsSession session)
    {
        // The shared input alone exceeds the KV storage cap. The remainder must
        // still be processed at its original positions on every candidate.
        string evidence = string.Concat(Enumerable.Repeat("<s>", 452));
        string[] options = ["yes", "not yet"];
        const string instructions = "Check.";
        const string body = instructions + "\nCandidates:\n- yes\n- not yet\nAmong the candidates, is it this one?\nCandidate: ";
        var answers = options.Select(option => session.Run(evidence, body + option)).ToArray();
        if (answers.Any(x => x.PromptTokens is <= 451 or > 512))
            throw new InvalidDataException("Long test must exceed the prefix limit.");
        var expected = JevOsChoiceResult.FromBinaryProbabilities(answers.Select(x => x.YesProbability).ToArray());
        var actual = session.Choose(evidence, instructions, options);
        if (!actual.Probabilities.SequenceEqual(expected.Probabilities) || actual.BestIndex != expected.BestIndex)
            throw new InvalidDataException("Prefix cap changed decision probabilities.");
        Console.WriteLine($"PASS long prefix vs full forwards, tokens={answers[0].PromptTokens}/{answers[1].PromptTokens}");
        return 2;
    }

    internal static int Run(JevOsSession session, string referencePath, string expectedSha)
    {
        using var reference = JsonDocument.Parse(File.ReadAllBytes(referencePath)); int checks = 0;
        if (reference.RootElement.GetProperty("modelSha256").GetString() != expectedSha) throw new InvalidDataException("Decision reference SHA differs.");
        foreach (var row in reference.RootElement.GetProperty("mathCases").EnumerateArray())
        {
            double[] ps = row.GetProperty("binaryProbabilities").EnumerateArray().Select(v => v.GetDouble()).ToArray();
            IReadOnlyList<double> p; double confidence;
            if (row.GetProperty("kind").GetString() == "score")
            {
                var result = JevOsScoreResult.FromThresholdProbabilities(ps); p = result.Probabilities; confidence = result.Confidence;
                if (Math.Abs(result.Score - row.GetProperty("score").GetDouble()) > 1e-12) throw new InvalidDataException("Independent PAV score");
            }
            else
            {
                var result = JevOsChoiceResult.FromBinaryProbabilities(ps); p = result.Probabilities; confidence = result.Confidence;
                if (result.BestIndex != row.GetProperty("bestIndex").GetInt32()) throw new InvalidDataException("Independent first-max tie");
            }
            double[] expected = row.GetProperty("probabilities").EnumerateArray().Select(v => v.GetDouble()).ToArray();
            for (int i = 0; i < expected.Length; i++) if (Math.Abs(p[i] - expected[i]) > 1e-12) throw new InvalidDataException("Independent aggregate distribution");
            if (Math.Abs(confidence - row.GetProperty("confidence").GetDouble()) > 1e-12) throw new InvalidDataException("Independent aggregate confidence");
            checks++;
        }
        foreach (double value in new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity, -.1, 1.1 })
        {
            try { JevOsChoiceResult.FromBinaryProbabilities([value, .5]); throw new InvalidDataException("Invalid choice probability accepted"); }
            catch (ArgumentOutOfRangeException) { checks++; }
            try { JevOsScoreResult.FromThresholdProbabilities([value]); throw new InvalidDataException("Invalid threshold probability accepted"); }
            catch (ArgumentOutOfRangeException) { checks++; }
        }
        foreach (int n in new[] { 0, 1, 27 })
        {
            try { JevOsChoiceResult.FromBinaryProbabilities(new double[n]); throw new InvalidDataException("Invalid choice count accepted"); }
            catch (ArgumentException) { checks++; }
        }
        foreach (int n in new[] { 0, 10 })
        {
            try { JevOsScoreResult.FromThresholdProbabilities(new double[n]); throw new InvalidDataException("Invalid threshold count accepted"); }
            catch (ArgumentException) { checks++; }
        }
        foreach (var row in reference.RootElement.GetProperty("probes").EnumerateArray())
        {
            string id = row.GetProperty("id").GetString()!, evidence = row.GetProperty("evidence").GetString()!, instructions = row.GetProperty("instructions").GetString()!;
            string[] values = row.GetProperty("values").EnumerateArray().Select(x => x.GetString()!).ToArray();
            IReadOnlyList<double> probabilities; double confidence;
            if (row.GetProperty("kind").GetString() == "choice")
            {
                var answer = session.Choose(evidence, instructions, values);
                if (answer.BestIndex != row.GetProperty("bestIndex").GetInt32()) throw new InvalidDataException(id + " best index");
                if (id == "first-max-tie" && (answer.BestIndex != 0 || answer.Confidence != 0)) throw new InvalidDataException("First-max tie handling");
                probabilities = answer.Probabilities; confidence = answer.Confidence; checks++;
            }
            else
            {
                var answer = session.Score(evidence, instructions, values);
                if (Math.Abs(answer.Score - row.GetProperty("score").GetDouble()) > .002) throw new InvalidDataException(id + " score");
                probabilities = answer.Probabilities; confidence = answer.Confidence; checks++;
            }
            double[] expected = row.GetProperty("probabilities").EnumerateArray().Select(x => x.GetDouble()).ToArray();
            if (probabilities.Count != expected.Length) throw new InvalidDataException(id + " distribution length"); checks++;
            for (int i = 0; i < expected.Length; i++) { if (Math.Abs(probabilities[i] - expected[i]) > .002) throw new InvalidDataException(id + " distribution"); checks++; }
            if (Math.Abs(confidence - row.GetProperty("confidence").GetDouble()) > .002 || Math.Abs(probabilities.Sum() - 1) > 1e-12) throw new InvalidDataException(id + " confidence/normalization"); checks++;
            Console.WriteLine("DECISION " + id + ": PASS");
        }
        return checks;
    }
}
