"""Build an out-of-tree Marian F32 vocabulary coalescing experiment against the current model package."""
from pathlib import Path
import argparse
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = ROOT / "src/Maomi.LLM.Runtime.Translation.Marian"
RUNNER = HERE.parent / "Runner"

HEAD = """
    internal int CooperativeVocabulary(SharedVocabulary shared, SharedVocabulary.Ticket request, CancellationToken ct)
    {
        if (request.Next == -1 && shared.Join(request) is { } tile)
        {
            bool failed = true;
            try
            {
                var inputs = tile.Inputs.AsSpan(0, tile.Count * 512);
                while (true)
                {
                    int col = Interlocked.Add(ref tile.Cursor, SharedVocabulary.Chunk) - SharedVocabulary.Chunk;
                    if (col >= 65001) break;
                    int width = Math.Min(SharedVocabulary.Chunk, 65001 - col);
                    var logits = tile.Logits.AsSpan(col * tile.Count, width * tile.Count);
                    Affine(14, 13, inputs, logits, tile.Count, 512, width, ct, col);
                }
                failed = false;
            }
            finally
            {
                if (shared.Leave(tile, failed)) FinishTile(shared, tile);
            }
        }
        int token = request.Next;
        if (token == -2) throw new InvalidOperationException("Batched vocabulary call failed.");
        if (token == -1) VocabularyDiagnostic.Retry();
        return token;
    }

    private static void FinishTile(SharedVocabulary shared, SharedVocabulary.Tile tile)
    {
        try
        {
            VocabularyDiagnostic.Record(tile, tile.Start);
            for (int row = 0; row < tile.Count; row++)
            {
                float maximum = float.NegativeInfinity;
                int best = -2;
                if (!tile.Failed)
                {
                    for (int col = 0; col < 65000; col += SharedVocabulary.Chunk)
                    {
                        int width = Math.Min(SharedVocabulary.Chunk, 65001 - col);
                        var logits = tile.Logits.AsSpan(col * tile.Count + row * width, Math.Min(width, 65000 - col));
                        for (int i = 0; i < logits.Length; i++)
                        {
                            if (logits[i] <= maximum) continue;
                            maximum = logits[i];
                            best = col + i;
                        }
                    }
                }
                tile.Owners[row].Next = best;
            }
        }
        finally { shared.Release(tile); }
    }

    internal int CompleteVocabulary(SharedVocabulary shared, SharedVocabulary.Ticket request, CancellationToken ct)
    {
        if (request.Next == -1 && shared.Take(request) is { } tile)
        {
            Span<int> winners = stackalloc int[SharedVocabulary.Capacity];
            try
            {
                long start = System.Diagnostics.Stopwatch.GetTimestamp();
                int n = tile.Count;
                var inputs = tile.Inputs.AsSpan(0, n * 512);
                var logits = tile.Logits.AsSpan(0, n * 65001);
                Affine(14, 13, inputs, logits, n, 512, 65001, ct);
                for (int row = 0; row < n; row++)
                {
                    var scores = logits.Slice(row * 65001, 65000);
                    int best = 0;
                    for (int i = 1; i < scores.Length; i++) if (scores[i] > scores[best]) best = i;
                    winners[row] = best;
                }
                VocabularyDiagnostic.Record(tile, start);
                for (int row = 0; row < n; row++) tile.Owners[row].Next = winners[row];
            }
            catch
            {
                for (int row = 0; row < tile.Count; row++) tile.Owners[row].Next = -2;
                throw;
            }
            finally { shared.Release(tile); }
        }
        int token = request.Next;
        if (token == -2) throw new InvalidOperationException("Batched vocabulary call failed.");
        if (token == -1) VocabularyDiagnostic.Retry();
        return token;
    }
"""

PENDING = """
                        int next;
                        if (operation._awaitingToken && operation._ticket is { } ticket)
                        {
                            var head = ((MarianProfile)s.Context.Profile).Head!;
                            next = SharedVocabulary.Cooperative
                                ? math.CooperativeVocabulary(head, ticket, s.Ct)
                                : math.CompleteVocabulary(head, ticket, s.Ct);
                        }
                        else next = operation._awaitingToken"""


def rewrite(out, source, edits):
    text = source.read_text(encoding="utf-8-sig")
    for before, after in edits:
        if text.count(before) != 1:
            raise RuntimeError(f"{source}: expected one occurrence of {before}")
        text = text.replace(before, after)
    path = out / source.name
    path.write_text(text, encoding="utf-8")
    return f'<Compile Remove="{source.name}" /><Compile Include="{path}" />'


def build(out):
    out.mkdir(exist_ok=True, parents=True)
    targets = ["<Project>", """<ItemGroup Condition="'$(MSBuildProjectName)' == 'Maomi.LLM.Runtime.Translation.Marian'">""",
               f'<Compile Include="{HERE / "SharedVocabulary.cs.in"}" />']
    targets.append(rewrite(out, MODEL / "MarianProfile.cs", [
        ("internal WeightEncoding Storage", """internal SharedVocabulary? Head { get; } =
        SharedVocabulary.Enabled ? new SharedVocabulary() : null;
    internal WeightEncoding Storage""")]))
    targets.append(rewrite(out, MODEL / "MarianModel.cs", [
        ("    internal int Decode(", HEAD + "    internal int Decode("),
        ("MarianVocabularyBatch.Request? vocabulary = null)",
         "MarianVocabularyBatch.Request? vocabulary = null, SharedVocabulary.Ticket? ticket = null)"),
        ("        var logits = scratch[..65001]; Affine(14, 13, hidden,",
         """        if (ticket is not null && ((MarianProfile)context.Profile).Head is { } head)
        {
            context.Cache.WriteTokenIds(position, id);
            context.Cache.AdvanceTo(position + 1);
            head.Submit(ticket, hidden);
            return -1;
        }
        var logits = scratch[..65001]; Affine(14, 13, hidden,""")]))
    targets.append(rewrite(out, MODEL / "MarianTranslationProgram.cs", [
        ("        private string? _input = input;", """        private readonly SharedVocabulary.Ticket? _ticket =
            SharedVocabulary.Enabled ? new SharedVocabulary.Ticket() : null;
        private string? _input = input;"""),
        ("                        int next = operation._awaitingToken", PENDING),
        ("s.Program._trace, s.Ct, operation._vocabulary);",
         "s.Program._trace, s.Ct, operation._vocabulary, operation._ticket);")]))
    targets.extend(["</ItemGroup>", """<ItemGroup Condition="'$(MSBuildProjectName)' == 'Runner'">"""])
    targets.append(rewrite(out, RUNNER / "Program.cs", [
        ("var wall = Stopwatch.StartNew();", "VocabularyDiagnostic.Reset();\nvar wall = Stopwatch.StartNew();"),
        ("    family, path, clients, workers, affinity, cores, beam,", """    vocabulary = VocabularyDiagnostic.Read(),
    family, path, clients, workers, affinity, cores, beam,""")]))
    targets.extend(["</ItemGroup>", "</Project>"])
    path = out / "vocabulary.targets"
    path.write_text("\n".join(targets), encoding="utf-8")
    subprocess.run(["dotnet", "build", RUNNER, "-c", "Release", "--artifacts-path", out,
                    "-p:NuGetAudit=false", f"-p:CustomAfterMicrosoftCommonTargets={path}"], check=True, cwd=ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out.resolve())
