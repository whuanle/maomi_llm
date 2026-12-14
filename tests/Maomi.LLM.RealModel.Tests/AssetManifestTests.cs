using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.RealModel.Tests;

internal static class AssetManifestTests
{
    internal const string InventorySha256 = "38141466f57f7c9e9739727cc19144d70b142a5031638806c6fc75acb96c0f03";

    internal static void Run(RealAssetContext context)
    {
        int checks = RunRunnerChecks(context.Output);
        Inventory inventory = LoadInventory();
        var expected = new Dictionary<string, InventoryFile>(StringComparer.Ordinal);
        foreach (InventoryFile file in inventory.Files)
        {
            if (file.Root is not ("assets" or "models")) throw new InvalidDataException($"Invalid inventory root: {file.Root}/{file.Path}");
            _ = file.Root == "assets" ? context.Asset(file.Path) : context.Model(file.Path);
            if (!expected.TryAdd(file.Root + "/" + file.Path, file))
                throw new InvalidDataException($"Duplicate inventory path: {file.Root}/{file.Path}");
        }

        // Verify the pinned index itself before using its relative entries. Original
        // absolute model paths are historical evidence and are never deserialized here.
        VerifyExpected(context, expected, "embedding-ocr-contract.json");
        var index = RealAssetContext.ReadJson(context.Asset("embedding-ocr-contract.json"), AssetJsonContext.Default.FrozenIndex);
        if (index.Files.Length != 246) throw new InvalidDataException($"Frozen index count mismatch: {context.Asset("embedding-ocr-contract.json")}");
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (InventoryFile file in index.Files)
        {
            string path = context.Asset(file.Path);
            string relative = file.Path.Replace('\\', '/');
            if (!seen.Add(relative) || !expected.TryGetValue("assets/" + relative, out var pinned)
                || !IndexEntryMatches(file, pinned))
                throw new InvalidDataException($"Frozen index differs from pinned inventory: {path}");
        }
        if (inventory.Supersessions.Length != 1) throw new InvalidDataException("Expected exactly one pinned evidence supersession");
        var supersession = inventory.Supersessions[0];
        context.Output.WriteLine($"Known evidence supersession: {context.Asset(supersession.Path)}; {supersession.OriginalSha256} -> {supersession.CurrentSha256}; bytes={supersession.Bytes}. {supersession.Reason}");

        int arrays = 0;
        foreach (string relative in new[] { "embedding/reference-binary/manifest.json", "ocr/reference-binary/manifest.json" })
        {
            VerifyExpected(context, expected, relative);
            var entries = RealAssetContext.ReadJson(context.Asset(relative), AssetJsonContext.Default.ArrayEntryArray);
            foreach (ArrayEntry entry in entries)
            {
                string path = context.Asset(entry.Path);
                int elements = ReferenceArrays.ValidateShape(path, entry.Dtype, entry.Shape, entry.Bytes);
                string key = "assets/" + entry.Path.Replace('\\', '/');
                if (!expected.TryGetValue(key, out var pinned) || pinned.Bytes != entry.Bytes || pinned.Sha256 != entry.Sha256)
                    throw new InvalidDataException($"Array differs from pinned inventory: {path}");
                if (entry.Dtype == "<i8") _ = ReferenceArrays.ReadInt64(path, elements, entry.Sha256);
                else _ = ReferenceArrays.ReadF32(path, elements, entry.Sha256);
                arrays++;
            }
        }
        VerifyExpected(context, expected, "translation/reference-fixture.json");
        var fixture = RealAssetContext.ReadJson(context.Asset("translation/reference-fixture.json"), AssetJsonContext.Default.TranslationFixture);
        foreach (FixtureArray entry in new[] { fixture.EncoderFinal, fixture.EncoderEmbeddingPosition, fixture.EncoderLayer0,
            fixture.DecoderFirstHidden, fixture.DecoderFirstLogits, fixture.SecondStepLogits })
        {
            string relative = "translation/" + entry.File;
            string path = context.Asset(relative);
            if (!expected.TryGetValue("assets/" + relative, out var pinned) || pinned.Sha256 != entry.Sha256)
                throw new InvalidDataException($"Fixture differs from pinned inventory: {path}");
            int elements = ReferenceArrays.ValidateShape(path, entry.Dtype, entry.Shape, pinned.Bytes);
            _ = ReferenceArrays.ReadF32(path, elements, entry.Sha256);
            arrays++;
        }
        context.Output.WriteLine($"PASS raw arrays {arrays}/{arrays}; frozen index entries {seen.Count}/246");

        int passed = 0, models = 0, ggufs = 0;
        var errors = new List<string>();
        foreach (InventoryFile file in inventory.Files)
        {
            string path = file.Root == "assets" ? context.Asset(file.Path) : context.Model(file.Path);
            int code = Program.RunChecked(() => RealAssetContext.VerifyFile(path, file.Bytes, file.Sha256), new FailureWriter(errors));
            if (code == 0) passed++;
            if (file.Root == "models") models++;
            if (file.Root == "models" && file.Path.EndsWith(".gguf", StringComparison.Ordinal)) ggufs++;
        }
        context.Output.WriteLine($"Inventory files {passed}/{inventory.Files.Length}; model source files={models}; GGUF={ggufs}; runner checks={checks}");
        if (errors.Count != 0) throw new InvalidDataException(string.Join(Environment.NewLine, errors));
        context.Output.WriteLine("PASS assets; metadata evidence includes fixed oracle environments, tokenizer goldens, quality thresholds, and roundtrip reports. No inference/quality execution is claimed.");
    }

    private static bool IndexEntryMatches(InventoryFile original, InventoryFile pinned)
    {
        if (original.Bytes != pinned.Bytes) return false;
        if (original.Path.Replace('\\', '/') == "translation/export-gguf.log")
            return original.Bytes == 160
                && original.Sha256 == "93d9be60680b4f513812674e134541203ac64225283bcc2b8baf3ba26ccfb15f"
                && pinned.Path == "translation/export-gguf.log"
                && pinned.Sha256 == "3f0f1aae87d3113c3e4c96de4dbb7e1f35b217aacf1589c0f40d59eb278f119a";
        return original.Sha256 == pinned.Sha256;
    }

    private static void VerifyExpected(RealAssetContext context, Dictionary<string, InventoryFile> expected, string relative)
    {
        if (!expected.TryGetValue("assets/" + relative, out var file))
            throw new InvalidDataException($"Missing pinned inventory entry: {context.Asset(relative)}");
        RealAssetContext.VerifyFile(context.Asset(relative), file.Bytes, file.Sha256);
    }

    private static Inventory LoadInventory()
    {
        using var stream = typeof(AssetManifestTests).Assembly.GetManifestResourceStream("ReferenceInventory.json")
            ?? throw new InvalidDataException("Missing embedded ReferenceInventory.json");
        if (stream.Length > 1024 * 1024) throw new InvalidDataException("Embedded ReferenceInventory.json exceeds size limit");
        string actual = Convert.ToHexStringLower(SHA256.HashData(stream));
        if (actual != InventorySha256) throw new InvalidDataException("Embedded ReferenceInventory.json SHA256 mismatch");
        stream.Position = 0;
        var inventory = JsonSerializer.Deserialize(stream, AssetJsonContext.Default.Inventory)
            ?? throw new InvalidDataException("Null embedded ReferenceInventory.json");
        if (inventory.Version != 1 || inventory.Files.Length != 342 || inventory.Sources.Length != 3)
            throw new InvalidDataException("Embedded ReferenceInventory.json schema/count mismatch");
        return inventory;
    }

    internal static int RunRunnerChecks(TextWriter output)
    {
        string root = Path.Combine(Path.GetTempPath(), "maomi-real-assets-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        int checks = 0;
        try
        {
            string file = Path.Combine(root, "oracle.bin");
            byte[] bytes = new byte[8];
            BinaryPrimitives.WriteInt64LittleEndian(bytes, -1234567890123456789);
            File.WriteAllBytes(file, bytes);
            string sha = Convert.ToHexStringLower(SHA256.HashData(bytes));
            void Failure(Action action, string exactPath)
            {
                using var error = new StringWriter();
                int code = Program.RunChecked(action, error);
                if (code == 0 || !error.ToString().Contains(exactPath, StringComparison.Ordinal))
                    throw new InvalidDataException($"Runner negative check failed: {exactPath}; code={code}; {error}");
                checks++;
            }
            void CliFailure(string[] args, string diagnostic)
            {
                using var error = new StringWriter();
                int code = Program.Execute(args, TextWriter.Null, error);
                if (code == 0 || !error.ToString().Contains(diagnostic, StringComparison.Ordinal))
                    throw new InvalidDataException($"Runner CLI negative check failed: {diagnostic}; code={code}; {error}");
                checks++;
            }
            Failure(() => ReferenceArrays.ReadInt64(Path.Combine(root, "missing.i64"), 1, sha), Path.Combine(root, "missing.i64"));
            Failure(() => ReferenceArrays.ReadInt64(file, 1, new string('0', 64)), file);
            Failure(() => ReferenceArrays.ReadInt64(file, 2, sha), file);
            Failure(() => ReferenceArrays.ReadF32(file, -1, sha), file);
            Failure(() => ReferenceArrays.ReadF32(file, int.MaxValue, sha), file);
            Failure(() => ReferenceArrays.ValidateShape(file, "float64", [1], 8), file);
            Failure(() => ReferenceArrays.ValidateShape(file, ">f4", [2], 8), file);
            Failure(() => ReferenceArrays.ValidateShape(file, "<f4", [3], 8), file);
            Failure(() => ReferenceArrays.ValidateShape(file, "<f4", [0, 2], 8), file);
            Failure(() => ReferenceArrays.ValidateShape(file, "<f4", [-1], 8), file);
            Failure(() => ReferenceArrays.ValidateShape(file, "<f4", [], 8), file);
            Failure(() => ReferenceArrays.ValidateShape(file, "<f4", [long.MaxValue, 2], 8), file);
            Failure(() => ReferenceArrays.ValidateShape(file, "<i8", [long.MaxValue], 8), file);
            if (ReferenceArrays.ReadInt64(file, 1, sha)[0] != -1234567890123456789)
                throw new InvalidDataException($"Int64 little-endian check failed: {file}");
            checks++;
            BinaryPrimitives.WriteSingleLittleEndian(bytes, 1.25f);
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(4), -2.5f);
            File.WriteAllBytes(file, bytes);
            sha = Convert.ToHexStringLower(SHA256.HashData(bytes));
            float[] floats = ReferenceArrays.ReadF32(file, 2, sha);
            if (floats[0] != 1.25f || floats[1] != -2.5f)
                throw new InvalidDataException($"F32 little-endian check failed: {file}");
            checks++;
            foreach (string invalid in new[] { "../escape", "..\\escape", "a/../escape", "/rooted", "C:\\rooted",
                "C:drive", "\\\\server\\share", "a\0b", "a//b", ".", "a/.", "a./b", "" })
                Failure(() => RealAssetContext.Resolve(root, invalid), root);
            string unicode = RealAssetContext.Resolve(root, "目录\\child.bin");
            if (unicode != Path.Combine(root, "目录", "child.bin")) throw new InvalidDataException($"Slash normalization failed: {unicode}");
            checks++;
            string json = Path.Combine(root, "manifest.json");
            File.WriteAllText(json, "null", Encoding.UTF8);
            Failure(() => RealAssetContext.ReadJson(json, AssetJsonContext.Default.ArrayEntryArray), json);
            File.WriteAllText(json, new string('[', 70) + "0" + new string(']', 70), Encoding.UTF8);
            Failure(() => RealAssetContext.ReadJson(json, AssetJsonContext.Default.ArrayEntryArray), json);
            File.WriteAllText(json, "[]", Encoding.UTF8);
            Failure(() => RealAssetContext.ReadJson(json, AssetJsonContext.Default.ArrayEntryArray, maximumBytes: 1), json);
            string[] valid = ["--suite", "not-a-suite", "--assets", root, "--models", root];
            CliFailure(valid, root);
            foreach (string suite in new[] { "embedding", "ocr-rec", "ocr-det", "translation-tokenizer", "translation" })
                if (!SuiteRegistry.IsRegistered(suite))
                    CliFailure(["--suite", suite, "--assets", root, "--models", root], "unimplemented suite");
            CliFailure(["--suite", "assets", "--models", root], "--assets");
            CliFailure(["--suite", "assets", "--assets", root], "--models");
            CliFailure(["--assets", root, "--models", root], "--suite");
            CliFailure([.. valid, "--assets", root], "Duplicate flag: --assets");
            CliFailure([.. valid, "--mystery", root], "Unknown flag: --mystery");
            CliFailure(["--assets"], "Missing value for --assets");
            var oldLog = new InventoryFile { Path = "translation/export-gguf.log", Bytes = 160,
                Sha256 = "93d9be60680b4f513812674e134541203ac64225283bcc2b8baf3ba26ccfb15f" };
            var newLog = new InventoryFile { Path = oldLog.Path, Bytes = 160,
                Sha256 = "3f0f1aae87d3113c3e4c96de4dbb7e1f35b217aacf1589c0f40d59eb278f119a" };
            if (!IndexEntryMatches(oldLog, newLog)) throw new InvalidDataException("Exact evidence supersession rejected");
            checks++;
            oldLog.Sha256 = new string('a', 64);
            if (IndexEntryMatches(oldLog, newLog)) throw new InvalidDataException("Changed frozen index SHA accepted");
            checks++;
            oldLog.Sha256 = "93d9be60680b4f513812674e134541203ac64225283bcc2b8baf3ba26ccfb15f";
            newLog.Sha256 = new string('b', 64);
            if (IndexEntryMatches(oldLog, newLog)) throw new InvalidDataException("Third log SHA accepted");
            checks++;
            output.WriteLine($"PASS runner checks {checks}/{checks}; temporary negatives require nonzero exit and exact path/flag");
            return checks;
        }
        finally
        {
            string resolved = Path.GetFullPath(root);
            string temporaryRoot = Path.GetFullPath(Path.GetTempPath());
            if (!Path.EndsInDirectorySeparator(temporaryRoot)) temporaryRoot += Path.DirectorySeparatorChar;
            if (!resolved.StartsWith(temporaryRoot, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal)
                || !Path.GetFileName(resolved).StartsWith("maomi-real-assets-", StringComparison.Ordinal))
                throw new InvalidDataException($"Unsafe temporary cleanup path: {resolved}");
            Directory.Delete(resolved, recursive: true);
        }
    }

    private sealed class FailureWriter(List<string> errors) : StringWriter
    {
        public override void WriteLine(string? value) { if (value is not null) errors.Add(value); }
    }
}
