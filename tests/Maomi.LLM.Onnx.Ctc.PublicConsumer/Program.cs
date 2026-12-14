using System.Runtime.InteropServices;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Onnx;

if (args.Length != 4) throw new ArgumentException("Expected model.onnx dictionary.txt input.bin|rgb-directory reference.bin");
string[] labels = ["", .. File.ReadAllLines(args[1]), " "];
var loader = new ModelLoader(new() { CpuKernels = new() { AllowFp32Accumulation = true } });
bool raw = Directory.Exists(args[2]);
using var input = raw ? null : File.OpenRead(args[2]);
var corpus = raw ? File.ReadAllLines(Path.Combine(args[2], "rows.tsv")) : [];
using var reference = File.OpenRead(args[3]);
int rows = 0;
using (var model = loader.LoadOnnx(args[0], [1, 3, 48, 320]))
using (var session = model.CreateTop1Session())
{
    if (model.Output.Shape is not [1, 40, var classes] || classes != labels.Length)
        throw new InvalidDataException("Unexpected OCR shape or dictionary.");
    var x = new float[model.Input.Elements];
    var ids = new int[session.Rows];
    var scores = new float[session.Rows];
    var probabilities = new float[classes];
    var scratch = new byte[3 * 48 * 320];
    while (input == null ? rows < corpus.Length : input.Position < input.Length)
    {
        if (input != null) input.ReadExactly(MemoryMarshal.AsBytes(x.AsSpan()));
        else
        {
            var fields = corpus[rows].Split('\t');
            int width = int.Parse(fields[1]), height = int.Parse(fields[2]);
            if (fields[0] != Path.GetFileName(fields[0])) throw new InvalidDataException("Invalid crop name.");
            byte[] rgb = File.ReadAllBytes(Path.Combine(args[2], fields[0] + ".rgb"));
            if (Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(rgb)) != fields[4])
                throw new InvalidDataException("Unexpected crop hash.");
            var view = new ImageView(rgb, width, height, checked(width * 3), ImagePixelFormat.Rgb24);
            PaddleCtcPreprocessor.Prepare48x320(in view, scratch, x);
        }
        session.Run(x, ids, scores, skipZeroClassScore: true);
        var result = CtcDecoder.DecodeTop1(ids, scores, labels);
        var expected = new StringBuilder();
        int previous = -1, count = 0;
        double sum = 0;
        for (int i = 0; i < session.Rows; i++)
        {
            reference.ReadExactly(MemoryMarshal.AsBytes(probabilities.AsSpan()));
            int best = Array.IndexOf(probabilities, probabilities.Max());
            if (best != 0 && best != previous)
            {
                expected.Append(labels[best]);
                sum += probabilities[best];
                count++;
            }
            previous = best;
        }
        if (result.Text != expected.ToString() || result.MeanConfidence != (float)(sum / Math.Max(1, count)))
            throw new InvalidDataException($"CTC mismatch at row {rows}.");
        rows++;
    }
}
if (rows == 0 || reference.Position != reference.Length || loader.Budget.ReservedBytes != 0)
    throw new InvalidDataException("Empty corpus, trailing data or unreleased budget.");
Console.WriteLine($"PASS {rows} texts and confidences, reserved=0");
