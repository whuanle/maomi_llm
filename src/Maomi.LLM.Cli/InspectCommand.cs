using Maomi.LLM.Runtime;
using System.Text.Json;

namespace Maomi.LLM.Cli;

internal static class InspectCommand
{
    internal static int Run(string path, bool json, CancellationToken ct)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        ModelDescriptor d = loader.Inspect(path, ct);
        InspectOutput output = new(d.FileVersion, d.Architecture, d.Profile, d.SchemaVersion, d.Name, d.FileBytes,
            d.WeightBytes, d.KnownWeightBytes, d.EstimatedMetadataBytes, d.EstimatedConstantBytes,
            d.EstimatedModelBytes, d.EstimatedSessionWorkspaceBytes, d.FileFormat == ModelFileFormat.Safetensors ? loader.SafetensorsParseReservationBytes : loader.ParseReservationBytes,
            d.Capability.Format.ToString(), d.Capability.Architecture.ToString(), d.Capability.Compute.ToString(),
            d.Capability.Tensors.Select(t => new TensorOutput(t.Tensor.Name, t.Tensor.Dimensions.ToArray(),
                t.Tensor.Type, t.Tensor.ByteLength, t.Tensor.RelativeOffset, t.StorageLayout.ToString(), t.Compute.ToString(), t.Tensor.SourceDtype)).ToArray(),
            d.Capability.Issues.Select(i => new IssueOutput(i.Code.ToString(), i.ObjectName, i.Offset, i.Message)).ToArray(), d.FileFormat?.ToString());
        if (json) Console.WriteLine(JsonSerializer.Serialize(output, CliJsonContext.Default.InspectOutput));
        else
        {
            string container = d.FileFormat == ModelFileFormat.Safetensors ? "Safetensors" : $"GGUF {d.FileVersion?.ToString() ?? "unknown"}";
            Console.WriteLine($"{container}: {d.Architecture ?? "unknown"} / {d.Profile ?? "unknown"}; schema={d.SchemaVersion?.ToString() ?? "unknown"}");
            Console.WriteLine($"Format={output.Format}; Architecture={output.ArchitectureStatus}; Compute={output.Compute}");
            Console.WriteLine($"Weights={d.WeightBytes?.ToString() ?? "unknown"}B; estimated model={d.EstimatedModelBytes?.ToString() ?? "unknown"}B; session={d.EstimatedSessionWorkspaceBytes?.ToString() ?? "unknown"}B; parse reservation={output.ParseReservationBytes}B (policy, not RSS)");
            foreach (TensorOutput t in output.Tensors) Console.WriteLine($"{t.Name} [{string.Join(',', t.Dimensions)}] type={t.Type} bytes={t.Bytes?.ToString() ?? "unknown"} layout={t.StorageLayout} compute={t.Compute}");
            foreach (IssueOutput i in output.Issues) Console.WriteLine($"{i.Code}: {i.Object} @{i.Offset?.ToString() ?? "unknown"}: {i.Message}");
        }
        return ExitCodes.For(d.Capability);
    }
}
