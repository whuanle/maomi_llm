using System.Security.Cryptography;
using Maomi.LLM.Runtime;

string path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName());
using var file = new FileStream(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None,
    4096, FileOptions.DeleteOnClose);
var block = new byte[65536];
new Random(19).NextBytes(block);
for (int i = 0; i < 512; i++)
{
    BitConverter.TryWriteBytes(block, i);
    file.Write(block);
}
file.Write(block, 0, 73);
file.Position = 0;
var pin = Convert.ToHexString(SHA256.HashData(file));
var loader = new ModelLoader(new EngineOptions
{
    MaxCpuConcurrency = 2,
    EnableModelReadAhead = true,
    ExpectedModelSha256 = pin
});
using var scheduler = loader.CpuScheduler;
loader.VerifyModelIntegrity(file);
if (file.Position != 0) throw new InvalidDataException("Did not rewind the verified handle.");
file.Position = file.Length - 1;
file.WriteByte((byte)(block[72] ^ 1));
file.Flush();
try
{
    loader.VerifyModelIntegrity(file);
    throw new InvalidDataException("Accepted a changed tail.");
}
catch (EngineException e) when (e.Code == EngineError.InvalidModelSchema && e.ObjectName == "integrity.sha256")
{
    Console.WriteLine($"PASS {Environment.Version.Major} rewind and changed tail rejected");
}
