// Run with the .NET 10 SDK. Compare two directories containing the respective
// public runtime assemblies and their dependencies, one DLL per module.
// This checks exported signatures, not binary layout or behavioral compatibility.
#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property SelfContained=false
#:property RuntimeFrameworkVersion=10.0.0
#:property NuGetAudit=false
using System.Reflection;
using System.Runtime.Loader;

if (args.Length != 2) throw new ArgumentException("Expected previous and current DLL directories.");
var old = Read(args[0]);
var current = Read(args[1]);
if (old.Count == 0) throw new InvalidDataException("No assemblies found.");
int missing = 0;
Console.WriteLine("module,previous_signatures,removed,added");
foreach (var (name, signatures) in old.OrderBy(k => k.Key))
{
    var next = current.GetValueOrDefault(name) ?? [];
    string[] removed = signatures.Except(next).ToArray();
    foreach (string member in removed) Console.Error.WriteLine($"{name}: {member}");
    missing += removed.Length;
    Console.WriteLine($"{name},{signatures.Count},{removed.Length},{next.Except(signatures).Count()}");
}
return missing == 0 ? 0 : 1;

static Dictionary<string, HashSet<string>> Read(string root)
{
    var files = Directory.GetFiles(Path.GetFullPath(root), "Maomi.LLM.Runtime*.dll");
    var context = new AssemblyLoadContext(root, isCollectible: true);
    try
    {
        var assemblies = files.Select(context.LoadFromAssemblyPath).ToArray();
        return assemblies.ToDictionary(a => a.GetName().Name!, a => a.GetExportedTypes()
            .SelectMany(Signatures).ToHashSet(StringComparer.Ordinal));
    }
    finally { context.Unload(); }
}

static IEnumerable<string> Signatures(Type t)
{
    yield return $"{t.FullName} {t.BaseType} {t.Attributes}";
    foreach (var contract in t.GetInterfaces().Where(i => i.IsVisible))
        yield return $"{t.FullName} implements {contract}";
    foreach (var member in t.GetMembers(BindingFlags.DeclaredOnly | BindingFlags.Public |
        BindingFlags.Instance | BindingFlags.Static))
    {
        string key = $"{t.FullName} {member.MemberType} {member}";
        if (member is MethodBase method)
        {
            key += $" {method.Attributes}";
            foreach (var p in method.GetParameters())
                key += $" {p.Name} {p.Attributes} {p.RawDefaultValue}";
        }
        if (member is FieldInfo field && field.IsLiteral)
            key += $" {field.GetRawConstantValue()}";
        yield return key;
    }
}
