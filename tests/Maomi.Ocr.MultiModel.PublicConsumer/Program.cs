using System.Text.Json;

try { return await MultiModelValidation.Run(args); }
catch (Exception error) { Console.Error.WriteLine(error); return 1; }
