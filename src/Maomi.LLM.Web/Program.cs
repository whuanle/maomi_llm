using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Web;
using Microsoft.AspNetCore.StaticFiles;
using Microsoft.OpenApi;
using Scalar.AspNetCore;

var builder = WebApplication.CreateSlimBuilder(new WebApplicationOptions
{
    Args = args,
    ContentRootPath = AppContext.BaseDirectory
});
builder.WebHost.ConfigureKestrel(options => options.Limits.MaxRequestBodySize = YoloImageAdmission.BodyLimit);
var adminKey = builder.Configuration["MAOMI_ADMIN_KEY"];
var apiKey = builder.Configuration["MAOMI_API_KEY"];
if (string.IsNullOrWhiteSpace(adminKey))
    throw new InvalidOperationException("Set MAOMI_ADMIN_KEY before starting the service.");
builder.Services.AddSingleton<DecisionDispatcher>();
builder.Services.AddSingleton<EmbeddingDispatcher>();
builder.Services.AddSingleton<ModelService>();
builder.Services.AddHostedService(sp => sp.GetRequiredService<ModelService>());
builder.Services.AddSingleton<YoloModelService>();
builder.Services.AddHostedService(sp => sp.GetRequiredService<YoloModelService>());
builder.Services.AddSingleton<YoloVideoUploadService>();
builder.Services.AddSingleton<YoloVideoSourceConfigurationLoader>();
builder.Services.AddSingleton<IYoloVideoLiveRunner, YoloVideoLiveRunner>();
builder.Services.AddSingleton<YoloVideoLiveCoordinator>();
builder.Services.AddHostedService(sp => sp.GetRequiredService<YoloVideoLiveCoordinator>());
builder.Services.Configure<HostOptions>(options =>
    options.ShutdownTimeout = Timeout.InfiniteTimeSpan);
builder.Services.ConfigureHttpJsonOptions(options =>
    options.SerializerOptions.TypeInfoResolverChain.Insert(0, WebJson.Default));
builder.Services.AddOpenApi(options => options.AddDocumentTransformer((doc, _, _) =>
{
    doc.Info.Title = "Maomi LLM";
    doc.Info.Description = "管理接口使用管理员密钥。推理接口使用 API 密钥或管理员密钥。";
    doc.Components ??= new();
    doc.Components.SecuritySchemes = new Dictionary<string, IOpenApiSecurityScheme>
    {
        ["Bearer"] = new OpenApiSecurityScheme { Type = SecuritySchemeType.Http, Scheme = "bearer" }
    };
    doc.Security = [new OpenApiSecurityRequirement { [new OpenApiSecuritySchemeReference("Bearer", doc)] = [] }];
    return Task.CompletedTask;
}));

var app = builder.Build();
var types = new FileExtensionContentTypeProvider();
types.Mappings[".wasm"] = "application/wasm";
types.Mappings[".dat"] = "application/octet-stream";
types.Mappings[".blat"] = "application/octet-stream";
app.UseDefaultFiles();
app.UseStaticFiles(new StaticFileOptions { ContentTypeProvider = types });
app.UseRouting();
var adminBytes = Encoding.UTF8.GetBytes(adminKey);
var apiBytes = string.IsNullOrWhiteSpace(apiKey) ? null : Encoding.UTF8.GetBytes(apiKey);
app.Use(async (context, next) =>
{
    // Authenticate before binding a potentially large image request.
    if (context.GetEndpoint()?.Metadata.GetMetadata<Access>() is { } access)
    {
        var header = context.Request.Headers.Authorization.ToString();
        var supplied = header.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase)
            ? Encoding.UTF8.GetBytes(header[7..]) : [];
        if (!CryptographicOperations.FixedTimeEquals(supplied, adminBytes) &&
            (access.AdminOnly || apiBytes is null || !CryptographicOperations.FixedTimeEquals(supplied, apiBytes)))
        {
            context.Response.StatusCode = StatusCodes.Status401Unauthorized;
            context.Response.Headers.WWWAuthenticate = "Bearer";
            return;
        }
    }
    if (context.GetEndpoint()?.Metadata.GetMetadata<YoloImageAdmission>() is { } admission)
    {
        await admission.InvokeAsync(context, next);
        return;
    }
    await next(context);
});
app.MapGet("/health", () => Results.Text("ok")).ExcludeFromDescription();
app.MapOpenApi();
app.MapScalarApiReference();

var admin = app.MapGroup("/admin").WithMetadata(new Access(AdminOnly: true)).WithTags("模型管理");
var api = app.MapGroup("/v1").WithMetadata(new Access(AdminOnly: false)).WithTags("模型推理");
admin.MapGet("/models", (ModelService models) => models.List(false)).WithSummary("可部署的模型及下载进度");
admin.MapPost("/models/{id}/{action}", (string id, string action, ModelService models) => models.Enqueue(id, action))
    .Produces(202).Produces(404).Produces(409).WithSummary("download 下载，enable 下载并加载，disable 卸载并停用");
admin.MapGet("/decisions/capacity", (DecisionDispatcher dispatcher) => dispatcher.Snapshot())
    .WithSummary("决策和分类的共享 CPU 额度、排队及拒绝计数");
admin.MapGet("/embeddings/capacity", (EmbeddingDispatcher dispatcher) => dispatcher.Snapshot())
    .WithSummary("文本嵌入的共享 CPU 额度、工作区、排队及合批计数");
admin.MapYoloVideoLive();
api.MapGet("/models", (ModelService models) => models.List(true)).WithSummary("列出已启用的模型");
api.MapInference();
api.MapYoloVideoUpload();
api.MapYoloVideoLiveEvents();
app.Run();

internal sealed record Access(bool AdminOnly);
