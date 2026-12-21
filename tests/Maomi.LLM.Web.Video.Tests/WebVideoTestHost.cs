using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Web;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

internal sealed class WebVideoTestHost : IAsyncDisposable
{
    private readonly WebApplication _application;
    private readonly string _root;

    private WebVideoTestHost(WebApplication application, string root, string modelId, string url)
    {
        _application = application;
        _root = root;
        ModelId = modelId;
        BaseUrl = url;
    }

    internal string ModelId { get; }
    internal string BaseUrl { get; }
    internal string TempRoot => Path.Combine(_root, "video-temp");
    internal IServiceProvider Services => _application.Services;

    internal static async Task<WebVideoTestHost> StartAsync(
        string modelDirectory,
        IReadOnlyDictionary<string, string?>? overrides = null,
        IYoloVideoLiveRunner? liveRunner = null)
    {
        string root = Path.Combine(
            Path.GetTempPath(),
            "maomi-web-video-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        var settings = new Dictionary<string, string?>(StringComparer.Ordinal)
        {
            ["MAOMI_YOLO_MODEL_DIR"] = Path.GetFullPath(modelDirectory),
            ["MAOMI_YOLO_VIDEO_TEMP_DIR"] = Path.Combine(root, "video-temp"),
            ["MAOMI_DATA"] = Path.Combine(root, "data"),
        };
        if (overrides is not null)
            foreach (KeyValuePair<string, string?> item in overrides)
                settings[item.Key] = item.Value;

        WebApplicationBuilder builder = WebApplication.CreateSlimBuilder(new WebApplicationOptions
        {
            ContentRootPath = AppContext.BaseDirectory,
        });
        builder.Configuration.AddInMemoryCollection(settings);
        builder.WebHost.UseKestrel();
        builder.Services.AddRouting();
        builder.Services.AddSingleton<YoloModelService>();
        builder.Services.AddHostedService(serviceProvider =>
            serviceProvider.GetRequiredService<YoloModelService>());
        builder.Services.AddSingleton<YoloVideoUploadService>();
        builder.Services.AddSingleton<YoloVideoSourceConfigurationLoader>();
        if (liveRunner is null)
            builder.Services.AddSingleton<IYoloVideoLiveRunner, YoloVideoLiveRunner>();
        else
            builder.Services.AddSingleton(liveRunner);
        builder.Services.AddSingleton<YoloVideoLiveCoordinator>();
        builder.Services.AddHostedService(serviceProvider =>
            serviceProvider.GetRequiredService<YoloVideoLiveCoordinator>());
        builder.Services.ConfigureHttpJsonOptions(options =>
            options.SerializerOptions.TypeInfoResolverChain.Insert(0, WebJson.Default));

        WebApplication app = builder.Build();
        app.UseRouting();
        byte[] apiKey = Encoding.UTF8.GetBytes("web-video-api-key");
        app.Use(async (context, next) =>
        {
            if (context.GetEndpoint()?.Metadata.GetMetadata<Access>() is { } access)
            {
                string header = context.Request.Headers.Authorization.ToString();
                byte[] supplied = header.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase)
                    ? Encoding.UTF8.GetBytes(header[7..])
                    : [];
                byte[] acceptedKey = access.AdminOnly
                    ? Encoding.UTF8.GetBytes("web-video-admin-key")
                    : apiKey;
                if (!CryptographicOperations.FixedTimeEquals(supplied, acceptedKey))
                {
                    context.Response.StatusCode = StatusCodes.Status401Unauthorized;
                    context.Response.Headers.WWWAuthenticate = "Bearer";
                    return;
                }
            }
            await next(context);
        });
        RouteGroupBuilder api = app.MapGroup("/v1").WithMetadata(new Access(AdminOnly: false));
        api.MapYoloVideoUpload();
        api.MapYoloVideoLiveEvents();
        RouteGroupBuilder admin = app.MapGroup("/admin").WithMetadata(new Access(AdminOnly: true));
        admin.MapYoloVideoLive();
        app.Urls.Add("http://127.0.0.1:0");
        await app.StartAsync();

        IServer server = app.Services.GetRequiredService<IServer>();
        string url = server.Features.Get<IServerAddressesFeature>()?.Addresses.Single() ??
            throw new InvalidOperationException("The test host did not publish an HTTP address.");
        string modelId = new DirectoryInfo(Path.GetFullPath(modelDirectory)).Name;
        return new WebVideoTestHost(app, root, modelId, url);
    }

    internal HttpClient CreateClient()
    {
        var client = new HttpClient { BaseAddress = new Uri(BaseUrl) };
        client.DefaultRequestHeaders.Authorization =
            new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", "web-video-api-key");
        return client;
    }

    internal HttpClient CreateAdminClient()
    {
        var client = new HttpClient { BaseAddress = new Uri(BaseUrl) };
        client.DefaultRequestHeaders.Authorization =
            new System.Net.Http.Headers.AuthenticationHeaderValue(
                "Bearer",
                "web-video-admin-key");
        return client;
    }

    internal DefaultHttpContext CreateContext(
        Stream body,
        long? contentLength = null,
        string contentType = "video/mp4")
    {
        var context = new DefaultHttpContext { RequestServices = Services };
        context.Request.Method = "POST";
        context.Request.Path = "/v1/vision/video/detect";
        context.Request.QueryString = QueryString.Create("model", ModelId);
        context.Request.ContentType = contentType;
        context.Request.ContentLength = contentLength ?? (body.CanSeek ? body.Length : null);
        context.Request.Body = body;
        context.Response.Body = new MemoryStream();
        return context;
    }

    internal Task StopAsync() => _application.StopAsync();

    public async ValueTask DisposeAsync()
    {
        await _application.StopAsync();
        await _application.DisposeAsync();
        if (Directory.Exists(_root))
            Directory.Delete(_root, recursive: true);
    }
}
