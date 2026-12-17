FROM mcr.microsoft.com/dotnet/sdk:11.0 AS source
WORKDIR /source
COPY Directory.Build.props Directory.Build.targets global.json ./
COPY src/ src/

FROM source AS publish-aot
ARG MAOMI_ISA
RUN apt-get update && apt-get install -y --no-install-recommends clang zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
RUN dotnet publish src/Maomi.LLM.Web -c Release -p:PublishAot=true -p:OptimizationPreference=Speed \
    -p:IlcInstructionSet="${MAOMI_ISA}" -p:MaomiTargetFrameworks=net11.0 \
    -o /out && test -s /out/wwwroot/index.html && test -x /out/Maomi.LLM.Web \
    && mkdir -p /out/data && chown 1654:1654 /out/data \
    && find /out -type f \( -name '*.pdb' -o -name '*.dbg' \) -delete

FROM mcr.microsoft.com/dotnet/runtime-deps:11.0 AS aot
WORKDIR /app
COPY --from=publish-aot /out/ ./
ENV ASPNETCORE_HTTP_PORTS=8080 MAOMI_DATA=/app/data
USER 1654
EXPOSE 8080
ENTRYPOINT ["./Maomi.LLM.Web"]

FROM source AS publish-jit
RUN dotnet publish src/Maomi.LLM.Web -c Release -p:MaomiTargetFrameworks=net11.0 \
    -o /out && test -s /out/wwwroot/index.html && test -s /out/Maomi.LLM.Web.dll \
    && mkdir -p /out/data && chown 1654:1654 /out/data \
    && find /out -type f -name '*.pdb' -delete

FROM mcr.microsoft.com/dotnet/aspnet:11.0 AS jit
WORKDIR /app
COPY --from=publish-jit /out/ ./
ENV ASPNETCORE_HTTP_PORTS=8080 MAOMI_DATA=/app/data
USER 1654
EXPOSE 8080
ENTRYPOINT ["dotnet", "Maomi.LLM.Web.dll"]
