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
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git python3 python3-venv \
    && python3 -m venv /opt/pleias \
    && /opt/pleias/bin/pip install --no-cache-dir --disable-pip-version-check \
        onnxruntime==1.23.2 opencv-python-headless==4.12.0.88 numpy==2.2.6 pillow==11.3.0 \
        'git+https://github.com/PleIAs/pleias-ocr@cce6d306bfa456e2412070d8046556eaa46033dd' \
    && rm -rf /var/lib/apt/lists/* /root/.cache/pip
WORKDIR /app
COPY --from=publish-aot /out/ ./
ENV ASPNETCORE_HTTP_PORTS=8080 MAOMI_DATA=/app/data PATH="/opt/pleias/bin:${PATH}"
USER 1654
EXPOSE 8080
ENTRYPOINT ["./Maomi.LLM.Web"]

FROM source AS publish-jit
RUN dotnet publish src/Maomi.LLM.Web -c Release -p:MaomiTargetFrameworks=net11.0 \
    -o /out && test -s /out/wwwroot/index.html && test -s /out/Maomi.LLM.Web.dll \
    && mkdir -p /out/data && chown 1654:1654 /out/data \
    && find /out -type f -name '*.pdb' -delete

FROM mcr.microsoft.com/dotnet/aspnet:11.0 AS jit
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git python3 python3-venv \
    && python3 -m venv /opt/pleias \
    && /opt/pleias/bin/pip install --no-cache-dir --disable-pip-version-check \
        onnxruntime==1.23.2 opencv-python-headless==4.12.0.88 numpy==2.2.6 pillow==11.3.0 \
        'git+https://github.com/PleIAs/pleias-ocr@cce6d306bfa456e2412070d8046556eaa46033dd' \
    && rm -rf /var/lib/apt/lists/* /root/.cache/pip
WORKDIR /app
COPY --from=publish-jit /out/ ./
ENV ASPNETCORE_HTTP_PORTS=8080 MAOMI_DATA=/app/data PATH="/opt/pleias/bin:${PATH}"
USER 1654
EXPOSE 8080
ENTRYPOINT ["dotnet", "Maomi.LLM.Web.dll"]
