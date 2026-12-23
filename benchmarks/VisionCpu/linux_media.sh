#!/usr/bin/env bash
# Run in a clean project directory containing the package consumer, feed, model and fixtures.
set -euo pipefail
: "${DOTNET_ROOT:?Set DOTNET_ROOT to the installed .NET 11 SDK}"
: "${FrameworkPackages:?Path to the offline platform and SkiaSharp NuGet source}"
export PATH="$DOTNET_ROOT:$PATH"
export DOTNET_PROCESSOR_COUNT=2
export DOTNET_CLI_TELEMETRY_OPTOUT=1
for variant in jit aot; do
    flags=(-p:PublishAot=false)
    if [[ "$variant" == aot ]]; then
        flags=(-p:PublishAot=true -p:IlcInstructionSet=x86-64-v3)
    fi
    dotnet publish Maomi.LLM.Yolo.Video.PackageConsumer.csproj -c Release -r linux-x64 \
        -p:NuGetAudit=false -p:MaomiPackageVersion="${VERSION:-0.1.5}" -p:UseSharedCompilation=false \
        --source "$PWD/feed" --source "$FrameworkPackages" --packages "$PWD/packages" \
        "${flags[@]}" -o "$variant"
    "./$variant/Maomi.LLM.Yolo.Video.PackageConsumer" --model "$PWD/model" --fixture-root "$PWD/fixtures"
done
