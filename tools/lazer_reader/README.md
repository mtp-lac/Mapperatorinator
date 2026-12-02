# LazerReader

Small .NET helper that reads the osu!lazer Realm database (used by Mapperatorinator to import beatmaps from a lazer install).

## Requirements

- Windows x64
- [.NET SDK 10.0](https://dotnet.microsoft.com/download/dotnet/10.0) (`dotnet --version` should print `10.x`)
- Internet access on first build (restores the `Realm` NuGet package)

## Build

From the repository root:

```powershell
cd tools\lazer_reader
powershell -ExecutionPolicy Bypass -File publish.ps1
```

This publishes a self-contained, untrimmed `win-x64` build to `tools\lazer_reader\dist\win-x64\LazerReader.exe`.

Equivalent manual command:

```powershell
dotnet publish tools/lazer_reader/LazerReader.csproj -c Release -r win-x64 --self-contained true -p:PublishTrimmed=false -o tools/lazer_reader/dist/win-x64
```

> A Fody/Realm warning about an "empty default schema" during build is expected and harmless.

> Do not enable trimming: Realm relies on reflection and breaks when trimmed.

## Prebuilt binary

Download `LazerReader-win-x64.zip` from the [Releases](../../releases) page and extract it anywhere; no .NET install is needed.
