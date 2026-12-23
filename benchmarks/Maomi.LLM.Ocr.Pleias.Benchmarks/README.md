# Pleias-OCR CPU benchmark

Measures the public managed adapter around the official `pleias-ocr` Python/ONNX Runtime worker. The report records worker startup, first recognition, hot end-to-end latency, the runtime-reported inference latency, process resources and the unmodified Markdown/document output.

```powershell
dotnet run --project benchmarks/Maomi.LLM.Ocr.Pleias.Benchmarks -c Release -- `
  --manifest C:/models/pleias-ocr/onnx/manifest.json `
  --module-path C:/src/pleias-ocr `
  --python C:/models/pleias-venv/Scripts/python.exe `
  --image tests/Maomi.LLM.Indra.Tests/page.png `
  --threads 4 --warmup 1 --iterations 5 `
  --json artifacts/pleias/threads-4.json
```

Run each thread count in a fresh process. The Python child process is persistent inside one run, so first recognition is separated from the warmed samples. The process-memory fields cover the managed benchmark parent; `runtimeMs` is supplied by Pleias from inside its Python/ONNX Runtime pipeline.

See [RESULTS-2026-12-20.md](RESULTS-2026-12-20.md) for the local CPU measurement and output-quality notes.
