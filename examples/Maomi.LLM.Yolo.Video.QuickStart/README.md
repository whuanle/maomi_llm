# YOLO video quick start

This executable keeps model and source ownership in five explicit modes. It targets `win-x64`
because the video package verifies and loads its locked FFmpeg 7.1.1 graph from
`runtimes/win-x64/native`. Build once with:

```powershell
dotnet build examples/Maomi.LLM.Yolo.Video.QuickStart -c Release
```

The model path is a converted YOLO ONNX deployment directory containing the checked model,
`labels.txt`, and `meta.json`. Image/video inputs are local files; no mode accepts a model,
checkpoint, or encoded-media URL.

## Encoded image

```powershell
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- `
  image --model C:\models\yolo11n-onnx --image C:\inputs\frame.png
```

The output is one JSON line containing the source image and ordered `YoloBox` results.

## Local file

```powershell
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- `
  file --model C:\models\yolo11n-onnx --video C:\inputs\recording.mp4
```

The iterator emits JSON `frame` records for committed detections, `state` records for source
transitions, and one final `complete` record at EOF. The example uses `Offline/Block`, so every
selected frame is processed before the iterator advances.

## RTSP stream

```powershell
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- `
  rtsp --model C:\models\yolo11n-onnx --uri rtsp://127.0.0.1:8554/live
```

The URI is operator supplied; the example does not contain a default camera or credentials.
RTSP uses `Live/DropOldest`, reports reconnect transitions, and stops cooperatively on `Ctrl+C`.

## Web upload

```powershell
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- `
  web-upload --base-url http://127.0.0.1:5000 `
  --api-key $env:MAOMI_API_KEY --model yolo11n --video C:\inputs\recording.mkv
```

This sends `POST /v1/vision/video/detect?model=yolo11n` with a raw `video/mp4` or
`video/x-matroska` body and `Authorization: Bearer ...`. The response is line-parsed as
`application/x-ndjson`; a `frame` record is emitted for each committed result, followed by one
`complete` or `error` record. Multipart uploads are not used.

## Web live stream

```powershell
dotnet run --project examples/Maomi.LLM.Yolo.Video.QuickStart -c Release -- `
  web-live --base-url http://127.0.0.1:5000 `
  --api-key $env:MAOMI_API_KEY --admin-key $env:MAOMI_ADMIN_KEY --source camera-1
```

The admin key starts `POST /admin/vision/streams` with `{ "sourceId": "camera-1" }`; the resulting
job is consumed from `GET /v1/vision/streams/{jobId}/events` as `text/event-stream`. The parser
validates `frame`, `state`, `complete`, and `error` blocks line by line and prints each JSON `data:`
payload. `Ctrl+C` asks `DELETE /admin/vision/streams/{jobId}` to stop the job cooperatively.

RTSP and Web modes require a real operator-supplied source or service and are therefore
compile-validated without credentials in automated Task 8 qualification.

Release qualification evidence is recorded in
[`yolo-video-win-x64`](../../docs/benchmarks/yolo-video-win-x64/README.md). The evidence separates
frozen-fixture JIT/AOT qualification, complete real-model managed-JIT and managed-AOT parity, the
bounded first-frame Native AOT probe, and the retained earlier real-model Native AOT timeout. It
does not promise a fixed frame rate.
