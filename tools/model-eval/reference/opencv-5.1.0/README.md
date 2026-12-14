# OpenCV 5.1.0 resize reference

`resize.cpp` is the exact upstream file from
https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/resize.cpp
(downloaded 2026-12-08). SHA256:
`f36178570c4cfca0d4d10f1fec6d229dddff36eb846b89c160fc351f1d67ffc8`.
The adjacent upstream Apache-2.0 LICENSE has SHA256
`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`.
The source retains its original copyright and license header, including its
file-specific BSD redistribution conditions and disclaimer. Both that notice
and the repository Apache license are retained under
`src/Maomi.LLM.Runtime/Models/Ocr/Notices/`. Package K/P7 must include these two
files in production distributions and count their actual bytes.

The independent C# BCL implementation in `ImagePreprocessor.cs` follows the
CV_8U INTER_LINEAR coefficient and descaling semantics documented here:
11-bit nearest-even coefficients, float pixel-center coordinates, horizontal
edge coefficient clamping, vertical source-row clamping without coefficient
replacement, and the uchar specialization of VResizeLinear. This is attributed
to OpenCV contributors under the accompanying license; no native code is linked
or loaded by Runtime.

The oracle generator separately invokes the already-installed pinned
opencv-python-headless 5.1.0.95 / OpenCV 5.1.0 and NumPy 2.5.4. Its actual build
information is captured in `artifacts/p5-f/opencv-build-information.txt`; this
does not claim the wheel was compiled locally from this source file. Package K
still owns full dependency-wheel/source/environment closure.
