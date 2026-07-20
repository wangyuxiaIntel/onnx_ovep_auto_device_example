# test_auto — OpenVINO EP Inference Benchmark Tool

A small, self-contained Windows command-line tool that benchmarks ONNX model
inference performance using the **OpenVINO Execution Provider (plugin EP)** in
ONNX Runtime. It registers the OpenVINO EP plugin, selects the requested device,
runs the model repeatedly, and reports latency and throughput statistics.

---

## Requirements

- Windows x64
- Visual Studio 2022 (with the **Desktop development with C++** workload,
  toolset v143)
- An Intel platform with the target device available (NPU / GPU / CPU) and the
  appropriate drivers installed (e.g. Intel NPU driver for NPU inference)

No separate ONNX Runtime or OpenVINO installation is required — all runtime
dependencies are bundled inside the project (see `third_party/`).

---

## Project Layout

```
test_auto/
?? test_auto.sln                     Visual Studio solution
?? README.md                         This file
?? test_auto/
   ?? test_auto.vcxproj              Project file (x64, C++20)
   ?? main.cpp                       Application source code
   ?? third_party/
      ?? onnxruntime/
         ?? include/                 ONNX Runtime C/C++ headers
         ?? lib/                     onnxruntime.lib (import library)
         ?? runtime/                 Runtime DLLs (ONNX Runtime + OpenVINO EP +
                                     OpenVINO + TBB) and cache.json
```

The project references the bundled headers/lib via the relative macro
`$(ProjectDir)third_party\onnxruntime\...`, so it can be copied to any location
or machine and still build.

---

## Building

1. Open `test_auto.sln` in Visual Studio 2022.
2. Set the configuration to **Release** and the platform to **x64**.
3. Build the solution (Build ? Build Solution, or `Ctrl+Shift+B`).

A **post-build step** automatically copies all runtime DLLs and `cache.json`
from `third_party\onnxruntime\runtime\` next to the produced executable
(`x64\Release\test_auto.exe`), so it is immediately runnable.

### Command-line build (optional)

```powershell
& "C:\Program Files\Microsoft Visual Studio\2022\<Edition>\MSBuild\Current\Bin\MSBuild.exe" `
    test_auto.sln /p:Configuration=Release /p:Platform=x64
```

---

## Usage

```
test_auto.exe -m <model.onnx> [-t <run_seconds>] [-d <device>]
```

| Option | Description                                              | Default        |
|--------|----------------------------------------------------------|----------------|
| `-m`   | Path to the ONNX model (required)                        | —              |
| `-t`   | Benchmark duration in seconds                            | `10`           |
| `-d`   | OpenVINO device string                                   | `AUTO:NPU,CPU` |

### Device string (`-d`)

- `AUTO:NPU,CPU` — use OpenVINO **AUTO** meta-device with the given priority
  list (automatic device selection / fallback). Any value starting with `AUTO`
  is routed to the `OpenVINOExecutionProvider.AUTO` meta-device.
- `NPU`, `GPU`, `CPU` — bind directly to a single physical device via the plain
  `OpenVINOExecutionProvider`.

### Examples

```powershell
# Default device (AUTO:NPU,CPU), 10-second benchmark
test_auto.exe -m model.onnx

# Run on NPU for 30 seconds
test_auto.exe -m model.onnx -d NPU -t 30

# Run on GPU
test_auto.exe -m model.onnx -d GPU
```

---

## Output

The tool prints:

- Selected EP device diagnostics (`[DEBUG]` lines).
- Session creation time (useful to observe compile-cache speed-ups).
- Inference performance summary:

```
===== Inference Performance =====
Iterations   : 2045
Total time   : 10.0002 s
Avg latency  : 4.88994 ms
Min latency  : 4.5066 ms
Max latency  : 10.0284 ms
P50 latency  : 4.8502 ms
P90 latency  : 5.0222 ms
P99 latency  : 6.9452 ms
Throughput   : 204.496 inferences/s
=================================
```

Inputs are filled with random data based on each input's element type
(supports `float`, `float16`, `double`, and integer types).

---

## Compile Cache

The tool enables OpenVINO's model compilation cache by passing `CACHE_DIR`
through the OpenVINO `load_config` provider option. Compiled blobs are stored in
a `model_cache/` folder next to the executable.

- **First run**: the model is compiled and the cache is written (slower session
  creation).
- **Subsequent runs**: the cache is reused, skipping recompilation (much faster
  session creation).

To force a clean recompile, delete the `model_cache/` folder.

---

## Notes

- The plugin EP performs device selection through the enumerated `OrtEpDevice`
  objects. Some provider options (e.g. `device_type`) may be reported as
  "ignored" in the logs — this is expected; the device is selected via the
  chosen EP device and the AUTO meta-device.
- `cache.json` in the output directory is an OpenVINO GPU kernel tuning cache
  shipped with the plugin package; it is only used for GPU inference and can be
  removed if GPU is not used.
