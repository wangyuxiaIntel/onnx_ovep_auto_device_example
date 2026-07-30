// test_auto: OpenVINO EP (plugin) inference benchmark tool
//
// Usage:
//   test_auto -m <model.onnx> [-t <run_seconds>] [-d <device>]
//
//   -m   Path to the ONNX model (required)
//   -t   Benchmark duration in seconds (default: 10)
//   -d   Device string (default: "AUTO:NPU,CPU")
//
// The tool registers the OpenVINO EP plugin, selects the OpenVINO EP device,
// appends it to the session options with the requested device, runs the model
// repeatedly and reports inference performance (latency / throughput).

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string model_path;
    double run_seconds = 10.0;
    std::string device = "AUTO:NPU,CPU";
};

void PrintUsage(const char* exe) {
    std::cout << "Usage: " << exe
              << " -m <model.onnx> [-t <run_seconds>] [-d <device>]\n"
              << "  -m   Path to the ONNX model (required)\n"
              << "  -t   Benchmark duration in seconds (default: 10)\n"
              << "  -d   Device string (default: \"AUTO:NPU,CPU\")\n";
}

bool ParseArgs(int argc, char** argv, Args& args) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            return false;
        } else if (a == "-m" && i + 1 < argc) {
            args.model_path = argv[++i];
        } else if (a == "-t" && i + 1 < argc) {
            args.run_seconds = std::atof(argv[++i]);
        } else if (a == "-d" && i + 1 < argc) {
            args.device = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << a << "\n";
            return false;
        }
    }
    if (args.model_path.empty()) {
        std::cerr << "Error: model path (-m) is required.\n";
        return false;
    }
    return true;
}

// Convert a std::string to the platform native ORTCHAR_T string.
#ifdef _WIN32
std::wstring ToOrtString(const std::string& s) {
    if (s.empty()) return std::wstring();
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(),
                                  static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(len, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()),
                        &w[0], len);
    return w;
}
#else
std::string ToOrtString(const std::string& s) { return s; }
#endif

// Compute the number of elements for a shape, treating dynamic dims (<=0) as 1.
size_t ElementCount(std::vector<int64_t>& shape) {
    size_t count = 1;
    for (auto& d : shape) {
        if (d <= 0) d = 1;  // resolve dynamic / symbolic dimensions to 1
        count *= static_cast<size_t>(d);
    }
    return count;
}

// Convert an OrtHardwareDeviceType to a readable string.
const char* HwTypeToString(OrtHardwareDeviceType type) {
    switch (type) {
        case OrtHardwareDeviceType_CPU:
            return "CPU";
        case OrtHardwareDeviceType_GPU:
            return "GPU";
        case OrtHardwareDeviceType_NPU:
            return "NPU";
        default:
            return "UNKNOWN";
    }
}

// Parse the device-priority list out of an OpenVINO device string.
//
//   "AUTO:NPU,CPU" -> [NPU, CPU]   (order == priority)
//   "AUTO"         -> []           (no constraint: use every available device)
//   "NPU"          -> [NPU]
//
// The returned order matters: it is the order in which the OrtEpDevice
// instances are handed to SessionOptionsAppendExecutionProvider_V2, and that
// array is what actually drives OpenVINO AUTO's device priority. The
// "device_type" provider option is ignored by this plugin EP.
std::vector<OrtHardwareDeviceType> ParseDevicePriority(const std::string& device) {
    // Normalize: upper-case and strip blanks. Device names are ASCII only.
    std::string d;
    for (char c : device) {
        if (c == ' ' || c == '\t') continue;
        d += static_cast<char>(
            std::toupper(static_cast<unsigned char>(c)));
    }

    if (d.rfind("AUTO:", 0) == 0) {
        d.erase(0, 5);  // strip the "AUTO:" prefix, keep the priority list
    } else if (d == "AUTO") {
        return {};      // bare AUTO -> no explicit constraint
    }

    std::vector<OrtHardwareDeviceType> order;
    for (size_t pos = 0; pos <= d.size();) {
        size_t comma = d.find(',', pos);
        std::string tok = d.substr(pos, comma - pos);  // npos-safe

        if (tok == "NPU") {
            order.push_back(OrtHardwareDeviceType_NPU);
        } else if (tok == "GPU") {
            order.push_back(OrtHardwareDeviceType_GPU);
        } else if (tok == "CPU") {
            order.push_back(OrtHardwareDeviceType_CPU);
        }

        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return order;
}

// Return the directory that contains the current executable.
std::string GetExecutableDir() {
#ifdef _WIN32
    char path[MAX_PATH] = {0};
    DWORD n = GetModuleFileNameA(nullptr, path, MAX_PATH);
    std::string full(path, n);
    size_t slash = full.find_last_of("\\/");
    return (slash == std::string::npos) ? "." : full.substr(0, slash);
#else
    return ".";
#endif
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    if (!ParseArgs(argc, argv, args)) {
        PrintUsage(argv[0]);
        return 1;
    }

    std::cout << "Model  : " << args.model_path << "\n";
    std::cout << "Device : " << args.device << "\n";
    std::cout << "Time   : " << args.run_seconds << " s\n";

    try {
        const OrtApi& ortApi = Ort::GetApi();
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "test_auto");

        // 1. Register the OpenVINO EP plugin library.
        Ort::ThrowOnError(ortApi.RegisterExecutionProviderLibrary(
            env, "OpenVINOExecutionProvider",
            ORT_TSTR("onnxruntime_providers_openvino_plugin.dll")));

        // 2. Enumerate available EP devices and find the OpenVINO EP.
        const OrtEpDevice* const* ep_devices = nullptr;
        size_t num_ep_devices = 0;
        Ort::ThrowOnError(
            ortApi.GetEpDevices(env, &ep_devices, &num_ep_devices));

        // --- Diagnostic: print every enumerated EP device ---
        std::cout << "\n[DEBUG] GetEpDevices returned " << num_ep_devices
                  << " OrtEpDevice(s):\n";
        std::cout << "[DEBUG] ep_devices (array ptr) = "
                  << static_cast<const void*>(ep_devices) << "\n";
        for (size_t i = 0; i < num_ep_devices; ++i) {
            const OrtEpDevice* dev = ep_devices[i];
            const char* ep_name = ortApi.EpDevice_EpName(dev);
            const char* ep_vendor = ortApi.EpDevice_EpVendor(dev);
            const OrtHardwareDevice* hw = ortApi.EpDevice_Device(dev);
            OrtHardwareDeviceType hw_type = ortApi.HardwareDevice_Type(hw);
            uint32_t vendor_id = ortApi.HardwareDevice_VendorId(hw);
            uint32_t device_id = ortApi.HardwareDevice_DeviceId(hw);

            std::cout << "[DEBUG]   ep_devices[" << i << "] = "
                      << static_cast<const void*>(dev)
                      << " | EpName=\"" << (ep_name ? ep_name : "(null)")
                      << "\" | EpVendor=\""
                      << (ep_vendor ? ep_vendor : "(null)") << "\""
                      << " | HwType=" << HwTypeToString(hw_type)
                      << " | VendorId=0x" << std::hex << vendor_id
                      << " | DeviceId=0x" << device_id << std::dec << "\n";
        }

        // Decide which OpenVINO EP to use based on the requested device string.
        // - "AUTO:..." (or "AUTO") -> use the AUTO meta device, whose EP name is
        //   "OpenVINOExecutionProvider.AUTO". This is a meta/virtual device that
        //   performs automatic device selection & fallback across NPU/GPU/CPU.
        // - anything else (e.g. "NPU", "CPU") -> use the plain
        //   "OpenVINOExecutionProvider", which binds a single physical device.
        bool use_auto = args.device.size() >= 4 &&
                        (args.device.compare(0, 4, "AUTO") == 0 ||
                         args.device.compare(0, 4, "auto") == 0);
        const char* target_ep_name =
            use_auto ? "OpenVINOExecutionProvider.AUTO"
                     : "OpenVINOExecutionProvider";

        std::cout << "[DEBUG] Requested device \"" << args.device
                  << "\" -> selecting EP \"" << target_ep_name << "\"\n";

        // Collect the candidate EP devices that belong to the chosen EP.
        // EpDevice_EpName returns the EP name string for the device, e.g.
        // "OpenVINOExecutionProvider", "OpenVINOExecutionProvider.AUTO" or
        // "CPUExecutionProvider".
        std::vector<const OrtEpDevice*> candidates;
        for (size_t i = 0; i < num_ep_devices; ++i) {
            const char* ep_name = ortApi.EpDevice_EpName(ep_devices[i]);
            if (std::strcmp(ep_name, target_ep_name) == 0) {
                candidates.push_back(ep_devices[i]);
            }
        }

        if (candidates.empty()) {
            std::cerr << "Error: no EP device found with name \""
                      << target_ep_name << "\".\n";
            return 2;
        }

        // Honour the priority list from the device string. The OrtEpDevice
        // array passed to AppendExecutionProvider_V2 is the ONLY thing that
        // selects devices: its contents form the candidate set and its order
        // is the priority. So "AUTO:NPU,CPU" becomes exactly [NPU, CPU] and
        // GPU is excluded.
        std::vector<OrtHardwareDeviceType> priority =
            ParseDevicePriority(args.device);

        std::vector<const OrtEpDevice*> openvino_devices;
        if (priority.empty()) {
            // Bare "AUTO" (or an unrecognized string): no constraint, let the
            // meta-device consider every device the EP exposes.
            openvino_devices = candidates;
        } else {
            for (OrtHardwareDeviceType want : priority) {
                for (const OrtEpDevice* dev : candidates) {
                    const OrtHardwareDevice* hw = ortApi.EpDevice_Device(dev);
                    if (ortApi.HardwareDevice_Type(hw) != want) continue;
                    if (std::find(openvino_devices.begin(),
                                  openvino_devices.end(),
                                  dev) == openvino_devices.end()) {
                        openvino_devices.push_back(dev);
                    }
                }
            }
            if (openvino_devices.empty()) {
                std::cerr << "Warning: no device matched \"" << args.device
                          << "\"; falling back to all devices of \""
                          << target_ep_name << "\".\n";
                openvino_devices = candidates;
            }
        }

        // --- Diagnostic: print the selected devices, in priority order ---
        std::cout << "[DEBUG] selected " << openvino_devices.size()
                  << " device(s) of " << candidates.size()
                  << " candidate(s), in priority order:\n";
        for (size_t i = 0; i < openvino_devices.size(); ++i) {
            const OrtEpDevice* dev = openvino_devices[i];
            const OrtHardwareDevice* hw = ortApi.EpDevice_Device(dev);
            std::cout << "[DEBUG]   #" << i << " (priority " << (i + 1)
                      << ") = " << static_cast<const void*>(dev)
                      << " | HwType="
                      << HwTypeToString(ortApi.HardwareDevice_Type(hw))
                      << "\n";
        }
        std::cout << std::endl;

        // 3. Append the OpenVINO EP.
        //
        // Device selection is driven entirely by the openvino_devices array
        // built above. The "device_type" provider option is deliberately NOT
        // passed: this plugin EP ignores it ("Provider option device_type is
        // ignored. Please pass one of the enumerated EP device to
        // AppendExecutionProvider_V2 for device selection.").
        //
        // The OpenVINO compile cache is enabled by passing "CACHE_DIR" through
        // the "load_config" provider option (this plugin EP ignores a direct
        // "cache_dir" option and requires load_config JSON instead). The cache
        // is placed in "./model_cache" under the executable's directory so
        // compiled blobs are reused across runs to skip recompilation.
        // See https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html
        std::string cache_dir = GetExecutableDir() + "\\model_cache";
        CreateDirectoryA(cache_dir.c_str(), nullptr);  // no-op if it exists

        // Build the load_config JSON. The top-level key is the OpenVINO device
        // that the cache applies to. Backslashes must be escaped for JSON.
        std::string device_key =
            use_auto ? "AUTO" : args.device;  // e.g. "NPU", "CPU", "AUTO"
        std::string cache_dir_json = cache_dir;
        {
            std::string escaped;
            for (char c : cache_dir_json) {
                if (c == '\\') escaped += "\\\\";
                else escaped += c;
            }
            cache_dir_json.swap(escaped);
        }
        std::string load_config = "{\"" + device_key +
                                  "\": {\"CACHE_DIR\": \"" + cache_dir_json +
                                  "\"}}";
        std::cout << "[DEBUG] OpenVINO load_config = " << load_config << "\n";

        Ort::SessionOptions session_options;
        const char* keys[] = {"load_config"};
        const char* values[] = {load_config.c_str()};
        Ort::ThrowOnError(ortApi.SessionOptionsAppendExecutionProvider_V2(
            session_options, env, openvino_devices.data(),
            openvino_devices.size(), keys, values, 1));

        // 4. Create the session.
        using clock = std::chrono::high_resolution_clock;
        auto model_native = ToOrtString(args.model_path);
        std::cout << "Create session...\n";
        auto create_sess_start = clock::now();
        Ort::Session session(env, model_native.c_str(), session_options);
        auto create_sess_end = clock::now();
        double create_time= std::chrono::duration<double>(create_sess_end - create_sess_start).count();
		std::cout << "Session created in " << create_time << " seconds.\n";

        Ort::AllocatorWithDefaultOptions allocator;

        // Gather input info and build random input tensors.
        size_t num_inputs = session.GetInputCount();
        std::vector<std::string> input_name_strings(num_inputs);
        std::vector<const char*> input_names(num_inputs);
        std::vector<Ort::Value> input_tensors;

        Ort::MemoryInfo mem_info =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        for (size_t i = 0; i < num_inputs; ++i) {
            auto name = session.GetInputNameAllocated(i, allocator);
            input_name_strings[i] = name.get();
            input_names[i] = input_name_strings[i].c_str();

            auto type_info = session.GetInputTypeInfo(i);
            auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            auto shape = tensor_info.GetShape();
            ONNXTensorElementDataType elem_type = tensor_info.GetElementType();
            size_t elem_count = ElementCount(shape);

            // Create a tensor owned by the default allocator, then fill it with
            // random data based on its element type.
            Ort::Value tensor = Ort::Value::CreateTensor(
                allocator, shape.data(), shape.size(), elem_type);

            switch (elem_type) {
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: {
                    auto* p = tensor.GetTensorMutableData<float>();
                    for (size_t k = 0; k < elem_count; ++k) p[k] = dist(rng);
                    break;
                }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: {
                    auto* p = tensor.GetTensorMutableData<Ort::Float16_t>();
                    for (size_t k = 0; k < elem_count; ++k)
                        p[k] = Ort::Float16_t(dist(rng));
                    break;
                }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: {
                    auto* p = tensor.GetTensorMutableData<double>();
                    for (size_t k = 0; k < elem_count; ++k) p[k] = dist(rng);
                    break;
                }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
                    auto* p = tensor.GetTensorMutableData<int64_t>();
                    for (size_t k = 0; k < elem_count; ++k) p[k] = 0;
                    break;
                }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: {
                    auto* p = tensor.GetTensorMutableData<int32_t>();
                    for (size_t k = 0; k < elem_count; ++k) p[k] = 0;
                    break;
                }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: {
                    auto* p = tensor.GetTensorMutableData<uint8_t>();
                    for (size_t k = 0; k < elem_count; ++k) p[k] = 0;
                    break;
                }
                default: {
                    // Leave zero-initialized for unhandled types.
                    break;
                }
            }

            input_tensors.emplace_back(std::move(tensor));
        }

        // Gather output names.
        size_t num_outputs = session.GetOutputCount();
        std::vector<std::string> output_name_strings(num_outputs);
        std::vector<const char*> output_names(num_outputs);
        for (size_t i = 0; i < num_outputs; ++i) {
            auto name = session.GetOutputNameAllocated(i, allocator);
            output_name_strings[i] = name.get();
            output_names[i] = output_name_strings[i].c_str();
        }

        // Benchmark loop.
        std::cout << "Running benchmark for " << args.run_seconds
                  << " seconds...\n";

        std::vector<double> latencies_ms;
        auto bench_start = clock::now();
        double elapsed = 0.0;

        while (elapsed < args.run_seconds) {
            auto t0 = clock::now();
            session.Run(Ort::RunOptions{nullptr}, input_names.data(),
                        input_tensors.data(), num_inputs, output_names.data(),
                        num_outputs);
            auto t1 = clock::now();

            double iter_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            latencies_ms.push_back(iter_ms);
            elapsed = std::chrono::duration<double>(t1 - bench_start).count();
        }

        // Report performance.
        size_t iters = latencies_ms.size();
        double total_ms =
            std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
        double avg_ms = iters ? total_ms / iters : 0.0;
        double min_ms =
            iters ? *std::min_element(latencies_ms.begin(), latencies_ms.end())
                  : 0.0;
        double max_ms =
            iters ? *std::max_element(latencies_ms.begin(), latencies_ms.end())
                  : 0.0;

        std::vector<double> sorted = latencies_ms;
        std::sort(sorted.begin(), sorted.end());
        double p50 = iters ? sorted[static_cast<size_t>(iters * 0.50)] : 0.0;
        double p90 =
            iters ? sorted[std::min(iters - 1, static_cast<size_t>(iters * 0.90))]
                  : 0.0;
        double p99 =
            iters ? sorted[std::min(iters - 1, static_cast<size_t>(iters * 0.99))]
                  : 0.0;
        double throughput = elapsed > 0.0 ? iters / elapsed : 0.0;

        std::cout << "\n===== Inference Performance =====\n";
        std::cout << "Iterations   : " << iters << "\n";
        std::cout << "Total time   : " << elapsed << " s\n";
        std::cout << "Avg latency  : " << avg_ms << " ms\n";
        std::cout << "Min latency  : " << min_ms << " ms\n";
        std::cout << "Max latency  : " << max_ms << " ms\n";
        std::cout << "P50 latency  : " << p50 << " ms\n";
        std::cout << "P90 latency  : " << p90 << " ms\n";
        std::cout << "P99 latency  : " << p99 << " ms\n";
        std::cout << "Throughput   : " << throughput << " inferences/s\n";
        std::cout << "=================================\n";

        // Clean up the registered EP library.
        ortApi.UnregisterExecutionProviderLibrary(env,
                                                   "OpenVINOExecutionProvider");
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 3;
    }

    return 0;
}
