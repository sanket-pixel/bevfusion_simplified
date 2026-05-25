#include "bevfusion/inference.hpp"

#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace bevfusion {

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cerr << "[TRT] " << msg << std::endl;
    }
};

static Logger g_logger;

int64_t Tensor::numel() const {
    return std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<>());
}

void* Inference::get_binding_ptr(const std::string& name) const {
    return find_binding(name).device_ptr;
}

void Inference::set_input_from_gpu(const std::string& name, const void* device_ptr, size_t bytes) {
    const Binding& b = find_binding(name);
    cudaMemcpy(b.device_ptr, device_ptr, bytes, cudaMemcpyDeviceToDevice);
}

Inference::Inference(const std::string& engine_path) {
    // Read engine file
    std::ifstream file(engine_path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open engine: " + engine_path);

    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> blob(size);
    file.read(blob.data(), size);

    // Create runtime + engine + context
    runtime_.reset(nvinfer1::createInferRuntime(g_logger));
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), size));
    if (!engine_) throw std::runtime_error("Failed to deserialize engine " + engine_path);

    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("Failed to create execution context");

    allocate_buffers();
    std::cout << "Loaded engine: " << engine_path
              << " (" << bindings_.size() << " bindings)" << std::endl;
}

Inference::~Inference() {
    free_buffers();
}

void Inference::allocate_buffers() {
    int n = engine_->getNbIOTensors();
    bindings_.resize(n);

    for (int i = 0; i < n; i++) {
        const char* name = engine_->getIOTensorName(i);
        auto mode = engine_->getTensorIOMode(name);
        auto dims = engine_->getTensorShape(name);

        Binding& b = bindings_[i];
        b.name = name;
        b.is_input = (mode == nvinfer1::TensorIOMode::kINPUT);

        b.shape.resize(dims.nbDims);
        int64_t numel = 1;
        for (int d = 0; d < dims.nbDims; d++) {
            b.shape[d] = dims.d[d];
            numel *= dims.d[d];
        }

        b.size_bytes = numel * sizeof(float);
        cudaMalloc(&b.device_ptr, b.size_bytes);
        cudaMemset(b.device_ptr, 0, b.size_bytes);

        context_->setTensorAddress(name, b.device_ptr);
        name_to_idx_[b.name] = i;
    }
}

void Inference::free_buffers() {
    for (auto& b : bindings_) {
        if (b.device_ptr) {
            cudaFree(b.device_ptr);
            b.device_ptr = nullptr;
        }
    }
}

const Inference::Binding& Inference::find_binding(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end())
        throw std::runtime_error("Binding not found: " + name);
    return bindings_[it->second];
}

void Inference::set_input(const std::string& name, const std::vector<float>& data) {
    const Binding& b = find_binding(name);
    if (!b.is_input)
        throw std::runtime_error(name + " is not an input");

    int64_t expected = b.size_bytes / sizeof(float);
    if ((int64_t)data.size() != expected)
        throw std::runtime_error(name + ": expected " + std::to_string(expected)
                                 + " floats, got " + std::to_string(data.size()));

    cudaMemcpy(b.device_ptr, data.data(), b.size_bytes, cudaMemcpyHostToDevice);
}

void Inference::execute() {
    bool ok = context_->enqueueV3(nullptr);
    cudaStreamSynchronize(nullptr);
    if (!ok) throw std::runtime_error("TRT execution failed");
}

Tensor Inference::get_output(const std::string& name) const {
    const Binding& b = find_binding(name);
    if (b.is_input)
        throw std::runtime_error(name + " is not an output");

    Tensor t;
    t.name = b.name;
    t.shape = b.shape;
    t.data.resize(b.size_bytes / sizeof(float));
    cudaMemcpy(t.data.data(), b.device_ptr, b.size_bytes, cudaMemcpyDeviceToHost);
    return t;
}

void Inference::print_bindings() const {
    for (const auto& b : bindings_) {
        std::string shape_str;
        for (int d = 0; d < (int)b.shape.size(); d++) {
            if (d > 0) shape_str += "x";
            shape_str += std::to_string(b.shape[d]);
        }
        std::cout << "  " << (b.is_input ? "IN " : "OUT")
                  << "  " << b.name
                  << "  [" << shape_str << "]"
                  << "  " << (b.size_bytes / 1024) << " KB"
                  << std::endl;
    }
}

} // namespace bevfusion