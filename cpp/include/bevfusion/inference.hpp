#pragma once

#include <NvInfer.h>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace bevfusion {

struct Tensor {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> data;

  int64_t numel() const;
};

class Inference {
public:
  explicit Inference(const std::string& engine_path);
  ~Inference();

  // Bind input data (copies into GPU buffer)
  void set_input(const std::string& name, const std::vector<float>& data);

  // Run inference
  void execute();

  // Get output (copies from GPU buffer)
  Tensor get_output(const std::string& name) const;

  // Introspection
  void print_bindings() const;
  // Zero-copy GPU access
  void* get_binding_ptr(const std::string& name) const;
  void set_input_from_gpu(const std::string& name, const void* device_ptr, size_t bytes);

private:
  struct Binding {
    std::string name;
    std::vector<int64_t> shape;
    int64_t size_bytes;
    void* device_ptr = nullptr;
    bool is_input;
  };

  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<Binding> bindings_;
  std::unordered_map<std::string, int> name_to_idx_;

  void allocate_buffers();
  void free_buffers();
  const Binding& find_binding(const std::string& name) const;
};

} // namespace bevfusion