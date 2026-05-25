#include "bevfusion/pipeline.hpp"
#include <fstream>
#include <iostream>
#include <numeric>

struct RawTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
    int64_t numel() const {
        return std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<>());
    }
};

RawTensor load_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open: " + path);
    int ndims;
    f.read(reinterpret_cast<char*>(&ndims), sizeof(int));
    std::vector<int> shape_i32(ndims);
    f.read(reinterpret_cast<char*>(shape_i32.data()), ndims * sizeof(int));
    RawTensor t;
    t.shape.assign(shape_i32.begin(), shape_i32.end());
    t.data.resize(t.numel());
    f.read(reinterpret_cast<char*>(t.data.data()), t.numel() * sizeof(float));
    return t;
}

int main() {
    const std::string data_dir = "../../weights/sample_bin/";
    const std::string engine_dir = "../../weights/trt_engines/";
    const std::string model_dir = "../../weights/resnet50/";

    // Config
    bevfusion::PipelineConfig cfg;
    cfg.camera_backbone_engine = engine_dir + "camera_backbone.engine";
    cfg.camera_vtransform_engine = engine_dir + "camera_vtransform.engine";
    cfg.fuser_engine = engine_dir + "fuser.engine";
    cfg.head_engine = engine_dir + "decoder_head.engine";
    cfg.lidar_model = model_dir + "lidar.backbone.xyz.onnx";
    cfg.score_threshold = 0.30f;

    // Init
    bevfusion::Pipeline pipeline(cfg);

    // Load data
    auto images      = load_bin(data_dir + "images.bin");
    auto depth        = load_bin(data_dir + "depth.bin");
    auto points       = load_bin(data_dir + "points.bin");

    auto camera2lidar = load_bin(data_dir + "camera2lidar.bin");
    auto intrinsics   = load_bin(data_dir + "intrinsics.bin");
    auto img_aug      = load_bin(data_dir + "img_aug_matrix.bin");

     // Warmup
    printf("Warming up (10 iterations)...\n");
    for (int i = 0; i < 10; i++) {
        pipeline.run(images.data, depth.data, points.data,
                     camera2lidar.data, intrinsics.data, img_aug.data);
    }

    // Benchmark
    int N_runs = 50;
    printf("Benchmarking (%d iterations)...\n", N_runs);
    bevfusion::Pipeline::Timing avg = {};
    for (int i = 0; i < N_runs; i++) {
        pipeline.run(images.data, depth.data, points.data,
                     camera2lidar.data, intrinsics.data, img_aug.data);
        auto t = pipeline.last_timing();
        avg.camera_backbone_ms += t.camera_backbone_ms;
        avg.bev_pool_ms += t.bev_pool_ms;
        avg.vtransform_ms += t.vtransform_ms;
        avg.lidar_ms += t.lidar_ms;
        avg.fuser_ms += t.fuser_ms;
        avg.head_ms += t.head_ms;
        avg.total_ms += t.total_ms;
    }
    avg.camera_backbone_ms /= N_runs;
    avg.bev_pool_ms /= N_runs;
    avg.vtransform_ms /= N_runs;
    avg.lidar_ms /= N_runs;
    avg.fuser_ms /= N_runs;
    avg.head_ms /= N_runs;
    avg.total_ms /= N_runs;

    // Final run for detections
    auto detections = pipeline.run(
        images.data, depth.data, points.data,
        camera2lidar.data, intrinsics.data, img_aug.data);

    // Print results
    printf("\n=== BEVFusion Detections: %zu objects ===\n\n", detections.size());
    for (auto& d : detections)
        printf("  %-20s  score=%.3f  xyz=(%.1f, %.1f, %.1f)  wlh=(%.1f, %.1f, %.1f)\n",
               d.class_name, d.score, d.x, d.y, d.z, d.w, d.l, d.h);
    std::ofstream csv("../../output/detections.csv");
    csv << "class,score,x,y,z,w,l,h,yaw\n";
    for (auto& d : detections)
        csv << d.class_name << "," << d.score << "," << d.x << "," << d.y << ","
            << d.z << "," << d.w << "," << d.l << "," << d.h << "," << d.yaw << "\n";
    csv.close();
    printf("Saved output/detections.csv\n");
    // Print timing
    printf("\n=== Profiling (avg of %d runs) ===\n", N_runs);
    printf("  Camera backbone:  %6.1f ms\n", avg.camera_backbone_ms);
    printf("  BEV pool:         %6.1f ms\n", avg.bev_pool_ms);
    printf("  VTransform:       %6.1f ms\n", avg.vtransform_ms);
    printf("  LiDAR backbone:   %6.1f ms\n", avg.lidar_ms);
    printf("  Fuser+Decoder:    %6.1f ms\n", avg.fuser_ms);
    printf("  Detection head:   %6.1f ms\n", avg.head_ms);
    printf("  ─────────────────────────\n");
    printf("  Total:            %6.1f ms (%.1f FPS)\n", avg.total_ms, avg.fps());
}