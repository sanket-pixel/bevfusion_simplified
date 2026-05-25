#pragma once
#include "bevfusion/types.h"
#include "bevfusion/inference.hpp"
#include "bevfusion/camera/bevpool.hpp"
#include "bevfusion/camera/geometry.h"
#include "bevfusion/lidar/lidar-scn.hpp"
#include <memory>
#include <vector>
#include <cuda_fp16.h>
namespace bevfusion {

class Pipeline {
public:
    explicit Pipeline(const PipelineConfig& cfg);
    ~Pipeline();

    // Full inference: raw data → detections
    std::vector<Detection> run(
        const std::vector<float>& images,       // (1,6,3,256,704)
        const std::vector<float>& depth,         // (1,6,1,256,704)
        const std::vector<float>& points,        // (N*5)
        const std::vector<float>& camera2lidar,  // (6,4,4)
        const std::vector<float>& intrinsics,    // (6,4,4)
        const std::vector<float>& img_aug        // (6,4,4)
    );

    // Timing from last run
    struct Timing {
        float camera_backbone_ms;
        float bev_pool_ms;
        float vtransform_ms;
        float lidar_ms;
        float fuser_ms;
        float head_ms;
        float total_ms;
        float fps() const { return 1000.0f / total_ms; }
    };
    Timing last_timing() const { return timing_; }

private:
    PipelineConfig cfg_;
    Timing timing_;

    std::unique_ptr<Inference> cam_engine_;
    std::unique_ptr<Inference> vt_engine_;
    std::unique_ptr<Inference> fuser_engine_;
    std::unique_ptr<Inference> head_engine_;

    std::shared_ptr<camera::Geometry> geometry_;
    std::shared_ptr<camera::BEVPool> bevpool_;
    std::shared_ptr<lidar::SCN> lidar_;

    // GPU buffers
    float* d_feat_f_ = nullptr;
    float* d_depth_f_ = nullptr;
    __half* d_feat_h_ = nullptr;
    __half* d_depth_h_ = nullptr;
    float* d_pts_f_ = nullptr;
    __half* d_pts_h_ = nullptr;
    float* d_bev_f_ = nullptr;
    float* d_lidar_f_ = nullptr;

    void allocate_buffers();
    void free_buffers();
    std::vector<Detection> decode(const Tensor& scores, const Tensor& reg,
                                   const Tensor& height, const Tensor& dim,
                                   const Tensor& rot, const Tensor& vel);
};

} // namespace bevfusion