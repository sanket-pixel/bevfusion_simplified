#include "bevfusion/pipeline.hpp"
#include "common/fp16_convert.h"
#include <chrono>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace bevfusion {

static const char* CLASS_NAMES[] = {
    "car","truck","construction_vehicle","bus","trailer",
    "barrier","motorcycle","bicycle","pedestrian","traffic_cone"
};

Pipeline::Pipeline(const PipelineConfig& cfg) : cfg_(cfg) {
    cam_engine_   = std::make_unique<Inference>(cfg.camera_backbone_engine);
    vt_engine_    = std::make_unique<Inference>(cfg.camera_vtransform_engine);
    fuser_engine_ = std::make_unique<Inference>(cfg.fuser_engine);
    head_engine_  = std::make_unique<Inference>(cfg.head_engine);

    // Geometry
    camera::GeometryParameter geo;
    geo.xbound = {cfg.xbound[0], cfg.xbound[1], cfg.xbound[2]};
    geo.ybound = {cfg.ybound[0], cfg.ybound[1], cfg.ybound[2]};
    geo.zbound = {cfg.zbound[0], cfg.zbound[1], cfg.zbound[2]};
    geo.dbound = {cfg.dbound[0], cfg.dbound[1], cfg.dbound[2]};
    geo.geometry_dim = {360, 360, 80};
    geo.feat_width = 88;
    geo.feat_height = 32;
    geo.image_width = cfg.image_w;
    geo.image_height = cfg.image_h;
    geo.num_camera = cfg.num_cameras;
    geometry_ = camera::create_geometry(geo);

    // BEV pool
    bevpool_ = camera::create_bevpool({6, 80, 118, 32, 88}, 360, 360);

    // LiDAR
    lidar::SCNParameter lp;
    lp.voxelization.min_range = {cfg.pc_range[0], cfg.pc_range[1], cfg.pc_range[2]};
    lp.voxelization.max_range = {cfg.pc_range[3], cfg.pc_range[4], cfg.pc_range[5]};
    lp.voxelization.voxel_size = {cfg.voxel_size[0], cfg.voxel_size[1], cfg.voxel_size[2]};
    lp.voxelization.grid_size = lidar::VoxelizationParameter::compute_grid_size(
        lp.voxelization.max_range, lp.voxelization.min_range, lp.voxelization.voxel_size);
    lp.voxelization.num_feature = 5;
    lp.voxelization.max_voxels = 160000;
    lp.voxelization.max_points_per_voxel = 10;
    lp.voxelization.max_points = cfg.max_points;
    lp.model = cfg.lidar_model;
    lp.order = lidar::CoordinateOrder::XYZ;
    lidar_ = lidar::create_scn(lp);

    allocate_buffers();
    std::cout << "Pipeline initialized." << std::endl;
}

Pipeline::~Pipeline() { free_buffers(); }

void Pipeline::allocate_buffers() {
    int feat_sz  = 6 * 32 * 88 * 80;
    int depth_sz = 6 * 118 * 32 * 88;
    int pts_sz   = cfg_.max_points * 5;
    cudaMalloc(&d_feat_f_,  feat_sz * sizeof(float));
    cudaMalloc(&d_depth_f_, depth_sz * sizeof(float));
    cudaMalloc(&d_feat_h_,  feat_sz * sizeof(__half));
    cudaMalloc(&d_depth_h_, depth_sz * sizeof(__half));
    cudaMalloc(&d_pts_f_,   pts_sz * sizeof(float));
    cudaMalloc(&d_pts_h_,   pts_sz * sizeof(__half));
    cudaMalloc(&d_bev_f_,   1 * 80 * 360 * 360 * sizeof(float));
    cudaMalloc(&d_lidar_f_, 1 * 256 * 180 * 180 * sizeof(float));
}

void Pipeline::free_buffers() {
    cudaFree(d_feat_f_);  cudaFree(d_feat_h_);
    cudaFree(d_depth_f_); cudaFree(d_depth_h_);
    cudaFree(d_pts_f_);   cudaFree(d_pts_h_);
    cudaFree(d_bev_f_);
    cudaFree(d_lidar_f_);
}

std::vector<Detection> Pipeline::run(
    const std::vector<float>& images,
    const std::vector<float>& depth,
    const std::vector<float>& points,
    const std::vector<float>& camera2lidar,
    const std::vector<float>& intrinsics,
    const std::vector<float>& img_aug)
{
    auto tick = []() { return std::chrono::high_resolution_clock::now(); };
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<float, std::milli>(b - a).count();
    };
    auto t_start = tick();

    // --- Camera backbone (TRT) ---
    auto t0 = tick();
    cam_engine_->set_input("img", images);
    cam_engine_->set_input("depth", depth);
    cam_engine_->execute();
    cudaDeviceSynchronize();
    auto t1 = tick();
    timing_.camera_backbone_ms = ms(t0, t1);

    // --- BEV pool (stays on GPU) ---
    t0 = tick();
    // TRT output already on GPU — convert in-place to FP16
    auto* feat_gpu = (float*)cam_engine_->get_binding_ptr("camera_feature");
    auto* depth_gpu = (float*)cam_engine_->get_binding_ptr("camera_depth_weights");
    int feat_numel = 6 * 32 * 88 * 80;
    int depth_numel = 6 * 118 * 32 * 88;
    launch_float2half(feat_gpu, d_feat_h_, feat_numel);
    launch_float2half(depth_gpu, d_depth_h_, depth_numel);

    geometry_->update(camera2lidar.data(), intrinsics.data(), img_aug.data());

    auto* bev_raw = bevpool_->forward(
        reinterpret_cast<const nvtype::half*>(d_feat_h_),
        reinterpret_cast<const nvtype::half*>(d_depth_h_),
        geometry_->indices(), geometry_->intervals(), geometry_->num_intervals());

    // BEV pool output (FP16 GPU) → convert to FP32 on GPU for vtransform
    int bev_numel = 1 * 80 * 360 * 360;
    launch_half2float(reinterpret_cast<const __half*>(bev_raw), d_bev_f_, bev_numel);
    cudaDeviceSynchronize();
    t1 = tick();
    timing_.bev_pool_ms = ms(t0, t1);

    // --- VTransform (GPU→GPU) ---
    t0 = tick();
    vt_engine_->set_input_from_gpu("feat_in", d_bev_f_, bev_numel * sizeof(float));
    vt_engine_->execute();
    cudaDeviceSynchronize();
    t1 = tick();
    timing_.vtransform_ms = ms(t0, t1);

    // --- LiDAR ---
    t0 = tick();
    int num_points = points.size() / 5;
    cudaMemcpy(d_pts_f_, points.data(), points.size() * sizeof(float), cudaMemcpyHostToDevice);
    launch_float2half(d_pts_f_, d_pts_h_, points.size());
    cudaDeviceSynchronize();

    const auto* lidar_bev_raw = lidar_->forward(
        reinterpret_cast<const nvtype::half*>(d_pts_h_), num_points);

    // LiDAR output (FP16 GPU) → FP32 on GPU
    int lidar_numel = 1;
    for (auto s : lidar_->shape()) lidar_numel *= s;
    launch_half2float(reinterpret_cast<const __half*>(lidar_bev_raw), d_lidar_f_, lidar_numel);
    cudaDeviceSynchronize();
    t1 = tick();
    timing_.lidar_ms = ms(t0, t1);

    // --- Fuser + Decoder (GPU→GPU) ---
    t0 = tick();
    auto* vt_out = vt_engine_->get_binding_ptr("feat_out");
    fuser_engine_->set_input_from_gpu("camera", vt_out, 1 * 80 * 180 * 180 * sizeof(float));
    fuser_engine_->set_input_from_gpu("lidar", d_lidar_f_, lidar_numel * sizeof(float));
    fuser_engine_->execute();
    cudaDeviceSynchronize();
    t1 = tick();
    timing_.fuser_ms = ms(t0, t1);

    // --- Head (GPU→GPU) ---
    t0 = tick();
    auto* fused_gpu = fuser_engine_->get_binding_ptr("middle");
    int fused_numel = 1 * 512 * 180 * 180;
    head_engine_->set_input_from_gpu("middle", fused_gpu, fused_numel * sizeof(float));
    head_engine_->execute();
    cudaDeviceSynchronize();
    t1 = tick();
    timing_.head_ms = ms(t0, t1);

    timing_.total_ms = ms(t_start, tick());

    // Only copy final outputs to host for decode
    auto scores = head_engine_->get_output("score");
    auto reg    = head_engine_->get_output("reg");
    auto height = head_engine_->get_output("height");
    auto dim    = head_engine_->get_output("dim");
    auto rot    = head_engine_->get_output("rot");
    auto vel    = head_engine_->get_output("vel");

    return decode(scores, reg, height, dim, rot, vel);
}

std::vector<Detection> Pipeline::decode(
    const Tensor& scores, const Tensor& reg,
    const Tensor& height, const Tensor& dim,
    const Tensor& rot, const Tensor& vel)
{
    std::vector<Detection> dets;

    for (int i = 0; i < 200; i++) {
        float best = 0;
        int best_cls = 0;
        for (int c = 0; c < 10; c++) {
            float s = scores.data[c * 200 + i];
            if (s > best) { best = s; best_cls = c; }
        }
        if (best < cfg_.score_threshold) continue;

        Detection d;
        d.x = reg.data[0 * 200 + i] * 0.6f - 54.0f;
        d.y = reg.data[1 * 200 + i] * 0.6f - 54.0f;
        d.z = height.data[i] - cfg_.z_offset;
        d.w = std::exp(dim.data[0 * 200 + i]);
        d.l = std::exp(dim.data[1 * 200 + i]);
        d.h = std::exp(dim.data[2 * 200 + i]);
        d.yaw = std::atan2(rot.data[0 * 200 + i], rot.data[1 * 200 + i]);
        d.score = best;
        d.class_id = best_cls;
        d.class_name = CLASS_NAMES[best_cls];
        dets.push_back(d);
    }

    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
    return dets;
}

} // namespace bevfusion