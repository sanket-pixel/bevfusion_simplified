#pragma once
#include <vector>
#include <string>

namespace bevfusion {

struct Detection {
  float x, y, z;
  float w, l, h;
  float yaw;
  float score;
  int class_id;
  const char* class_name;
};

struct PipelineConfig {
  // Engine paths
  std::string camera_backbone_engine;
  std::string camera_vtransform_engine;
  std::string fuser_engine;
  std::string head_engine;
  std::string lidar_model;

  // BEV grid
  float xbound[3] = {-54.0f, 54.0f, 0.3f};
  float ybound[3] = {-54.0f, 54.0f, 0.3f};
  float zbound[3] = {-10.0f, 10.0f, 20.0f};
  float dbound[3] = {1.0f, 60.0f, 0.5f};

  // Image
  int image_h = 256, image_w = 704;
  int num_cameras = 6;

  // LiDAR
  float voxel_size[3] = {0.075f, 0.075f, 0.2f};
  float pc_range[6] = {-54,-54,-5, 54,54,3};
  int max_points = 300000;

  // Detection
  float score_threshold = 0.3f;
  float z_offset = 0.8;
};

} // namespace bevfusion