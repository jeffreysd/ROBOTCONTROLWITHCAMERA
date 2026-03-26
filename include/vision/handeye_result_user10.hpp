#pragma once

#include "Eigen/Eigen"

namespace handeye_user10
{
// Hand-eye calibration result from:
//   dataset: camera_test/captures_final + camera_test/pose (10 pairs)
//   valid chessboard frames: 8
//   robust subset used: [001, 003, 004, 007, 009, 010]
//   method: DANIILIDIS
//   euler sequence: ZYX
//   angle signs: [1, 1, 1]
//   board: 9x6 inner corners, square size = 25 mm
//   static-target consistency: translation RMSE = 26.821 mm, rotation RMSE = 2.941 deg
//
// T_camera_gripper: transform from gripper frame to camera frame
// p_camera = T_camera_gripper * p_gripper
inline Eigen::Matrix4d GetCameraToGripperTransform()
{
    return (Eigen::Matrix4d() <<
        0.02734156554747865,   0.9640653162764637,  -0.264254621049803,   0.6691506943925456,
       -0.9994026975491185,    0.031952210230237685, 0.013164512636183514, 0.19320166620781112,
        0.021134969244322906,  0.26373684273185033,  0.9643631011506385,  0.5493538442056074,
        0.0,                   0.0,                  0.0,                 1.0).finished();
}

inline const char* GetCalibrationSummary()
{
    return "user10 robust hand-eye (25mm board, subset 001/003/004/007/009/010, DANIILIDIS, ZYX, [1,1,1], t_rmse=26.82mm, r_rmse=2.94deg)";
}
}
