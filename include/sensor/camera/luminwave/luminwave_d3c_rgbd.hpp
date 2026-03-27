#ifndef LUMINWAVE_D3C_RGBD_HPP
#define LUMINWAVE_D3C_RGBD_HPP

#include <iostream>
#include <sstream>

#include "opencv2/opencv.hpp"
#include "LWD3Api.h"
#include "LWD3Type.h"

class LuminWaveD3CRGBD
{
public:
    struct Intrinsics
    {
        double fx=0, fy=0, cx=0, cy=0;
        double k1=0, k2=0, p1=0, p2=0, k3=0;
        int width=0, height=0;   // undistort前整图尺寸
        cv::Rect crop;           // 当前输出裁剪ROI
        bool valid=false;
    };

public:
    LuminWaveD3CRGBD();
    ~LuminWaveD3CRGBD();

    // 输出：已去畸变 + 已裁剪 的 RGB 与 DEPTH_TO_RGB（depth为CV_16UC1，单位mm）
    // 失败时输出为空Mat
    void Get_Image(cv::Mat &rgb_image_out, cv::Mat &depth_image_out);

    // 获取“输出口径”的内参（已考虑裁剪后cx/cy平移）
    Intrinsics GetOutputIntrinsics() const { return out_intr_; }

    void StopStream();
    void StartStream();
    bool IsReady() const { return opened_ && streaming_; }

    // 保留原接口（兼容旧代码）
    void ShowStream();

private:
    static cv::Rect ClampRect(const cv::Rect& r, int w, int h);
    void EnsureMaps(int width, int height);

private:
    LWDeviceHandle handle_list = 0;
    bool opened_ = false;
    bool streaming_ = false;

    bool have_rgb_intr_ = false;
    LWSensorIntrinsicParam rgb_intr_raw_{};

    bool maps_ready_ = false;
    int map_w_ = 0, map_h_ = 0;
    cv::Mat map1_, map2_;

    // 你原程序固定裁剪ROI：如需改为可配置，就改这里
    cv::Rect crop_roi_{208, 8, 1184, 1184};

    // SDK输出像素通道顺序是否为RGB（默认true）。
    // 若设备实际输出是BGR，可设环境变量 LW_RGB_FRAME_ORDER=BGR。
    bool frame_order_is_rgb_ = true;

    Intrinsics out_intr_;
};

#endif
