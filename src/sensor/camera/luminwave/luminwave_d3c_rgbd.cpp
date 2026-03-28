#include "debug.hpp"
#include "luminwave_d3c_rgbd.hpp"

cv::Rect LuminWaveD3CRGBD::ClampRect(const cv::Rect& r, int w, int h)
{
    int x = std::max(0, r.x);
    int y = std::max(0, r.y);
    int rw = std::min(r.width,  w - x);
    int rh = std::min(r.height, h - y);
    if (rw < 1 || rh < 1) return cv::Rect(0,0,0,0);
    return cv::Rect(x,y,rw,rh);
}

LuminWaveD3CRGBD::LuminWaveD3CRGBD()
{
    LWReturnCode ret_code = LWInitializeResources();
    if (ret_code != LW_RETURN_OK)
    {
        OutPut_Error_Log((std::ostringstream() << "LWInitializeResources: " << LWGetReturnCodeDescriptor(ret_code)).str());
        return;
    }

    int32_t filledCount = 0;
    ret_code = LWFindDevices(&handle_list, 1, &filledCount);
    if (ret_code != LW_RETURN_OK || filledCount < 1)
    {
        OutPut_Error_Log((std::ostringstream() << "LWFindDevices: " << LWGetReturnCodeDescriptor(ret_code) << " filled=" << filledCount).str());
        return;
    }

    ret_code = LWOpenDevice(handle_list);
    if (ret_code != LW_RETURN_OK)
    {
        OutPut_Error_Log((std::ostringstream() << "LWOpenDevice: " << LWGetReturnCodeDescriptor(ret_code)).str());
        return;
    }
    opened_ = true;

    ret_code = LWSetTransformDepthToRgbEnable(handle_list, true);
    if (ret_code != LW_RETURN_OK)
    {
        OutPut_Error_Log((std::ostringstream() << "LWSetTransformDepthToRgbEnable: " << LWGetReturnCodeDescriptor(ret_code)).str());
        return;
    }

    // Exposure / FPS / Filters —— 失败不直接return，尽量继续
    int32_t etime[] = {1000};
    ret_code = LWSetExposureTime(handle_list, LW_TOF_SENSOR, etime, 1);
    if (ret_code != LW_RETURN_OK)
        OutPut_Error_Log((std::ostringstream() << "LWSetExposureTime: " << LWGetReturnCodeDescriptor(ret_code)).str());

    ret_code = LWSetFrameRate(handle_list, 10);
    if (ret_code != LW_RETURN_OK)
        OutPut_Error_Log((std::ostringstream() << "LWSetFrameRate: " << LWGetReturnCodeDescriptor(ret_code)).str());

    ret_code = LWSetSpatialFilterParams(handle_list, LWFilterParam{true, 3, 0, 0});
    if (ret_code != LW_RETURN_OK)
        OutPut_Error_Log((std::ostringstream() << "LWSetSpatialFilterParams: " << LWGetReturnCodeDescriptor(ret_code)).str());

    ret_code = LWSetTimeFilterParams(handle_list, LWFilterParam{false, 3, 100, 0});
    if (ret_code != LW_RETURN_OK)
        OutPut_Error_Log((std::ostringstream() << "LWSetTimeFilterParams: " << LWGetReturnCodeDescriptor(ret_code)).str());

    ret_code = LWSetFlyingPixelsFilterParams(handle_list, LWFilterParam{true, 5, 0, 0});
    if (ret_code != LW_RETURN_OK)
        OutPut_Error_Log((std::ostringstream() << "LWSetFlyingPixelsFilterParams: " << LWGetReturnCodeDescriptor(ret_code)).str());

    ret_code = LWSetConfidenceFilterParams(handle_list, LWFilterParam{true, 5, 0, 0});
    if (ret_code != LW_RETURN_OK)
        OutPut_Error_Log((std::ostringstream() << "LWSetConfidenceFilterParams: " << LWGetReturnCodeDescriptor(ret_code)).str());

    ret_code = LWSetIRGMMGain(handle_list, 200);
    if (ret_code != LW_RETURN_OK)
        OutPut_Error_Log((std::ostringstream() << "LWSetIRGMMGain: " << LWGetReturnCodeDescriptor(ret_code)).str());

    // 读取RGB内参（你使用的是DEPTH_TO_RGB_FRAME，因此以RGB口径为准）
    LWSensorIntrinsicParam rgbp{};
    ret_code = LWGetIntrinsicParam(handle_list, LW_RGB_SENSOR, &rgbp);
    if (ret_code != LW_RETURN_OK)
    {
        OutPut_Error_Log((std::ostringstream() << "LWGetIntrinsicParam(RGB): " << LWGetReturnCodeDescriptor(ret_code)).str());
        return;
    }
    rgb_intr_raw_ = rgbp;
    have_rgb_intr_ = true;

    ret_code = LWStartStream(handle_list);
    if (ret_code != LW_RETURN_OK)
    {
        OutPut_Error_Log((std::ostringstream() << "LWStartStream: " << LWGetReturnCodeDescriptor(ret_code)).str());
        return;
    }
    streaming_ = true;
}

LuminWaveD3CRGBD::~LuminWaveD3CRGBD()
{
    // 析构函数必须“尽力清理”，不要中途return
    if (streaming_)
    {
        LWReturnCode ret = LWStopStream(handle_list);
        if (ret != LW_RETURN_OK)
            OutPut_Error_Log((std::ostringstream() << "LWStopStream: " << LWGetReturnCodeDescriptor(ret)).str());
        streaming_ = false;
    }

    if (opened_)
    {
        LWReturnCode ret = LWCloseDevice(handle_list);
        if (ret != LW_RETURN_OK)
            OutPut_Error_Log((std::ostringstream() << "LWCloseDevice: " << LWGetReturnCodeDescriptor(ret)).str());
        opened_ = false;
    }

    LWReturnCode ret = LWCleanupResources();
    if (ret != LW_RETURN_OK)
        OutPut_Error_Log((std::ostringstream() << "LWCleanupResources: " << LWGetReturnCodeDescriptor(ret)).str());
}

void LuminWaveD3CRGBD::EnsureMaps(int width, int height)
{
    if (!have_rgb_intr_) return;
    if (maps_ready_ && width == map_w_ && height == map_h_) return;

    map_w_ = width;
    map_h_ = height;

    const double fx = rgb_intr_raw_.fx;
    const double fy = rgb_intr_raw_.fy;
    const double cx = rgb_intr_raw_.cx;
    const double cy = rgb_intr_raw_.cy;

    const double k1 = rgb_intr_raw_.k1;
    const double k2 = rgb_intr_raw_.k2;
    const double p1 = rgb_intr_raw_.p1;
    const double p2 = rgb_intr_raw_.p2;
    const double k3 = rgb_intr_raw_.k3;

    cv::Mat K = (cv::Mat_<double>(3,3) << fx, 0,  cx,
                                          0,  fy, cy,
                                          0,  0,  1);
    cv::Mat D = (cv::Mat_<double>(1,5) << k1, k2, p1, p2, k3);

    cv::initUndistortRectifyMap(
        K, D, cv::Mat(), K,
        cv::Size(width, height),
        CV_32FC1, map1_, map2_);

    maps_ready_ = true;

    out_intr_.fx = fx; out_intr_.fy = fy; out_intr_.cx = cx; out_intr_.cy = cy;
    // Output images are remapped to undistorted space. Keep output distortion = 0
    // so downstream PnP/Charuco won't compensate distortion twice.
    out_intr_.k1 = 0.0; out_intr_.k2 = 0.0; out_intr_.p1 = 0.0; out_intr_.p2 = 0.0; out_intr_.k3 = 0.0;
    out_intr_.width = width; out_intr_.height = height;
    out_intr_.valid = true;
}

void LuminWaveD3CRGBD::Get_Image(cv::Mat &rgb_image_out, cv::Mat &depth_image_out)
{
    rgb_image_out.release();
    depth_image_out.release();

    if (!streaming_)
        return;

    LWReturnCode ret_code = LWGetFrameReady(handle_list);
    if (ret_code != LW_RETURN_OK)
    {
        OutPut_Error_Log((std::ostringstream() << "LWGetFrameReady: " << LWGetReturnCodeDescriptor(ret_code)).str());
        return;
    }

    LWFrameData rgb{}, depth{};
    ret_code = LWGetFrame(handle_list, &depth, LWFrameType::LW_DEPTH_TO_RGB_FRAME);
    if (ret_code != LW_RETURN_OK)
    {
        OutPut_Error_Log((std::ostringstream() << "LWGetFrame(DEPTH_TO_RGB): " << LWGetReturnCodeDescriptor(ret_code)).str());
        return;
    }

    ret_code = LWGetFrame(handle_list, &rgb, LWFrameType::LW_RGB_FRAME);
    if (ret_code != LW_RETURN_OK)
    {
        OutPut_Error_Log((std::ostringstream() << "LWGetFrame(RGB): " << LWGetReturnCodeDescriptor(ret_code)).str());
        return;
    }

    cv::Mat rgb_raw(rgb.height, rgb.width, CV_8UC3, (LWRGB888Pixel*)rgb.pFrameData);
    cv::Mat depth_raw(depth.height, depth.width, CV_16UC1, (unsigned short*)depth.pFrameData);

    EnsureMaps(rgb_raw.cols, rgb_raw.rows);

    cv::Mat rgb_ud, depth_ud;
    if (maps_ready_)
    {
        // RGB用线性插值；深度必须最近邻（避免插值引入系统偏差）
        cv::remap(rgb_raw,   rgb_ud,   map1_, map2_, cv::INTER_LINEAR);
        cv::remap(depth_raw, depth_ud, map1_, map2_, cv::INTER_NEAREST);
    }
    else
    {
        rgb_ud = rgb_raw;
        depth_ud = depth_raw;
    }

    cv::Rect crop = ClampRect(crop_roi_, rgb_ud.cols, rgb_ud.rows);
    if (crop.width <= 0 || crop.height <= 0)
    {
        OutPut_Error_Log("Crop ROI out of bounds.");
        return;
    }

    rgb_image_out = rgb_ud(crop).clone();
    depth_image_out = depth_ud(crop).clone();

    // 输出口径内参：裁剪平移cx/cy（仅裁剪不缩放时fx/fy不变）
    if (out_intr_.valid)
    {
        out_intr_.crop = crop;
        out_intr_.cx = rgb_intr_raw_.cx - crop.x;
        out_intr_.cy = rgb_intr_raw_.cy - crop.y;
    }
}

void LuminWaveD3CRGBD::StartStream()
{
    if (!opened_) return;
    if (streaming_) return;
    LWReturnCode ret = LWStartStream(handle_list);
    if (ret != LW_RETURN_OK)
    {
        OutPut_Error_Log((std::ostringstream() << "LWStartStream: " << LWGetReturnCodeDescriptor(ret)).str());
        return;
    }
    streaming_ = true;
}

void LuminWaveD3CRGBD::StopStream()
{
    if (!streaming_) return;
    LWReturnCode ret = LWStopStream(handle_list);
    if (ret != LW_RETURN_OK)
        OutPut_Error_Log((std::ostringstream() << "LWStopStream: " << LWGetReturnCodeDescriptor(ret)).str());
    streaming_ = false;
}

void LuminWaveD3CRGBD::ShowStream()
{
    // 兼容旧接口：不建议在生产代码使用
    if (!streaming_) return;
    LWFrameData frame{};
    LWReturnCode ret = LWGetFrameReady(handle_list);
    if (ret != LW_RETURN_OK) return;
    ret = LWGetFrame(handle_list, &frame, LWFrameType::LW_DEPTH_FRAME);
    (void)ret;
}
