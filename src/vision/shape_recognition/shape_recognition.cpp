#include <iostream>
#include <filesystem>
#include <algorithm>
#include <numbers>
#include <cmath>

#include "EDCircles.h"
#include "debug.hpp"
#include "shape_recognition.hpp"

ShapeRecognition::ShapeRecognition(Eigen::Matrix4d k_intrinsic_, Eigen::Matrix4d k_extrinsic_,
                                   double depth_upper_limit_, double depth_lower_limit_)
    : k_depth_upper_limit(depth_upper_limit_),
      k_depth_lower_limit(depth_lower_limit_),
      k_intrinsic(k_intrinsic_),
      k_extrinsic(k_extrinsic_)
{}

ShapeRecognition::~ShapeRecognition(){}

static inline cv::Rect ClampRectSafe(const cv::Rect& r, int w, int h)
{
    int x = std::max(0, r.x);
    int y = std::max(0, r.y);
    int rw = std::min(r.width,  w - x);
    int rh = std::min(r.height, h - y);
    if (rw < 1 || rh < 1) return cv::Rect(0,0,0,0);
    return cv::Rect(x,y,rw,rh);
}

CirclePixelFeature ShapeRecognition::Recognize_Pixel_Circle(cv::Mat &rgb_image_, const cv::Rect roi_in)
{
    CirclePixelFeature result{};
    result.x = 0; result.y = 0; result.radius = 0;

    if (rgb_image_.empty()) return result;

    cv::Rect roi = ClampRectSafe(roi_in, rgb_image_.cols, rgb_image_.rows);
    if (roi.width <= 0 || roi.height <= 0) return result;

    cv::Mat gray;
    if (rgb_image_.channels() == 3)
        cv::cvtColor(rgb_image_, gray, cv::COLOR_RGB2GRAY);
    else
        gray = rgb_image_;

    // 只在ROI内检测
    cv::Mat gray_roi = gray(roi).clone();

    EDCircles Find(gray_roi);
    std::vector<mCircle> circles = Find.getCircles();
    std::vector<mEllipse> ellipses = Find.getEllipses();

    const cv::Point2d roi_center(roi.width * 0.5, roi.height * 0.5);

    auto pick_best_circle = [&]() -> bool {
        if (circles.empty()) return false;

        const double rmin = std::max(3.0, 0.02 * std::min(roi.width, roi.height));
        const double rmax = 0.49 * std::min(roi.width, roi.height);

        double best_score = 1e100;
        int best_i = -1;

        for (int i = 0; i < (int)circles.size(); ++i)
        {
            const double r = circles[i].r;
            if (!(r >= rmin && r <= rmax)) continue;

            const double dx = circles[i].center.x - roi_center.x;
            const double dy = circles[i].center.y - roi_center.y;
            const double dist2 = dx*dx + dy*dy;

            // 简单可用：离ROI中心近者优先
            const double score = dist2;
            if (score < best_score) { best_score = score; best_i = i; }
        }

        if (best_i < 0) return false;

        result.x = circles[best_i].center.x + roi.x;
        result.y = circles[best_i].center.y + roi.y;
        result.radius = circles[best_i].r;
        return true;
    };

    auto pick_best_ellipse = [&]() -> bool {
        if (ellipses.empty()) return false;

        double best_score = 1e100;
        int best_i = -1;

        for (int i = 0; i < (int)ellipses.size(); ++i)
        {
            const double dx = ellipses[i].center.x - roi_center.x;
            const double dy = ellipses[i].center.y - roi_center.y;
            const double dist2 = dx*dx + dy*dy;

            const double a = ellipses[i].axes.width;
            const double b = ellipses[i].axes.height;
            const double aspect = (std::max(a,b) > 1e-9) ? (std::min(a,b)/std::max(a,b)) : 0.0;
            const double aspect_penalty = (1.0 - aspect) * 1e4;

            const double score = dist2 + aspect_penalty;
            if (score < best_score) { best_score = score; best_i = i; }
        }

        if (best_i < 0) return false;

        result.x = ellipses[best_i].center.x + roi.x;
        result.y = ellipses[best_i].center.y + roi.y;
        result.radius = 0.5 * std::min(ellipses[best_i].axes.height, ellipses[best_i].axes.width);
        return true;
    };

    bool ok = pick_best_circle();
    if (!ok) ok = pick_best_ellipse();

    if (!ok)
    {
        // 退化：回ROI中心；radius=0表示“未可靠识别”
        result.x = roi.x + roi.width * 0.5;
        result.y = roi.y + roi.height * 0.5;
        result.radius = 0.0;
        return result;
    }

    // 调试绘制
    cv::circle(rgb_image_, cv::Point((int)std::lround(result.x), (int)std::lround(result.y)),
               (int)std::max(1.0, result.radius), cv::Scalar(255, 0, 0), 2);
    return result;
}

double ShapeRecognition::Get_Depth_Around_Point(cv::Mat& depth_image_, cv::Point2d point_)
{
    return Get_Depth_Around_Point(depth_image_, point_, nullptr);
}

double ShapeRecognition::Get_Depth_Around_Point(cv::Mat& depth_image_, cv::Point2d point_, int* valid_count_out)
{
    if (valid_count_out) *valid_count_out = 0;
    if (depth_image_.empty()) return 0.0;

    auto inb = [&](int x, int y){
        return (x >= 0 && x < depth_image_.cols && y >= 0 && y < depth_image_.rows);
    };

    const int rings[] = {3, 5, 7};
    std::vector<double> ring_meds;
    ring_meds.reserve(3);

    int valid_total = 0;

    for (int rr : rings)
    {
        std::vector<double> zs;
        for (double rad = 0.0; rad < std::numbers::pi * 2.0; rad += 0.15)
        {
            int x = (int)std::lround(point_.x + rr * std::cos(rad));
            int y = (int)std::lround(point_.y + rr * std::sin(rad));
            if (!inb(x,y)) continue;

            // 深度图单位mm，转m
            const double z = depth_image_.at<uint16_t>(y,x) / 1000.0;
            if ((k_depth_lower_limit < z) && (z < k_depth_upper_limit))
            {
                zs.push_back(z);
                valid_total++;
            }
        }
        if (!zs.empty())
        {
            std::sort(zs.begin(), zs.end());
            ring_meds.push_back(zs[zs.size()/2]);
        }
    }

    if (valid_count_out) *valid_count_out = valid_total;
    if (ring_meds.empty()) return 0.0;

    std::sort(ring_meds.begin(), ring_meds.end());
    return ring_meds[ring_meds.size()/2];
}

CirclePhysicalFeature ShapeRecognition::Recognize_Physical_Circle(cv::Mat &rgb_image_, cv::Rect roi_, double object_distance_)
{
    CirclePixelFeature pix = Recognize_Pixel_Circle(rgb_image_, roi_);
    CirclePhysicalFeature out{};
    out.x = 0; out.y = 0; out.z = object_distance_; out.radius = 0;

    if (object_distance_ <= 0.0) return out;

    const double fx = k_intrinsic(0,0);
    const double fy = k_intrinsic(1,1);
    const double cx = k_intrinsic(0,2);
    const double cy = k_intrinsic(1,2);
    if (std::abs(fx) < 1e-12 || std::abs(fy) < 1e-12) return out;

    Eigen::Vector4d p_cam;
    p_cam << (pix.x - cx) * object_distance_ / fx,
             (pix.y - cy) * object_distance_ / fy,
             object_distance_,
             1.0;

    Eigen::Vector4d p_world = k_extrinsic.inverse() * p_cam;

    out.x = p_world(0);
    out.y = p_world(1);
    out.z = p_world(2);

    const double fmean = 0.5 * (fx + fy);
    out.radius = (fmean > 1e-12) ? (pix.radius * object_distance_ / fmean) : 0.0;
    return out;
}

CirclePhysicalFeature ShapeRecognition::Recognize_Physical_Circle(cv::Mat &rgb_image_, cv::Rect roi_, cv::Mat &depth_image_)
{
    CirclePixelFeature pix = Recognize_Pixel_Circle(rgb_image_, roi_);
    const double z = Get_Depth_Around_Point(depth_image_, cv::Point2d(pix.x, pix.y));
    return Recognize_Physical_Circle(rgb_image_, roi_, z);
}

Eigen::VectorXd ShapeRecognition::Calculate_Pose_Through_Three_Circle(
    RotationRepresentationType rotation_representation_type_,
    cv::Mat &rgb_image_, std::vector<cv::Rect> roi_, cv::Mat &depth_image_)
{
    return Calculate_Pose_Through_Three_Circle(rotation_representation_type_, rgb_image_, roi_, depth_image_, nullptr);
}

Eigen::VectorXd ShapeRecognition::Calculate_Pose_Through_Three_Circle(
    RotationRepresentationType rotation_representation_type_,
    cv::Mat &rgb_image_, std::vector<cv::Rect> roi_, cv::Mat &depth_image_, DebugReport* dbg)
{
    Eigen::VectorXd error_pose;

    if (roi_.size() != 3)
    {
        OutPut_Error_Log("Shape Recognition: The size of roi is not equal 3, it is: " + std::to_string(roi_.size()));
        if (dbg) dbg->flags = 1;
        return error_pose;
    }

    Eigen::Vector3d p_small, p_mid, p_big;
    bool got_small=false, got_mid=false, got_big=false;

    for (int i = 0; i < 3; ++i)
    {
        CirclePixelFeature pix = Recognize_Pixel_Circle(rgb_image_, roi_[i]);
        int vcnt = 0;
        double z = Get_Depth_Around_Point(depth_image_, cv::Point2d(pix.x, pix.y), &vcnt);

        if (dbg)
        {
            dbg->pix[i] = pix;
            dbg->z_m[i] = z;
            dbg->valid_depth_pts[i] = vcnt;
        }

        if (!(z > 0.0))
        {
            OutPut_Error_Log("Shape Recognition: invalid depth (z<=0).");
            if (dbg) dbg->flags = 2;
            return error_pose;
        }

        const double fx = k_intrinsic(0,0);
        const double fy = k_intrinsic(1,1);
        const double cx = k_intrinsic(0,2);
        const double cy = k_intrinsic(1,2);

        Eigen::Vector4d p_cam;
        p_cam << (pix.x - cx) * z / fx,
                 (pix.y - cy) * z / fy,
                 z,
                 1.0;

        Eigen::Vector4d p_world4 = k_extrinsic.inverse() * p_cam;
        Eigen::Vector3d p(p_world4(0), p_world4(1), p_world4(2));
        if (dbg) dbg->p_world[i] = p;

        const double fmean = 0.5 * (fx + fy);
        double rad_m = (fmean > 1e-12) ? (pix.radius * z / fmean) : 0.0;
        if (dbg) dbg->rad_m[i] = rad_m;

        if (!(rad_m > 0.0))
        {
            OutPut_Error_Log("Shape Recognition: invalid physical radius.");
            if (dbg) dbg->flags = 4;
            return error_pose;
        }

        if (0.045 < rad_m && rad_m < 0.055)
        {
            p_small = p; got_small = true;
            if (dbg) dbg->class_id[i] = 0;
        }
        else if (0.055 < rad_m && rad_m < 0.065)
        {
            p_mid = p; got_mid = true;
            if (dbg) dbg->class_id[i] = 1;
        }
        else if (0.07 < rad_m && rad_m < 0.08)
        {
            p_big = p; got_big = true;
            if (dbg) dbg->class_id[i] = 2;
        }
        else
        {
            OutPut_Error_Log("Shape Recognition: circle radius out of range: " + std::to_string(rad_m));
            if (dbg) dbg->flags = 8;
            return error_pose;
        }
    }

    if (!(got_small && got_mid && got_big))
    {
        OutPut_Error_Log("Shape Recognition: missing circle class (small/mid/big).");
        if (dbg) dbg->flags = 16;
        return error_pose;
    }

    // 坐标系：原点=中圆；x->大圆；y->小圆(正交化)；z=x×y
    Eigen::Vector3d origin = p_mid;

    Eigen::Vector3d x = (p_big - p_mid);
    if (x.norm() < 1e-9) { if (dbg) dbg->flags = 32; return error_pose; }
    x.normalize();

    Eigen::Vector3d y_raw = (p_small - p_mid);
    Eigen::Vector3d y = y_raw - y_raw.dot(x) * x;
    if (y.norm() < 1e-9) { if (dbg) dbg->flags = 64; return error_pose; }
    y.normalize();

    Eigen::Vector3d z = x.cross(y);
    if (z.norm() < 1e-9) { if (dbg) dbg->flags = 128; return error_pose; }
    z.normalize();

    x = y.cross(z);
    x.normalize();

    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.block<3,1>(0,0) = x;
    T.block<3,1>(0,1) = y;
    T.block<3,1>(0,2) = z;
    T.block<3,1>(0,3) = origin;

    return Rotation_Matrix_To_Pose(rotation_representation_type_, T);
}
