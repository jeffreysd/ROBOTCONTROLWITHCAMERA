#ifndef SHAPE_RECOGNITION_HPP
#define SHAPE_RECOGNITION_HPP
#include <iostream>

#include "Eigen/Eigen"
#include "opencv2/opencv.hpp"

#include "cimswxy_math.hpp"

struct CirclePixelFeature
{
    double x;  // 像素坐标x
    double y;  // 像素坐标y
    double radius;//半径 像素pixel
};

struct CirclePhysicalFeature
{
    double x;  // 空间坐标x
    double y;  // 空间坐标y
    double z;  // 空间坐标z
    double radius; //mm
};

class ShapeRecognition
{
    private:
    const double k_depth_upper_limit, k_depth_lower_limit;
    Eigen::Matrix4d k_intrinsic, k_extrinsic;

    public:
    struct DebugReport
    {
        CirclePixelFeature pix[3]{};           // u,v,r_px (全图坐标)
        double z_m[3]{0,0,0};                  // 深度(m)
        int valid_depth_pts[3]{0,0,0};         // 深度有效采样数
        Eigen::Vector3d p_world[3]{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
        double rad_m[3]{0,0,0};                // 物理半径(m)
        int class_id[3]{-1,-1,-1};             // 0 small 1 mid 2 big
        int flags{0};                           // bit flags
    };

    ShapeRecognition(Eigen::Matrix4d k_intrinsic_, Eigen::Matrix4d k_extrinsic_, double depth_upper_limit_, double depth_lower_limit_);
    ~ShapeRecognition();

    CirclePixelFeature Recognize_Pixel_Circle(cv::Mat &rgb_image_, const cv::Rect roi_);
    CirclePhysicalFeature Recognize_Physical_Circle(cv::Mat &rgb_image_, cv::Rect roi_, double object_distance_);
    /**
     * @brief 获取某个点处的深度信息
     * @param depth_image_ 深度图，其中深度信息单位是mm，程序内部自动转换成了m。
     * @param point_ 需要获取深度的点的坐标。
     * @return double 某个像素点的深度信息，单位为m。
     * @author Cimswxy (Cimswxy@gmail.com)
     * @date 2025-11-06
    */
    double Get_Depth_Around_Point(cv::Mat& depth_image_, cv::Point2d point_);
    double Get_Depth_Around_Point(cv::Mat& depth_image_, cv::Point2d point_, int* valid_count_out);
    CirclePhysicalFeature Recognize_Physical_Circle(cv::Mat &rgb_image_, cv::Rect roi_, cv::Mat &depth_image_);
    
    Eigen::VectorXd Calculate_Pose_Through_Three_Circle(RotationRepresentationType rotation_representation_type_, cv::Mat &rgb_image_, std::vector<cv::Rect> roi_, cv::Mat &depth_image_);
    Eigen::VectorXd Calculate_Pose_Through_Three_Circle(RotationRepresentationType rotation_representation_type_, cv::Mat &rgb_image_, std::vector<cv::Rect> roi_, cv::Mat &depth_image_, DebugReport* dbg);
};
#endif