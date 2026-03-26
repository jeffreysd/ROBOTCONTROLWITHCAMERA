#ifndef ONNXRUNTIME_YOLO_HPP
#define ONNXRUNTIME_YOLO_HPP
#include <regex>
#include <iostream>

#include "opencv2/opencv.hpp"
#include "onnxruntime_cxx_api.h"

struct YOLODetectResult
{
    int class_ID;
    double confidence;
    cv::Rect box;
};

class OnnxRuntimeYOLO
{
    private:
    Ort::Env* env;
    Ort::Session* session;

    bool CUDA_use_flag;
    float IoU_threshold;
    float confidence_threshold;

    std::vector<std::string> classes;
    std::vector<std::string> inPut_nodenames, output_nodenames;
    std::vector<const char*> inPut_nodenames_char_ptr_vector, output_nodenames_char_ptr_vector;

    public:
    //若做目标检测的构造函数，模型路径、分类名称（必须按照训练模型时的排列顺序书写，因为笔记里有些的，模型只会返回类别对应的ID号，而不会返回字符串，如果顺序不对，那么就对不上号了）、置信度阈值、交并比阈值。
    OnnxRuntimeYOLO(std::string model_path_, std::vector<std::string> classes_, double confidence_threshold_, double IoU_threshold_, double CUDA_use_flag_);
    ~OnnxRuntimeYOLO(void);

    std::vector<YOLODetectResult> Detect(cv::Mat &rgb_image_);
};

#endif