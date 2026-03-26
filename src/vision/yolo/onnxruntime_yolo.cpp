#include "debug.hpp"
#include "onnxruntime_yolo.hpp"

OnnxRuntimeYOLO::OnnxRuntimeYOLO(std::string model_path_, std::vector<std::string> classes_, double confidence_threshold_, double IoU_threshold_, double CUDA_use_flag_):
    classes(classes_), confidence_threshold(confidence_threshold_), IoU_threshold(IoU_threshold_), CUDA_use_flag(CUDA_use_flag_)
{
    if (std::regex_search(model_path_, std::regex ("[\u4e00-\u9fa5]")))
    {
        OutPut_Error_Log("[OnnxRuntimeYOLO]: please change your model path without Chinese characters.");
        return;
    }

    env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "Cimswxy");
    Ort::SessionOptions session_options;
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_options.SetLogSeverityLevel(2);
    session_options.SetIntraOpNumThreads(1);
    session_options.SetInterOpNumThreads(1);
    session_options.SetExecutionMode(ExecutionMode::ORT_PARALLEL);
    if (CUDA_use_flag)
    {
        OrtCUDAProviderOptions CUDA_pptions;
        CUDA_pptions.device_id = 0;
        session_options.AppendExecutionProvider_CUDA(CUDA_pptions);
    }

    session = new Ort::Session(*env, model_path_.c_str(), session_options);
    Ort::AllocatorWithDefaultOptions allocator;
    size_t num_input_nodes = session->GetInputCount();
    // std::cout << "Number of inputs: " << num_input_nodes << std::endl;
    for (size_t i = 0; i < num_input_nodes; i++)
    {
        auto input_name = session->GetInputNameAllocated(i, allocator);
        auto input_dims = session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();

        // std::cout << "Input " << i << " name: " << input_name.get() << std::endl;
        // std::cout << "Input shape: ";
        // for(auto dim : input_dims)
        //     std::cout << dim << " ";
        // std::cout << std::endl;

        inPut_nodenames.push_back(input_name.get());
        inPut_nodenames_char_ptr_vector.push_back(inPut_nodenames[i].data());
    }
    
    size_t num_output_nodes = session->GetOutputCount();
    // std::cout << "Number of outputs: " << num_output_nodes << std::endl;
    for (size_t i = 0; i < num_output_nodes; i++)
    {
        // 获取输出名称
        auto output_name = session->GetOutputNameAllocated(i, allocator);
        auto output_dims = session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();

        // std::cout << "Output " << i << " name: " << output_name.get() << std::endl;
        // std::cout << "Output shape: ";
        // for(auto dim : output_dims)
        //     std::cout << dim << " ";
        // std::cout << std::endl;

        output_nodenames.push_back(output_name.get());
        output_nodenames_char_ptr_vector.push_back(output_nodenames[i].data());
    }

    if (CUDA_use_flag)//开启CUDA加速需要先运行一下以下代码，把用到的资源内存拷贝一下，之后再运行就不需要拷贝了，会加快很多速度。
    {
        clock_t start = clock();
        cv::Mat Blob = cv::dnn::blobFromImage(cv::Mat (640, 640, CV_8UC3), 1.0/255.0, cv::Size(640, 640), cv::Scalar(0, 0, 0), false, false, CV_32F);
        std::vector<int64_t> Tensor_Shape = {1, 3, 640, 640};
        Ort::Value InPut_Tensor = Ort::Value::CreateTensor<float>(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU), (float*)Blob.data, Blob.total(), Tensor_Shape.data(), Tensor_Shape.size());
        auto OutPut_Tensors = session->Run(Ort::RunOptions(), inPut_nodenames_char_ptr_vector.data(), &InPut_Tensor, inPut_nodenames_char_ptr_vector.size(), output_nodenames_char_ptr_vector.data(), output_nodenames_char_ptr_vector.size());
        std::cout << "ONNX warm up time: " << (double)(clock() - start)/1000.0 << "ms" << std::endl;
    }
}
OnnxRuntimeYOLO::~OnnxRuntimeYOLO(){}

std::vector<YOLODetectResult> OnnxRuntimeYOLO::Detect(cv::Mat &rgb_image_)
{
    std::vector<YOLODetectResult> run_session_result;
    clock_t start = clock();
    double scalefactor = 0;
    switch (rgb_image_.depth())
    {
        case CV_8U:
        {
            scalefactor = 1.0/255.0;
            break;
        }
        case CV_16U:
        {
            scalefactor = 1.0/65535.0;
            break;
        }
    }
    cv::Mat blob = cv::dnn::blobFromImage(rgb_image_, scalefactor, cv::Size(rgb_image_.cols, rgb_image_.rows), cv::Scalar(0, 0, 0), false, false, CV_32F);
    std::vector<int64_t> tensor_shape = {1, 3, rgb_image_.cols, rgb_image_.rows};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU), (float*)blob.data, blob.total(), tensor_shape.data(), tensor_shape.size());
    auto output_tensors = session->Run(Ort::RunOptions(), inPut_nodenames_char_ptr_vector.data(), &input_tensor, inPut_nodenames_char_ptr_vector.size(), output_nodenames_char_ptr_vector.data(), output_nodenames_char_ptr_vector.size());
    /*
        输出结果是1x(4+class类)x8400，其中1代表1幅图，即1张图运行一次YOLO，获得1张图上的输出
        (4+class类)代表x、y、w、h、类别1的置信度、类别2的置信度，以此类推
        8400是8400个框，每个框都是疑似类别
    */
    std::vector<int64_t> output_dims = output_tensors.front().GetTypeInfo().GetTensorTypeAndShapeInfo().GetShape();
    cv::Mat raw_data = cv::Mat(output_dims[1], output_dims[2], CV_32F, output_tensors.front().GetTensorMutableData<float>());

    std::vector<int> total_class_ID;
    std::vector<float> total_confidence;
    std::vector<cv::Rect> total_box;
    double max_class_score;
    cv::Point corresponding_class_ID;
    for (int i = 0; i < output_dims[2]; i++)//遍历所有列，也就是所有可能的检测框
    {
        // 每一列的元素都是x、y、w、h、类别1置信度、类别2置信度这么个排列
        // 因此从元素4也就是第五个元素开始，凑成一列，求最大值，得到置信度最大的检测框对应的类别ID和置信度
        cv::minMaxLoc(raw_data.col(i).rowRange(cv::Range(4, raw_data.rows)), nullptr, &max_class_score, nullptr, &corresponding_class_ID);
        if (max_class_score > confidence_threshold)//如果最大置信度大于给定置信度阈值，就添加到队列里
        {
            total_confidence.push_back(max_class_score);
            total_class_ID.push_back(corresponding_class_ID.y);
            total_box.emplace_back(raw_data.at<float>(0,i) - raw_data.at<float>(2, i)/2, raw_data.at<float>(1,i) - raw_data.at<float>(3,i)/2, raw_data.at<float>(2,i), raw_data.at<float>(3,i));
        }
    }

    std::vector<int> NMS_result;
    cv::dnn::NMSBoxes(total_box, total_confidence, confidence_threshold, IoU_threshold, NMS_result);//把队列里的元素进行非极大值抑制Non-Maximum Suppression得到最可能的不重叠的检测框
    for (int i = 0; i < NMS_result.size(); ++i)
    {
        YOLODetectResult result = {total_class_ID[NMS_result[i]], total_confidence[NMS_result[i]], total_box[NMS_result[i]]};
        run_session_result.push_back(result);
    }
    // cv::RNG是OpenCV(Open Source Computer Vision Library)中的一个随机数生成器类(Random Number Generator)
    // 用于生成各种类型的随机数（如整数、浮点数、随机颜色等）。它在计算机视觉任务中常用于数据增强、随机颜色生成、噪声添加、随机采样等场景。
    // cv::RNG可以通过种子(seed)初始化，如果使用固定种子，则每次运行生成的随机数序列相同；如果使用动态种子（如当前时间），则每次运行结果不同。
    // rng.uniform(a, b)生成[a, b)范围内的整数或浮点数
    // rng.gaussian(sigma)生成高斯分布（正态分布）的随机数
    // rng.fill(mat, distType)用随机数填充矩阵（如 cv::RNG::UNIFORM 或 cv::RNG::NORMAL）

    // cv::Scalar 是 OpenCV 中用于存储 1~4 通道数值 的模板类，通常用于表示 像素值（BGR/RGB 颜色）、向量、标量数据。
    // 默认存储4个double类型的数值（未使用的通道默认为 0）：
    for (size_t i = 0; i < run_session_result.size(); i++)
    {
        cv::RNG rng(cv::getTickCount());
        cv::Scalar color(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
        cv::rectangle(rgb_image_, run_session_result[i].box, color, 3);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << classes[run_session_result[i].class_ID] << "(" << (run_session_result[i].confidence * 100) << "%)";
        cv::rectangle(rgb_image_, cv::Point(run_session_result[i].box.x - 5, run_session_result[i].box.y - 25), cv::Point(run_session_result[i].box.x + oss.str().length() * 14, run_session_result[i].box.y), color, cv::FILLED);
        cv::putText(rgb_image_, oss.str(), cv::Point(run_session_result[i].box.x, run_session_result[i].box.y - 5), cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 0, 0), 2);
    }
    // std::cout << "ONNX inference time: " << (double)(clock() - start)/1000.0 << "ms" << std::endl;
    return run_session_result;
}
