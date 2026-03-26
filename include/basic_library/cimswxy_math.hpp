/**
 * @file cimswxy_math.hpp
 * @brief 提供一些基本的数学库，包括弧度化简、旋转表示法互换、三次样条插值、五次多项式插值、直线插值、多段直线插值、圆弧插值、多段圆弧插值等。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
 * @copyright Copyright (c) 2025  西安交通大学 Cimswxy
*/
#ifndef CIMSWXY_MATH_HPP
#define CIMSWXY_MATH_HPP
#include <eigen3/Eigen/Eigen>

#define CALCULATION_PRICISION 1e-10
#define POSE_ERROR_ACCURACY 0.01
#define RADIAN_TO_ANGLE 57.295779513082320876798154814105
#define ANGLE_TO_RADIAN 0.01745329251994329576923690768489

/*
    位姿向量pose，用于描述一个坐标系相对于另一个坐标系的位姿关系，在本程序里该向量用std::vector<double>表示；
    前三个代表沿XYZ轴移动的位置，后面代表姿态变换，根据不同的旋转表示法决定。

    并且如果旋转表示法是欧拉角、固定角等，在本程序中pose可以少于6维，但必须按照XYZ移动、欧拉角转动次序的顺序来定义向量，中间缺少的维度手动补0。
    不然程序内无法知道一个含有2个元素的姿态向量，到底是指的沿XY移动，还是沿X、Z移动等等。
    例如若只想指定沿X轴移动，那么只需要pose[0]=x即可，后续的5维会在程序里自动补为0。
    若想指定沿X轴和Z轴移动，那么需要pose[0]=x；pose[1]=0（或当前y的值）;pose[2]=z;后续的3维会在程序里自动补为0。
    若想指定沿X轴移动，并且沿着y轴转动（假设旋转表示法是固定角XYZ），那么需要pose[0]=x；pose[1]=0（或当前y的值）；pose[2]=0（或当前z的值）；
    pose[3]=0（或当前rx的值）；pose[4]=ry;后续的维度会在程序里自动补为0。

    机械臂位姿指的是机械臂末端工具坐标系相对于世界坐标系的位姿表示。
*/



/**
 * @brief 旋转表示法的枚举类型。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
*/
enum class RotationRepresentationType
{
    fixed_angle_xyz
};
/**
 * @brief 把位姿向量转换为旋转矩阵。
 * @param rotation_representation_type_ 输入位姿向量表示旋转的类型，例如固定角XYZ、轴角、四元数等。
 * @param pose_ 由上一条决定的位姿向量，欧拉角、轴角等的单位都是弧度。
 * @return Eigen::Matrix4d 转换后的齐次位姿矩阵。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
*/
Eigen::Matrix4d Pose_To_Rotation_Matrix(RotationRepresentationType rotation_representation_type_, Eigen::VectorXd pose_);
/**
 * @brief 将homogeneous matrix转变为给定姿态表示方法的位姿向量。
 * @param  rotation_representation_type_ 旋转表示方法，例如固定角XYZ、轴角、四元数等。
 * @param  homogeneous_matrix_ 期望姿态对应的矩阵，4x4。
 * @return std::vector<double> 返回由参数指定的旋转表示法所表达的homogeneous_matrix对应的位姿向量，前三位为X、Y、Z，后面是旋转表示法所对应的姿态。
    例如若旋转表示法是固定角XYZ，则姿态向量共有6位，后三位是RX、RY、RZ，单位都是弧度。
    若是四元数，则姿态向量共有7位。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
*/
Eigen::VectorXd Rotation_Matrix_To_Pose(RotationRepresentationType rotation_representation_type_, Eigen::Matrix4d homogeneous_matrix_);
/**
 * @brief 将目标弧度转换为距离当前弧度最近且不超出给定上下限的弧度，适用于三角函数等单圈周期性场合（即theta+2π和theta产生的实际效果一样的场合）。
 * 例如当前弧度为0，期望弧度3π，上下限是±2π，从而距离当前弧度最近的期望弧度应该是π。
 * @param upper_limit_ 弧度上限
 * @param lower_limit_ 弧度下限
 * @param target_angle_ 期望弧度
 * @param current_angle_ 当前弧度
 * @return true 如果找到这个弧度，则返回true，并把target_theta赋值为找到的弧度。
 * @return false 如果找不到则返回false，同时不改变target_angle的值。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
*/
bool Wrap_Radian(double upper_limit_, double lower_limit_, double *target_angle_, double current_angle_);



/**
 * @brief 5次多项式参数方程插值，注意，只有在参数为delta的整数倍时，才可确保规划结果在参数终点时达到dependent_variable_end_点。
 * @param independent_variable_start_ 参数起点，单位任意。
 * @param independent_variable_end_ 参数重点，单位同independent_variable_start_。
 * @param dependent_variable_start_ 因变量起点，单位任意。
 * @param dependent_variable_end_ 因变量终点，单位同dependent_variable_start_。
 * @param delta_ 参数递增量，单位同independent_variable_start_。
 * @param first_derivative_limit_ 一阶导数限制，即规划结果的一阶导数值不应超过该参数，若超过则报错并且返回的规划结果是空的。
 * @param second_derivative_limit_ 二阶导数限制，即规划结果的二阶导数值不应超过该参数，若超过则报错并且返回的规划结果是空的。
 * @param dot_dependent_variable_start_ 参数为independent_variable_start_时因变量的1阶导数值，默认为零。
 * @param dot_dependent_variable_end_ 参数为independent_variable_end_时因变量的1阶导数值，默认为零。
 * @param ddot_dependent_variable_start_ 参数为independent_variable_start_时因变量的2阶导数值，默认为零。
 * @param ddot_dependent_variable_end_ 参数为independent_variable_end_时因变量的2阶导数值，默认为零。
 * @return Eigen::VectorXd 
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-23
*/
Eigen::VectorXd Quintic_Polynomial(double independent_variable_start_, double independent_variable_end_, double dependent_variable_start_, double dependent_variable_end_, double delta_,
    double first_derivative_limit_ = std::numeric_limits<double>::max(), double second_derivative_limit_ = std::numeric_limits<double>::max(),
    double dot_dependent_variable_start_ = 0, double dot_dependent_variable_end_ = 0, double ddot_dependent_variable_start_ = 0, double ddot_dependent_variable_end_ = 0);

/**
 * @brief 三次样条曲线边界条件。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-04
*/
enum class CubicSplineBoundaryCondition
{
    quintic_polynomial,
    first_derivative,
    second_derivative
};
/**
 * @brief 3次样条参数方程插补，必须得有三组点以上，不然会报错。因为本来三次样条曲线就要有中间点，如果只有两组点就成了点到点的五次多项式了。
 * 注意，只有在t[]为delta的整数倍时，才可确保在t[]达到u[]所给定的期望位置。否则为了轨迹不出现突变，程序内部会强行修改t（延长或缩短），以使t[]为delta的整数倍。
 * @param independent_variable_ 参数，单位任意。要求t[0]必须≥0（即t[0]不一定从0开始），t[i+1]必须≥t[i]。
 * @param dependent_variable_ 因变量，单位任意。在每一t[]时规划结果一定是u[]，例如t[0]对应的规划结果一定是u[0]，这也就是起始位置；参数t为t[1]时规划结果即为u[1]，以此类推。
 * @param delta 参数递增量，单位任意。
 * @param first_derivative_limit 一阶导数限制，即三次样条最终规划结果在区间范围内的的一阶导数值不应超过该参数，若超过则报错并且空容器。
 * @param second_derivative_limit 二阶导数限制，即三次样条最终规划结果在区间范围内的的二阶导数值不应超过该参数，若超过则报错并且空容器。
 * @param boundary_condition 边界条件，=0时为五次多项式替代两侧三次样条，=1时为已知一阶导数值，=2时为已知二阶导数值。
 * @param derivative_a 上述边界条件中的区间端点导数值，若边界条件=0,则该参数为区间左端点a的一阶导数值，以此类推。
 * @param derivative_b 上述边界条件中的区间端点导数值，若边界条件=0,则该参数为区间右端点b的一阶导数值，以此类推。
 * @return std::vector<double> 返回从independent_variable_[0]开始，每增加自变量递增量时，所对应的三次样条曲线值。最终构成一个std::vector<double>容器。
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-01
*/
Eigen::VectorXd Cubic_Spline(Eigen::VectorXd independent_variable_, Eigen::VectorXd dependent_variable_, double delta_,
    double first_derivative_limit_ = std::numeric_limits<double>::max(), double second_derivative_limit_ = std::numeric_limits<double>::max(),
    CubicSplineBoundaryCondition cubic_spline_boundary_condition_ = CubicSplineBoundaryCondition::quintic_polynomial, double derivative_a_ = 0, double derivative_b_ = 0);
/**
 * @brief 线性方程插补函数，必须得有4组点以上，不然会报错。第一个是当前点，第二个是直线起点，第三个是直线终点，第四个是结束点。保证在第二和第三之间是直线。
 * @param independent_variable_ 参数，单位任意。
 * @param dependent_variable_ 
 * @param delta_ 参数递增量，单位任意。
 * @param first_derivative_limit_ 
 * @param second_derivative_limit_ 
 * @return Eigen::VectorXd 
 * @author Cimswxy (Cimswxy@gmail.com)
 * @date 2025-11-23
*/
Eigen::VectorXd Straight_Line(Eigen::VectorXd independent_variable_, Eigen::VectorXd dependent_variable_,
    double delta_, double first_derivative_limit_ = std::numeric_limits<double>::max(),
    double second_derivative_limit_ = std::numeric_limits<double>::max());
    
// /*
//     @brief 圆弧插补，起始段为当前位置通过五次多项式平滑到圆弧起点，终止段为圆弧终点通过五次多项式平滑到给定位置。
//     @param x0，自变量当前点，单位任意。
//     @param xs，自变量圆弧起点，单位同x0。
//     @param xe，自变量圆弧终点，单位同x0。
//     @param x1，自变量结束点，单位同x0。
//     @param y0，因变量当前点，单位任意。
//     @param ys，因变量圆弧起点，单位同y0。
//     @param ye，因变量圆弧终点，单位同y0。
//     @param y1，因变量圆弧点，单位同y0。
//     @param delta，自变量递增量，单位任意。
//     @param derivative_limit 规划结果的导数限制，即最终规划结果在起终点范围内的的一阶导数值不应超过该参数，若超过则报错并且返回空容器。
//     @return 返回从x = x0时刻开始，x每增加自变量递增量时，所对应的y。最终构成一个VectorXd容器。
// */
// Eigen::VectorXd Circle(double tb, double t, double u0, double u1, double o, double r, double theta, double vector_u,
//     double vector_v, double delta, double first_derivative_limit = INFINITY, double second_derivative_limit = INFINITY);

// Eigen::VectorXd MultiCircle(std::vector<double> tb, std::vector<double> t, double u0, double u1, Eigen::VectorXd o, 
//     std::vector<double> r, std::vector<double> theta, Eigen::VectorXd vector_u, Eigen::VectorXd vector_v,
//     double delta, double first_derivative_limit = INFINITY, double second_derivative_limit = INFINITY);
#endif