#include <thread>
#include <chrono>
#include <numbers>
#include <iostream>

#include "debug.hpp"
#include "cimswxy_math.hpp"

//函数必须用bool返回是否wrap成功，true成功，false失败。因为失败时目标值会被赋值为当前值，而若目标值本来就是当前值，那么就无从知道是否wrap成功。
bool Wrap_Radian(double upper_limit_, double lower_limit_, double *target_angle_, double current_angle_)
{
    if(((*target_angle_) != 0.0) && (!std::isnormal(*target_angle_)))
    {
        OutPut_Error_Log("Cimswxy_Math: Abnormal target angle: " + std::to_string(*target_angle_));
        return false;
    }

    if(upper_limit_ <= lower_limit_)
    {
        OutPut_Error_Log("Cimswxy_Math: Upper_limit: " + std::to_string(upper_limit_) + " is low than lower_limit: " + std::to_string(lower_limit_));
        return false;
    }

    while((*target_angle_) > upper_limit_)
        (*target_angle_) -= 2*std::numbers::pi;
    while((*target_angle_) < lower_limit_)
        (*target_angle_) += 2*std::numbers::pi;

    if(((*target_angle_) > upper_limit_) || ((*target_angle_) < lower_limit_))
    {
        // OutPut_Error_Log("Cimswxy_Math: Target angle: " + std::to_string(*target_angle_) + " is out of upper_limit: " + std::to_string(upper_limit_) + ", lower_limit: " + std::to_string(lower_limit_));
        return false;
    }
    
    //能运行到这的肯定是在上下限内的正常数据。
    double temp = (*target_angle_), norm = fabs((*target_angle_) - current_angle_);//此时刻期望弧度和目标弧度的之间的距离。

    while(temp > current_angle_)//如果期望弧度大于当前弧度
    {
        temp -= 2*std::numbers::pi;
        if (temp < lower_limit_)//反转一圈后超出下限。
            break;
        if(fabs(temp - current_angle_) < norm)//不超出下限，如果距离小于最开始的距离，则返回该弧度。
        {
            (*target_angle_) = temp;
            norm = fabs((*target_angle_) - current_angle_);
        }
    }

    while(temp < current_angle_)//如果期望弧度小于当前弧度
    {
        temp += 2*std::numbers::pi;
        if (temp > upper_limit_)//正转一圈后还不超出上限。
            break;
        if(fabs(temp - current_angle_) < norm)//如果距离小于最开始的距离，则返回该弧度。
        {
            (*target_angle_) = temp;
            norm = fabs((*target_angle_) - current_angle_);
        }
    }
    //如果正着试、反着试后都不满足（此时target_theta没有被改变），那么此时在这里就返回最初的target_theta。
    return true;
}
Eigen::Matrix4d Pose_To_Rotation_Matrix(RotationRepresentationType rotation_representation_type_, Eigen::VectorXd p_)
{
    Eigen::Matrix4d rotation_matrix;
    switch (rotation_representation_type_)
    {
        case RotationRepresentationType::fixed_angle_xyz:
        {
            if (p_.size() > 6)
            {
                OutPut_Error_Log("Cimswxy_Math: Pose vector is more than 6 elements.");
                return rotation_matrix;
            }
            else if (p_.size() < 6)
            {
                p_.resize(6);
                for (uint8_t i = p_.size(); i < 6; i++)
                    p_[i] = 0;
            }

            rotation_matrix <<
            cos(p_[5])*cos(p_[4]), cos(p_[5])*sin(p_[4])*sin(p_[3]) - sin(p_[5])*cos(p_[3]), cos(p_[5])*sin(p_[4])*cos(p_[3]) + sin(p_[5])*sin(p_[3]), p_[0],
            sin(p_[5])*cos(p_[4]), sin(p_[5])*sin(p_[4])*sin(p_[3]) + cos(p_[5])*cos(p_[3]), sin(p_[5])*sin(p_[4])*cos(p_[3]) - cos(p_[5])*sin(p_[3]), p_[1],
            -sin(p_[4]),           cos(p_[4])*sin(p_[3]),                                    cos(p_[4])*cos(p_[3]),                                    p_[2],
            0,0,0,1;
            break;
        }
    }
    return rotation_matrix;
}
Eigen::VectorXd Rotation_Matrix_To_Pose(RotationRepresentationType rotation_representation_type_, Eigen::Matrix4d h_m_)
{
    Eigen::VectorXd pose = Eigen::VectorXd::Zero(6);
    switch (rotation_representation_type_)
    {
        case RotationRepresentationType::fixed_angle_xyz:
        {
            for (uint8_t i = 0; i < 3; i++)//前三位是位置，不管有没有姿态的改变，齐次矩阵一定是4x4的，只不过其中的旋转矩阵可能是单位矩阵而已。
                pose[i] = h_m_(i,3);

            pose[4] = atan2(-h_m_(2,0), sqrt(h_m_(0,0)*h_m_(0,0) + h_m_(1,0)*h_m_(1,0)));//new_pose[4] = kPi - new_pose[4];
            if (sin(pose[4]) == 1)//beta = 90
            {
                pose[3] = atan2(h_m_(0,1), h_m_(1,1));
                pose[5] = 0;
            }
            else if (sin(pose[4]) == -1)///beta = -90
            {
                pose[3] = -atan2(h_m_(0,1), h_m_(1,1));
                pose[5] = 0;
            }
            else
            {
                pose[3] = atan2(h_m_(2,1), h_m_(2,2));//new_pose[3] = new_pose[3] - kPi;
                pose[5] = atan2(h_m_(1,0), h_m_(0,0));//new_pose[5] = new_pose[5] + kPi;
            }
        }
    }
    return pose;
}

Eigen::VectorXd Quintic_Polynomial(double i_v_s_, double i_v_e_, double d_v_s_, double d_v_e_, double delta_, double f_d_l_, double s_d_l_, double d_d_v_s_, double d_d_v_e_, double dd_d_v_s_, double dd_d_v_e_)
{
    Eigen::VectorXd error;
    if (i_v_s_ >= i_v_e_)
    {
        OutPut_Error_Log("Cimswxy_Math—Quintic_Polynomial: The independent_variable_start_: " + std::to_string(i_v_s_) + " >= independent_variable_end_: " + std::to_string(i_v_e_));
        return error;
    }
    
    uint64_t length = std::round((i_v_e_ - i_v_s_)/delta_) + 1;//插补结果VectorXd向量长度，包括了起点时的插补结果，因此需要+1。
    i_v_e_ = i_v_s_ + (double)(length - 1)*delta_;//将时间重新圆整为递增量的整数倍。
    
    Eigen::Matrix<double,6,6> A;
    A << 
        1, i_v_s_,   std::pow(i_v_s_,2),   std::pow(i_v_s_,3),   std::pow(i_v_s_,4),    std::pow(i_v_s_,5),
        1, i_v_e_,   std::pow(i_v_e_,2),   std::pow(i_v_e_,3),   std::pow(i_v_e_,4),    std::pow(i_v_e_,5),
        0,      1,             2*i_v_s_, 3*std::pow(i_v_s_,2), 4*std::pow(i_v_s_,3),  5*std::pow(i_v_s_,4),
        0,      1,             2*i_v_e_, 3*std::pow(i_v_e_,2), 4*std::pow(i_v_e_,3),  5*std::pow(i_v_e_,4),
        0,      0,                    2,           6*i_v_s_,  12*std::pow(i_v_s_,2), 20*std::pow(i_v_s_,3),
        0,      0,                    2,           6*i_v_e_,  12*std::pow(i_v_e_,2), 20*std::pow(i_v_e_,3);
    Eigen::Matrix<double,6,1> y = {d_v_s_, d_v_e_, d_d_v_s_, d_d_v_e_, dd_d_v_s_, dd_d_v_e_};
    Eigen::Matrix<double,6,1> a = A.inverse() * y;

    double delta_t = 0, dotu, ddotu;
    Eigen::VectorXd result = Eigen::VectorXd::Zero(length);
    for (uint64_t i = 0; i < length; i++)
    {
        delta_t = i_v_s_ + i * delta_;
        dotu = a[1] + 2*a[2]*delta_t + 3*a[3]*delta_t*delta_t + 4*a[4]*delta_t*delta_t*delta_t + 5*a[5]*delta_t*delta_t*delta_t*delta_t;
        ddotu = 2*a[2] + 6*a[3]*delta_t + 12*a[4]*delta_t*delta_t + 20*a[5]*delta_t*delta_t*delta_t;

        if (abs(dotu) > f_d_l_)
        {
            OutPut_Error_Log("Cimswxy_Math—Quintic_Polynomial: The interval between the given independent variable: [" + std::to_string(i_v_s_) + ", " + std::to_string(i_v_e_) + " is too small, so when independent variable = " + std::to_string(delta_t) + " the first derivative: " + std::to_string(dotu) + " is out of the limit: " + std::to_string(f_d_l_));
            return error;
        }
        else if (abs(ddotu) > s_d_l_)
        {
            OutPut_Error_Log("Cimswxy_Math—Quintic_Polynomial: The interval between the given independent variable: [" + std::to_string(i_v_s_) + ", " + std::to_string(i_v_e_) + " is too small, so when independent variable = " + std::to_string(delta_t) + " the second derivative: " + std::to_string(ddotu) + " is out of the limit:  " + std::to_string(s_d_l_));
            return error;
        }
        else
            result[i] = a[0] + a[1]*delta_t + a[2]*delta_t*delta_t + a[3]*delta_t*delta_t*delta_t + a[4]*delta_t*delta_t*delta_t*delta_t + a[5]*delta_t*delta_t*delta_t*delta_t*delta_t;
    }
    return result;
}
Eigen::VectorXd Cubic_Spline(Eigen::VectorXd i_v_, Eigen::VectorXd d_v_, double delta_, double f_d_l_, double s_d_l_, CubicSplineBoundaryCondition c_s_b_c_, double d_a_, double d_b_)
{
    Eigen::VectorXd error;
    if (i_v_.size() != d_v_.size())
    {
        OutPut_Error_Log("Cimswxy_Math—Cubic_Spline: The size of independent_variable_ is not equal to the size of dependent_variable_.");
        return error;
    }
    else if (i_v_.size() < 3)
    {
        OutPut_Error_Log("Cimswxy_Math—Cubic_Spline: Given point is less than 3. ");
        return error;
    }
    for (size_t i = 0; i < i_v_.size()-1; i++)
    {
        if (i_v_[i+1] <= i_v_[i])
        {
            OutPut_Error_Log("Cimswxy_Math—Cubic_Spline: The independent_variable_ " + std::to_string(int(i+1)) +" : " + std::to_string(i_v_[i+1]) + " <= independent_variable_ " + std::to_string(int(i)) +" : " + std::to_string(i_v_[i]));
            return error;
        }
        else
        {
            i_v_[i+1] = i_v_[i] + (double)(std::round((i_v_[i+1]-i_v_[i])/delta_))*delta_;//将自变量重新圆整为递增量的整数倍。
        }
    }
    uint64_t n = i_v_.size() - 1, total_length = 0, loop_start = 0, loop_end = 0;//t0 -> tn共n+1个，从而n = t_size()-1
    Eigen::VectorXd h = Eigen::VectorXd::Zero(n+1);//hi = ti - ti-1。从而h共n+1个。但循环要从1开始，至n结束。
    Eigen::VectorXd d = Eigen::VectorXd::Zero(n+1);//d0-dn共n+1个。但循环要从1开始，至n-1结束。d0在边界条件2中按公式赋值。
    Eigen::VectorXd m = Eigen::VectorXd::Zero(n+1);//m0-mn共n+1个，按照不同边界条件求解。
    Eigen::VectorXd mu = Eigen::VectorXd::Zero(n+1);//同上
    Eigen::VectorXd lambda = Eigen::VectorXd::Zero(n+1);//同上
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Identity(n+1, n+1)*2;

    for (uint64_t i = 1; i < n+1; i++)
        h(i) = i_v_[i] - i_v_[i-1];
    for (uint64_t i = 1; i < n; i++)
        d(i) = 6*(((d_v_[i+1] - d_v_[i])/h(i+1)) - ((d_v_[i] - d_v_[i-1])/h(i)))/(h(i) + h(i+1));
    for (uint64_t i = 0; i < n; i++)
    {
        mu(i) = h(i)/(h(i) + h(i+1));
        lambda(i) = 1 - mu(i);
    }

    double delta_t, dotSt, ddotSt;
    Eigen::VectorXd result_start, result_end;

    if (c_s_b_c_ == CubicSplineBoundaryCondition::quintic_polynomial)
    {
        loop_start = 2;
        loop_end = n;

        if (n > 2)
        {
            matrix.block(1,1,n-1,n-1).diagonal(1) = lambda.segment(1,n-2);
            matrix.block(1,1,n-1,n-1).diagonal(-1) = mu.segment(2,n-2);
            if (abs(matrix.block(1,1,n-1,n-1).determinant()) == 0)
            {
                OutPut_Error_Log((std::ostringstream() << "Cimswxy_Math—Cubic_Spline: The matrix: " << matrix.block(1,1,n-1,n-1) << "\n is in singularity, can't be inversed. ").str());
                return error;
            }
            else
                m.segment(1, n-1) = matrix.block(1,1,n-1,n-1).inverse()*d.segment(1,n-1);
        }
        else
            m(1) = (d(1) - mu(1)*m(0) - lambda(1)*m(2))/2;

        dotSt = (std::pow(i_v_[1] - i_v_[0], 2)*m(1)/(2.0*h(1))) + ((d_v_[1] - d_v_[0])/h(1)) - ((m(1) - m(0))*h(1)/6.0);
        result_start = Quintic_Polynomial(i_v_[0], i_v_[1], d_v_[0], d_v_[1], delta_, f_d_l_, s_d_l_, 0, dotSt, 0, m(1));
        if (result_start.size() == 0)
        {
            OutPut_Error_Log("Cimswxy_Math—Cubic_Spline: The quintic polynomial is null, independent_variable_start = " + std::to_string(i_v_[0]) + ", independent_variable_end = " + std::to_string(i_v_[1]) + ", dependent_variable_start =" + std::to_string(d_v_[0]) + ", dependent_variable_end = " + std::to_string(d_v_[1]));
            return error;
        }
        
        dotSt = -(std::pow(i_v_[n] - i_v_[n-1], 2)*m(n-1)/(2.0*h(n))) + ((d_v_[n] - d_v_[n-1])/h(n)) - ((m(n) - m(n-1))*h(n)/6.0);
        result_end = Quintic_Polynomial(i_v_[n-1], i_v_[n], d_v_[n-1], d_v_[n], delta_, f_d_l_, s_d_l_, dotSt, 0, m(n-1), 0);
        if (result_end.size() == 0)
        {
            OutPut_Error_Log("Cimswxy_Math—Cubic_Spline: The quintic polynomial is null, independent_variable_start = " + std::to_string(i_v_[n-1]) + ", independent_variable_end = " + std::to_string(i_v_[n]) + ", dependent_variable_start =" + std::to_string(d_v_[n-1]) + ", dependent_variable_end = " + std::to_string(d_v_[n]));
            return error;
        }
    }
    else if (c_s_b_c_ == CubicSplineBoundaryCondition::first_derivative)
    {
        loop_start = 1;
        loop_end = n+1;

        m(0) = d_a_;
        m(n) = d_b_;
        d(1) -= mu(1)*m(0);
        d(n-1) -= lambda(n-1)*m(n);
        if (n > 2)
        {
            matrix.block(1,1,n-1,n-1).diagonal(1) = lambda.segment(1,n-2);
            matrix.block(1,1,n-1,n-1).diagonal(-1) = mu.segment(2,n-2);
            if (abs(matrix.block(1,1,n-1,n-1).determinant()) == 0)
            {
                OutPut_Error_Log((std::ostringstream() << "Cimswxy_Math—Cubic_Spline: The matrix: " << matrix.block(1,1,n-1,n-1) << "\n is singularity, can't be inversed.").str());
                return error;
            }
            else
                m.segment(1, n-1) = matrix.block(1,1,n-1,n-1).inverse()*d.segment(1,n-1);
        }
        else
            m(1) = (d(1) - mu(1)*m(0) - lambda(1)*m(2))/2;
    }
    else if (c_s_b_c_ == CubicSplineBoundaryCondition::second_derivative)
    {
        loop_start = 1;
        loop_end = n+1;
        
        mu(n) = 1;
        d(0) = 6*(((d_v_[1] - d_v_[0])/h(1)) - d_a_)/h(1);
        d(n) = 6*(d_b_ - ((d_v_[n] - d_v_[n-1])/h(n)))/h(n);
        matrix.diagonal(1) = lambda.segment(0,n);
        matrix.diagonal(-1) = mu.segment(1,n);
        if (abs(matrix.determinant()) == 0)
        {
            OutPut_Error_Log((std::ostringstream() << "Cimswxy_Math—Cubic_Spline: The matrix: " << matrix << "\n is singularity, can't be inversed.").str());
            return error;
        }
        else
            m = matrix.inverse()*d;
    }

    for (uint64_t i = loop_start; i < loop_end; i++)//计算所有三次样条角度的长度。
        total_length += std::round((i_v_[i] - i_v_[i-1])/delta_);
    Eigen::VectorXd result_middle = Eigen::VectorXd::Zero(total_length + 1);
    total_length = 0;//之后归零，在下述循环中逐次增加，便于给VectorXd赋值，确定是第几个元素。
    for (uint64_t i = loop_start; i < loop_end; i++)
    {
        for (uint64_t j = 0; j < std::round(abs(i_v_[i] - i_v_[i-1])/delta_); j++)
        {
            delta_t = i_v_[i-1] + j*delta_;
            ddotSt = ((i_v_[i] - delta_t)*m(i-1) + (delta_t - i_v_[i-1])*m(i))/h(i);
            dotSt = (((std::pow(delta_t - i_v_[i-1], 2)*m(i)) - (std::pow(i_v_[i] - delta_t, 2)*m(i-1)))/(2.0*h(i)))
                    + ((d_v_[i] - d_v_[i-1])/h(i)) - ((m(i) - m(i-1))*h(i)/6.0);
            if (abs(ddotSt) > s_d_l_)
            {
                OutPut_Error_Log("Cimswxy_Math—Cubic_Spline: Too short given time, the second derivative: " + std::to_string(ddotSt) + " is out of the limit. ");
                return error;
            }
            else if (abs(dotSt) > f_d_l_)
            {
                OutPut_Error_Log("Cimswxy_Math—Cubic_Spline: Too short given time, the first derivative: " + std::to_string(dotSt) + " is out of the limit. ");
                return error;
            }
            else
                result_middle[total_length++] = (((std::pow(i_v_[i] - delta_t, 3)*m(i-1)) + (std::pow(delta_t - i_v_[i-1], 3)*m(i)))/(6.0*h(i))) + ((d_v_[i-1] - (h(i)*h(i)*m(i-1)/6.0))*(i_v_[i] - delta_t)/h(i)) + ((d_v_[i] - (h(i)*h(i)*m(i)/6.0))*(delta_t - i_v_[i-1])/h(i));
        }
    }
    result_middle[result_middle.size()-1] = ((std::pow(i_v_[loop_end-1] - i_v_[loop_end-2], 3)*m(loop_end-1)/(6.0*h(loop_end-1)))
        +((d_v_[loop_end-1] - (h(loop_end-1)*h(loop_end-1)*m(loop_end-1)/6.0))*(i_v_[loop_end-1] - i_v_[loop_end-2])/h(loop_end-1)));
    // 上述嵌套for循环外层是每组点，内层是每组点内的delta_t递增。从而计算结果是delta_t从t[0]到t[n]的所有对应的u。
    // 而每组点都能等于两侧端点，因此内层选择的是等于左端点，不等于右端点（每个区间的右侧），从而保证了不至于出现每个区间端点值重复。
    // 也即内层循环选择的是j=0，j<single_length;但最后一个区间的右端点值是整段三次样条曲线的末尾，必须要有，因此在这里加上这一个点。从而最开始ut_middle的大小为total_length+1。
    Eigen::VectorXd result = Eigen::VectorXd::Zero((result_start.size() ? result_start.size()-1 : 0) + result_middle.size() + (result_start.size() ? result_end.size()-1 : 0));
    result << result_start.head(result_start.size() ? result_start.size()-1 : 0), result_middle, result_end.tail(result_end.size() ? result_end.size()-1 : 0);

    return result;
}
Eigen::VectorXd Straight_Line(Eigen::VectorXd i_v_, Eigen::VectorXd d_v_, double delta_, double f_d_l_, double s_d_l_)
{
    Eigen::VectorXd error;
    if (i_v_.size() < 4)
    {
        OutPut_Error_Log("Cimswxy_Math—Straight_Line: Given independent_variable_ number: " + std::to_string(i_v_.size()) + " is less than 4.");
        return error;
    }
    else if (i_v_.size() != d_v_.size())
    {
        OutPut_Error_Log("Cimswxy_Math—Straight_Line: The size of independent_variable_: " + std::to_string(i_v_.size()) + " is not equal to the size of dependent_variable_: " + std::to_string(d_v_.size()));
        return error;
    }
    else if (i_v_.size()%2 != 0)
    {
        OutPut_Error_Log("Cimswxy_Math—Straight_Line: The size of independent_variable_: " + std::to_string(i_v_.size()) + " can not combine to straight line");
        return error;
    }
    
    for (size_t i = 0; i < i_v_.size()-1; i++)
    {
        if (i_v_[i+1] <= i_v_[i])
        {
            OutPut_Error_Log("Cimswxy_Math—Straight_Line: The independent_variable_ " + std::to_string(int(i+1)) +" : " + std::to_string(i_v_[i+1]) + " <= independent_variable_ " + std::to_string(int(i)) +" : " + std::to_string(i_v_[i]));
            return error;
        }
        else
        {
            i_v_[i+1] = i_v_[i] + (double)(std::round((i_v_[i+1]-i_v_[i])/delta_))*delta_;//将自变量重新圆整为递增量的整数倍。
        }
    }

    size_t straiglt_line_number = (i_v_.size()-2)/2;
    std::vector<double> first_derivative(straiglt_line_number);
    std::vector<size_t> length(straiglt_line_number);
    for (size_t i = 0; i < straiglt_line_number; i++)
    {
        first_derivative[i] = (d_v_[i*2+2]-d_v_[i*2+1])/(i_v_[i*2+2]-i_v_[i*2+1]);
        if (abs(first_derivative[i]) >= f_d_l_)
        {
            OutPut_Error_Log("Cimswxy_Math—Straight_Line: The abs_first_derivative " + std::to_string(int(i)) + ": " + std::to_string(abs(first_derivative[i])) + " > first_derivative_limit: " + std::to_string(f_d_l_));
            return error;
        }
        else
        {
            length[i] = std::round((i_v_[i*2+2]-i_v_[i*2+1])/delta_)-1;//直线段掐头去尾，缺少的两个元素在相应的五次多项式插补里。从而原本这里应该是+1，掐头去尾两个元素之后就是-1。
        }
    }

    Eigen::VectorXd result_start = Quintic_Polynomial(i_v_[0], i_v_[1], d_v_[0], d_v_[1], delta_, f_d_l_, s_d_l_, 0, first_derivative[0]);
    Eigen::VectorXd result_end = Quintic_Polynomial(i_v_[i_v_.size()-2], i_v_[i_v_.size()-1], d_v_[d_v_.size()-2], d_v_[d_v_.size()-1], delta_, f_d_l_, s_d_l_, first_derivative.back());

    std::vector<Eigen::VectorXd> result_straight_line(straiglt_line_number), result_transition(straiglt_line_number-1);
    for (size_t i = 0; i < straiglt_line_number; i++)
    {
        double delta_t = 0;
        result_straight_line[i].resize(length[i]);
        for (size_t j = 1; j <= length[i]; j++)
        {
            delta_t = j * delta_;
            result_straight_line[i][j-1] = d_v_[i*2+1] + delta_t*first_derivative[i];
        }
    }
    for (size_t i = 0; i < result_transition.size(); i++)
    {
        result_transition[i] = Quintic_Polynomial(i_v_[i*2+2], i_v_[i*2+3], d_v_[i*2+2], d_v_[i*2+3], delta_, f_d_l_, s_d_l_, first_derivative[i], first_derivative[i+1]);
    }
    
    size_t total_length = 0;
    for (const auto& vecor : result_straight_line)
        total_length += vecor.size();
    for (const auto& vecor : result_transition)
        total_length += vecor.size();
    Eigen::VectorXd result(total_length + result_start.size() + result_end.size());

    size_t current_pos = 0;
    result.segment(current_pos, result_start.size()) = result_start;
    current_pos += result_start.size();
    for (size_t i = 0; i < straiglt_line_number; i++)
    {
        result.segment(current_pos, result_straight_line[i].size()) = result_straight_line[i];
        current_pos += result_straight_line[i].size();
        if (i < straiglt_line_number - 1)
        {
            result.segment(current_pos, result_transition[i].size()) = result_transition[i];
            current_pos += result_transition[i].size();
        }
    }
    result.segment(current_pos, result_end.size()) = result_end;

    return result;
}
// Eigen::VectorXd Circle(double tb, double t, double u0, double u1, double o, double r, double theta, double vector_u, double vector_v, double delta, double first_derivative_limit, double second_derivative_limit)
// {
//     Eigen::VectorXd error_ut;
//     if ((tb < CALCULATION_PRICISION) || (t <= CALCULATION_PRICISION))
//     {
//         OutPut_Error_Log("Cimswxy_Math: Given wrong params, tb < 0 or t < 0 ");
//         return error_ut;
//     }

//     tb = std::ceil(tb/delta)*delta;
//     t = std::ceil(t/delta)*delta;

//     if (fabs(r*vector_v*theta/t) > first_derivative_limit)
//     {
//         OutPut_Error_Log("Cimswxy_Math: Too short given time, the second derivative: " + std::to_string(r*vector_v*theta/t) + " is out of the limit. " );
//         return error_ut;
//     }

//     Eigen::VectorXd ut_start, ut_middle((uint64_t)std::ceil(t/delta)), ut_end;
//     ut_start = QuinticPolynomial(tb,u0, o + r*vector_u, delta,first_derivative_limit,second_derivative_limit,0, r*vector_v*theta/t);
//     ut_end = QuinticPolynomial(tb, o + r*vector_u*cos(theta) + r*vector_v*sin(theta),u1,delta,first_derivative_limit,second_derivative_limit, (vector_v*cos(theta) - vector_u*sin(theta))*r*theta/t,0);
    
//     for (int64_t i = 0; i < ut_middle.size(); i++)//圆弧段
//         ut_middle(i) = o + r*cos(i*delta*theta/t)*vector_u + r*sin(i*delta*theta/t)*vector_v;

//     Eigen::VectorXd ut(ut_start.size() + ut_middle.size() + ut_end.size() - 1);
//     ut << ut_start, ut_middle.segment(1, ut_middle.size() - 1), ut_end;

//     return ut;
// }
// Eigen::VectorXd MultiCircle(std::vector<double> tb, std::vector<double> t, double u0, double u1, Eigen::VectorXd o, std::vector<double> r, std::vector<double> theta, Eigen::VectorXd vector_u, Eigen::VectorXd vector_v, double delta, double first_derivative_limit, double second_derivative_limit)
// {
//     Eigen::VectorXd error_ut;
//     uint64_t n = tb.size(); 
//     if (n < 2)
//     {
//         OutPut_Error_Log("Cimswxy_Math: Given wrong params, the size of tb, t, us, te is less than 2");
//         return error_ut;
//     }
    
//     if ((n != t.size()) || ((int64_t)n != o.size()) || (n != r.size()) || (n != theta.size()) || ((int64_t)n != vector_u.size()) || ((int64_t)n != vector_v.size()))
//     {
//         OutPut_Error_Log("Cimswxy_Math: Given wrong params, the size of tb, t, o, r, theta, vector_u, vector_v is unequal");
//         return error_ut;
//     }
    
//     for (uint64_t i = 0; i < n; i++)
//     {
//         if ((tb[i] < CALCULATION_PRICISION) || (t[i] < CALCULATION_PRICISION))
//         {
//             OutPut_Error_Log("Cimswxy_Math: Given wrong params, tb < 0 or t < 0");
//             return error_ut;
//         }
//         tb[i] = std::ceil(tb[i]/delta)*delta;
//         t[i] = std::ceil(t[i]/delta)*delta;
//     }

//     Eigen::VectorXd ut_start = QuinticPolynomial(tb[0], u0, o[0]+r[0]*vector_u[0], delta,first_derivative_limit,second_derivative_limit, 0, r[0]*vector_v[0]*theta[0]/t[0]);
//     Eigen::VectorXd ut_end = QuinticPolynomial(tb[n-1], o[n-1]+r[n-1]*vector_u[n-1]*cos(theta[n-1])+r[n-1]*vector_v[n-1]*sin(theta[n-1]), u1, delta, first_derivative_limit,second_derivative_limit, (vector_v[n-1]*cos(theta[n-1]) - vector_u[n-1]*sin(theta[n-1]))*r[n-1]*theta[n-1]/t[n-1]);

//     std::vector<Eigen::VectorXd> ut_circle(n);//Circle
//     for (uint64_t i = 0; i < n; i++)
//     {
//         ut_circle[i].resize((uint64_t)(std::ceil(t[i]/delta) - 1));
//         for (int64_t j = 0; j < ut_circle[i].size(); j++)
//             ut_circle[i][j] = o[i] + r[i]*cos(j*delta*theta[i]/t[i])*vector_u[i] + r[i]*sin(j*delta*theta[i]/t[i])*vector_v[i];
//     }

//     std::vector<Eigen::VectorXd> ut_transition(n-1);//Transition
//     for (uint64_t i = 0; i < n-1; i++)
//         ut_transition[i] = QuinticPolynomial(tb[i], o[i]+r[i]*vector_u[i]*cos(theta[i])+r[i]*vector_v[i]*sin(theta[i]), o[i+1]+r[i+1]*vector_u[i+1], delta, first_derivative_limit, second_derivative_limit, (vector_v[i]*cos(theta[i]) - vector_u[i]*sin(theta[i]))*r[i]*theta[i]/t[i], r[i+1] * vector_v[i+1] * theta[i+1]/t[i+1]);

//     uint64_t total_number = ut_start.size() + ut_end.size();
//     for (uint64_t i = 0; i < ut_circle.size(); i++)
//         total_number += ut_circle[i].size();
//     for (uint64_t i = 0; i < ut_transition.size(); i++)
//         total_number += ut_transition[i].size();

//     Eigen::VectorXd ut(total_number);
//     ut.segment(0, ut_start.size()) = ut_start;
//     total_number = ut_start.size();

//     for (uint64_t i = 0; i < ut_transition.size(); i++)
//     {
//         ut.segment(total_number, ut_circle[i].size()) = ut_circle[i];
//         total_number += ut_circle[i].size();
//         ut.segment(total_number, ut_transition[i].size()) = ut_transition[i];
//         total_number += ut_transition[i].size();
//     }

//     ut.segment(total_number, ut_circle[n-1].size()) = ut_circle[n-1];
//     total_number += ut_circle[n-1].size();
//     ut.segment(total_number, ut_end.size()) = ut_end;

//     return ut;
// }