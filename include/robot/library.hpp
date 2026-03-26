#include <vector>
/*
    修改记录：
    1.Where函数只需提供当前关节角，并不再需要提供当前末端位姿。
    2.支持关节空间点对点、多个途经点，笛卡尔空间直线、多段直线；圆弧、多段圆弧共六种运动。
    3.支持规划运动时提供速度限制，但要注意关节空间运动规划函数提供的是关节速度限制，单位rad/s即弧度每秒（而不是末端笛卡尔速度限制），
        笛卡尔空间运动规划函数提供的是末端笛卡尔速度限制，单位mm/s，
        此外为了保证轨迹连续，还必须有一个加速过程，因此函数必须提供加速过程的加速度限制，单位则为mm/s²。
*/


/*
    位姿向量pose，用于描述一个坐标系相对于另一个坐标系的位姿关系，在本程序里该向量用std::vector<double>表示；
    最多6维（即6个元素），前三个代表沿XYZ轴移动的位置，后三个代表绕XYZ固定轴旋转的欧拉角。
    并且在本程序中pose可以少于6维，但必须按照XYZ移动、XYZ转动的顺序来定义向量，中间缺少的维度手动补0。
    不然程序内无法知道一个含有2个元素的姿态向量，到底是指的沿XY移动，还是沿X、Z移动等等。
    例如若只想指定沿X轴移动，那么只需要pose[0]=x即可，后续的5维会在程序里自动补为0。
    若想指定沿X轴和Z轴移动，那么需要pose[0]=x；pose[1]=0（或当前y的值）;pose[2]=z;后续的3维会在程序里自动补为0。
    若想指定沿X轴移动，并且沿着y轴转动，那么需要pose[0]=x；pose[1]=0（或当前y的值）；pose[2]=0（或当前z的值）；
    pose[3]=0（或当前rx的值）；pose[4]=ry;后续的维度会在程序里自动补为0。

    机械臂位姿指的是机械臂末端工具坐标系相对于世界坐标系的位姿表示。
*/

/*
    @brief 获取当机械臂处于给定关节弧度时，距离当前位姿最近的期望位姿。
    @param theta，表示机械臂关节弧度，几个自由度的机械臂就有几个元素，theta[0]=关节1的弧度，以此类推，单位为弧度制。注意是弧度制。
    @return Matrix4d类型，返回为homogeneous transform，4x4矩阵。
*/
std::vector<double> Where(std::vector<double> theta);



/*
    @brief 获取当机械臂处于给定位姿时，所对应的距离当前机械臂关节角最近的期望关节弧度，单位是rad。
    @param pose姿态向量。
    @param current_theta当前机械臂关节弧度。
    @return 满足给定姿态向量时所对应的机械臂期望关节弧度。
*/
std::vector<double> Solve(std::vector<double> pose, std::vector<double> current_theta);



/*
    @brief 关节空间点对点运动，仅能保证在运动结束时一定通过给定关节弧度，无法保证两个状态之间的运动路径。
    @param pose，期望位姿向量。
    @param current_theta机械臂当前关节弧度，用于程序内部反求当前位姿向量。
    @param value，机械臂从当前位姿运动到给定位姿过程中，关节最大角速度，单位是rad/s弧度每秒。
    @return 程序会根据给定关节角速度，自动计算运动所需时间并规划运动，之后返回从t = 0时刻开始，
            t每增加控制周期时，机械臂的期望关节角（是std::vector<std::vector<double>>的外侧元素），单位是rad，弧度。
            第0时刻对应第0列，为机械臂当前关节角，第1时刻对应第1个外侧std::vector，最终构成一个嵌套std::vector<std::vector>>。
            内侧的std::vector为所有关节角的组合, 第一个元素代表关节1的弧度，第2个元素代表关节2的弧度，以此类推，
            最后一个元素代表达到该组期望关节角所需要的时间。
*/
std::vector<std::vector<double>> MoveToPoint(std::vector<double> pose, double value, std::vector<double> current_theta);



/*
    @brief 关节空间连续经过轨迹点运动，仅能保证在运动过程中一定依次经过给定的关节弧度，无法保证两组关节弧度之间的运动轨迹。
    @param pose，期望位姿向量构成的std::vector，pose[0]=第一个期望达到的位姿，pose[1]=第二个期望达到的位姿。
    @param value，关节运动速度构成的std::vector<double>，其中value[0]=关节运动至pose[0]这一段过程中，关节最大角速度，
           value[1]=关节运动至pose[1]这一段过程中，关节最大角速度。单位均是rad/s即弧度每秒。
    @param current_theta机械臂当前关节弧度，用于程序内部反求当前位姿向量。
    @return 程序会根据给定关节角速度，自动计算运动所需时间并规划运动，之后返回从t = 0时刻开始，t每增加控制周期时，
            机械臂的期望关节弧度（是std::vector<std::vector<double>>的外侧元素）
            第0时刻对应第0列，为机械臂当前关节角，第1时刻对应第1个外侧std::vector，最终构成一个嵌套std::vector<std::vector>>。
            内侧的std::vector为所有关节角的组合, 第一个元素代表关节1的弧度，第2个元素代表关节2的弧度，以此类推，
            最后一个元素代表达到该组期望关节角所需要的时间。
*/
std::vector<std::vector<double>> MoveToMultiPoint(std::vector<std::vector<double>> pose, std::vector<double> value, std::vector<double> current_theta);



/*
    @brief 笛卡尔空间匀速直线运动，保证机械臂在直线起点start和终点end之间为匀速直线运动。
    @param value_b，加速阶段的加速度，单位为mm/s²。
    @param value_t，直线运动阶段的速度，单位为mm/s。
    @param start，直线运动起点对应的位姿向量。
    @param end，直线运动终点对应的位姿向量。
    @param current_theta机械臂当前关节弧度，用于程序内部反求当前位姿向量。
    @return 程序会根据给定关节角速度，自动计算运动所需时间并规划运动，之后返回从t = 0时刻开始，t每增加控制周期时，
            机械臂的期望关节弧度（是std::vector<std::vector<double>>的外侧元素）
            第0时刻对应第0列，为机械臂当前关节角，第1时刻对应第1个外侧std::vector，最终构成一个嵌套std::vector<std::vector>>。
            内侧的std::vector为所有关节角的组合, 第一个元素代表关节1的弧度，第2个元素代表关节2的弧度，以此类推，
            最后一个元素代表达到该组期望关节角所需要的时间。
*/
std::vector<std::vector<double>> MoveStraightLine(double value_b, double value_t, std::vector<double> start, std::vector<double> end, std::vector<double> current_theta);



/*
    @brief 笛卡尔空间多段匀速直线运动，保证机械臂在每一条直线的起点start和终点end之间为匀速直线运动。
    @param value_b，std::vector<double>类型，加速阶段的加速度，单位为mm/s²，
           第一个元素为机械臂当前末端位姿到给定的第一条直线起点这段加速运动中的加速度，
           第二个元素为第一条直线终点到第二条直线起点之间这段加速运动中的加速度，以此类推。
    @param value_t，std::vector<double>类型，直线运动阶段的速度，单位为mm/s，
           第一个元素代表第一条直线匀速运动过程中的速度，以此类推。
    @param start，std::vector<std::vector<double>>类型，外侧的vector代表有几条直线段，
           内侧的vector为该条直线起点对应的位姿向量。
    @param end，std::vector<std::vector<double>>类型，外侧的vector代表有几条直线段，
           内侧的vector为该条直线终点对应的位姿向量。
    @param current_theta机械臂当前关节弧度，用于程序内部反求当前位姿向量。
    @return 程序会根据给定关节角速度，自动计算运动所需时间并规划运动，之后返回从t = 0时刻开始，t每增加控制周期时，
            机械臂的期望关节弧度（是std::vector<std::vector<double>>的外侧元素）
            第0时刻对应第0列，为机械臂当前关节角，第1时刻对应第1个外侧std::vector，最终构成一个嵌套std::vector<std::vector>>。
            内侧的std::vector为所有关节角的组合, 第一个元素代表关节1的弧度，第2个元素代表关节2的弧度，以此类推，
            最后一个元素代表达到该组期望关节角所需要的时间。
*/
std::vector<std::vector<double>> MoveMultiStraightLine(std::vector<double> value_b, std::vector<double> value_t, std::vector<std::vector<double>> start, std::vector<std::vector<double>> end, std::vector<double> current_theta);



/*
    @brief 笛卡尔空间匀速圆弧运动，保证机械臂在圆弧起点start和终点（注意不是end，下文会解释）之间为匀速圆周运动。
           start和end均为位姿向量，其中的XYZ位置是对应的圆弧运动；
           RX、RY、RZ对应的是姿态，其还是直线运动，姿态没有所谓的圆弧还是直线一说。
    @param value_b，double类型，加速阶段的加速度，单位为mm/s²。
    @param value_t，double类型，圆弧运动阶段的速度，单位为mm/s。
    @param theta，double类型，圆弧所对应的圆心角，决定这一段圆弧有多长，单位为弧度；
           例如如果为π，那么这个圆弧会是一个半圆，会从起点start开始，以end规定的方向进行运动，
           运动到某一点和起点start以及圆心center之间所夹的圆心角=theta=π时停止，此时圆弧是一个半圆，
           至于是哪一侧的半圆则是由end中的xyz位置向量指定的，详见end参数解释。
    @param start，圆弧运动起点对应的位姿向量，其位置XYZ部分一定是圆弧的起点，姿态RX、RY、RZ部分也是姿态运动起点。
    @param end，位姿向量，其位置XYZ部分不是圆弧的终点，※※※而是圆弧上从起点开始，沿着圆弧转动方向，并且不与起点和圆心共线的任意一点※※※
           用于决定圆弧运动的方向是沿着起点开始往哪一侧沿着圆弧运动。
           位姿向量的姿态部分RX、RY、RZ为姿态运动终点。
    @param center，圆弧运动对应的圆心，start、end、center三个std::vector的长度必须一致，
           其中center的XYZ部分是圆弧运动的圆心，姿态RX、RY、RZ部分设置为0即可，程序中没有使用。
    @param current_theta机械臂当前关节弧度，用于程序内部反求当前位姿向量。
    @return 程序会根据给定关节角速度，自动计算运动所需时间并规划运动，之后返回从t = 0时刻开始，
            t每增加控制周期时，机械臂的期望关节角度（是std::vector<std::vector<double>>的外侧元素）
            第0时刻对应第0列，为机械臂当前关节角，第1时刻对应第1个外侧std::vector，最终构成一个嵌套std::vector<std::vector>>。
            内侧的std::vector为所有关节角的组合, 第一个元素代表关节1的弧度，第2个元素代表关节2的弧度，以此类推，
            最后一个元素代表达到该组期望关节角所需要的时间。
*/
std::vector<std::vector<double>> MoveCircle(double value_b, double value_t, double theta, std::vector<double> start, std::vector<double> end, std::vector<double> center, std::vector<double> current_theta);



/*
    @brief 笛卡尔空间匀速圆弧运动，保证机械臂在每个圆弧的起点start和终点（注意不是end，下文会解释）之间为匀速圆周运动。
           start和end均为位姿向量，其中的XYZ位置是对应的圆弧运动；
           RX、RY、RZ对应的是姿态，其还是直线运动，姿态没有所谓的圆弧还是直线一说。
    @param value_b，std::vector<double>类型，加速阶段的加速度，单位为mm/s²，
           第一个元素为机械臂当前末端位姿到给定的第一段圆弧起点这段加速运动中的加速度，
           第二个元素为第一段圆弧终点到第二段圆弧起点之间这段加速运动中的加速度，以此类推。
    @param value_t，std::vector<double>类型，圆弧运动阶段的速度，单位为mm/s，
           第一个元素代表第一段圆弧匀速运动过程中的速度，以此类推。
    @param theta，std::vector<double>类型，其长度为这次多段圆弧运动中共有几段圆弧，每个元素是指该段圆弧所对应的圆心角，
           其意义MoveCircle函数中theta参数一致，即和决定这一段圆弧有多长，单位为弧度；
           例如如果为π，那么这个圆弧会是一个半圆，会从起点start开始，以end规定的方向进行运动，
           运动到某一点和起点start以及圆心center之间所夹的圆心角=theta=π时停止，此时圆弧是一个半圆，
           至于是哪一侧的半圆则是由end中的xyz位置向量指定的，详见end参数解释。
    @param start，std::vector<std::vector<double>>类型，外侧是每段圆弧，有几段圆弧则有几个元素，
           内侧是圆弧运动起点对应的位姿向量，其位置XYZ部分一定是圆弧的起点，姿态RX、RY、RZ部分也是姿态运动起点。
    @param end，std::vector<std::vector<double>>类型，外侧是每段圆弧，有几段圆弧则有几个元素，
           内侧是一个位姿向量，其位置XYZ部分不是圆弧的终点，※※※而是圆弧上从起点开始，沿着圆弧转动方向，并且不与起点和圆心共线的任意一点※※※
           用于决定圆弧运动的方向是沿着起点开始往哪一侧沿着圆弧运动。
           位姿向量的姿态部分RX、RY、RZ为姿态运动终点。
    @param center，std::vector<std::vector<double>>类型，外侧是每段圆弧，有几段圆弧则有几个元素，
           内侧是圆弧运动对应的圆心，start、end、center三个std::vector的长度必须一致，
           其中center的XYZ部分是圆弧运动的圆心，姿态RX、RY、RZ部分设置为0即可，程序中没有使用。
    @param current_theta机械臂当前关节弧度，用于程序内部反求当前位姿向量。
    @return 程序会根据给定关节角速度，自动计算运动所需时间并规划运动，之后返回从t = 0时刻开始，
            t每增加控制周期时，机械臂的期望关节角度（是std::vector<std::vector<double>>的外侧元素）
            第0时刻对应第0列，为机械臂当前关节角，第1时刻对应第1个外侧std::vector，最终构成一个嵌套std::vector<std::vector>>。
            内侧的std::vector为所有关节角的组合, 第一个元素代表关节1的弧度，第2个元素代表关节2的弧度，以此类推，
            最后一个元素代表达到该组期望关节角所需要的时间。
*/
std::vector<std::vector<double>> MoveMultiCircle(std::vector<double> value_b, std::vector<double> value_t, std::vector<double> theta, std::vector<std::vector<double>> start, std::vector<std::vector<double>> end, std::vector<std::vector<double>> center, std::vector<double> current_theta);