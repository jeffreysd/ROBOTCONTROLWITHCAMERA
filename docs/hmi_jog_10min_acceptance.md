# HMI 连续点动/MoveL 增量工业验收脚本（全关节 + 全方向）

## 0. 验收范围
本脚本面向最终工业验收，不是热点诊断，必须覆盖：
1. 6 个关节点动：`J1~J6`，每轴 `+/-` 两个方向。
2. BASE 连续点动（MoveL 速度链路）：`X/Y/Z/RX/RY/RZ` 六个自由度。
3. BASE 增量（case102）：至少覆盖 `X/Y/Z/RZ`。
4. 急停、解除急停、清故障互锁。

## 1. 启动与记录
```bash
cd /home/easycell/Desktop/Robot+camera
mkdir -p runtime_records/acceptance
./build/Robot 2>&1 | tee runtime_records/acceptance/hmi_accept_$(date +%Y%m%d_%H%M%S).log
```
HMI：`http://127.0.0.1:8080/`

## 2. 速度一致性
1. 默认不操作滑条，确认 HMI 显示 `控制器实际值=20%`。
2. 日志出现 `[hmi:speed] pct=20`。
3. 调到 `35%` 再回 `20%`，日志出现两条对应记录。

## 3. 关节点动（J1~J6，全覆盖）
1. 操作模式：`机器人调试`。
2. `关节点动速度(rad/s)` 设 `0.05`。
3. 逐轴执行：`J1~J6`，每轴执行 `+` 和 `-`，每次长按约 `2s`。
4. 每轴至少 2 次循环（`+/-` 各一次）。

通过标准：
1. 无 `[RT safety] stop`，无 `The System is exited`。
2. 按下时 `jog_active=true`；松开后 `<=0.6s` 回到 `false`。
3. 无“停顿-冲一下-再停顿”顿挫链，无松开回退。
4. 日志文件应覆盖全轴标签：`rt_hmi_jog_joint_J1p/J1n ... J6p/J6n_*.csv`。

## 4. BASE 连续点动（MoveL 速度链路）
逐项测试并每项保持约 `2s`：
1. `X=0.02`，其余 0。
2. `Y=0.02`，其余 0。
3. `Z=0.02`，其余 0。
4. `RX=0.05`，其余 0。
5. `RY=0.05`，其余 0。
6. `RZ=0.05`，其余 0。

通过标准：
1. 全程无 RT 安全停机、无进程退出。
2. 松开/停止后，不继续漂移，不反向回摆。
3. 日志文件应覆盖标签：`rt_hmi_jog_cart_Xp/Xn ... RZp/RZn_*.csv`（实际方向按操作产生）。

## 5. BASE 增量（case102）
在 `指令格式=BASE增量` 下点运行，至少执行：
1. `X=0.02`
2. `Y=0.02`
3. `Z=0.02`
4. `RZ=0.05`

通过标准：
1. 轨迹无明显振动/反复摆动。
2. 无轴跟随误差故障导致 E-STOP 锁存。
3. 每次动作完成后 `running=false` 且系统保持可继续操作。

## 6. 安全互锁
1. 点动期间按急停，机械臂应立即停止。
2. 急停锁存时，所有运动按钮应被拦截。
3. 解除急停 + 清故障后，需显式重新触发，系统不得自动恢复运动。

## 7. 快速复核命令
```bash
cd /home/easycell/Desktop/Robot+camera
LOG=$(ls -t runtime_records/acceptance/hmi_accept_*.log | head -n 1)
echo "LOG=$LOG"
grep -nE "\\[hmi:speed\\]|\\[RT safety\\]|The System is exited|\\[RT fault\\]" "$LOG"
./scripts/rtlog_latest.sh
```

## 8. 失败证据打包
```bash
cd /home/easycell/Desktop/Robot+camera
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p runtime_records/acceptance/fail_$STAMP
cp "$(ls -t runtime_records/acceptance/hmi_accept_*.log | head -n 1)" runtime_records/acceptance/fail_$STAMP/
cp runtime_records/test_outputs/rt_hmi_jog_*.csv runtime_records/acceptance/fail_$STAMP/ 2>/dev/null || true
cp runtime_records/test_outputs/rt_hmi_jog_*.meta.txt runtime_records/acceptance/fail_$STAMP/ 2>/dev/null || true
echo "saved: runtime_records/acceptance/fail_$STAMP"
```
