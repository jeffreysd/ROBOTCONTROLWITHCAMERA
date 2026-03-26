# 眼在手上手眼标定（RGB棋盘图 + 示教器位姿照片）

这个工具链用于 **Eye-in-Hand**（相机装在末端执行器上）手眼标定，输入是：
- 每个姿态 1 张 RGB 图（含棋盘格）
- 同姿态 1 张示教器位姿照片（显示 `X Y Z W P R`）

输出：
- `T_gripper_camera`（相机在夹爪坐标系下的位姿）
- 每种算法/欧拉约定的评分
- 靶标静止一致性误差（mm/deg）

## 1. 数据准备
建议目录：

```text
handeye_calibration/
  data/
    rgb/
      rgb_001.png
      ...
    pose/
      pose_001.jpg
      ...
```

要求：
- 每组 `rgb` 和 `pose` 是同一相机姿态对应。
- 姿态建议 >= 20 组，且姿态变化要充分（平移+旋转都变化，避免退化）。
- 棋盘格尺寸和内角点数量要准确。
- 棋盘纸必须尽量平整、刚性固定。像 `rgb_20260312_165359.png` 这种明显起皱/弯曲的样本，通常会导致角点检测失败或几何误差偏大。

## 1.1 推荐采集方式（已集成到父工程）

在父目录 `Robot+camera` 中已新增 `camera_capture_once`，可在机械臂停到目标位后一次性采集：
- 当前位姿 RGB 图
- 深度图
- 当前机械臂 TCP 位姿（xyz+rpy）
- 并自动追加到 `manifest.csv`

示例（每到一个姿态执行一次）：

```bash
cd /home/easycell/Desktop/Robot+camera
./build_local/camera_capture_once \
  --output-dir handeye_calibration/data \
  --manifest handeye_calibration/data/manifest.csv \
  --sample-id 001
```

再次采集时修改 `--sample-id`（如 `002`、`003`...）。
如果 `manifest.csv` 中已经有 `x_mm...r_deg`，可跳过下面“录入示教器位姿”步骤。

## 2. 生成清单（manifest）
按顺序配对（index 模式）：

```bash
cd /home/easycell/Desktop/Robot+camera/handeye_calibration
python3 scripts/build_manifest.py \
  --rgb-glob "data/rgb/*" \
  --pose-glob "data/pose/*" \
  --mode index \
  --output data/manifest.csv
```

如果文件名里有共同时间戳（如 `...173136...`），也可用 `--mode timestamp`。

## 3. 录入示教器位姿（XYZWPR）
程序会逐张显示 pose 照片，让你输入 `x y z w p r`：

```bash
python3 scripts/transcribe_pose_photos.py --manifest data/manifest.csv
```

如果你使用了父工程的 `camera_capture_once --manifest ...` 自动写入位姿，可跳过本步骤。

输入单位：
- 平移：mm
- 角度：deg

命令说明：
- `s` 跳过当前
- `d` 禁用当前样本
- `q` 保存并退出

## 4. 相机内参
你有两种方式：

1. 已有内参：准备 `camera_intrinsics.json`，格式如下：

```json
{
  "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
  "dist_coeffs": [k1, k2, p1, p2, k3]
}
```

2. 没有内参：用同一批棋盘图估计

```bash
python3 scripts/calibrate_intrinsics.py \
  --manifest data/manifest.csv \
  --cols 9 \
  --rows 6 \
  --square-mm 20.0 \
  --output output/camera_intrinsics.json \
  --debug-dir output/intrinsics_debug
```

## 5. 运行手眼标定
先复制模板配置：

```bash
cp config_template.json config.json
```

修改 `config.json` 中：
- `manifest_csv`
- `intrinsics_json`
- `board.inner_corners_cols/rows`
- `board.square_size_mm`

然后执行：

```bash
python3 scripts/run_handeye_calibration.py --config config.json
```

输出文件：
- `output/handeye_result.json`：完整结果（所有候选）
- `output/handeye_best.txt`：最优结果摘要
- `output/detection_debug/*.png`：每张图的角点检测与坐标轴可视化

## 5.1 先做数据体检（强烈建议）

在正式手眼标定前，先跑一次数据质量检查：

```bash
python3 scripts/check_dataset.py \
  --manifest data/manifest.csv \
  --cols 9 \
  --rows 6 \
  --debug-dir output/check_debug
```

可选参数：
- `--auto-disable-failed`：自动把失败样本的 `enabled` 置为 `0`
- `--intrinsics output/camera_intrinsics.json --max-reproj 5.0`：连同重投影误差一起筛样本

## 6. 结果解释
`output/handeye_best.txt` 里核心是：
- `T_gripper_camera`：相机在夹爪坐标系下的齐次矩阵
- `translation_rmse_mm`：靶标在基座坐标系下的平移离散度（越小越好）
- `rotation_rmse_deg`：靶标在基座坐标系下的旋转离散度（越小越好）

如果离散度偏大（例如 >5mm 或 >0.5deg），优先检查：
- pose 照片录入是否有误
- 棋盘尺寸/角点参数是否正确
- 采样姿态是否过于集中
- 控制器 `WPR` 角定义（脚本已自动尝试多欧拉序）

## 7. 当前样例说明
仓库中已放一个示例清单：
- `data/manifest_example.csv`

只有 1 组样本，不能做手眼标定（至少 8 组才有意义，建议 >=20 组）。
