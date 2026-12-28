# OAK-D Lite 双目跟踪与运动重获

本车在 ROS 2 Humble 上使用 640×400 校正双目和相机 IMU。JetRover 的 `three_odom.launch.py` 默认启用 `mode:=vio`、`oak_rectified:=true` 和 `motion_recovery:=true`。冷启动请保持车身静止，让相机看到近处有纹理的物体。VINS 运行时只消费 OAK 双目和 IMU。

## 弱纹理与停车

- 双目支持不足时，前端抑制亮度变化和高频噪声，重新检测角点。正常 LK 左右匹配少于 32 对时，在校正后的原始图像上沿同一行搜索视差，最多尝试 144 个未匹配点，补到 42 对即停止。已有匹配和特征 ID 保持不变。相关峰必须唯一，并通过双向和重复位置检查。
- 左图突然大面积欠曝时，最多跳过一对异常图像。持续变暗或完全黑屏仍进入失锁检测。图像和 IMU 时间戳保持原值。
- 重获时优先用最近两对真实双目观测重建 PnP 初值，同时检查左右重投影、运动范围和陀螺旋转。转向结束后，只有新鲜、分布充分的双目点支持平移，才接受继续直行。初次静止启动要求连续 8 次有效求解，运动重获要求 10 次。
- 停车时用持续跟踪的近景特征和惯性数据核对速度。已完成验证且陀螺仪偏置与静止参考一致时，连续三帧静止证据可加强零速约束。若估计仍有小幅残速，暂停发布并检查恢复后的位移，沿用 0.6 秒上限。严重矛盾、惯性故障或长时间缺少视觉约束仍会触发重置。

## 接入和验证

只在 `/vins/health` 的 `state` 为 `tracking` 且消息新鲜时使用 `/vins/odometry`。重置后按 `epoch` 重新建立参考，禁止跨代计算位移。等待期间没有有效视觉观测。切勿将缺帧当作零速或把 IMU 预测当作独立传感器。

在 Jetson 的 `ros2_ws` 下执行以下离线回归。相机模型和 `ugv_vins` 需已构建。故障注入仅回放图像和 IMU。

```bash
source /opt/ros/humble/setup.bash
export CMAKE_BUILD_PARALLEL_LEVEL=2 ROS_LOCALHOST_ONLY=1
colcon build --executor sequential --packages-select vins \
  --cmake-args -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG' \
  -DOpenCV_DIR=/usr/local/lib/cmake/opencv4
source install/setup.bash
colcon test --packages-select vins --return-code-on-test-failure
colcon test-result --test-result-base build/vins --verbose
bags=../data/drive_tests
bag="$bags/20261227-231219-vins_reliability_01"
python3 src/ugv_vins/tools/test_recovery.py "$bags/20261227-223043-timing_01"
python3 src/ugv_vins/tools/test_recovery.py --motion "$bag"
python3 scripts/replay_vins.py "$bag" --domain 89 --start 335 --end 425 \
  --blackout 365 370 --output "../data/blackout_$(date +%Y%m%d_%H%M%S)"
```

记录画面恢复至首个可信位姿的时间、重置次数、图像到位姿延迟、停车段位移和同一代内的相对运动误差。比较不同起始帧，分别报告共同有效区间和新增区间。全黑、白墙或重复纹理可能没有唯一的视差解。此时应继续使用其他有效里程计，等待视觉重新获得约束。
