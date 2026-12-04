# Python bindings

`nitroslam` wraps `ORB_SLAM3::System` with numpy in and out ([nitroslam.cc](nitroslam.cc)).

## Build

Needs the library's dependencies (OpenCV, Eigen, Pangolin, Boost serialization, OpenSSL, CUDA,
cuDSS 0.8) and pybind11 (`pip install pybind11`).

```bash
# DBoW2 and g2o must be C++14 like the library. With GCC 11's default (C++17), g2o frees Eigen
# objects the library allocated with another aligned allocator: "double free or corruption"
# in the first pose optimization, on CPUs with AVX or AVX-512.
for lib in DBoW2 g2o; do
    cmake -S Thirdparty/$lib -B Thirdparty/$lib/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-std=c++14
    cmake --build Thirdparty/$lib/build -j
done
tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary
# CMake < 3.24 needs the GPU architecture spelled out, e.g. 120 (RTX 50xx) or 87 (Jetson Orin)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DBUILD_PYTHON_BINDINGS=ON -DPython_EXECUTABLE="$(which python)"
cmake --build build --target nitroslam -j
export PYTHONPATH=$PWD/lib   # or put this directory in a .pth file
```

## Use

```python
import nitroslam

slam = nitroslam.System(nitroslam.DEFAULT_VOCABULARY, "EuRoC.yaml", nitroslam.Sensor.STEREO)
for t, left, right, imu in frames:          # imu: (N, 7) [t, gyro xyz, accel xyz] or None
    T_w_c = slam.track_stereo(left, right, t, imu)   # 4x4 of the left camera, or None
    if slam.new_keyframe is not None:
        ...                                  # a keyframe was made from this frame
kfs = slam.keyframes()      # id, frame_id, timestamp, T_w_c (N, 4, 4), culled, in_active_map
slam.map_state()            # map_id, loop_closures, merges, global_bas, running_gba, ...
stamps, poses = slam.frame_poses()          # every tracked frame's current SLAM pose
slam.shutdown()
```

- Settings files are ORB-SLAM3's (`File.version: "1.0"`). Images are uint8, gray or RGB/BGR per
  `Camera.RGB`. `track_*` release the GIL.
- Poses are of the raw left camera. For pinhole stereo, ORB-SLAM3 tracks the rectified left
  camera, and the bindings rotate its poses back (`T_rectified_left`).
- `fast_track`, `turbo_map` and `fast_loop` choose the GPU kernels, with the status strings of
  `run_script.sh`. The defaults are its defaults (`"111111"`, `"1111"`, `"001111"`), and `""` turns
  a part off; all three off is plain ORB-SLAM3. They are global, so one `System` per process.
- Keyframes moved by a loop closure or by the global BA after it are read under the map's
  update lock, so `keyframes()` never mixes corrected and uncorrected poses.
  `map_state()["loop_closures"]`, `["merges"]` and `["global_bas"]` count corrections once
  their poses are in place. Culled keyframes are posed through their spanning-tree parents.
- `relocalization_timeout` (s): without an IMU, how long relocalization is tried after tracking
  is lost before a new map is started (ORB-SLAM3's hardcoded 3 s, now `Tracking::mTimeRelocalization`).
- With an IMU, `imu_bridge` (default `False`, ORB-SLAM3's behaviour) carries the pose with the IMU
  when tracking is lost as soon as the IMU is initialized, instead of resetting the map until its
  second inertial BA, 15 s in (`Tracking::mbImuBridgeBeforeBA2`). `imu_lost_timeout` (s, default 5)
  is how long the IMU carries it before a new map is started, and `imu_init_keyframes` /
  `imu_init_time` (10, 1 s) what a stereo map needs before the IMU initializes
  (`LocalMapping::mnImuInitMinKFs`, `mImuInitMinTime`).
- `frame_stats()`: the last frame's ORB keypoints, stereo matches, local-map inliers and IMU bias
  estimates.
- `tracked_camera()` gives the camera ORB-SLAM3 tracks (`tracked_points()`'s pixels are in it): its
  parameters, whether it is fisheye, and for pinhole stereo the `cv2.remap` maps that rectify a
  raw left image.
- A keyframe that shares no map point with another (inserted from the IMU's pose while tracking is
  lost, e.g. facing a blank wall) takes the keyframe before it as its spanning-tree parent.
  ORB-SLAM3 left it without one, and culling it then crashed in `KeyFrame::SetBadFlag`.
- Keyframes are never freed while the system runs. Local mapping used to delete the keyframes
  still queued when it was released or the IMU initialized; it now marks them bad instead
  (`RetireQueuedKeyFrame`), so pointers to them stay valid.
