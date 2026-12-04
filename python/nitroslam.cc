// Python bindings for Nitro-SLAM. Build with -DBUILD_PYTHON_BINDINGS=ON; see python/README.md.
//
// Poses are returned as 4x4 float64 numpy arrays T_w_c (world_from_camera) of the *raw* left
// camera. For pinhole stereo, ORB-SLAM3 rectifies the images and tracks the rectified left
// camera; the bindings rotate its poses back, so callers never see the rectified frame. The
// world frame is ORB-SLAM3's: the first keyframe's rectified camera, or gravity-aligned once
// the IMU is initialized.
//
// Nitro-SLAM's GPU kernels are configured per process, before a System is made, by the same
// kernel status strings as run_script.sh (FastTrack, TurboMap, FastLoop). Off ("") for all
// three is plain ORB-SLAM3.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <vector>

#include "Atlas.h"
#include "Kernels/LoopClosingKernelController.h"
#include "Kernels/MappingKernelController.h"
#include "Kernels/TrackingKernelController.h"
#include "KeyFrame.h"
#include "LoopClosing.h"
#include "Map.h"
#include "MapPoint.h"
#include "Settings.h"
#include "System.h"
#include "Tracking.h"

namespace py = pybind11;
using ORB_SLAM3::GeometricCamera;
using ORB_SLAM3::KeyFrame;
using ORB_SLAM3::Map;
using ORB_SLAM3::MapPoint;
using ORB_SLAM3::Settings;
using ORB_SLAM3::System;
using ORB_SLAM3::Tracking;

namespace {

using Image = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

bool file_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

cv::Mat to_mat(const Image& image, const char* name) {
    if (image.ndim() == 2)
        return cv::Mat(image.shape(0), image.shape(1), CV_8UC1, const_cast<uint8_t*>(image.data())).clone();
    if (image.ndim() == 3 && (image.shape(2) == 3 || image.shape(2) == 4))
        return cv::Mat(image.shape(0), image.shape(1), CV_8UC(image.shape(2)), const_cast<uint8_t*>(image.data()))
            .clone();
    throw std::invalid_argument(std::string(name) + " must be (H, W), (H, W, 3) or (H, W, 4) uint8");
}

cv::Mat to_depth(const Array& depth) {
    if (depth.ndim() != 2) throw std::invalid_argument("depth must be (H, W)");
    cv::Mat d(depth.shape(0), depth.shape(1), CV_64FC1, const_cast<double*>(depth.data()));
    cv::Mat out;
    d.convertTo(out, CV_32FC1);
    return out;
}

// IMU rows are [t (s), gyro x, y, z (rad/s), accel x, y, z (m/s^2)], the column order of EuRoC's
// imu0/data.csv, in the IMU frame.
std::vector<ORB_SLAM3::IMU::Point> to_imu(const py::object& imu) {
    std::vector<ORB_SLAM3::IMU::Point> points;
    if (imu.is_none()) return points;
    Array a = py::cast<Array>(imu);
    if (a.size() == 0) return points;
    if (a.ndim() != 2 || a.shape(1) != 7) throw std::invalid_argument("imu must be (N, 7): t, gyro xyz, accel xyz");
    auto r = a.unchecked<2>();
    points.reserve(a.shape(0));
    for (py::ssize_t i = 0; i < a.shape(0); ++i)
        points.emplace_back(r(i, 4), r(i, 5), r(i, 6), r(i, 1), r(i, 2), r(i, 3), r(i, 0));
    return points;
}

// A kernel status string ("1101"...) as flags; a shorter string leaves the rest at their defaults.
std::vector<bool> kernel_flags(const std::string& status, std::vector<bool> defaults, const char* name) {
    if (status.size() > defaults.size() || status.find_first_not_of("01") != std::string::npos)
        throw std::invalid_argument(std::string(name) + " must be at most " + std::to_string(defaults.size()) +
                                    " characters of 0 and 1");
    for (size_t i = 0; i < status.size(); ++i) defaults[i] = status[i] == '1';
    return defaults;
}

// As in Examples/Stereo-Inertial/stereo_inertial_euroc.cc. An empty status leaves that part off.
void configure_kernels(const std::string& fast_track, const std::string& turbo_map, const std::string& fast_loop) {
    // orbExtraction, stereoMatch, searchLocalPoints, poseEstimation, poseOptimization, poseOptimizationOnGPU
    auto ft = kernel_flags(fast_track, {false, false, false, false, false, true}, "fast_track");
    // searchForTriangulation, fuse, keyframeCulling, LBA
    auto tm = kernel_flags(turbo_map, {false, false, false, false}, "turbo_map");
    // mergedSearchByProjection, merged3SearchByProjection, searchAndFuse, singleSearchByProjection,
    // graphOptimization, globalBA
    auto fl = kernel_flags(fast_loop, {false, false, false, false, false, false}, "fast_loop");
    if (!fast_track.empty()) {
        TrackingKernelController::activate();
        TrackingKernelController::setGPURunMode(ft[0], ft[1], ft[2], ft[3], ft[4], ft[5]);
    }
    if (!turbo_map.empty()) {
        MappingKernelController::activate();
        MappingKernelController::setGPURunMode(tm[0], tm[1], tm[2], tm[3]);
    }
    if (!fast_loop.empty()) {
        LoopClosingKernelController::activate();
        LoopClosingKernelController::setGPURunMode(fl[0], fl[1], fl[2], fl[3], fl[4], fl[5]);
    }
}

void write_pose(const Sophus::SE3f& T, double* out) {
    Eigen::Matrix4f m = T.matrix();
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out[4 * r + c] = m(r, c);
}

py::array_t<double> pose_array(const Sophus::SE3f& T) {
    py::array_t<double> out({4, 4});
    write_pose(T, out.mutable_data());
    return out;
}

// Follows bad (culled) keyframes up the spanning tree, as System::SaveTrajectoryEuRoC does: a
// culled keyframe keeps its pose relative to its parent (mTcp). Returns the good ancestor, or
// null, and the pose of kf relative to it in T_kf_ancestor.
KeyFrame* good_ancestor(KeyFrame* kf, Sophus::SE3f& T_kf_ancestor) {
    T_kf_ancestor = Sophus::SE3f();
    while (kf && kf->isBad()) {
        T_kf_ancestor = T_kf_ancestor * kf->mTcp;
        kf = kf->GetParent();
    }
    return kf;
}

class PySystem {
public:
    PySystem(const std::string& vocabulary, const std::string& settings, System::eSensor sensor, bool use_viewer,
             const std::string& fast_track, const std::string& turbo_map, const std::string& fast_loop)
        : sensor_(sensor) {
        // ORB-SLAM3 calls exit() on a missing file, which would kill the interpreter
        if (!file_exists(vocabulary)) throw std::invalid_argument("no vocabulary at " + vocabulary);
        if (!file_exists(settings)) throw std::invalid_argument("no settings file at " + settings);
        if (instances_++ > 0)
            throw std::runtime_error("only one System per process: Nitro-SLAM's kernels and ORB-SLAM3's ids are global");
        configure_kernels(fast_track, turbo_map, fast_loop);
        {
            py::gil_scoped_release release;
            system_ = new System(vocabulary, settings, sensor, use_viewer);
        }
        if (system_->GetSettings()) T_r1_u1_ = system_->GetSettings()->Tr1u1();
    }

    // The System is never deleted: Shutdown() leaves its threads' objects alive, and upstream
    // ORB-SLAM3 never deletes it either. Shut it down so its threads stop.
    ~PySystem() {
        py::gil_scoped_release release;
        shutdown_locked();
    }

    py::object track_stereo(const Image& left, const Image& right, double timestamp, const py::object& imu) {
        cv::Mat l = to_mat(left, "left"), r = to_mat(right, "right");
        auto meas = to_imu(imu);
        return track([&] { return system_->TrackStereo(l, r, timestamp, meas); });
    }

    py::object track_monocular(const Image& image, double timestamp, const py::object& imu) {
        cv::Mat im = to_mat(image, "image");
        auto meas = to_imu(imu);
        return track([&] { return system_->TrackMonocular(im, timestamp, meas); });
    }

    py::object track_rgbd(const Image& image, const Array& depth, double timestamp, const py::object& imu) {
        cv::Mat im = to_mat(image, "image"), d = to_depth(depth);
        auto meas = to_imu(imu);
        return track([&] { return system_->TrackRGBD(im, d, timestamp, meas); });
    }

    int tracking_state() { return system_->GetTrackingState(); }

    py::object new_keyframe() const {
        if (new_keyframe_ < 0) return py::none();
        return py::int_(new_keyframe_);
    }

    // Every keyframe created so far, in creation order, with its current pose.
    py::dict keyframes() {
        size_t n = keyframes_.size();
        py::array_t<int64_t> ids(n), frame_ids(n);
        py::array_t<double> stamps(n), poses({n, size_t(4), size_t(4)});
        py::array_t<bool> culled(n), active(n);
        {
            py::gil_scoped_release release;
            Map* map = system_->GetAtlas()->GetCurrentMap();
            // Loop closure and global BA move keyframes under this lock, so the poses read
            // here are never a mix of corrected and uncorrected ones
            std::unique_lock<std::mutex> lock(map->mMutexMapUpdate);
            for (size_t i = 0; i < n; ++i) {
                KeyFrame* kf = keyframes_[i];
                ids.mutable_at(i) = kf->mnId;
                frame_ids.mutable_at(i) = kf->mnFrameId;
                stamps.mutable_at(i) = kf->mTimeStamp;
                culled.mutable_at(i) = kf->isBad();
                Sophus::SE3f T_kf_a;
                KeyFrame* a = good_ancestor(kf, T_kf_a);
                active.mutable_at(i) = a && a->GetMap() == map;
                Sophus::SE3f T_w_c = a ? (T_kf_a * a->GetPose()).inverse() * T_r1_u1_ : Sophus::SE3f();
                write_pose(T_w_c, poses.mutable_data(i));
            }
        }
        py::dict out;
        out["id"] = ids;
        out["frame_id"] = frame_ids;
        out["timestamp"] = stamps;
        out["T_w_c"] = poses;
        out["culled"] = culled;
        out["in_active_map"] = active;
        return out;
    }

    // Counters for the active map. big_change goes up when a loop closure corrects it and again
    // when the global BA that the correction starts finishes; change goes up on every local BA,
    // map merge and IMU initialization too. map_id changes when tracking starts a new map or the
    // active map is merged into another.
    py::dict map_state() {
        Map* map = system_->GetAtlas()->GetCurrentMap();
        py::dict out;
        out["map_id"] = map->GetId();
        out["big_change"] = map->GetLastBigChangeIdx();
        out["change"] = map->GetMapChangeIndex();
        out["maps"] = system_->GetAtlas()->CountMaps();
        out["running_gba"] = system_->GetLoopCloser()->isRunningGBA();
        // Corrections applied so far, over all maps; each is counted once its poses are in place
        out["loop_closures"] = system_->GetLoopCloser()->mnLoopCorrectionsApplied.load();
        out["merges"] = system_->GetLoopCloser()->mnMergesApplied.load();
        out["global_bas"] = system_->GetLoopCloser()->mnGlobalBAsApplied.load();
        out["imu_initialized"] = map->isImuInitialized();
        return out;
    }

    // The current SLAM pose of every tracked frame of the active map (frames tracked before a
    // map reset, or in a map not merged into it, are left out), recomputed from the keyframes
    // they were tracked against, so loop closures and global BA apply to them too.
    py::tuple frame_poses() {
        std::vector<double> stamps;
        std::vector<Sophus::SE3f> poses;
        {
            py::gil_scoped_release release;
            Tracking* t = system_->GetTracker();
            Map* map = system_->GetAtlas()->GetCurrentMap();
            std::unique_lock<std::mutex> lock(map->mMutexMapUpdate);
            auto ref = t->mlpReferences.begin();
            auto stamp = t->mlFrameTimes.begin();
            auto lost = t->mlbLost.begin();
            for (auto rel = t->mlRelativeFramePoses.begin(); rel != t->mlRelativeFramePoses.end();
                 ++rel, ++ref, ++stamp, ++lost) {
                if (*lost || !*ref) continue;
                Sophus::SE3f T_kf_a;
                KeyFrame* a = good_ancestor(*ref, T_kf_a);
                if (!a || a->GetMap() != map) continue;
                stamps.push_back(*stamp);
                poses.push_back((*rel * T_kf_a * a->GetPose()).inverse() * T_r1_u1_);
            }
        }
        py::array_t<double> s(stamps.size()), p({stamps.size(), size_t(4), size_t(4)});
        for (size_t i = 0; i < stamps.size(); ++i) {
            s.mutable_at(i) = stamps[i];
            write_pose(poses[i], p.mutable_data(i));
        }
        return py::make_tuple(s, p);
    }

    // The map points matched in the last tracked frame: world positions (N, 3) and their
    // keypoints (N, 2) in the image ORB-SLAM3 tracked (rectified for pinhole stereo).
    py::tuple tracked_points() {
        std::vector<MapPoint*> points = system_->GetTrackedMapPoints();
        std::vector<cv::KeyPoint> keys = system_->GetTrackedKeyPointsUn();
        std::vector<float> xyz, uv;
        for (size_t i = 0; i < points.size() && i < keys.size(); ++i) {
            MapPoint* p = points[i];
            if (!p || p->isBad()) continue;
            Eigen::Vector3f x = p->GetWorldPos();
            xyz.insert(xyz.end(), {x.x(), x.y(), x.z()});
            uv.insert(uv.end(), {keys[i].pt.x, keys[i].pt.y});
        }
        return py::make_tuple(reshape(xyz, 3), reshape(uv, 2));
    }

    // Every map point of the active map (N, 3).
    py::array_t<float> map_points() {
        std::vector<float> xyz;
        {
            py::gil_scoped_release release;
            for (MapPoint* p : system_->GetAtlas()->GetCurrentMap()->GetAllMapPoints()) {
                if (!p || p->isBad()) continue;
                Eigen::Vector3f x = p->GetWorldPos();
                xyz.insert(xyz.end(), {x.x(), x.y(), x.z()});
            }
        }
        return reshape(xyz, 3);
    }

    py::array_t<double> T_rectified_left() const { return pose_array(T_r1_u1_); }

    // The left camera as ORB-SLAM3 tracks it, which tracked_points' pixels are in: its
    // parameters (pinhole fx, fy, cx, cy, or Kannala-Brandt with k1..k4 after them) and, for
    // pinhole stereo, the cv2.remap maps that rectify raw left images.
    py::dict tracked_camera() {
        Settings* settings = system_->GetSettings();
        if (!settings) throw std::runtime_error("the system was made from an old-style settings file");
        GeometricCamera* camera = settings->camera1();
        py::dict out;
        out["parameters"] = py::cast(camera->getParameters());
        out["fisheye"] = camera->GetType() == GeometricCamera::CAM_FISHEYE;
        if (settings->needToRectify()) {
            cv::Mat m1 = settings->M1l(), m2 = settings->M2l();
            auto copy = [](const cv::Mat& m) {
                py::array_t<float> a({m.rows, m.cols});
                for (int r = 0; r < m.rows; ++r) std::memcpy(a.mutable_data(r), m.ptr<float>(r), m.cols * sizeof(float));
                return a;
            };
            out["rectify"] = py::make_tuple(copy(m1), copy(m2));
        } else {
            out["rectify"] = py::none();
        }
        return out;
    }

    // The last frame tracked: its ORB keypoints, how many have a stereo depth, and how many
    // matched map points survived the local map's pose optimization (tracking fails below 15
    // with an IMU, 30 without).
    py::dict frame_stats() {
        Tracking* t = system_->GetTracker();
        const ORB_SLAM3::Frame& f = t->mCurrentFrame;
        int stereo = 0;
        for (float d : f.mvDepth) stereo += d > 0;
        py::dict out;
        out["keypoints"] = f.N;
        out["stereo"] = stereo;
        out["inliers"] = t->GetMatchesInliers();
        const ORB_SLAM3::IMU::Bias& b = f.mImuBias;
        out["gyro_bias"] = std::vector<float>{b.bwx, b.bwy, b.bwz};
        out["accel_bias"] = std::vector<float>{b.bax, b.bay, b.baz};
        return out;
    }

    bool imu_bridge() { return system_->GetTracker()->mbImuBridgeBeforeBA2; }
    void set_imu_bridge(bool b) { system_->GetTracker()->mbImuBridgeBeforeBA2 = b; }
    double imu_lost_timeout() { return system_->GetTracker()->GetImuLostTimeout(); }
    void set_imu_lost_timeout(double s) { system_->GetTracker()->SetImuLostTimeout(s); }

    int imu_init_keyframes() { return system_->GetLocalMapper()->mnImuInitMinKFs; }
    void set_imu_init_keyframes(int n) { system_->GetLocalMapper()->mnImuInitMinKFs = n; }
    float imu_init_time() { return system_->GetLocalMapper()->mImuInitMinTime; }
    void set_imu_init_time(float s) { system_->GetLocalMapper()->mImuInitMinTime = s; }

    double relocalization_timeout() { return system_->GetTracker()->mTimeRelocalization; }
    void set_relocalization_timeout(double s) { system_->GetTracker()->mTimeRelocalization = s; }

    void shutdown() {
        py::gil_scoped_release release;
        shutdown_locked();
    }

private:
    template <typename F>
    py::object track(F&& call) {
        if (shut_down_) throw std::runtime_error("the system was shut down");
        Sophus::SE3f Tcw;
        int state;
        {
            py::gil_scoped_release release;
            Tcw = call();
            state = system_->GetTrackingState();
            collect_new_keyframe();
        }
        if (state != Tracking::OK && state != Tracking::OK_KLT) return py::none();
        return pose_array(Tcw.inverse() * T_r1_u1_);
    }

    // Tracking (this thread) creates keyframes, one at most per frame: remember each.
    void collect_new_keyframe() {
        new_keyframe_ = -1;
        Tracking* t = system_->GetTracker();
        KeyFrame* kf = t->GetLastKeyFrame();
        if (!kf || long(kf->mnId) <= last_keyframe_id_) return;
        last_keyframe_id_ = kf->mnId;
        keyframes_.push_back(kf);
        if (kf->mnFrameId == t->mCurrentFrame.mnId) new_keyframe_ = kf->mnId;
    }

    void shutdown_locked() {
        if (shut_down_) return;
        shut_down_ = true;
        system_->Shutdown();
    }

    static py::array_t<float> reshape(const std::vector<float>& v, size_t cols) {
        py::array_t<float> out({v.size() / cols, cols});
        std::copy(v.begin(), v.end(), out.mutable_data());
        return out;
    }

    static int instances_;
    System* system_ = nullptr;
    System::eSensor sensor_;
    Sophus::SE3f T_r1_u1_;
    std::vector<KeyFrame*> keyframes_;  // never freed: culled ones are kept (see RetireQueuedKeyFrame)
    long last_keyframe_id_ = -1;
    long new_keyframe_ = -1;
    bool shut_down_ = false;
};

int PySystem::instances_ = 0;

}  // namespace

PYBIND11_MODULE(nitroslam, m) {
    m.doc() = "Python bindings for Nitro-SLAM (CUDA-accelerated ORB-SLAM3)";
    m.attr("DEFAULT_VOCABULARY") = NITROSLAM_SOURCE_DIR "/Vocabulary/ORBvoc.txt";

    py::enum_<System::eSensor>(m, "Sensor")
        .value("MONOCULAR", System::MONOCULAR)
        .value("STEREO", System::STEREO)
        .value("RGBD", System::RGBD)
        .value("IMU_MONOCULAR", System::IMU_MONOCULAR)
        .value("IMU_STEREO", System::IMU_STEREO)
        .value("IMU_RGBD", System::IMU_RGBD);

    py::enum_<Tracking::eTrackingState>(m, "TrackingState")
        .value("SYSTEM_NOT_READY", Tracking::SYSTEM_NOT_READY)
        .value("NO_IMAGES_YET", Tracking::NO_IMAGES_YET)
        .value("NOT_INITIALIZED", Tracking::NOT_INITIALIZED)
        .value("OK", Tracking::OK)
        .value("RECENTLY_LOST", Tracking::RECENTLY_LOST)
        .value("LOST", Tracking::LOST)
        .value("OK_KLT", Tracking::OK_KLT);

    py::class_<PySystem>(m, "System")
        .def(py::init<const std::string&, const std::string&, System::eSensor, bool, const std::string&,
                      const std::string&, const std::string&>(),
             py::arg("vocabulary"), py::arg("settings"), py::arg("sensor"), py::arg("use_viewer") = false,
             py::arg("fast_track") = "111111", py::arg("turbo_map") = "1111", py::arg("fast_loop") = "001111",
             "Loads the vocabulary (ORBvoc.txt, a few seconds) and starts local mapping and loop closing. "
             "fast_track, turbo_map and fast_loop are the GPU kernel status strings of run_script.sh (the "
             "defaults are its defaults; \"\" turns that part off). One System per process.")
        .def("track_stereo", &PySystem::track_stereo, py::arg("left"), py::arg("right"), py::arg("timestamp"),
             py::arg("imu") = py::none(),
             "Tracks a stereo pair (uint8, gray or RGB per Camera.RGB) at timestamp (s). imu: (N, 7) rows of "
             "[t (s), gyro xyz, accel xyz] since the previous frame. Returns T_w_c of the left camera, or None "
             "when not tracking. Releases the GIL.")
        .def("track_monocular", &PySystem::track_monocular, py::arg("image"), py::arg("timestamp"),
             py::arg("imu") = py::none())
        .def("track_rgbd", &PySystem::track_rgbd, py::arg("image"), py::arg("depth"), py::arg("timestamp"),
             py::arg("imu") = py::none())
        .def_property_readonly("tracking_state", &PySystem::tracking_state)
        .def_property_readonly("new_keyframe", &PySystem::new_keyframe,
                               "Id of the keyframe made from the last tracked frame, or None.")
        .def_property("relocalization_timeout", &PySystem::relocalization_timeout,
                      &PySystem::set_relocalization_timeout,
                      "Without an IMU: seconds relocalization is tried after tracking is lost before a new "
                      "map is started (ORB-SLAM3's default 3).")
        .def("frame_stats", &PySystem::frame_stats)
        .def_property("imu_bridge", &PySystem::imu_bridge, &PySystem::set_imu_bridge,
                      "With an IMU: carry the pose with the IMU when tracking is lost as soon as the IMU is "
                      "initialized, instead of resetting the map until its second inertial BA (15 s in), as "
                      "ORB-SLAM3 does (the default, False).")
        .def_property("imu_init_keyframes", &PySystem::imu_init_keyframes, &PySystem::set_imu_init_keyframes,
                      "Stereo/RGB-D with an IMU: keyframes a map needs before the IMU initializes (ORB-SLAM3's 10).")
        .def_property("imu_init_time", &PySystem::imu_init_time, &PySystem::set_imu_init_time,
                      "Stereo/RGB-D with an IMU: seconds of keyframes a map needs before the IMU initializes "
                      "(ORB-SLAM3's 1).")
        .def_property("imu_lost_timeout", &PySystem::imu_lost_timeout, &PySystem::set_imu_lost_timeout,
                      "With an IMU: seconds the IMU carries the pose after tracking is lost before a new map "
                      "is started (ORB-SLAM3's default 5).")
        .def("keyframes", &PySystem::keyframes,
             "Every keyframe so far as arrays: id, frame_id, timestamp (s), T_w_c (N, 4, 4), culled, "
             "in_active_map. Culled keyframes are posed through their spanning-tree parents.")
        .def("map_state", &PySystem::map_state)
        .def("frame_poses", &PySystem::frame_poses,
             "(timestamps (N,), T_w_c (N, 4, 4)): the current SLAM pose of every tracked frame of the active map.")
        .def("tracked_points", &PySystem::tracked_points)
        .def("map_points", &PySystem::map_points)
        .def("tracked_camera", &PySystem::tracked_camera,
             "parameters, fisheye and rectify (cv2.remap maps, or None) of the camera ORB-SLAM3 tracks.")
        .def_property_readonly("T_rectified_left", &PySystem::T_rectified_left,
                               "Rotation from the raw left camera to the rectified one ORB-SLAM3 tracks.")
        .def("shutdown", &PySystem::shutdown, "Stops local mapping and loop closing (waits for a running global BA).");
}
