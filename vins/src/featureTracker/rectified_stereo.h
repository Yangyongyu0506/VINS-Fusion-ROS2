#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace oak {
// Below the trigger, rebuild a small margin of stereo support before
// reverting to the standard optical flow and corner detector.
constexpr int kStereoTrigger = 32;
constexpr int kStereoTarget = 42;

// Used by the stereo synchronizer before either tracker or IMU backend
// consumes the pair. The left view supplies the persistent feature IDs.
class ExposureGuard
{
public:
    bool skip(const cv::Mat &left, double stamp);
private:
    double lastStamp_ = -1.;
    float previousDark_ = 1.f;
};

// Supplement only missing stereo observations, preserving all feature IDs.
void recoverStereo(const cv::Mat &left, const cv::Mat &right,
                   const std::vector<cv::Point2f> &points,
                   std::vector<cv::Point2f> &matches, std::vector<uchar> &valid);
}
