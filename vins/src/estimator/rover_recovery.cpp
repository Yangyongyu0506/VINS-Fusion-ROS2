#include "estimator.h"
#include <cstring>
#include <opencv2/calib3d.hpp>

namespace {
// Cold-window gyro averages are more reliable than an optimized
// bias alone. Neither can support unlimited dead time.
constexpr double kPriorLifetime = 12.;
constexpr double kStaticPriorLifetime = 20.;
constexpr double kQuietFlow = .012;  // normalized image coordinates/s
constexpr int kMinMotionPoints = 12;
constexpr double kMaxBootstrapSpeed = .7;   // m/s for this skid-steer rover
}

bool Estimator::haveMotionPrior(double t) const
{
    return allowMotionRecovery && priorTime >= 0 && t >= priorTime &&
           t - priorTime <= (gyroReferenceValid ? kStaticPriorLifetime : kPriorLifetime) && !imuFault.load();
}

void Estimator::rememberGravity(double t)
{
    // Only update from a well constrained *published* state. The accelerometer
    // measures gravity plus bias at rest, in the local IMU frame.
    const int i = WINDOW_SIZE;
    if (currentInliers < 20 || stereoMatches < 20 || reprojectionPx > 1.5 ||
        Bgs[i].norm() > .04 || Bas[i].norm() > .65)
        return;
    priorGravity = Rs[i].transpose() * g + Bas[i];
    priorGyroBias = gyroReferenceValid ? gyroReference : Bgs[i];
    priorTime = t;
}

// Backend, with mBuf locked. Waiting never feeds a weak stereo pair into the
// initialization window or increments the odometry epoch.
bool Estimator::readyToStart(double t, const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &image)
{
    stereoMatches = 0;
    int overlap = 0, quiet = 0;
    std::set<int> ids;
    for (const auto &point : image)
    {
        if (point.second.size() != 2) continue;
        ++stereoMatches;
        ids.insert(point.first);
        if (previousStartTracks.count(point.first))
        {
            ++overlap;
            if (point.second.front().second.tail<2>().norm() < kQuietFlow) ++quiet;
        }
    }
    previousStartTracks.swap(ids);
    startFrames = stereoMatches >= 15 && overlap >= 12 ? startFrames + 1 : 0;

    // During preflight quietFrames counts consecutive low-flow pairs. Clear
    // it before handing off to the solver's separate stillness detector.
    quietFrames = startFrames && 4 * quiet >= 3 * overlap ? quietFrames + 1 : 0;
    while (!accBuf.empty() && accBuf.front().first < t - .8)
    {
        accBuf.pop();
        gyrBuf.pop();
    }
    motionBootstrap = false;
    if (startFrames < 3 || accBuf.empty() || t - accBuf.front().first < .6)
        return false;

    auto a = accBuf;
    auto w = gyrBuf;
    int count = 0;
    bool still = true;
    Vector3d meanA = Vector3d::Zero(), meanW = Vector3d::Zero();
    double energy = 0, peakRate = 0;
    while (!a.empty() && a.front().first <= t)
    {
        const auto &acc = a.front().second;
        const double rate = w.front().second.norm();
        still &= fabs(acc.norm() - g.norm()) <= .8 && rate <= .08;
        peakRate = std::max(peakRate, rate);
        meanA += acc;
        meanW += w.front().second;
        energy += acc.squaredNorm();
        ++count;
        a.pop();
        w.pop();
    }
    if (count < 40) return false;
    // Constant-speed travel can look stationary to an IMU. Require quiet
    // optical flow on persistent stereo tracks before trusting a cold bias.
    if (still && quietFrames)
    {
        if (quietFrames < 3) return false;
        quietFrames = 0;
        meanW /= count;
        gyroReferenceValid = peakRate < .035 && meanW.norm() < .02;
        if (gyroReferenceValid) gyroReference = meanW;
        return true;
    }
    if (!haveMotionPrior(t) || peakRate > 1.8) return false;

    meanA /= count;
    // This is a low-dynamics ground-vehicle restart. A changed tilt, strong
    // acceleration, or shock disables warm start. Cold start remains static.
    if ((meanA - priorGravity).norm() > .7 || energy / count - meanA.squaredNorm() > 3.)
        return false;
    quietFrames = 0;
    motionBootstrap = true;
    return true;
}

// Build metric pose seeds only from real binocular observations, never the
// triangulator's nominal fallback depth. Test each against the independently
// integrated gyro before accepting a new initialization window.
bool Estimator::checkMotionSeed()
{
    const int k = frame_count;
    if (k == 0) return true;
    vector<cv::Point3f> points;
    vector<cv::Point2f> measurements;
    for (auto &track : f_manager.feature)
    {
        if (track.start_frame >= k || track.endFrame() != k) continue;
        const auto &first = track.feature_per_frame.front();
        if (!first.is_stereo || track.estimated_depth < .18 || track.estimated_depth > 12.) continue;
        const Vector3d pt = ric[0] * (first.point * track.estimated_depth) + tic[0];
        const Vector3d right = ric[1].transpose() * (pt - tic[1]);
        if (!right.allFinite() || right.z() <= 0 ||
            (right.hnormalized() - first.pointRight.head<2>()).norm() * FOCAL_LENGTH > 2.) continue;
        const Vector3d xyz = Rs[track.start_frame] * pt + Ps[track.start_frame];
        const auto &uv = track.feature_per_frame.back().point;
        points.emplace_back(xyz.x(), xyz.y(), xyz.z());
        measurements.emplace_back(uv.x(), uv.y());
    }
    if (points.size() < kMinMotionPoints) return false;
    cv::Mat rvec, tvec, R, inliers;
    const auto K = cv::Mat::eye(3, 3, CV_64F);
    if (!cv::solvePnPRansac(points, measurements, K, cv::noArray(), rvec, tvec,
                            false, 80, 2.5 / FOCAL_LENGTH, .99, inliers) ||
        inliers.rows < kMinMotionPoints || 2 * inliers.rows < static_cast<int>(points.size()))
        return false;
    cv::Rodrigues(rvec, R);
    Eigen::Matrix3d rw;
    Eigen::Vector3d tw;
    cv::cv2eigen(R, rw);
    cv::cv2eigen(tvec, tw);
    const Matrix3d candidateR = rw.transpose() * ric[0].transpose();
    const Vector3d candidateP = -rw.transpose() * tw - candidateR * tic[0];
    const double dt = Headers[k] - Headers[k - 1];
    if (!candidateR.allFinite() || !candidateP.allFinite() || dt <= 0 || dt > .18 ||
        Eigen::AngleAxisd(Rs[k].transpose() * candidateR).angle() > .035 ||
        (candidateP - Ps[k - 1]).norm() > .02 + kMaxBootstrapSpeed * dt)
        return false;
    Rs[k] = candidateR;
    Ps[k] = candidateP;
    Vs[k] = (Ps[k] - Ps[k - 1]) / dt;
    if (k == 1) Vs[0] = Vs[k];
    return true;
}

bool Estimator::motionStateValid() const
{
    const int i = WINDOW_SIZE;
    if (!haveMotionPrior(Headers[i] + td) || Vs[i].norm() > kMaxBootstrapSpeed ||
        std::abs(Vs[i].z()) > .12 || (Bgs[i] - priorGyroBias).norm() > .04 ||
        Bas[i].norm() > .65 || (Rs[i].transpose() * g + Bas[i] - priorGravity).norm() > .8)
        return false;
    // A short PnP fit across the end of a turn can still predict lateral
    // motion after a stop. Require a fresh window for either straight travel
    // or a standstill. Never infer zero translation from quiet gyro alone.
    const auto *latest = pre_integrations[i];
    if (latest && latest->sum_dt > .03 &&
        2. * latest->delta_q.vec().norm() < .05 * latest->sum_dt)
    {
        for (int j = 1; j < i; ++j)
        {
            const auto *prior = pre_integrations[j];
            if (prior && prior->sum_dt > .03 &&
                2. * prior->delta_q.vec().norm() > .20 * prior->sum_dt)
                return false;
        }
    }
    // A low-residual but inconsistent solve must not release stale predictions.
    const double dt = Headers[i] - Headers[i - 1];
    const Vector3d delta = Ps[i] - Ps[i - 1];
    return dt > 0 && dt < .18 && (delta - .5 * (Vs[i] + Vs[i - 1]) * dt).norm() <= .02;
}

namespace {
// Speed/bias parameter order is velocity, accelerometer bias, gyro bias.
// Constrain the newest state once per solve. Historical windows are not
// repeatedly treated as independent observations of the same calibration.
class VectorPrior final : public ceres::SizedCostFunction<3, 9>
{
public:
    VectorPrior(int offset, const Vector3d &measurement, double sigma)
        : offset_(offset), measurement_(measurement), weight_(1. / sigma) {}

    bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override
    {
        Eigen::Map<Vector3d> residual(residuals);
        residual = weight_ * (Eigen::Map<const Vector3d>(parameters[0] + offset_) - measurement_);
        if (jacobians && jacobians[0])
        {
            Eigen::Map<Eigen::Matrix<double, 3, 9, Eigen::RowMajor>> J(jacobians[0]);
            J.setZero();
            J.middleCols<3>(offset_) = weight_ * Matrix3d::Identity();
        }
        return true;
    }
private:
    const int offset_;
    const Vector3d measurement_;
    const double weight_;
};
}

void Estimator::addRoverPriors(ceres::Problem &problem)
{
    // During a low-excitation restart, tilt and accelerometer bias can
    // drift in opposite directions while their sum still matches gravity.
    // Regularize bias independently and leave room for the observed ~0.1
    // m/s² static error. This contributes no direct position constraint.
    if (featureTracker.oakRectified)
        problem.AddResidualBlock(new VectorPrior(3, Vector3d::Zero(), .12), nullptr,
                                 para_SpeedBias[frame_count]);
    // A 0.8 s moving PnP window is not a new stationary gyro calibration.
    if (gyroReferenceValid)
        problem.AddResidualBlock(new VectorPrior(6, gyroReference, .002), nullptr,
                                 para_SpeedBias[frame_count]);
    if (quietFrames >= 3)
        problem.AddResidualBlock(new VectorPrior(0, Vector3d::Zero(), .012), nullptr,
                                 para_SpeedBias[frame_count]);
}

void Estimator::updateStillness(const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &image)
{
    // New points have artificial zero flow. Only count persisted observations.
    int quiet = 0, visible = 0, nearQuiet = 0;
    for (auto &track : f_manager.feature)
    {
        if (track.start_frame >= frame_count || track.endFrame() != frame_count) continue;
        ++visible;
        const auto &frame = track.feature_per_frame.back();
        if (frame.velocity.norm() < kQuietFlow)
        {
            ++quiet;
            // Far landmarks can look static during slow driving. On the OAK
            // 75 mm baseline a normalized disparity of .02 implies < 3.8 m.
            if (frame.is_stereo && frame.point.x() - frame.pointRight.x() > .02)
                ++nearQuiet;
        }
    }
    const bool steady = featureTracker.oakRectified && nearQuiet >= 12 &&
                        image.size() >= 30 && visible >= 24 && 4 * quiet >= 3 * visible &&
                        gyr_0.norm() < .035 && fabs(acc_0.norm() - g.norm()) < .45;
    quietFrames = steady ? quietFrames + 1 : 0;
}

double Estimator::healthTime() const
{
    // resetBackend owns mBuf. Date IMU-triggered faults at the offending
    // sample, including visual timeout while the last image is frozen.
    const char *reason = resetReason.load();
    const bool imuEvent = reason && (!std::strcmp(reason, "invalid_imu") ||
        !std::strcmp(reason, "imu_gap") || !std::strcmp(reason, "invalid_prediction") ||
        !std::strcmp(reason, "visual_timeout"));
    return (imuEvent && lastImuTime > 0.) || !(curTime > 0.) ? lastImuTime : curTime;
}
