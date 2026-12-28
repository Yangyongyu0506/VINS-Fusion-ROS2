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

// Triangulate the previous raw stereo pair. The right y coordinate
// supplies an independent consistency check.
bool measuredPoint(const FeaturePerFrame &frame, const Matrix3d &toRight,
                   const Vector3d &baseline, Vector3d &point)
{
    if (!frame.is_stereo) return false;
    const Vector3d ray = toRight * frame.point;
    const double denom = ray.x() - frame.pointRight.x() * ray.z();
    if (denom <= 0.) return false;
    const double depth = (frame.pointRight.x() * baseline.z() - baseline.x()) / denom;
    if (!(depth > .20 && depth < 5.)) return false;
    point = depth * frame.point;
    const Vector3d right = toRight * point + baseline;
    return right.z() > 0. &&
           (right.hnormalized() - frame.pointRight.head<2>()).norm() * FOCAL_LENGTH <= 1.5;
}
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
    if (frame_count == 0) return true;
    // The starting view may be poorly conditioned, especially at close
    // range. Prefer the latest two stereo pairs if both ends can be verified.
    if (featureTracker.oakRectified && frame_count > 1 && tryMotionSeed(true))
        return true;
    return tryMotionSeed(false);
}

bool Estimator::tryMotionSeed(bool adjacent)
{
    const int k = frame_count;
    const Matrix3d toRight = ric[1].transpose() * ric[0];
    const Vector3d baseline = ric[1].transpose() * (tic[0] - tic[1]);
    vector<cv::Point3f> points;
    vector<cv::Point2f> measurements;
    vector<Vector2d> rightMeasurements;
    for (auto &track : f_manager.feature)
    {
        if (track.start_frame >= k || track.endFrame() != k) continue;
        const auto &frames = track.feature_per_frame;
        const auto &first = frames.front();
        Vector3d point;
        if (adjacent)
        {
            if (!frames.back().is_stereo ||
                !measuredPoint(frames[frames.size() - 2], toRight, baseline, point)) continue;
            rightMeasurements.push_back(frames.back().pointRight.head<2>());
        }
        else
        {
            if (!first.is_stereo || track.estimated_depth < .18 || track.estimated_depth > 12.) continue;
            point = first.point * track.estimated_depth;
            const Vector3d right = toRight * point + baseline;
            if (!right.allFinite() || right.z() <= 0 ||
                (right.hnormalized() - first.pointRight.head<2>()).norm() * FOCAL_LENGTH > 2.) continue;
        }
        const int anchor = adjacent ? k - 1 : track.start_frame;
        const Vector3d xyz = Rs[anchor] * (ric[0] * point + tic[0]) + Ps[anchor];
        const auto &uv = frames.back().point;
        points.emplace_back(xyz.x(), xyz.y(), xyz.z());
        measurements.emplace_back(uv.x(), uv.y());
    }
    if (points.size() < kMinMotionPoints) return false;
    cv::Mat rvec, tvec, R, inliers;
    const auto K = cv::Mat::eye(3, 3, CV_64F);
    if (adjacent)
    {
        // Seed the iterative solve with the preintegration, leaving all six
        // degrees of freedom free. Check its final rotation against the IMU.
        const Matrix3d worldToCam = ric[0].transpose() * Rs[k].transpose();
        const Vector3d offset = -worldToCam * Ps[k] - ric[0].transpose() * tic[0];
        cv::eigen2cv(worldToCam, R);
        cv::Rodrigues(R, rvec);
        cv::eigen2cv(offset, tvec);
    }
    if (!cv::solvePnPRansac(points, measurements, K, cv::noArray(), rvec, tvec,
                            adjacent, 80, 2.5 / FOCAL_LENGTH, .99, inliers) ||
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
    if (adjacent)
    {
        int support = 0;
        for (int j = 0; j < inliers.rows; ++j)
        {
            const int index = inliers.at<int>(j);
            const auto &p = points[index];
            const Vector3d left = rw * Vector3d(p.x, p.y, p.z) + tw;
            const Vector3d right = toRight * left + baseline;
            const auto &uv = measurements[index];
            if (left.z() > 0. && right.z() > 0. &&
                (left.hnormalized() - Vector2d(uv.x, uv.y)).norm() * FOCAL_LENGTH < 2.5 &&
                (right.hnormalized() - rightMeasurements[index]).norm() * FOCAL_LENGTH < 2.5)
                ++support;
        }
        if (support < kMinMotionPoints || 2 * support < static_cast<int>(points.size()))
            return false;
    }
    Rs[k] = candidateR;
    Ps[k] = candidateP;
    Vs[k] = (Ps[k] - Ps[k - 1]) / dt;
    if (k == 1) Vs[0] = Vs[k];
    return true;
}

// A quiet gyro after turning is compatible with both a stop and straight
// travel. Require fresh binocular evidence for the latter. Do not reuse a
// landmark depth optimized over the preceding turn.
bool Estimator::stereoConfirmsTranslation() const
{
    const int i = WINDOW_SIZE;
    const auto *imu = pre_integrations[i];
    const double dt = Headers[i] - Headers[i - 1];
    const Vector3d step = Ps[i] - Ps[i - 1];
    if (!featureTracker.oakRectified || quietFrames || !imu ||
        dt < .03 || dt > .18 || std::abs(dt - imu->sum_dt) > .005 ||
        step.norm() < .08 * dt || (Vs[i] * dt - step).norm() > .003 + .25 * step.norm())
        return false;

    const Matrix3d toRight = ric[1].transpose() * ric[0];
    const Vector3d baseline = ric[1].transpose() * (tic[0] - tic[1]);
    const Matrix3d rotation = imu->delta_q.normalized().toRotationMatrix().transpose();
    const Vector3d translation = ric[0].transpose() * Rs[i].transpose() * step;
    int eligible = 0, votes = 0;
    Vector2d low = Vector2d::Constant(1.), high = Vector2d::Constant(-1.);
    for (const auto &track : f_manager.feature)
    {
        const auto &frames = track.feature_per_frame;
        if (frames.size() < 2 || track.start_frame + static_cast<int>(frames.size()) != i + 1)
            continue;
        const auto &a = frames[frames.size() - 2];
        const auto &b = frames.back();
        Vector3d point;
        if (!b.is_stereo || !measuredPoint(a, toRight, baseline, point)) continue;
        const Vector3d oldPoint = ric[0] * point + tic[0];
        const Vector3d rotated = ric[0].transpose() * (rotation * oldPoint - tic[0]);
        const Vector3d moved = rotated - translation;
        const Vector3d right = toRight * moved + baseline;
        if (rotated.z() <= 0. || moved.z() <= 0. || right.z() <= 0.) continue;
        const double signal = (rotated.hnormalized() - moved.hnormalized()).norm() * FOCAL_LENGTH;
        if (signal < .8) continue;
        ++eligible;
        const double still = (rotated.hnormalized() - b.point.head<2>()).norm() * FOCAL_LENGTH;
        const double error = (moved.hnormalized() - b.point.head<2>()).norm() * FOCAL_LENGTH;
        const double rightError = (right.hnormalized() - b.pointRight.head<2>()).norm() * FOCAL_LENGTH;
        if (error < 2. && rightError < 2. && error < .6 * std::min(still, signal))
        {
            ++votes;
            low = low.cwiseMin(b.point.head<2>());
            high = high.cwiseMax(b.point.head<2>());
        }
    }
    return votes >= kMinMotionPoints && 2 * votes >= eligible &&
           high.x() - low.x() > .25 && high.y() - low.y() > .12;
}

bool Estimator::motionStateValid() const
{
    const int i = WINDOW_SIZE;
    if (!haveMotionPrior(Headers[i] + td) || Vs[i].norm() > kMaxBootstrapSpeed ||
        std::abs(Vs[i].z()) > .12 || (Bgs[i] - priorGyroBias).norm() > .04 ||
        Bas[i].norm() > .65 || (Rs[i].transpose() * g + Bas[i] - priorGravity).norm() > .8)
        return false;
    const auto *latest = pre_integrations[i];
    // Braking can finish inside the very last 80 ms interval. Its mean
    // rotation may still describe a turn while the gyro is already quiet.
    // Never release that transition as the first pose of a new epoch.
    if (featureTracker.oakRectified && stableFrames >= 7 && latest &&
        latest->sum_dt > .03 && latest->gyr_buf.size() >= 4)
    {
        Vector3d tail = Vector3d::Zero();
        for (size_t n = 0; n < 4; ++n)
            tail += latest->gyr_buf[latest->gyr_buf.size() - 1 - n];
        const double rate = 2. * latest->delta_q.vec().norm() / latest->sum_dt;
        if (rate > .05 && (.25 * tail - priorGyroBias).norm() < std::min(.08, .5 * rate))
            return false;
    }
    // A mixed turn/straight window needs direct evidence of continued travel.
    if (latest && latest->sum_dt > .03 &&
        2. * latest->delta_q.vec().norm() < .05 * latest->sum_dt)
    {
        for (int j = 1; j < i; ++j)
        {
            const auto *prior = pre_integrations[j];
            if (prior && prior->sum_dt > .03 &&
                2. * prior->delta_q.vec().norm() > .20 * prior->sum_dt)
            {
                if (!stereoConfirmsTranslation()) return false;
                break;
            }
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
    {
        // Use a tighter zero-velocity prior only during confirmed standstill
        // with an independent gyro reference and an already validated pose.
        const bool settled = featureTracker.oakRectified && gyroReferenceValid &&
            stableFrames >= validationFrames() && (Bgs[frame_count] - gyroReference).norm() <= .010;
        problem.AddResidualBlock(new VectorPrior(0, Vector3d::Zero(), settled ? .004 : .012),
                                 nullptr, para_SpeedBias[frame_count]);
    }
}

void Estimator::updateStillness(const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &image)
{
    // New points have artificial zero flow. Only count persisted observations.
    int quiet = 0, visible = 0, nearQuiet = 0;
    for (auto &track : f_manager.feature)
    {
        if (track.start_frame >= frame_count || track.endFrame() != frame_count) continue;
        ++visible;
        const auto &frames = track.feature_per_frame;
        const auto &frame = frames.back();
        // The frontend also tracks the intervening image. Prefer the longer
        // two-image displacement to avoid testing 0.2 px against LK noise.
        const double dt = Headers[frame_count] - Headers[frame_count - 1];
        const bool lowFlow = dt > .06 && dt < .14 ?
            (frame.point - frames[frames.size() - 2].point).head<2>().norm() < kQuietFlow * dt :
            frame.velocity.norm() < kQuietFlow;
        if (lowFlow)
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
