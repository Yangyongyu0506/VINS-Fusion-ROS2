#include <gtest/gtest.h>
#include "estimator.h"

class VioGuard : public ::testing::Test {
 protected:
    Estimator e;
    void SetUp() override {
        e.roverGuard = true;
        e.Headers[WINDOW_SIZE] = 10.;
        e.stereoMatches = 60;
        e.currentInliers = 50;
        e.td = -.01;
        e.g = Eigen::Vector3d(0., 0., 9.81);
        e.f_manager.last_track_num = 90;
    }
    void setImuStep(const Vector3d &bodyDeltaV) {
        const auto zero = Vector3d::Zero();
        auto *imu = new IntegrationBase(e.g, zero, zero, zero);
        e.pre_integrations[WINDOW_SIZE] = imu;
        imu->sum_dt = .08;
        imu->delta_v = .08 * e.last_R.transpose() * e.g + bodyDeltaV;
        imu->delta_p = .04 * imu->delta_v;
    }
    void validateStart() {
        for (int i = 0; i < 8; ++i) {
            EXPECT_FALSE(e.publishable());
            e.Headers[WINDOW_SIZE] += .08;
            ASSERT_TRUE(e.validateSolution());
        }
        ASSERT_TRUE(e.publishable());
    }
};

TEST_F(VioGuard, RejectsOriginalFailureBeforePublication) {
    e.Vs[WINDOW_SIZE].x() = 21.19;
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("speed", e.resetReason.load());
    EXPECT_FALSE(e.publishable());
}

TEST_F(VioGuard, RejectsSlowStartupDrift) {
    e.Vs[WINDOW_SIZE].z() = .15;
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("unstable_start", e.resetReason.load());
}

TEST_F(VioGuard, RejectsInvalidStateAndPreservesFirstReason) {
    e.Ps[WINDOW_SIZE].x() = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(e.validateSolution());
    e.requestReset("another_fault");
    EXPECT_STREQ("nonfinite_state", e.resetReason.load());
}

TEST_F(VioGuard, RejectsPoseJumpAfterWarmup) {
    validateStart();
    e.Headers[WINDOW_SIZE] += .08;
    e.Ps[WINDOW_SIZE].x() += .3;
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("pose_jump", e.resetReason.load());
    EXPECT_FALSE(e.publishable());
}

TEST_F(VioGuard, SuppressesWeakTrackingBeforeReset) {
    validateStart();
    e.stereoMatches = 0;
    e.currentInliers = 0;
    for (int i = 0; i < 3; ++i) {
        e.Headers[WINDOW_SIZE] += .08;
        EXPECT_EQ(i < 2, e.validateSolution());
        EXPECT_FALSE(e.publishable());
    }
    EXPECT_STREQ("lost_tracks", e.resetReason.load());
}

TEST_F(VioGuard, SuppressesOneBadSolveAndResumesWithoutReset) {
    validateStart();
    e.Headers[WINDOW_SIZE] += .08;
    e.Vs[WINDOW_SIZE].x() = .581;
    e.reprojectionPx = 7.646;
    EXPECT_TRUE(e.validateSolution());
    EXPECT_FALSE(e.publishable());
    e.Headers[WINDOW_SIZE] += .08;
    e.Vs[WINDOW_SIZE].x() = .149;
    e.reprojectionPx = .78;
    EXPECT_TRUE(e.validateSolution());
    EXPECT_TRUE(e.publishable());
    EXPECT_EQ(nullptr, e.resetReason.load());
}

TEST_F(VioGuard, ShortVisualGapPausesAndLongGapRequestsReset) {
    e.predictorReady = true;
    e.optimizedTime = e.latest_time = 10.;
    e.inputIMU(10.45, Vector3d(0, 0, 9.81), Vector3d::Zero());
    EXPECT_EQ(nullptr, e.resetReason.load());
    EXPECT_DOUBLE_EQ(e.latest_time, 10.);
    for (int i = 1; i <= 12; ++i)
        e.inputIMU(10.45 + i*.05, Vector3d(0, 0, 9.81), Vector3d::Zero());
    EXPECT_STREQ("visual_timeout", e.resetReason.load());
}

TEST_F(VioGuard, RetainsWindowThroughShortWeakRun) {
    validateStart();
    e.reprojectionPx = 4.;
    for (int i = 0; i < 3; ++i) {
        e.Headers[WINDOW_SIZE] += .08;
        EXPECT_TRUE(e.validateSolution());
        EXPECT_FALSE(e.publishable());
    }
    e.reprojectionPx = .9;
    for (int i = 0; i < 3; ++i) {
        e.Headers[WINDOW_SIZE] += .08;
        EXPECT_TRUE(e.validateSolution());
        EXPECT_EQ(e.publishable(), i == 2);
    }
    EXPECT_EQ(nullptr, e.resetReason.load());
    EXPECT_EQ(e.epoch, 0);
}

TEST_F(VioGuard, NoCurrentReprojectionConstraintsCannotSeedPrediction) {
    validateStart();
    e.currentInliers = 0;
    for (int i = 0; i < 8; ++i) {
        e.Headers[WINDOW_SIZE] += .08;
        EXPECT_EQ(i < 7, e.validateSolution());
        EXPECT_FALSE(e.publishable());
    }
    EXPECT_STREQ("lost_tracks", e.resetReason.load());
}

TEST_F(VioGuard, SuspendedPredictorStillDetectsVisualTimeout) {
    e.optimizedTime = 10.;
    e.predictorReady = false;
    e.inputIMU(11.1, e.g, Eigen::Vector3d::Zero());
    EXPECT_STREQ("visual_timeout", e.resetReason.load());
}

TEST_F(VioGuard, OccludedStereoDoesNotAttemptInitialization) {
    decltype(e.featureBuf)::value_type image;
    for (int i = 0; i < 80; ++i)
        e.inputIMU(9.21 + i * .01, e.g, Eigen::Vector3d::Zero());
    for (int i = 0; i < 60; ++i)
        image.second[i].resize(1);
    for (int i = 0; i < 20; ++i)
        EXPECT_FALSE(e.readyToStart(10., image.second));
    EXPECT_EQ(nullptr, e.resetReason.load());
    EXPECT_EQ(e.epoch, 0);
    for (auto &p : image.second) {
        p.second.resize(2);
        p.second.front().second.setZero();
    }
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(i == 3, e.readyToStart(10., image.second));
    EXPECT_FALSE(e.motionBootstrap);
}

TEST_F(VioGuard, MotionStartRequiresRecentPriorAndContinuousIMU) {
    decltype(e.featureBuf)::value_type image;
    for (int i = 0; i < 40; ++i) {
        image.second[i].resize(2);
        image.second[i].front().second.setZero();
    }
    for (int i = 0; i < 80; ++i)
        e.inputIMU(9.21 + i * .01, e.g, Eigen::Vector3d(0.,0.,.6));
    for (int i = 0; i < 6; ++i) EXPECT_FALSE(e.readyToStart(10., image.second));
    e.rememberGravity(9.);
    EXPECT_TRUE(e.readyToStart(10., image.second));
    EXPECT_TRUE(e.motionBootstrap);
    EXPECT_FALSE(e.haveMotionPrior(22.));
    e.allowMotionRecovery = false;
    EXPECT_FALSE(e.readyToStart(10., image.second));
    e.allowMotionRecovery = true;
    e.inputIMU(10.09, e.g, Eigen::Vector3d::Zero());
    EXPECT_FALSE(e.haveMotionPrior(10.09));
    EXPECT_STREQ("imu_gap", e.resetReason.load());
}

TEST_F(VioGuard, MotionStartRejectsUnphysicalVelocityBeforePublishing) {
    e.rememberGravity(9.);
    e.motionBootstrap = true;
    e.Headers[WINDOW_SIZE-1] = 9.92;
    e.Vs[WINDOW_SIZE] = Eigen::Vector3d(.2,0,0);
    e.Ps[WINDOW_SIZE] = Eigen::Vector3d(.016,0,0);
    EXPECT_TRUE(e.validateSolution());
    EXPECT_FALSE(e.publishable());
    e.Vs[WINDOW_SIZE].z() = .2;
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("motion_consistency", e.resetReason.load());
}

TEST_F(VioGuard, MotionSeedRejectsMissingPnP) {
    e.frame_count = 1;
    EXPECT_FALSE(e.checkMotionSeed());
}

TEST_F(VioGuard, StereoPnPAgreesWithGyroBeforeSeedingMotion) {
    e.frame_count = 1;
    e.Headers[0] = 9.;
    e.Headers[1] = 9.08;
    e.ric[0].setIdentity();
    e.ric[1].setIdentity();
    e.tic[0].setZero();
    e.tic[1] = Eigen::Vector3d(.075, 0, 0);
    const Eigen::Matrix3d turn = Eigen::AngleAxisd(.045, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d translation(.012, .001, 0);
    for (int k = 0; k < 42; ++k) {
        const Eigen::Vector3d pt(.18 * (k%7 - 3), .17 * (k/7 - 2), 1.3 + .08 * (k%5));
        const Eigen::Vector3d right = pt - e.tic[1];
        const Eigen::Vector3d next = turn.transpose() * (pt - translation);
        Eigen::Matrix<double, 7, 1> obs = Eigen::Matrix<double, 7, 1>::Zero();
        obs.head<3>() = pt / pt.z();
        e.f_manager.feature.emplace_back(k, 0);
        auto &track = e.f_manager.feature.back();
        track.estimated_depth = pt.z();
        track.feature_per_frame.emplace_back(obs, 0.);
        obs.head<3>() = right / right.z();
        track.feature_per_frame.front().rightObservation(obs);
        obs.head<3>() = next / next.z();
        track.feature_per_frame.emplace_back(obs, 0.);
    }
    e.Rs[1].setIdentity();
    EXPECT_FALSE(e.checkMotionSeed());
    e.Rs[1] = turn;
    ASSERT_TRUE(e.checkMotionSeed());
    EXPECT_NEAR((e.Ps[1] - translation).norm(), 0., 1e-4);
    EXPECT_NEAR((e.Vs[1] - translation / .08).norm(), 0., 1e-3);
}

TEST_F(VioGuard, ImuFaultBeforeFirstImageHasSensorTimestamp) {
    e.curTime = 0.;
    e.lastImuTime = 1234.567;
    EXPECT_DOUBLE_EQ(e.healthTime(), e.lastImuTime);
    e.curTime = 1234.5;
    EXPECT_DOUBLE_EQ(e.healthTime(), e.curTime);
}

TEST_F(VioGuard, AbortsDriftWhenSceneAndImuAreStill) {
    validateStart();
    e.quietFrames = 3;
    e.Headers[WINDOW_SIZE] += .08;
    e.Vs[WINDOW_SIZE].x() = .13;
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("stationary_mismatch", e.resetReason.load());
    EXPECT_FALSE(e.publishable());
}

TEST_F(VioGuard, NewPointsCannotTriggerZeroVelocityPrior) {
    decltype(e.featureBuf)::value_type image;
    for (int i = 0; i < 60; ++i)
        image.second[i].resize(2);
    e.gyr_0.setZero();
    e.acc_0 = e.g;
    for (int i = 0; i < 4; ++i)
        e.updateStillness(image.second);
    EXPECT_EQ(e.quietFrames, 0);
}

TEST_F(VioGuard, PrivateCandidateStartsValidationOverOnOneMarginalFrame) {
    e.rememberGravity(9.);
    e.motionBootstrap = true;
    for (int i = 0; i <= 12; ++i) {
        e.Headers[WINDOW_SIZE] += .08;
        e.Headers[WINDOW_SIZE - 1] = e.Headers[WINDOW_SIZE] - .08;
        e.reprojectionPx = i == 4 ? 2.1 : .9;
        EXPECT_TRUE(e.validateSolution());
        EXPECT_EQ(e.publishable(), i == 12);
    }
    EXPECT_EQ(e.epoch, 0);
    EXPECT_EQ(e.resetReason.load(), nullptr);
}

TEST_F(VioGuard, MotionCandidateWithNoCurrentSupportIsDiscarded) {
    e.rememberGravity(9.);
    e.motionBootstrap = true;
    e.Headers[WINDOW_SIZE - 1] = e.Headers[WINDOW_SIZE] - .08;
    e.currentInliers = 0;
    EXPECT_FALSE(e.validateSolution());
    EXPECT_FALSE(e.publishable());
    EXPECT_STREQ("insufficient_start_tracks", e.resetReason.load());
}

TEST_F(VioGuard, StationaryGyroPriorHasFiniteLifetime) {
    e.gyroReferenceValid = true;
    e.rememberGravity(9.);
    EXPECT_TRUE(e.haveMotionPrior(22.));
    EXPECT_FALSE(e.haveMotionPrior(30.));
    EXPECT_FALSE(e.haveMotionPrior(8.));
    e.imuFault.store(true);
    EXPECT_FALSE(e.haveMotionPrior(10.));
}

TEST_F(VioGuard, ConstantVelocityFlowDoesNotCountAsStationary) {
    decltype(e.featureBuf)::value_type image;
    for (int i = 0; i < 40; ++i) {
        image.second[i].resize(2);
        auto &measurement = image.second[i].front().second;
        measurement.setZero();
        measurement(5) = .05;
    }
    for (int i = 0; i < 80; ++i)
        e.inputIMU(9.21 + i * .01, e.g, Eigen::Vector3d::Zero());
    for (int i = 0; i < 6; ++i) EXPECT_FALSE(e.readyToStart(10., image.second));
    EXPECT_FALSE(e.gyroReferenceValid);
    e.rememberGravity(9.);
    EXPECT_TRUE(e.readyToStart(10., image.second));
    EXPECT_TRUE(e.motionBootstrap);
}

TEST_F(VioGuard, OneWeakFrameCannotResumeAfterDeadline) {
    validateStart();
    e.Headers[WINDOW_SIZE] += .35;
    e.reprojectionPx = 5.;
    ASSERT_TRUE(e.validateSolution());
    EXPECT_FALSE(e.publishable());
    e.Headers[WINDOW_SIZE] += .35;
    e.reprojectionPx = .8;
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("lost_tracks", e.resetReason.load());
}

TEST_F(VioGuard, ThreeRecoveryFramesMustFitInsidePauseDeadline) {
    validateStart();
    for (int i = 0; i < 5; ++i) {
        e.Headers[WINDOW_SIZE] += .13;
        e.reprojectionPx = i < 2 ? 4. : .8;
        EXPECT_EQ(e.validateSolution(), i < 4);
        EXPECT_FALSE(e.publishable());
    }
    EXPECT_STREQ("lost_tracks", e.resetReason.load());
}

TEST_F(VioGuard, LongGoodHistoryCannotMaskBadCurrentStereo) {
    const int savedStereo = STEREO;
    STEREO = 1;
    e.ric[0].setIdentity();
    e.ric[1].setIdentity();
    e.tic[0].setZero();
    e.tic[1].setZero();
    Eigen::Matrix<double, 7, 1> obs = Eigen::Matrix<double, 7, 1>::Zero();
    obs(2) = 1.;
    e.f_manager.feature.emplace_back(42, 0);
    auto &track = e.f_manager.feature.back();
    track.estimated_depth = 2.;
    for (int k = 0; k <= WINDOW_SIZE; ++k) {
        track.feature_per_frame.emplace_back(obs, 0.);
        track.feature_per_frame.back().rightObservation(obs);
    }
    std::set<int> rejected;
    auto &last = track.feature_per_frame.back();
    e.outliersRejection(rejected);
    EXPECT_EQ(e.currentInliers, 1);
    last.pointRight.x() = 15. / FOCAL_LENGTH;
    e.outliersRejection(rejected);
    EXPECT_LT(e.reprojectionPx, 1.);
    EXPECT_EQ(e.currentInliers, 0);
    last.pointRight.x() = 0.;
    last.point.x() = 15. / FOCAL_LENGTH;
    e.outliersRejection(rejected);
    EXPECT_EQ(e.currentInliers, 0);
    last.point.x() = 0.;
    last.is_stereo = false;
    e.outliersRejection(rejected);
    EXPECT_EQ(e.currentInliers, 1);
    e.motionBootstrap = true;
    e.outliersRejection(rejected);
    EXPECT_EQ(e.currentInliers, 0);
    e.motionBootstrap = false;
    last.is_stereo = true;
    e.Ps[WINDOW_SIZE].z() = 3.;
    e.outliersRejection(rejected);
    EXPECT_EQ(e.currentInliers, 0);
    EXPECT_EQ(rejected.count(42), 1u);
    STEREO = savedStereo;
}

TEST_F(VioGuard, ColdStartNeedsConsecutiveQuietStereoTracks) {
    decltype(e.featureBuf)::value_type image;
    for (int i = 0; i < 40; ++i) {
        image.second[i].resize(2);
        auto &measurement = image.second[i].front().second;
        measurement.setZero();
        measurement(5) = .05;
    }
    for (int i = 0; i < 80; ++i)
        e.inputIMU(9.21 + i * .01, e.g, Eigen::Vector3d::Zero());
    for (int i = 0; i < 4; ++i) EXPECT_FALSE(e.readyToStart(10., image.second));
    for (auto &point : image.second) point.second.front().second(5) = 0.;
    for (int i = 0; i < 3; ++i) EXPECT_EQ(e.readyToStart(10., image.second), i == 2);
    EXPECT_TRUE(e.gyroReferenceValid);
    EXPECT_EQ(e.quietFrames, 0);
}

TEST_F(VioGuard, DistantQuietTracksDoNotImplyZeroVelocity) {
    decltype(e.featureBuf)::value_type image;
    e.featureTracker.oakRectified = true;
    e.frame_count = 1;
    e.gyr_0.setZero();
    e.acc_0 = e.g;
    for (int i = 0; i < 40; ++i) {
        image.second[i].resize(2);
        e.f_manager.feature.emplace_back(i, 0);
        auto &track = e.f_manager.feature.back();
        Eigen::Matrix<double, 7, 1> obs = Eigen::Matrix<double, 7, 1>::Zero();
        obs(2) = 1.;
        obs(5) = .01;
        track.feature_per_frame.emplace_back(obs, 0.);
        track.feature_per_frame.emplace_back(obs, 0.);
        obs(0) -= .075 / 8.;
        track.feature_per_frame.back().rightObservation(obs);
    }
    for (int i = 0; i < 4; ++i) e.updateStillness(image.second);
    EXPECT_EQ(e.quietFrames, 0);
    for (auto &track : e.f_manager.feature)
        track.feature_per_frame.back().pointRight.x() = -.075 / 2.;
    for (int i = 0; i < 3; ++i) e.updateStillness(image.second);
    EXPECT_EQ(e.quietFrames, 3);
}

TEST_F(VioGuard, ImuTriggeredFaultUsesDetectionTimeWithFrozenImage) {
    e.curTime = 10.;
    e.optimizedTime = 10.;
    e.inputIMU(11.01, e.g, Eigen::Vector3d::Zero());
    EXPECT_STREQ("visual_timeout", e.resetReason.load());
    EXPECT_DOUBLE_EQ(e.healthTime(), 11.01);
}

TEST_F(VioGuard, GapReportsFirstReturningImuAndPreservesFirstReason) {
    e.curTime = 10.;
    e.lastImuTime = 10.05;
    e.inputIMU(10.3, e.g, Eigen::Vector3d::Zero());
    e.inputIMU(10.31, 10. * e.g, Eigen::Vector3d::Zero());
    EXPECT_STREQ("imu_gap", e.resetReason.load());
    EXPECT_DOUBLE_EQ(e.healthTime(), 10.3);
}

TEST_F(VioGuard, ImuFailureWhileResetPendingInvalidatesPrior) {
    e.curTime = 10.;
    e.lastImuTime = 10.;
    e.rememberGravity(9.);
    e.requestReset("lost_tracks");
    e.inputIMU(10.01, 10. * e.g, Eigen::Vector3d::Zero());
    EXPECT_STREQ("lost_tracks", e.resetReason.load());
    EXPECT_DOUBLE_EQ(e.healthTime(), 10.);
    EXPECT_FALSE(e.haveMotionPrior(10.01));
}

TEST_F(VioGuard, MotionCandidateCannotHideBiasBehindTilt) {
    e.rememberGravity(9.);
    e.motionBootstrap = true;
    e.Headers[WINDOW_SIZE - 1] = 9.92;
    const auto tilt = Eigen::AngleAxisd(.1, Eigen::Vector3d::UnitY()).toRotationMatrix();
    e.Rs[WINDOW_SIZE] = tilt;
    e.Bas[WINDOW_SIZE] = e.g - tilt.transpose() * e.g;
    ASSERT_GT(e.Bas[WINDOW_SIZE].norm(), .65);
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("motion_consistency", e.resetReason.load());
    EXPECT_FALSE(e.publishable());
}

TEST_F(VioGuard, EndOfTurnNeedsFreshWindowBeforeMotionHandoff) {
    e.rememberGravity(9.);
    e.motionBootstrap = true;
    e.Headers[WINDOW_SIZE - 1] = 9.92;
    const auto zero = Eigen::Vector3d::Zero();
    for (int j : {1, WINDOW_SIZE}) {
        e.pre_integrations[j] = new IntegrationBase(e.g, zero, zero, zero);
        e.pre_integrations[j]->sum_dt = .08;
    }
    // Uniform straight travel is allowed even with a quiet gyro.
    e.Vs[WINDOW_SIZE] = e.Vs[WINDOW_SIZE - 1] = Eigen::Vector3d(.2, 0, 0);
    e.Ps[WINDOW_SIZE].x() = .016;
    ASSERT_TRUE(e.motionStateValid());
    const auto turn = Eigen::Quaterniond(Eigen::AngleAxisd(.05, Eigen::Vector3d::UnitY()));
    e.pre_integrations[1]->delta_q = turn;
    EXPECT_FALSE(e.motionStateValid());
    e.pre_integrations[WINDOW_SIZE]->delta_q = turn;
    EXPECT_TRUE(e.motionStateValid());
}

TEST_F(VioGuard, HoldsVelocityImpulseDespiteManyInliers) {
    validateStart();
    setImuStep(Vector3d::Zero());
    e.Headers[WINDOW_SIZE] += .08;
    e.Vs[WINDOW_SIZE].x() = .18;
    e.Ps[WINDOW_SIZE].x() = .0072;
    ASSERT_TRUE(e.validateSolution());
    EXPECT_FALSE(e.publishable());
    e.Headers[WINDOW_SIZE] += .08;
    e.Vs[WINDOW_SIZE].setZero();
    e.Ps[WINDOW_SIZE].setZero();
    ASSERT_TRUE(e.validateSolution());
    EXPECT_TRUE(e.publishable());
    EXPECT_EQ(e.epoch, 0);
}

TEST_F(VioGuard, HoldsPositionImpulseEvenIfVelocityLooksNormal) {
    validateStart();
    setImuStep(Vector3d::Zero());
    e.Headers[WINDOW_SIZE] += .08;
    e.Ps[WINDOW_SIZE].x() = .055;
    ASSERT_TRUE(e.validateSolution());
    EXPECT_FALSE(e.publishable());
}

TEST_F(VioGuard, AcceptsImuSupportedAccelerationInRotatedWorld) {
    e.Rs[WINDOW_SIZE] = Eigen::AngleAxisd(M_PI / 2., Vector3d::UnitZ()).toRotationMatrix();
    validateStart();
    setImuStep(Vector3d(.18, 0., 0.));
    e.Headers[WINDOW_SIZE] += .08;
    e.Vs[WINDOW_SIZE].y() = .18;
    e.Ps[WINDOW_SIZE].y() = .0072;
    ASSERT_TRUE(e.validateSolution());
    EXPECT_TRUE(e.publishable());
}

namespace {
using Observation = Eigen::Matrix<double, 7, 1>;

void addPair(FeaturePerId &track, const Vector3d &point, const Vector3d &baseline)
{
    Observation image = Observation::Zero();
    image.head<3>() = point / point.z();
    track.feature_per_frame.emplace_back(image, 0.);
    const Vector3d right = point - baseline;
    image.head<3>() = right / right.z();
    track.feature_per_frame.back().rightObservation(image);
}

// A turn followed by 0.2 m/s of forward travel, with fresh stereo in
// the last two frames. The old optimized landmark depths are unusable.
void makeTurnExit(Estimator &e, bool moving)
{
    const int i = WINDOW_SIZE;
    e.featureTracker.oakRectified = true;
    e.rememberGravity(9.);
    e.motionBootstrap = true;
    e.ric[0].setIdentity();
    e.ric[1].setIdentity();
    e.tic[0].setZero();
    e.tic[1] = Vector3d(.075, 0., 0.);
    e.Headers[i - 1] = 9.92;
    const auto zero = Vector3d::Zero();
    for (int k : {1, i}) {
        e.pre_integrations[k] = new IntegrationBase(e.g, zero, zero, zero);
        e.pre_integrations[k]->sum_dt = .08;
    }
    e.pre_integrations[1]->delta_q = Quaterniond(AngleAxisd(.05, Vector3d::UnitY()));
    e.Vs[i] = e.Vs[i - 1] = Vector3d(.2, 0., 0.);
    e.Ps[i] = .08 * e.Vs[i];
    for (int k = 0; k < 42; ++k) {
        const Vector3d p(.18 * (k%7 - 3), .17 * (k/7 - 2), 1.3 + .08 * (k%5));
        e.f_manager.feature.emplace_back(k, i - 1);
        auto &track = e.f_manager.feature.back();
        track.estimated_depth = -1.;
        addPair(track, p, e.tic[1]);
        addPair(track, moving ? Vector3d(p - e.Ps[i]) : p, e.tic[1]);
    }
}
}

TEST_F(VioGuard, TurnExitRequiresRealTranslationOnBothCameras) {
    makeTurnExit(e, true);
    ASSERT_TRUE(e.motionStateValid());
    ASSERT_TRUE(e.validateSolution());
    EXPECT_FALSE(e.publishable());
    EXPECT_EQ(e.stableFrames, 1);
    e.quietFrames = 1;
    EXPECT_FALSE(e.motionStateValid());
    e.quietFrames = 0;
    for (auto &track : e.f_manager.feature)
        track.feature_per_frame.back().pointRight.x() += .04;
    EXPECT_FALSE(e.motionStateValid());
}

TEST_F(VioGuard, TurnExitDoesNotTrustCoastingVelocityAtAStop) {
    makeTurnExit(e, false);
    EXPECT_FALSE(e.motionStateValid());
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("motion_consistency", e.resetReason.load());
    EXPECT_FALSE(e.publishable());
}

TEST_F(VioGuard, TurnExitRejectsStaleOrSparseGeometry) {
    makeTurnExit(e, true);
    e.pre_integrations[WINDOW_SIZE]->sum_dt = .16;
    EXPECT_FALSE(e.motionStateValid());
    e.pre_integrations[WINDOW_SIZE]->sum_dt = .08;
    int n = 0;
    for (auto &track : e.f_manager.feature)
        if (++n > 11) track.feature_per_frame.back().is_stereo = false;
    EXPECT_FALSE(e.motionStateValid());
}

TEST_F(VioGuard, MotionSeedCanReanchorToFreshStereoButStillChecksGyroAndRightImage) {
    makeTurnExit(e, true);
    e.frame_count = WINDOW_SIZE;
    const Vector3d translation = e.Ps[WINDOW_SIZE];
    e.Ps[WINDOW_SIZE].setZero();
    e.featureTracker.oakRectified = false;
    EXPECT_FALSE(e.checkMotionSeed());
    e.featureTracker.oakRectified = true;
    e.Rs[WINDOW_SIZE] = AngleAxisd(.08, Vector3d::UnitY()).toRotationMatrix();
    EXPECT_FALSE(e.checkMotionSeed());
    e.Rs[WINDOW_SIZE].setIdentity();
    ASSERT_TRUE(e.checkMotionSeed());
    EXPECT_NEAR((e.Ps[WINDOW_SIZE] - translation).norm(), 0., 1e-4);
    for (auto &track : e.f_manager.feature)
        track.feature_per_frame.back().pointRight.y() += .07;
    EXPECT_FALSE(e.checkMotionSeed());
}

TEST_F(VioGuard, LastGyroSamplesBlockReleaseDuringBraking) {
    makeTurnExit(e, true);
    auto *latest = e.pre_integrations[WINDOW_SIZE];
    latest->delta_q = Quaterniond(AngleAxisd(.04, Vector3d::UnitY()));
    latest->gyr_buf.assign(16, Vector3d(0., .55, 0.));
    e.stableFrames = 7;
    ASSERT_TRUE(e.motionStateValid());
    for (size_t n = 12; n < 16; ++n)
        latest->gyr_buf[n].setZero();
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("motion_consistency", e.resetReason.load());
    EXPECT_FALSE(e.publishable());
}

TEST_F(VioGuard, TurnExitRejectsConcentratedMatches) {
    makeTurnExit(e, true);
    for (auto &track : e.f_manager.feature)
        for (auto &frame : track.feature_per_frame) {
            frame.point.y() *= .1;
            frame.pointRight.y() *= .1;
        }
    EXPECT_FALSE(e.motionStateValid());
}

TEST_F(VioGuard, MotionSeedRejectsUnusableStereoDepth) {
    makeTurnExit(e, true);
    e.frame_count = WINDOW_SIZE;
    for (auto &track : e.f_manager.feature)
        track.feature_per_frame.front().pointRight = track.feature_per_frame.front().point;
    EXPECT_FALSE(e.checkMotionSeed());
}

TEST_F(VioGuard, MovingOakRequiresTwoMoreCleanSolvesThanAColdStart) {
    makeTurnExit(e, true);
    const int i = WINDOW_SIZE;
    for (int k = 0; k < 10; ++k) {
        ASSERT_FALSE(e.publishable());
        ASSERT_TRUE(e.validateSolution());
        e.Ps[i - 1] = e.Ps[i];
        e.Ps[i] += .08 * e.Vs[i];
        e.Headers[i - 1] = e.Headers[i];
        e.Headers[i] += .08;
    }
    EXPECT_TRUE(e.publishable());
    EXPECT_FALSE(e.motionBootstrap);
}

TEST_F(VioGuard, RejectsStationaryDriftWithConflictingGyroBias) {
    e.featureTracker.oakRectified = true;
    validateStart();
    e.gyroReferenceValid = true;
    e.Bgs[WINDOW_SIZE].x() = .016;
    e.Headers[WINDOW_SIZE] += .08;
    e.Vs[WINDOW_SIZE].x() = .09;
    e.quietFrames = 1;
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("stationary_mismatch", e.resetReason.load());
    EXPECT_FALSE(e.publishable());
}

TEST_F(VioGuard, SolverIntervalFlowDistinguishesFlickerFromTravel) {
    makeTurnExit(e, false);
    e.frame_count = WINDOW_SIZE;
    e.gyr_0.setZero();
    e.acc_0 = e.g;
    decltype(e.featureBuf)::value_type image;
    for (auto &track : e.f_manager.feature) {
        image.second[track.feature_id].resize(2);
        track.feature_per_frame.back().velocity.x() = .03;
    }
    e.updateStillness(image.second);
    EXPECT_EQ(e.quietFrames, 1);
    for (auto &track : e.f_manager.feature) {
        auto &frame = track.feature_per_frame.back();
        frame.velocity.setZero();
        frame.point.x() += .004;
        frame.pointRight.x() += .004;
    }
    e.updateStillness(image.second);
    EXPECT_EQ(e.quietFrames, 0);
}

TEST_F(VioGuard, BriefStopPausesBothOutputsWithoutChangingOrigin) {
    e.featureTracker.oakRectified = true;
    validateStart();
    e.quietFrames = 3;
    e.Headers[WINDOW_SIZE] += .08;
    e.Vs[WINDOW_SIZE].x() = .08;
    ASSERT_TRUE(e.validateSolution());
    EXPECT_FALSE(e.publishable());
    EXPECT_EQ(e.weakFrames, 1);
    EXPECT_EQ(e.resetReason.load(), nullptr);
    e.Headers[WINDOW_SIZE] += .08;
    e.Vs[WINDOW_SIZE].setZero();
    ASSERT_TRUE(e.validateSolution());
    EXPECT_TRUE(e.publishable());
    EXPECT_EQ(e.epoch, 0);
}

TEST_F(VioGuard, PersistentStopDisagreementCannotResumeOnStaleMotion) {
    e.featureTracker.oakRectified = true;
    validateStart();
    e.quietFrames = 3;
    e.Vs[WINDOW_SIZE].x() = .08;
    for (int n = 0; n < 7; ++n) {
        e.Headers[WINDOW_SIZE] += .08;
        ASSERT_TRUE(e.validateSolution());
        EXPECT_FALSE(e.publishable());
    }
    e.Headers[WINDOW_SIZE] += .08;
    EXPECT_FALSE(e.validateSolution());
    EXPECT_STREQ("lost_tracks", e.resetReason.load());
    EXPECT_FALSE(e.publishable());
}

TEST_F(VioGuard, TighterStandstillPriorNeedsAValidatedGyroReference) {
    e.featureTracker.oakRectified = true;
    e.frame_count = WINDOW_SIZE;
    e.quietFrames = 3;
    e.gyroReferenceValid = true;
    auto cost = [&]() {
        ceres::Problem problem;
        auto *state = e.para_SpeedBias[WINDOW_SIZE];
        std::fill_n(state, 9, 0.);
        state[0] = .04;
        e.addRoverPriors(problem);
        double value = 0.;
        EXPECT_TRUE(problem.Evaluate(ceres::Problem::EvaluateOptions{}, &value, nullptr, nullptr, nullptr));
        return value;
    };
    const double cold = cost();
    e.stableFrames = 8;
    EXPECT_GT(cost(), 4 * cold);
    e.Bgs[WINDOW_SIZE].x() = .018;
    EXPECT_NEAR(cost(), cold, 1e-6);
    e.Bgs[WINDOW_SIZE].setZero();
    e.gyroReferenceValid = false;
    EXPECT_NEAR(cost(), cold, 1e-6);
    e.quietFrames = 2;
    EXPECT_DOUBLE_EQ(cost(), 0.);
}

TEST_F(VioGuard, PredictsAUnitRotationAcrossAVisualPause) {
    e.latest_time = 10.;
    e.latest_Q.setIdentity();
    e.latest_P.setZero();
    e.latest_V.setZero();
    e.latest_Ba.setZero();
    e.latest_Bg.setZero();
    e.latest_acc_0 = e.g;
    const Vector3d omega(0., 0., 1.5);
    e.latest_gyr_0 = omega;
    for (int k = 1; k <= 50; ++k)
        e.fastPredictIMU(10. + .005 * k, e.g, omega);
    EXPECT_NEAR(e.latest_Q.norm(), 1., 1e-12);
    EXPECT_NEAR(AngleAxisd(e.latest_Q).angle(), .375, 5e-6);
    EXPECT_LT(e.latest_V.norm(), 1e-10);
    EXPECT_LT(e.latest_P.norm(), 1e-10);
}
