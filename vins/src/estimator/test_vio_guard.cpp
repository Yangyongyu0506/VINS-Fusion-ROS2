#include <gtest/gtest.h>
#include "estimator.h"

class VioGuard : public ::testing::Test {
 protected:
    Estimator e;
    void SetUp() override {
        e.roverGuard = true;
        e.Headers[WINDOW_SIZE] = 10.;
        e.stereoMatches = 60;
        e.f_manager.last_track_num = 90;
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
