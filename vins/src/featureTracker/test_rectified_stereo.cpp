#include "rectified_stereo.h"
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace {
std::vector<cv::Point2f> grid()
{
    std::vector<cv::Point2f> points;
    for (int y = 40; y <= 340; y += 60)
        for (int x = 220; x <= 580; x += 60)
            points.emplace_back(x + .25f, y + .25f);
    return points;
}

cv::Mat shifted(const cv::Mat &left, int disparity)
{
    cv::Mat right(left.size(), left.type(), cv::Scalar(70));
    const int width = left.cols - disparity;
    left(cv::Rect(disparity, 0, width, left.rows)).convertTo(
        right(cv::Rect(0, 0, width, left.rows)), CV_8U, .9, 23.);
    return right;
}
}

TEST(RectifiedStereo, RecoversLargeDisparityWithIndependentBrightness)
{
    cv::Mat left(400, 640, CV_8U);
    cv::RNG(41).fill(left, cv::RNG::UNIFORM, 78, 178);
    auto points = grid();
    points.push_back(points[1]);
    std::vector<cv::Point2f> matches(points.size());
    std::vector<uchar> valid(points.size());
    matches[0] = cv::Point2f(80, 41);
    valid[0] = 1;
    oak::recoverStereo(left, shifted(left, 111), points, matches, valid);
    EXPECT_EQ(matches[0], cv::Point2f(80, 41));
    EXPECT_GE(std::count(valid.begin(), valid.end(), 1), 20);
    for (size_t i = 1; i < valid.size(); ++i)
    {
        if (!valid[i]) continue;
        EXPECT_NEAR(points[i].x - matches[i].x, 111., .3);
        EXPECT_EQ(points[i].y, matches[i].y);
    }
    EXPECT_FALSE(valid.back());
}

TEST(RectifiedStereo, DoesNotReuseARightPatchOrReadAcrossBorders)
{
    cv::Mat left(400, 640, CV_8U);
    cv::RNG(52).fill(left, cv::RNG::UNIFORM, 50, 200);
    std::vector<cv::Point2f> points{{310, 120}, {310, 120}, {0, 0}, {639, 399}, {5, 220}};
    std::vector<cv::Point2f> matches(points.size());
    std::vector<uchar> valid(points.size());
    oak::recoverStereo(left, shifted(left, 102), points, matches, valid);
    EXPECT_EQ(valid, (std::vector<uchar>{1, 0, 0, 0, 0}));
}

TEST(RectifiedStereo, RejectsFlatPeriodicZeroAndOutOfRangeDisparities)
{
    const auto rejected = [](const cv::Mat &a, const cv::Mat &b) {
        auto points = grid();
        std::vector<cv::Point2f> matches(points.size());
        std::vector<uchar> valid(points.size());
        oak::recoverStereo(a, b, points, matches, valid);
        EXPECT_EQ(std::count(valid.begin(), valid.end(), 1), 0);
    };
    cv::Mat left(400, 640, CV_8U, cv::Scalar(80));
    rejected(left, shifted(left, 75));
    cv::Mat tile(400, 16, CV_8U);
    cv::RNG(123).fill(tile, cv::RNG::UNIFORM, 20, 220);
    cv::repeat(tile, 1, 40, left);
    rejected(left, shifted(left, 80));
    cv::RNG(32).fill(left, cv::RNG::UNIFORM, 50, 190);
    rejected(left, left);
    rejected(left, shifted(left, 182));
}

TEST(RectifiedStereo, LeavesHealthyObservationsUntouched)
{
    cv::Mat left(400, 640, CV_8U);
    cv::RNG(88).fill(left, cv::RNG::UNIFORM, 50, 180);
    const auto points = grid();
    auto matches = points;
    std::vector<uchar> valid(points.size());
    std::fill_n(valid.begin(), oak::kStereoTrigger, 1);
    const auto before = valid;
    oak::recoverStereo(left, shifted(left, 85), points, matches, valid);
    EXPECT_EQ(matches, points);
    EXPECT_EQ(valid, before);
}

TEST(ExposureGuard, PreservesOnlyOneReferenceThroughClipping)
{
    oak::ExposureGuard guard;
    cv::Mat normal(400, 640, CV_8U, cv::Scalar(90));
    cv::Mat clipped = normal.clone();
    clipped.rowRange(0, 300).setTo(0);
    EXPECT_FALSE(guard.skip(normal, 1.));
    EXPECT_TRUE(guard.skip(clipped, 1.04));
    EXPECT_FALSE(guard.skip(clipped, 1.08));
    EXPECT_FALSE(guard.skip(normal, 1.12));
    EXPECT_FALSE(guard.skip(clipped, 1.32));
    EXPECT_FALSE(guard.skip(normal, 1.36));
    EXPECT_FALSE(guard.skip(cv::Mat::zeros(normal.size(), CV_8U), 1.40));
    oak::ExposureGuard cold;
    EXPECT_FALSE(cold.skip(clipped, 4.));
}

TEST(RectifiedStereo, ResolvesSubpixelShiftInWeakTexture)
{
    cv::Mat left(400, 640, CV_8U), right;
    cv::RNG(191).fill(left, cv::RNG::UNIFORM, 100, 156);
    const cv::Matx23d shift(1., 0., -26.375, 0., 1., 0.);
    cv::warpAffine(left, right, shift, left.size(), cv::INTER_LINEAR);
    auto points = grid();
    std::vector<cv::Point2f> matches(points.size());
    std::vector<uchar> valid(points.size());
    oak::recoverStereo(left, right, points, matches, valid);
    EXPECT_GE(std::count(valid.begin(), valid.end(), 1), 12);
    for (size_t i = 0; i < points.size(); ++i)
        if (valid[i]) EXPECT_NEAR(points[i].x - matches[i].x, 26.375, .35);
}
