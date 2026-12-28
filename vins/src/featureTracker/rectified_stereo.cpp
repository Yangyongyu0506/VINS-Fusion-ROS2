#include "rectified_stereo.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace oak {
namespace {
constexpr int kRadius = 8;
constexpr int kMaxDisparity = 180;
constexpr int kBudget = 144;

// Search a single epipolar line. The extra pixels let zero and out-of-range
// disparities win outright instead of being clamped to an admissible depth.
bool findPeak(const cv::Mat &from, const cv::Mat &to, int x, int y, int sign,
              float &disparity)
{
    const int radius = kRadius;
    if (x < radius || x + radius >= from.cols ||
        y < radius || y + radius >= from.rows)
        return false;
    constexpr int length = kMaxDisparity + 7;
    const int first = std::max(radius, x - (sign < 0 ? kMaxDisparity : 0) - 3);
    const int last = std::min(to.cols - radius - 1, x + (sign > 0 ? kMaxDisparity : 0) + 3);
    const int width = last - first + 1;
    if (width < 9) return false;

    // Sample every other pixel on the smoothed patch, but score every
    // disparity at single-pixel steps. Keep candidate pixels contiguous.
    int sums[length]{}, squares[length]{}, products[length]{};
    int total = 0, square = 0;
    for (int j = -radius; j <= radius; j += 2)
    {
        const uchar *a = from.ptr<uchar>(y + j) + x;
        const uchar *b = to.ptr<uchar>(y + j) + first;
        for (int k = -radius; k <= radius; k += 2)
        {
            const int v = a[k];
            total += v;
            square += v * v;
            for (int i = 0; i < width; ++i)
            {
                const int u = b[i + k];
                sums[i] += u;
                squares[i] += u * u;
                products[i] += u * v;
            }
        }
    }
    constexpr int n = (kRadius + 1) * (kRadius + 1);
    const float variance = n * square - total * total;
    if (variance < n * n * 16) return false;
    float s[length];
    for (int i = 0; i < width; ++i)
    {
        const int var = n * squares[i] - sums[i] * sums[i];
        s[i] = var >= n * n * 16 ?
            (n * products[i] - total * sums[i]) / std::sqrt(variance * var) : -1.f;
    }
    const int best = std::max_element(s, s + width) - s;
    if (best == 0 || best + 1 == width || s[best] < .82f) return false;
    for (int i = 0; i < width; ++i)
        if (std::abs(i - best) > 3 && s[best] - s[i] < .055f) return false;

    const float curve = 2 * s[best] - s[best - 1] - s[best + 1];
    if (curve < .006f) return false;
    const float offset = .5f * (s[best + 1] - s[best - 1]) / curve;
    disparity = sign * (first + best + offset - x);
    return disparity >= 1.f && disparity <= kMaxDisparity;
}
}

bool ExposureGuard::skip(const cv::Mat &left, double stamp)
{
    CV_Assert(left.type() == CV_8UC1 && !left.empty());
    int dark = 0, total = 0;
    for (int y = 0; y < left.rows; y += 4)
    {
        const uchar *row = left.ptr<uchar>(y);
        for (int x = 0; x < left.cols; x += 4)
        {
            dark += row[x] < 5;
            ++total;
        }
    }
    // A sudden clipped exposure can destroy every track for one frame.
    // Keep the previous reference for at most one 25 Hz period. Sustained
    // darkness and an actual blackout must reach the usual loss detector.
    const float fraction = static_cast<float>(dark) / total;
    const double dt = stamp - lastStamp_;
    const bool drop = lastStamp_ >= 0. && dt > 0. && dt < .06 &&
        previousDark_ < .35f && fraction > .55f && fraction < .99f &&
        fraction - previousDark_ > .40f;
    lastStamp_ = stamp;
    previousDark_ = fraction;
    return drop;
}

void recoverStereo(const cv::Mat &left, const cv::Mat &right,
                   const std::vector<cv::Point2f> &points,
                   std::vector<cv::Point2f> &matches, std::vector<uchar> &valid)
{
    CV_Assert(points.size() == matches.size() && points.size() == valid.size());
    int count = std::count_if(valid.begin(), valid.end(), [](uchar value) { return value != 0; });
    if (count >= kStereoTrigger || points.empty()) return;
    CV_Assert(left.type() == CV_8UC1 && right.type() == CV_8UC1 && left.size() == right.size());

    // Match the raw pair. Independent CLAHE tiles can change the appearance
    // of the same patch when a foreground object has a large disparity.
    cv::Mat a, b;
    cv::GaussianBlur(left, a, cv::Size(5, 5), 1.);
    cv::GaussianBlur(right, b, cv::Size(5, 5), 1.);
    int attempts = 0;
    // The tracker puts persistent tracks first and newly detected corners last.
    for (size_t i = 0; i < points.size() && count < kStereoTarget && attempts < kBudget; ++i)
    {
        if (valid[i]) continue;
        ++attempts;
        const int x = cvRound(points[i].x), y = cvRound(points[i].y);
        float forward, backward;
        if (!findPeak(a, b, x, y, -1, forward) ||
            !findPeak(b, a, cvRound(x - forward), y, 1, backward) ||
            std::abs(forward - backward) > .5f)
            continue;

        const cv::Point2f candidate(points[i].x - .5f * (forward + backward), points[i].y);
        bool duplicate = false;
        for (size_t j = 0; j < valid.size(); ++j)
            if (valid[j] && cv::norm(matches[j] - candidate) < 3.)
            {
                duplicate = true;
                break;
            }
        if (duplicate) continue;
        matches[i] = candidate;
        valid[i] = 1;
        ++count;
    }
}
}
