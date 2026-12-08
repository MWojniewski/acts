// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "ActsExamples/TrackFinding/AdaptiveHoughTransformSeeder.hpp"

#include "Acts/Utilities/ScopedTimer.hpp"
#include "ActsExamples/EventData/SpacePoint.hpp"
#include "ActsExamples/Framework/AlgorithmContext.hpp"
#include <chrono>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <map>
#include <numeric>
#include <stdexcept>

namespace ActsExamples {

AdaptiveHoughTransformSeeder::AdaptiveHoughTransformSeeder(
    const Config &cfg, std::unique_ptr<const Acts::Logger> logger)
    : IAlgorithm("AdaptiveHoughTransformSeeder", std::move(logger)),
      m_cfg(cfg),
      m_bFieldA(static_cast<float>(1.0 / cfg.inverseA)) {
  if (m_cfg.inputSpacePoints.empty()) {
    throw std::invalid_argument(
        "AdaptiveHoughTransformSeeder: Input space points collection name "
        "empty");
  }
  if (m_cfg.outputSeeds.empty()) {
    throw std::invalid_argument(
        "AdaptiveHoughTransformSeeder: Output seeds collection name empty");
  }

  m_inputSpacePoints.initialize(m_cfg.inputSpacePoints);
  m_outputSeeds.initialize(m_cfg.outputSeeds);
}

// When traversing parameters space in various directions it is useful
// to record the "path".
// Acts::Experimental::HoughAccumulatorSection has simple functionality allowing
// that in a form of a plain vector of floats. These numbers need to be accessed
// consistently, thus this indices.
namespace {
constexpr unsigned int phiSplitMinIndex = 0;
constexpr unsigned int phiSplitWidthIndex = 1;
constexpr unsigned int zSplitMinIndex = 2;
constexpr unsigned int zSplitWidthIndex = 3;
constexpr unsigned int cotThetaSplitMinIndex = 4;
constexpr unsigned int cotThetaSplitWidthIndex = 5;
}  // namespace

ProcessCode AdaptiveHoughTransformSeeder::execute(
    const AlgorithmContext &ctx) const {
  using Clock = std::chrono::steady_clock;
  auto ms = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };

  std::vector<unsigned> sizes;

  const auto t0 = Clock::now();
  const SpacePointContainer &spacePoints = m_inputSpacePoints(ctx);

  std::vector<PreprocessedMeasurement> measurements;
  preparePreprocessedMeasurements(spacePoints, measurements);
  sizes.push_back(measurements.size());
  const auto t1 = Clock::now();

  std::vector<Acts::Experimental::HoughAccumulatorSection> stack1;
  fillStackPhiSplit(stack1, measurements);
  const auto t2 = Clock::now();
  sizes.push_back(stack1.size());

  for (auto &section : stack1) {
    section.updateDimensions(2.0f * m_cfg.zRange, 2.0f * m_cfg.cotThetaRange,
                             -m_cfg.zRange, -m_cfg.cotThetaRange);
  }
  std::vector<Acts::Experimental::HoughAccumulatorSection> stack2;
  processStackZCotThetaSplit(stack1, stack2, measurements);
  sizes.push_back(stack2.size());
  if (m_cfg.doSecondPhase) {
    for (auto &section : stack2) {
      section.setHistory(zSplitMinIndex, section.xBegin());
      section.setHistory(zSplitWidthIndex, section.xSize());
      section.setHistory(cotThetaSplitMinIndex, section.yBegin());
      section.setHistory(cotThetaSplitWidthIndex, section.ySize());
    }
  }
  const auto t3 = Clock::now();

  for (auto &section : stack2) {
    section.updateDimensions(
        section.history(phiSplitWidthIndex), 2.0f * m_cfg.qOverPtMin,
        section.history(phiSplitMinIndex), -m_cfg.qOverPtMin);
    section.setDivisionLevel(0);
  }

  processStackQOverPtPhi(stack2, stack1, measurements);
  const auto t4 = Clock::now();

  sizes.push_back(stack1.size());

  std::vector<Phase1Candidate> phase1Candidates;
  processQOverPtPhiSlidingWindow(stack1, phase1Candidates, measurements);

  sizes.push_back(phase1Candidates.size());

  const auto t5 = Clock::now();

  std::vector<SeedCandidate> stack3;
  if (m_cfg.doSecondPhase) {
    processStackZCotTheta(phase1Candidates, stack3, measurements);
  }
  const auto t6 = Clock::now();

  std::vector<SeedCandidate> selectedCandidates;
  if (m_cfg.doSecondPhase) {
    selectedCandidates = std::move(stack3);
  } else {
    selectedCandidates.reserve(phase1Candidates.size());
    for (auto &candidate : phase1Candidates) {
      selectedCandidates.push_back(
          {{candidate.indices[0], candidate.indices[1], candidate.indices[2]}});
    }
  }
  sizes.push_back(selectedCandidates.size());
  SeedContainer seeds;
  seeds.assignSpacePointContainer(spacePoints);
  seeds.reserve(selectedCandidates.size());
  makeSeeds(seeds, selectedCandidates, measurements);
  sizes.push_back(seeds.size());
  const auto t7 = Clock::now();

  m_outputSeeds(ctx, std::move(seeds));

  ACTS_INFO("AHT_BENCH," << ctx.eventNumber << ","
            << ms(t0, t1) << ","   // prep
            << ms(t1, t2) << ","   // phiSplit
            << ms(t2, t3) << ","   // zCotSplit
            << ms(t3, t4) << ","   // qOverPtPhi_tree
            << ms(t4, t5) << ","   // slidingWindow_phase1
            << ms(t5, t6) << ","   // slidingWindow_phase2
            << ms(t6, t7) << ","   // makeSeeds
            << ms(t0, t7));        // total_AHT
  ACTS_INFO("AHT_SIZES," << ctx.eventNumber << "," << sizes[0] << ","
            << sizes[1] << "," << sizes[2] << "," << sizes[3] << ","
            << sizes[4] << "," << sizes[5] << "," << sizes[6]);

  return ProcessCode::SUCCESS;
}

void AdaptiveHoughTransformSeeder::preparePreprocessedMeasurements(
    const SpacePointContainer &spacePoints,
    std::vector<PreprocessedMeasurement> &measurements) const {
  ACTS_DEBUG("Inserting " << spacePoints.size()
                          << " space points from collection\""
                          << m_cfg.inputSpacePoints << "\"");

  for (const ConstSpacePointProxy sp : spacePoints) {
    const float rVal = sp.r();
    const float phi = std::atan2(sp.y(), sp.x());
    const float invr = 1.0f / rVal;
    measurements.emplace_back(rVal, invr, phi, sp.z(), sp.index());
    // wrap phi by duplicating some seeds
    if (phi < -std::numbers::pi + m_cfg.phiWrap * std::numbers::pi) {
      measurements.emplace_back(rVal, invr, phi + 2 * std::numbers::pi, sp.z(),
                                sp.index());
    }
    if (phi > std::numbers::pi - m_cfg.phiWrap * std::numbers::pi) {
      measurements.emplace_back(rVal, invr, phi - 2 * std::numbers::pi, sp.z(),
                                sp.index());
    }
  }

  ACTS_DEBUG("Total number of " << measurements.size()
                                << " used to account for phi wrapping");
}

void AdaptiveHoughTransformSeeder::fillStackPhiSplit(
    std::vector<Acts::Experimental::HoughAccumulatorSection> &stack,
    const std::vector<PreprocessedMeasurement> &measurements) const {
  //Acts::ScopedTimer st("splitInQuadrants", logger());
  const int nSplits = 215;
  const auto wedgeWidth = static_cast<float>(2.0 * std::numbers::pi / nSplits);
  constexpr float wedgeOverlap = 1.05f;

  // Create the empty phi wedges.
  stack.reserve(nSplits);
  for (int phiIndex = 0; phiIndex < nSplits; phiIndex++) {
    const auto startPhi = static_cast<float>(
        wedgeWidth * static_cast<float>(phiIndex) - std::numbers::pi);
    stack.emplace_back(wedgeOverlap * wedgeWidth, 2.0f * m_cfg.qOverPtMin,
                       startPhi, -m_cfg.qOverPtMin);
    stack.back().setHistory(phiSplitMinIndex, startPhi);
    stack.back().setHistory(phiSplitWidthIndex, wedgeWidth);
  }

  // Assign measurements to wedges analytically. The line
  //   y(x) = invr * inverseA * (x - phi)
  // is monotone and, the wedge y-range [-qOverPtMin, qOverPtMin] being
  // symmetric, stays inside it exactly on the x-interval
  //   [phi - qOverPtMin / |invr * inverseA|,
  //    phi + qOverPtMin / |invr * inverseA|]
  // regardless of the slope sign, so a measurement belongs to every wedge
  // whose x-range
  //   [j * width - pi, j * width - pi + overlap * width]
  // intersects this interval, which yields the covered wedge range directly.
  // This avoids evaluating the line functor for every (measurement, wedge)
  // pair; only the two edge wedges are re-checked with the exact isLineInside
  // test to absorb float rounding of the stored section bounds.
  const double qOverPtMax = static_cast<double>(m_cfg.qOverPtMin);
  const double width = static_cast<double>(wedgeWidth);
  const double overlap = static_cast<double>(wedgeOverlap);
  for (unsigned index = 0; index < measurements.size(); ++index) {
    const PreprocessedMeasurement &m = measurements[index];
    const double halfSpan =
        std::abs(qOverPtMax / (m.invr * m_cfg.inverseA));
    const double xLo = m.phi - halfSpan;
    const double xHi = m.phi + halfSpan;
    int jLo =
        static_cast<int>(std::ceil((xLo + std::numbers::pi) / width - overlap));
    int jHi = static_cast<int>(std::floor((xHi + std::numbers::pi) / width));
    jLo = std::clamp(jLo, 0, nSplits - 1);
    jHi = std::clamp(jHi, 0, nSplits - 1);
    for (int j = jLo; j <= jHi; ++j) {
      Acts::Experimental::HoughAccumulatorSection &section =
          stack[static_cast<std::size_t>(j)];
      if ((j == jLo || j == jHi) &&
          !section.isLineInside(
              std::bind_front(m_qOverPtPhiLineParams, std::cref(m)))) {
        continue;
      }
      section.indices().push_back(index);
    }
  }

  for (const auto &section : stack) {
    ACTS_DEBUG("Initial split " << section.count()
                                << " for region starting from "
                                << section.xBegin());
    for (unsigned index : section.indices()) {
      const PreprocessedMeasurement &m = measurements[index];
      ACTS_DEBUG("phi section "
                 << section.xBegin() << " x: " << std::cos(m.phi) / m.invr
                 << " y: " << std::sin(m.phi) / m.invr << " z: " << m.z);
    }
  }
}

void AdaptiveHoughTransformSeeder::processStackQOverPtPhi(
    std::vector<Acts::Experimental::HoughAccumulatorSection> &input,
    std::vector<Acts::Experimental::HoughAccumulatorSection> &output,
    const std::vector<PreprocessedMeasurement> &measurements) const {
  struct Stats {
    double drilledArea{};
    double acceptedArea{};
    int nDrilledSectionsStandard{};
    int nDrilledSectionsExtra{};
    int nAcceptedLines{};
    int nAcceptedSections{};
    int discardedByThresholdCut{};
    int discardedByCrossingCut{};
  };
  std::map<int, Stats> sStat;
  ExplorationOptions opt;
  opt.xMinBinSize = m_cfg.phiMinBinSize;
  opt.yMinBinSize = m_cfg.qOverPtMinBinSize;
  opt.lineFunctor = m_qOverPtPhiLineParams;
  opt.decisionFunctor =
      [&sStat, &cfg = m_cfg](
          const Acts::Experimental::HoughAccumulatorSection &section,
          const std::vector<PreprocessedMeasurement> &) {
        using enum HoughAccumulatorSection::Decision;

        if (section.count() < cfg.threshold) {
          sStat[section.divisionLevel()].discardedByThresholdCut += 1;
          return Discard;
        }

        if (section.divisionLevel() <= cfg.maxDivision - 1) {
          sStat[section.divisionLevel()].nDrilledSectionsStandard++;
          sStat[section.divisionLevel()].drilledArea +=
              section.xSize() * section.ySize();
          return Drill;
        }

        if (section.count() >= cfg.threshold &&
            section.xSize() <= cfg.phiMinBinSize &&
            section.ySize() <= cfg.qOverPtMinBinSize) {
          sStat[section.divisionLevel()].nAcceptedSections++;
          sStat[section.divisionLevel()].nAcceptedLines += section.count();
          sStat[section.divisionLevel()].acceptedArea +=
              section.xSize() * section.ySize();
          return Accept;
        }
        sStat[section.divisionLevel()].drilledArea +=
            section.xSize() * section.ySize();
        sStat[section.divisionLevel()].nDrilledSectionsExtra++;
        return Drill;
      };

  exploreHoughParametersSpace(input, measurements, opt, output);
  const unsigned nl = std::accumulate(
      output.begin(), output.end(), 0,
      [](unsigned sum, const Acts::Experimental::HoughAccumulatorSection &s) {
        return sum + s.count();
      });
  ACTS_VERBOSE("Phi - qOverPt scan finds "
               << output.size() << " solutions, included measurements " << nl);
  ACTS_VERBOSE("size " << sStat.size());
  ACTS_VERBOSE("===========================================================");
  ACTS_VERBOSE(" [Q/pT - Phi] process stats ");
  ACTS_VERBOSE("===========================================================");
  for (const auto &[div, stats] : sStat) {
    ACTS_VERBOSE(
        "Lvl: " << div << " | Cut(Thresh): " << stats.discardedByThresholdCut
                << " | Cut(Cross): " << stats.discardedByCrossingCut
                << " | Area(Drill): " << stats.drilledArea
                << " | nSections(Drill_standard): "
                << stats.nDrilledSectionsStandard
                << " | nSections(Drill_expand): " << stats.nDrilledSectionsExtra
                << " | Area(Accept): " << stats.acceptedArea
                << " | nSections(Accept): " << stats.nAcceptedSections
                << " | nLines(Accept): " << stats.nAcceptedLines);
  }
  ACTS_VERBOSE("===========================================================");
}

// Phase 1 cluster extraction in (phi, q/pT) parameter space: Here the
// horizontal axis is x = phi and the vertical axis is y = q/pT. Track
// trajectories follow: phi = phi_meas + (q/pT) * r * A. Because the field
// factor A is small, lines in this plane are nearly vertical (steep slope in
// q/pT vs phi). Slicing horizontally at fixed y = q/pT (checkPoints) and
// evaluating intersections along x = phi (xVals) therefore yields sharp cluster
// localization. After sorting xVals in, a greedy two-pointer sliding
// window collects the first dense bundle of at least `threshold` lines within
// `maxSpread` and packages all participating measurement indices into a
// Phase1Candidate.
void AdaptiveHoughTransformSeeder::findClustersQOverPtPhi(
    const Acts::Experimental::HoughAccumulatorSection &section,
    std::span<const float> checkPoints,
    const std::vector<PreprocessedMeasurement> &measurements,
    const LineFunctor &lineFunctor, float maxSpread,
    std::vector<Phase1Candidate> &output) const {
  const unsigned cnt = section.count();
  const unsigned reqLines = m_cfg.threshold;

  if (cnt < reqLines) {
    return;
  }

  struct LinePoint {
    float x;
    unsigned idx;
    bool operator<(const LinePoint &other) const { return x < other.x; }
  };

  std::vector<LinePoint> xVals;
  xVals.reserve(cnt);

  // Slice horizontally at fixed y = q/pT and evaluate x = phi intersections
  for (float yCheck : checkPoints) {
    xVals.clear();

    for (unsigned i = 0; i < cnt; ++i) {
      unsigned measIdx = section.indices()[i];
      const auto &m = measurements[measIdx];

      xVals.push_back({lineFunctor(m, yCheck), measIdx});
    }

    // Sort phi (x) intersections to find dense line crossings via 1D scan
    std::sort(xVals.begin(), xVals.end());

    unsigned start = 0;
    unsigned end = reqLines - 1;

    // Two-pointer greedy sliding window along phi (x)
    while (end < cnt) {
      while (end < cnt && xVals[end].x - xVals[start].x <= maxSpread) {
        ++end;
      }
      if (end - start >= reqLines) {
        std::vector<unsigned> clusteredIndices;
        clusteredIndices.reserve(end - start);
        for (unsigned k = start; k < end; ++k) {
          clusteredIndices.push_back(xVals[k].idx);
        }

        // // Sort measurement indices to form a canonical key for hash
        // // deduplication
        // std::sort(clusteredIndices.begin(), clusteredIndices.end());

        // if (uniqueClusters.insert(clusteredIndices).second) {
        //   Phase1Candidate candidate;
        //   candidate.indices = std::move(clusteredIndices);
        //   candidate.zMin = section.history(zSplitMinIndex);
        //   candidate.zWidth = section.history(zSplitWidthIndex);
        //   candidate.cotThetaMin = section.history(cotThetaSplitMinIndex);
        //   candidate.cotThetaWidth = section.history(cotThetaSplitWidthIndex);
        //   output.push_back(std::move(candidate));
        //   break;
        // }

        Phase1Candidate candidate;
          candidate.indices = std::move(clusteredIndices);
          candidate.zMin = section.history(zSplitMinIndex);
          candidate.zWidth = section.history(zSplitWidthIndex);
          candidate.cotThetaMin = section.history(cotThetaSplitMinIndex);
          candidate.cotThetaWidth = section.history(cotThetaSplitWidthIndex);
          output.push_back(std::move(candidate));
          break;

      }
      ++start;
    }
  }
}

void AdaptiveHoughTransformSeeder::processQOverPtPhiSlidingWindow(
    const std::vector<Acts::Experimental::HoughAccumulatorSection> &input,
    std::vector<Phase1Candidate> &output,
    const std::vector<PreprocessedMeasurement> &measurements) const {


  const float maxXSpread = m_cfg.phiMinBinSize * 0.35f;
  const unsigned reqLines = m_cfg.threshold;
  constexpr std::size_t kNumCheckPoints = 1;

  for (const auto &section : input) {
    if (section.count() < reqLines) {
      continue;
    }

    const float yBottom = section.yBegin();
    const float yTop = yBottom + section.ySize();

    // Since sections entering this step are already subdivided down to
    // phiMinBinSize x qOverPtMinBinSize, evaluating at the y = q/pT midpoint
    // accurately captures the crossing bundle.
    const std::array<float, kNumCheckPoints> checkPoints = {
        std::lerp(yBottom, yTop, 0.5f)};

    findClustersQOverPtPhi(section, checkPoints, measurements,
                           m_phiQOverPtLineParams, maxXSpread,
                           output);
  }
}

// Phase 2 cluster extraction and triplet verification in (z, cot(theta)) space:
// In contrast to Phase 1, the horizontal axis is x = z (vertex z) and the
// vertical axis is y = cot(theta). Track trajectories follow:
// cot(theta) = (z_meas - z) / r = -z / r + z_meas / r. The slope (-1/r) is
// shallow and lines run nearly horizontally. Slicing vertically at fixed x = z
// (checkPoints) and evaluating intersections along y = cot(theta) (yVals)
// therefore provides sharp cluster localization. Within each dense cot(theta)
// window of at least `threshold` lines, we perform in-place radial verification
// to form a physical 3-point seed:
//   1. Identify minR and maxR space points.
//   2. Require total radial span (maxR - minR >= 2 * minDeltaR) and at least
//      one intermediate point separated by > minDeltaR from both extremes.
//   3. Canonicalize and deduplicate the resulting 3-index array via Array3Hash.
void AdaptiveHoughTransformSeeder::findClustersZCotTheta(
    const std::vector<unsigned> &indices, std::span<const float> checkPoints,
    const std::vector<PreprocessedMeasurement> &measurements,
    const LineFunctor &lineFunctor, float maxSpread,
    std::unordered_set<std::array<unsigned, 3>, Array3Hash> &uniqueClusters,
    std::vector<SeedCandidate> &output) const {
  const unsigned cnt = indices.size();
  const unsigned reqLines = m_cfg.threshold;

  if (cnt < reqLines) {
    return;
  }

  struct LinePoint {
    float y;
    unsigned idx;
    bool operator<(const LinePoint &other) const { return y < other.y; }
  };

  std::vector<LinePoint> yVals(cnt);

  // Slice vertically at fixed x = z and evaluate y = cot(theta) intersections
  for (float xCheck : checkPoints) {
    for (unsigned i = 0; i < cnt; ++i) {
      unsigned measIdx = indices[i];
      const auto &m = measurements[measIdx];

      yVals[i].y = lineFunctor(m, xCheck);
      yVals[i].idx = measIdx;
    }

    // Sort cot(theta) intersections to find dense crossings
    std::sort(yVals.begin(), yVals.end());

    // 1D sliding window scan along cot(theta) with radial triplet verification
    for (unsigned i = 0; i <= cnt - reqLines; ++i) {
      if (yVals[i + reqLines - 1].y - yVals[i].y <= maxSpread) {
        const float baseY = yVals[i].y;

        double minR = measurements[yVals[i].idx].r;
        double maxR = minR;
        unsigned clusterEndIdx = cnt;
        unsigned idxMax = i;
        unsigned idxMin = i;
        unsigned idxMid = i;

        // Find radial bounds (minR and maxR) within the current dense cluster
        for (unsigned j = i; j < cnt; ++j) {
          if (yVals[j].y - baseY <= maxSpread) {
            const double r = measurements[yVals[j].idx].r;
            if (r < minR) {
              minR = r;
              idxMin = j;
            } else if (r > maxR) {
              maxR = r;
              idxMax = j;
            }
          } else {
            clusterEndIdx = j;
            break;
          }
        }

        // // Verify that an intermediate space point exists with sufficient
        // // radial separation (> minDeltaR) from both inner and outer points
        // bool validRSpread = false;
        // for (unsigned j = i; j < clusterEndIdx; ++j) {
        //   const double r = measurements[yVals[j].idx].r;
        //   if (r - minR > m_cfg.minDeltaR && maxR - r > m_cfg.minDeltaR) {
        //     validRSpread = true;
        //     idxMid = j;
        //     break;
        //   }
        // }

        // if (!validRSpread || maxR - minR < 2 * m_cfg.minDeltaR) {
        //   continue;
        // }

        /// New variant with early cotThetha check
        
        if (maxR - minR <= 2.0 * m_cfg.minDeltaR) {
          continue;
        }

        const double minZ = measurements[yVals[idxMin].idx].z;
        const double maxZ = measurements[yVals[idxMax].idx].z;

        // Verify that an intermediate space point exists with sufficient
        // radial separation (> minDeltaR) and collinear r-z slope
        bool validRSpread = false;
        for (unsigned j = i; j < clusterEndIdx; ++j) {
          const auto &mMid = measurements[yVals[j].idx];
          if (mMid.r - minR > m_cfg.minDeltaR &&
              maxR - mMid.r > m_cfg.minDeltaR) {
            const auto cotTheta01 =
                static_cast<float>((mMid.z - minZ) / (mMid.r - minR));
            const auto cotTheta12 =
                static_cast<float>((maxZ - mMid.z) / (maxR - mMid.r));
            if (std::abs(cotTheta01 - cotTheta12) <= 0.1f) {
              validRSpread = true;
              idxMid = j;
              break;
            }
          }
        }

        if (!validRSpread) {
          continue;
        }

        std::array<unsigned, 3> clusteredIndices = {
            yVals[idxMin].idx, yVals[idxMax].idx, yVals[idxMid].idx};

        // Sort measurement indices to form a canonical key for hash
        // deduplication
        std::sort(clusteredIndices.begin(), clusteredIndices.end());

        if (uniqueClusters.insert(clusteredIndices).second) {
          output.push_back({clusteredIndices});
        }
      }
    }
  }
}

void AdaptiveHoughTransformSeeder::processStackZCotTheta(
    std::vector<Phase1Candidate> &input, std::vector<SeedCandidate> &output,
    const std::vector<PreprocessedMeasurement> &measurements) const {
  //Acts::ScopedTimer st("processStackZCotTheta", logger());

  // Hash set to root out duplicate triplets across candidates and check points
  std::unordered_set<std::array<unsigned, 3>, Array3Hash> uniqueClusters;

  const float maxYSpread = m_cfg.cotThetaMinBinSize * 1.5f;
  const unsigned reqLines = m_cfg.threshold;
  constexpr std::size_t kNumCheckPoints = 9;

  for (const auto &candidate : input) {
    if (candidate.indices.size() < reqLines) {
      continue;
    }

    const float xLeft = candidate.zMin;
    const float xRight = xLeft + candidate.zWidth;

    // Sweeping across 9 evenly spaced z check points ensures we sample close to
    // the true track vertex z, where lines converge tightly in cot(theta).
    std::array<float, kNumCheckPoints> checkPoints{};
    for (std::size_t i = 0; i < kNumCheckPoints; ++i) {
      checkPoints[i] = std::lerp(xLeft, xRight,
                                 static_cast<float>(i) / (kNumCheckPoints - 1));
    }

    // Perform 1D cluster search in z - cot(theta) space
    findClustersZCotTheta(candidate.indices, checkPoints, measurements,
                          m_zCotThetaLineParams, maxYSpread, uniqueClusters,
                          output);
  }

  ACTS_DEBUG("===========================================================");
  ACTS_DEBUG(" [Z - CotTheta] process stats ");
  ACTS_DEBUG("===========================================================");
  ACTS_DEBUG("Input sections from Phase 1: " << input.size());
  ACTS_DEBUG("Valid physical clusters found: " << output.size());
  ACTS_DEBUG("===========================================================");
}

void AdaptiveHoughTransformSeeder::processStackZCotThetaSplit(
    std::vector<Acts::Experimental::HoughAccumulatorSection> &input,
    std::vector<Acts::Experimental::HoughAccumulatorSection> &output,
    const std::vector<PreprocessedMeasurement> &measurements) const {
  ExplorationOptions opt;
  opt.xMinBinSize = 121.0f * Acts::UnitConstants::mm;
  opt.yMinBinSize = 10.1f;
  opt.lineFunctor = m_zCotThetaLineParams;
  opt.decisionFunctor =
      [&cfg = m_cfg, &opt](
          const Acts::Experimental::HoughAccumulatorSection &section,
          const std::vector<PreprocessedMeasurement> &) {
        using enum HoughAccumulatorSection::Decision;
        if (section.count() < cfg.threshold) {
          return Discard;
        }
        if (section.count() >= cfg.threshold &&
            section.xSize() <= opt.xMinBinSize &&
            section.ySize() <= opt.yMinBinSize) {
          return Accept;
        }
        return Drill;
      };

  exploreHoughParametersSpace(input, measurements, opt, output);
  const unsigned nl = std::accumulate(
      output.begin(), output.end(), 0,
      [](unsigned sum, const Acts::Experimental::HoughAccumulatorSection &s) {
        return sum + s.count();
      });
  ACTS_DEBUG("Z - cotTheta split scan finds "
             << output.size() << " included measurements " << nl);
}

void AdaptiveHoughTransformSeeder::makeSeeds(
    SeedContainer &seeds, const std::vector<SeedCandidate> &solutions,
    const std::vector<PreprocessedMeasurement> &measurements) const {
  const SpacePointContainer &spacePoints = seeds.spacePointContainer();

  unsigned int skippedCandidatesCounter = 0;

  for (const SeedCandidate &s : solutions) {
    std::array<unsigned, 3> sortedIndices = s.indices;
    std::ranges::sort(sortedIndices, [&measurements](unsigned i1, unsigned i2) {
      return measurements[i1].r < measurements[i2].r;
    });

    unsigned spIndex = 0;
    std::array<std::optional<ConstSpacePointProxy>, 3> sp = {
        std::nullopt, std::nullopt, std::nullopt};
    double lastR = -1000.0;
    for (unsigned sidx : sortedIndices) {
      const PreprocessedMeasurement &m = measurements[sidx];
      if (spIndex == 0 || std::abs(m.r - lastR) > m_cfg.minDeltaR) {
        sp[spIndex] = spacePoints.at(m.sp);
        lastR = m.r;
        spIndex++;
      }
      if (spIndex >= sp.size()) {
        break;
      }
    }

    if (spIndex < 3) {
      skippedCandidatesCounter++;
      continue;
    }

    auto cotThetaEstimate = static_cast<float>((sp[2]->z() - sp[0]->z()) /
                                               (sp[2]->r() - sp[0]->r()));
    auto cotThetaEstimate01 = static_cast<float>((sp[1]->z() - sp[0]->z()) /
                                                 (sp[1]->r() - sp[0]->r()));
    auto cotThetaEstimate12 = static_cast<float>((sp[2]->z() - sp[1]->z()) /
                                                 (sp[2]->r() - sp[1]->r()));
    if (std::abs(cotThetaEstimate01 - cotThetaEstimate12) > 0.1f) {
      ACTS_VERBOSE("Large difference in cotTheta " << cotThetaEstimate01 << " "
                                                   << cotThetaEstimate12);
      continue;
    }

    auto seed = seeds.createSeed();
    seed.assignSpacePointIndices(std::array<SpacePointIndex, 3>{
        sp[0]->index(), sp[1]->index(), sp[2]->index()});

    // for the time the quality is fixed
    // in the future we can use section count for instance
    seed.quality() = 1.0;

    const auto z =
        static_cast<float>(sp[1]->z() - sp[1]->r() * cotThetaEstimate);
    seed.vertexZ() = z;
  }
  if (skippedCandidatesCounter > 0) {
    ACTS_VERBOSE("Diagnostic: Skipped "
                 << skippedCandidatesCounter
                 << " invalid seed candidates (insufficient points) out of "
                 << solutions.size() << " total sections.");
  }
}

bool AdaptiveHoughTransformSeeder::passIntersectionsCheck(
    const Acts::Experimental::HoughAccumulatorSection &section,
    const std::vector<PreprocessedMeasurement> &measurements,
    const LineFunctor &lineFunctor, unsigned threshold) const {
  unsigned inside = 0;
  for (std::size_t idx1 = 0; idx1 < section.count(); ++idx1) {
    const auto &m1 = measurements[section.indices()[idx1]];
    std::function<float(float)> line1 =
        std::bind_front(lineFunctor, std::cref(m1));
    for (std::size_t idx2 = idx1 + 1; idx2 < section.count(); ++idx2) {
      const auto &m2 = measurements[section.indices()[idx2]];
      std::function<float(float)> line2 =
          std::bind_front(lineFunctor, std::cref(m2));
      if (section.isCrossingInside(line1, line2)) {
        inside++;
        if (inside >= threshold) {
          return true;
        }
      }
    }
  }
  ACTS_VERBOSE("Number of crossings inside of section " << inside);
  return inside >= threshold;
}

void AdaptiveHoughTransformSeeder::deduplicate(
    std::vector<Acts::Experimental::HoughAccumulatorSection> &input) const {
  std::vector<const Acts::Experimental::HoughAccumulatorSection *> op;
  op.reserve(input.size());
  std::ranges::transform(
      input, std::back_inserter(op),
      [](const Acts::Experimental::HoughAccumulatorSection &s) { return &s; });

  auto binaryPredSort =
      [](const Acts::Experimental::HoughAccumulatorSection *a,
         const Acts::Experimental::HoughAccumulatorSection *b) {
        return a->indices() < b->indices();
      };
  auto binaryPredUnique =
      [](const Acts::Experimental::HoughAccumulatorSection *a,
         const Acts::Experimental::HoughAccumulatorSection *b) {
        return a->indices() == b->indices();
      };

  std::ranges::sort(op, binaryPredSort);
  auto [rbegin, rend] = std::ranges::unique(op, binaryPredUnique);
  std::vector<Acts::Experimental::HoughAccumulatorSection> temp;
  for (auto sPtr = std::begin(op); sPtr != rbegin; ++sPtr) {
    temp.push_back(**sPtr);
  }
  input = std::move(temp);
}

}  // namespace ActsExamples
