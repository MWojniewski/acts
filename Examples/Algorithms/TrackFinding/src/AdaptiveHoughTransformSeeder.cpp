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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <span>

namespace {

float envFloat(const char *name, float fallback) {
  if (const char *val = std::getenv(name); val != nullptr && *val != '\0') {
    return std::stof(val);
  }
  return fallback;
}

unsigned envUint(const char *name, unsigned fallback) {
  if (const char *val = std::getenv(name); val != nullptr && *val != '\0') {
    return static_cast<unsigned>(std::stoul(val));
  }
  return fallback;
}

struct TuningParams {
  int nPhiSplits = 215;
  float wedgeOverlap = 1.05f;
  float zCoarseBinSize = 121.0f;
  float cotThetaCoarseBinSize = 10.1f;
  unsigned crossMinLevel = 3;
  unsigned crossCountMult = 6;
  std::size_t crossXBins = 8;
  std::size_t crossYBins = 2;
  std::size_t crossZBins = 4;
  std::size_t crossCotThetaBins = 4;
  float sw1SpreadFactor = 0.35f;
  std::size_t nQOverPtCheckPoints = 1;
  float sw2SpreadFactor = 1.5f;
  std::size_t nZCheckPoints = 9;
  float cotThetaDiffMax = 0.1f;
};

const TuningParams &getTuning() {
  static const TuningParams kParams = []() {
    TuningParams p;
    p.nPhiSplits = static_cast<int>(envUint("AHT_N_PHI_SPLITS", 215));
    p.wedgeOverlap = envFloat("AHT_WEDGE_OVERLAP", 1.05f);
    p.zCoarseBinSize = envFloat("AHT_Z_COARSE_BIN", 121.0f);
    p.cotThetaCoarseBinSize = envFloat("AHT_COT_COARSE_BIN", 10.1f);
    p.crossMinLevel = envUint("AHT_CROSS_MIN_LVL", 3);
    p.crossCountMult = envUint("AHT_CROSS_COUNT_MULT", 6);
    p.crossXBins = static_cast<std::size_t>(envUint("AHT_CROSS_XBINS", 8));
    p.crossYBins = static_cast<std::size_t>(envUint("AHT_CROSS_YBINS", 2));
    p.crossZBins = static_cast<std::size_t>(envUint("AHT_CROSS_ZBINS", 4));
    p.crossCotThetaBins =
        static_cast<std::size_t>(envUint("AHT_CROSS_COTBINS", 4));
    p.sw1SpreadFactor = envFloat("AHT_SW1_SPREAD_FACTOR", 0.35f);
    p.nQOverPtCheckPoints =
        std::max<std::size_t>(1, envUint("AHT_SW1_N_CHECKPOINTS", 1));
    p.sw2SpreadFactor = envFloat("AHT_SW2_SPREAD_FACTOR", 1.5f);
    p.nZCheckPoints =
        std::max<std::size_t>(1, envUint("AHT_SW2_N_CHECKPOINTS", 9));
    p.cotThetaDiffMax = envFloat("AHT_COT_DIFF_MAX", 0.1f);
    return p;
  }();
  return kParams;
}

}  // namespace

namespace ActsExamples {

struct SectionDumper {
  bool enabled = false;
  int maxPerBucket = 4;
  int maxPhase1PerBucket = 20;
  float targetPhiMin = 0.0f;
  bool hasTargetPhi = false;
  std::ofstream sectionsOut;
  std::map<std::string, int> bucketCounts;

  void init(std::size_t eventNumber, const std::string &phase1Mode,
            const AdaptiveHoughTransformSeeder::Config &cfg, float bFieldA,
            const std::vector<
                AdaptiveHoughTransformSeeder::PreprocessedMeasurement>
                &measurements) {
    const char *dirEnv = std::getenv("AHT_DUMP_SECTIONS_DIR");
    if (dirEnv == nullptr || *dirEnv == '\0') {
      return;
    }

    std::size_t targetEvent = 0;
    if (const char *evEnv = std::getenv("AHT_DUMP_EVENT");
        evEnv != nullptr && *evEnv != '\0') {
      targetEvent = static_cast<std::size_t>(std::stoul(evEnv));
    }
    if (eventNumber != targetEvent) {
      return;
    }

    if (const char *maxEnv = std::getenv("AHT_DUMP_MAX_PER_LEVEL");
        maxEnv != nullptr && *maxEnv != '\0') {
      maxPerBucket = std::max(1, std::stoi(maxEnv));
    }
    if (const char *maxEnv = std::getenv("AHT_DUMP_PHASE1_MAX_PER_LEVEL");
        maxEnv != nullptr && *maxEnv != '\0') {
      maxPhase1PerBucket = std::max(1, std::stoi(maxEnv));
    }

    const std::filesystem::path outDir(dirEnv);
    std::filesystem::create_directories(outDir);

    // 1. Write algorithm metadata
    {
      std::ofstream meta(outDir / "meta.json");
      meta << std::setprecision(9) << "{\n"
           << "  \"event\": " << eventNumber << ",\n"
           << "  \"phase1_mode\": \"" << phase1Mode << "\",\n"
           << "  \"inverseA\": " << cfg.inverseA << ",\n"
           << "  \"bFieldA\": " << bFieldA << ",\n"
           << "  \"phiMinBinSize\": " << cfg.phiMinBinSize << ",\n"
           << "  \"qOverPtMinBinSize\": " << cfg.qOverPtMinBinSize << ",\n"
           << "  \"cotThetaMinBinSize\": " << cfg.cotThetaMinBinSize << ",\n"
           << "  \"minDeltaR\": " << cfg.minDeltaR << ",\n"
           << "  \"maxDivision\": " << cfg.maxDivision << "\n"
           << "}\n";
    }

    // 2. Write preprocessed measurements once for the dumped event
    {
      std::ofstream meas(outDir / "measurements.csv");
      meas << "idx,r,invr,phi,z\n" << std::setprecision(9);
      for (std::size_t i = 0; i < measurements.size(); ++i) {
        const auto &m = measurements[i];
        meas << i << "," << m.r << "," << m.invr << "," << m.phi << "," << m.z
             << "\n";
      }
    }

    // 3. Open JSONL stream for dumped sections
    sectionsOut.open(outDir / "sections.jsonl");
    sectionsOut << std::setprecision(9);
    enabled = sectionsOut.is_open();
  }

  bool canDump(const std::string &stage, int level,
               const std::string &space = "") const {
    if (!enabled) {
      return false;
    }
    const std::string key = stage + "_L" + std::to_string(level) + "_" + space;
    auto it = bucketCounts.find(key);
    const bool isPhase1 = stage == "aht_phase1" || stage == "analytical_phase1";
    const int limit = isPhase1 ? maxPhase1PerBucket : maxPerBucket;
    return it == bucketCounts.end() || it->second < limit;
  }

  static void writeUnsignedArray(std::ofstream &os,
                                 std::span<const unsigned> arr) {
    os << "[";
    for (std::size_t i = 0; i < arr.size(); ++i) {
      if (i > 0) {
        os << ",";
      }
      os << arr[i];
    }
    os << "]";
  }

  static void writeFloatArray(std::ofstream &os, std::span<const float> arr) {
    os << "[";
    for (std::size_t i = 0; i < arr.size(); ++i) {
      if (i > 0) {
        os << ",";
      }
      os << arr[i];
    }
    os << "]";
  }

  void dumpSection(const std::string &stage, int level,
                   const std::string &space, float xMin, float xMax, float yMin,
                   float yMax, std::span<const unsigned> indices,
                   const std::string &decision = "", int gridNx = 0,
                   int gridNy = 0, std::span<const float> checkPoints = {},
                   bool hasWindow = false, float winCheck = 0.0f,
                   float winLow = 0.0f, float winHigh = 0.0f,
                   std::span<const unsigned> selectedIndices = {}) {
    if (!canDump(stage, level, space)) {
      return;
    }
    const std::string key = stage + "_L" + std::to_string(level) + "_" + space;
    const int seqId = bucketCounts[key]++;

    sectionsOut << "{"
                << "\"stage\":\"" << stage << "\","
                << "\"level\":" << level << ","
                << "\"seq_id\":" << seqId << ","
                << "\"space\":\"" << space << "\","
                << "\"x_min\":" << xMin << ","
                << "\"x_max\":" << xMax << ","
                << "\"y_min\":" << yMin << ","
                << "\"y_max\":" << yMax << ","
                << "\"decision\":\"" << decision << "\","
                << "\"grid_nx\":" << gridNx << ","
                << "\"grid_ny\":" << gridNy << ","
                << "\"has_window\":" << (hasWindow ? "true" : "false") << ","
                << "\"win_check\":" << winCheck << ","
                << "\"win_low\":" << winLow << ","
                << "\"win_high\":" << winHigh << ","
                << "\"check_points\":";
    writeFloatArray(sectionsOut, checkPoints);
    sectionsOut << ",\"indices\":";
    writeUnsignedArray(sectionsOut, indices);
    sectionsOut << ",\"selected_indices\":";
    writeUnsignedArray(sectionsOut, selectedIndices);
    sectionsOut << "}\n";
  }

  void dumpPhase1Section(const std::string &stage, int level, float phiMin,
                         float phiMax, float qOverPtMin, float qOverPtMax,
                         float zMin, float zMax, float cotThetaMin,
                         float cotThetaMax, std::span<const unsigned> indices,
                         const std::string &decision = "", int gridNx = 0,
                         int gridNy = 0) {
    dumpSection(stage, level, "phi_qOverPt", phiMin, phiMax, qOverPtMin,
                qOverPtMax, indices, decision, gridNx, gridNy);
    dumpSection(stage, level, "z_cotTheta", zMin, zMax, cotThetaMin,
                cotThetaMax, indices, decision);
  }
};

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
  m_cfg.phiMinBinSize = envFloat("AHT_PHI_MIN_BIN", m_cfg.phiMinBinSize);
  m_cfg.qOverPtMinBinSize =
      envFloat("AHT_QOVERPT_MIN_BIN", m_cfg.qOverPtMinBinSize);
  m_cfg.cotThetaMinBinSize =
      envFloat("AHT_COT_MIN_BIN", m_cfg.cotThetaMinBinSize);
  m_cfg.maxDivision = envUint("AHT_MAX_DIVISION", m_cfg.maxDivision);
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

  const char *modeEnv = std::getenv("AHT_PHASE1_MODE");
  const bool useClassicAht =
      (modeEnv != nullptr && std::string(modeEnv) == "classic");
  const std::string phase1Mode = useClassicAht ? "classic" : "analytical";

  SectionDumper dumper;
  dumper.init(ctx.eventNumber, phase1Mode, m_cfg, m_bFieldA, measurements);
  SectionDumper *dumperPtr = dumper.enabled ? &dumper : nullptr;

  std::vector<Acts::Experimental::HoughAccumulatorSection> stack1;
  fillStackPhiSplit(stack1, measurements, dumperPtr);
  const auto t2 = Clock::now();
  sizes.push_back(stack1.size());

  for (auto &section : stack1) {
    section.updateDimensions(2.0f * m_cfg.zRange, 2.0f * m_cfg.cotThetaRange,
                             -m_cfg.zRange, -m_cfg.cotThetaRange);
  }
  std::vector<Acts::Experimental::HoughAccumulatorSection> stack2;
  processStackZCotThetaSplit(stack1, stack2, measurements, dumperPtr);
  sizes.push_back(stack2.size());
  for (auto &section : stack2) {
    section.setHistory(zSplitMinIndex, section.xBegin());
    section.setHistory(zSplitWidthIndex, section.xSize());
    section.setHistory(cotThetaSplitMinIndex, section.yBegin());
    section.setHistory(cotThetaSplitWidthIndex, section.ySize());
  }
  const auto t3 = Clock::now();

  for (auto &section : stack2) {
    section.updateDimensions(
        section.history(phiSplitWidthIndex), 2.0f * m_cfg.qOverPtMin,
        section.history(phiSplitMinIndex), -m_cfg.qOverPtMin);
    section.setDivisionLevel(0);
  }

  processStackQOverPtPhi(stack2, stack1, measurements, useClassicAht,
                         dumperPtr);
  const auto t4 = Clock::now();

  sizes.push_back(stack1.size());

  std::vector<Phase1Candidate> phase1Candidates;
  processQOverPtPhiSlidingWindow(stack1, phase1Candidates, measurements,
                                 dumperPtr);

  sizes.push_back(phase1Candidates.size());

  const auto t5 = Clock::now();

  std::vector<SeedCandidate> stack3;
  if (m_cfg.doSecondPhase) {
    processStackZCotTheta(phase1Candidates, stack3, measurements, dumperPtr);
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
    const std::vector<PreprocessedMeasurement> &measurements,
    SectionDumper *dumper) const {
  // Acts::ScopedTimer st("splitInQuadrants", logger());
  const auto &tuning = getTuning();
  const int nSplits = tuning.nPhiSplits;
  const auto wedgeWidth = static_cast<float>(2.0 * std::numbers::pi / nSplits);
  const float wedgeOverlap = tuning.wedgeOverlap;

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
    const double halfSpan = std::abs(qOverPtMax / (m.invr * m_cfg.inverseA));
    const double xLo = m.phi - halfSpan;
    const double xHi = m.phi + halfSpan;
    int jLo =
        static_cast<int>(std::ceil((xLo + std::numbers::pi) / width - overlap));
    int jHi = static_cast<int>(std::floor((xHi + std::numbers::pi) / width));
    if (jHi < 0 || jLo >= nSplits) {
      continue;
    }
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

  if (dumper != nullptr && dumper->enabled && !stack.empty()) {
    const int mid = nSplits / 2;
    dumper->targetPhiMin =
        stack[static_cast<std::size_t>(mid)].history(phiSplitMinIndex);
    dumper->hasTargetPhi = true;
    for (int offset = 0; offset < dumper->maxPerBucket; ++offset) {
      const int idx = std::clamp(mid - 1 + offset, 0, nSplits - 1);
      const auto &sec = stack[static_cast<std::size_t>(idx)];
      dumper->dumpSection("phiSplit", 0, "phi_qOverPt", sec.xBegin(),
                          sec.xBegin() + sec.xSize(), sec.yBegin(),
                          sec.yBegin() + sec.ySize(), sec.indices());
    }
  }
}

void AdaptiveHoughTransformSeeder::processStackQOverPtPhi(
    std::vector<Acts::Experimental::HoughAccumulatorSection> &input,
    std::vector<Acts::Experimental::HoughAccumulatorSection> &output,
    const std::vector<PreprocessedMeasurement> &measurements,
    bool useClassicAht, SectionDumper *dumper) const {
  output.clear();
  if (input.empty()) {
    return;
  }

  if (useClassicAht) {
    const auto &tuning = getTuning();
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
        [this, &sStat, &cfg = m_cfg, &tuning, &measurements, dumper](
            const Acts::Experimental::HoughAccumulatorSection &section,
            const std::vector<PreprocessedMeasurement> &) {
          using enum HoughAccumulatorSection::Decision;

          auto maybeDump = [&](const char *decisionStr) {
            if (dumper != nullptr && dumper->enabled &&
                (!dumper->hasTargetPhi ||
                 std::abs(section.history(phiSplitMinIndex) -
                          dumper->targetPhiMin) <= 1e-5f)) {
              const int lvl = section.divisionLevel();
              if (dumper->canDump("aht_phase1", lvl, "phi_qOverPt")) {
                dumper->dumpPhase1Section(
                    "aht_phase1", lvl, section.xBegin(),
                    section.xBegin() + section.xSize(), section.yBegin(),
                    section.yBegin() + section.ySize(),
                    section.history(zSplitMinIndex),
                    section.history(zSplitMinIndex) +
                        section.history(zSplitWidthIndex),
                    section.history(cotThetaSplitMinIndex),
                    section.history(cotThetaSplitMinIndex) +
                        section.history(cotThetaSplitWidthIndex),
                    section.indices(), decisionStr);
              }
            }
          };

          if (section.count() < cfg.threshold) {
            sStat[section.divisionLevel()].discardedByThresholdCut += 1;
            maybeDump("Discard");
            return Discard;
          }

          if (section.divisionLevel() >= tuning.crossMinLevel &&
              section.count() < tuning.crossCountMult * cfg.threshold) {
            const bool passes =
                Acts::Experimental::passIntersectionsCheck(
                    section, measurements, m_qOverPtPhiLineParams,
                    cfg.threshold, tuning.crossXBins, tuning.crossYBins) &&
                Acts::Experimental::passIntersectionsCheck(
                    section.history(zSplitMinIndex),
                    section.history(zSplitWidthIndex),
                    section.history(cotThetaSplitMinIndex),
                    section.history(cotThetaSplitWidthIndex),
                    section.indices(), measurements, m_zCotThetaLineParams,
                    cfg.threshold, tuning.crossZBins, tuning.crossCotThetaBins);

            if (!passes) {
              sStat[section.divisionLevel()].discardedByCrossingCut += 1;
              maybeDump("Discard");
              return Discard;
            }
          }

          const bool canSplitFurther =
              section.xSize() > cfg.phiMinBinSize ||
              section.ySize() > cfg.qOverPtMinBinSize;

          if (section.divisionLevel() < cfg.maxDivision && canSplitFurther) {
            sStat[section.divisionLevel()].nDrilledSectionsStandard++;
            sStat[section.divisionLevel()].drilledArea +=
                section.xSize() * section.ySize();
            maybeDump("Drill");
            return Drill;
          }

          if (section.count() >= cfg.threshold &&
              section.xSize() <= cfg.phiMinBinSize &&
              section.ySize() <= cfg.qOverPtMinBinSize) {
            sStat[section.divisionLevel()].nAcceptedSections++;
            sStat[section.divisionLevel()].nAcceptedLines += section.count();
            sStat[section.divisionLevel()].acceptedArea +=
                section.xSize() * section.ySize();
            maybeDump("Accept");
            return Accept;
          }
          sStat[section.divisionLevel()].drilledArea +=
              section.xSize() * section.ySize();
          sStat[section.divisionLevel()].nDrilledSectionsExtra++;
          maybeDump("Drill");
          return Drill;
        };

    exploreHoughParametersSpace(input, measurements, opt, output);
    const unsigned nl = std::accumulate(
        output.begin(), output.end(), 0,
        [](unsigned sum, const Acts::Experimental::HoughAccumulatorSection &s) {
          return sum + s.count();
        });
    ACTS_VERBOSE("Phi - qOverPt scan finds "
                 << output.size() << " solutions, included measurements "
                 << nl);
    ACTS_VERBOSE("size " << sStat.size());
    ACTS_VERBOSE("===========================================================");
    ACTS_VERBOSE(" [Q/pT - Phi] process stats ");
    ACTS_VERBOSE("===========================================================");
    for (const auto &[div, stats] : sStat) {
      ACTS_VERBOSE("Lvl: " << div
                           << " | Cut(Thresh): " << stats.discardedByThresholdCut
                           << " | Cut(Cross): " << stats.discardedByCrossingCut
                           << " | Area(Drill): " << stats.drilledArea
                           << " | nSections(Drill_standard): "
                           << stats.nDrilledSectionsStandard
                           << " | nSections(Drill_expand): "
                           << stats.nDrilledSectionsExtra
                           << " | Area(Accept): " << stats.acceptedArea
                           << " | nSections(Accept): "
                           << stats.nAcceptedSections
                           << " | nLines(Accept): " << stats.nAcceptedLines);
    }
    ACTS_VERBOSE("===========================================================");
    return;
  }

  // Analytical 1-shot binning mode matching the uniform leaf grid (nx x ny)
  const float xSize0 = input.front().xSize();
  const float ySize0 = input.front().ySize();

  int kx = 0;
  for (float xs = xSize0; xs > m_cfg.phiMinBinSize; xs *= 0.5f) {
    ++kx;
  }
  int ky = 0;
  for (float ys = ySize0; ys > m_cfg.qOverPtMinBinSize; ys *= 0.5f) {
    ++ky;
  }
  const int extraDivs =
      std::max(0, static_cast<int>(m_cfg.maxDivision) - std::max(kx, ky));
  const int nx = 1 << (kx + extraDivs);
  const int ny = 1 << (ky + extraDivs);
  const int totalLevels = std::max(kx, ky) + extraDivs;

  const float dx = xSize0 / static_cast<float>(nx);
  const float dy = ySize0 / static_cast<float>(ny);
  const double dDy = static_cast<double>(dy);

  std::vector<std::vector<unsigned>> yBins(static_cast<std::size_t>(ny));
  std::size_t totalAcceptedLines = 0;

  for (const auto &section : input) {
    if (section.count() < m_cfg.threshold) {
      continue;
    }

    const bool dumpThisSection =
        dumper != nullptr && dumper->enabled &&
        (!dumper->hasTargetPhi ||
         std::abs(section.history(phiSplitMinIndex) - dumper->targetPhiMin) <=
             1e-5f);

    const float x0 = section.xBegin();
    const float y0 = section.yBegin();
    const std::size_t sectionOutputBegin = output.size();
    if (dumpThisSection) {
      dumper->dumpPhase1Section(
          "analytical_phase1", 0, x0, x0 + section.xSize(), y0,
          y0 + section.ySize(), section.history(zSplitMinIndex),
          section.history(zSplitMinIndex) + section.history(zSplitWidthIndex),
          section.history(cotThetaSplitMinIndex),
          section.history(cotThetaSplitMinIndex) +
              section.history(cotThetaSplitWidthIndex),
          section.indices(), "AnalyticalGrid", nx, ny);
    }

    const double dY0 = static_cast<double>(y0);

    for (int ix = 0; ix < nx; ++ix) {
      for (auto &bin : yBins) {
        bin.clear();
      }

      const float subX0 = x0 + static_cast<float>(ix) * dx;
      const float subX1 = subX0 + dx;

      // Project each measurement line onto [subX0, subX1] and bin analytically
      // along the monotonic y = q/pT axis in O(1) per measurement.
      for (unsigned measIdx : section.indices()) {
        const PreprocessedMeasurement &m = measurements[measIdx];
        const double slope = m.invr * m_cfg.inverseA;
        const double v0 = slope * (static_cast<double>(subX0) - m.phi);
        const double v1 = slope * (static_cast<double>(subX1) - m.phi);
        const double yLo = std::min(v0, v1);
        const double yHi = std::max(v0, v1);

        int bLo = static_cast<int>(std::ceil((yLo - dY0) / dDy - 1.0));
        int bHi = static_cast<int>(std::floor((yHi - dY0) / dDy));
        if (bHi < 0 || bLo >= ny) {
          continue;
        }
        bLo = std::clamp(bLo, 0, ny - 1);
        bHi = std::clamp(bHi, 0, ny - 1);

        for (int b = bLo; b <= bHi; ++b) {
          if (b == bLo || b == bHi) {
            const float binY0 = y0 + static_cast<float>(b) * dy;
            Acts::Experimental::HoughAccumulatorSection probe(dx, dy, subX0,
                                                              binY0);
            if (!probe.isLineInside(
                    std::bind_front(m_qOverPtPhiLineParams, std::cref(m)))) {
              continue;
            }
          }
          yBins[static_cast<std::size_t>(b)].push_back(measIdx);
        }
      }

      // Emit only leaf sections meeting the occupancy threshold
      for (int b = 0; b < ny; ++b) {
        auto &binIndices = yBins[static_cast<std::size_t>(b)];
        if (binIndices.size() < m_cfg.threshold) {
          continue;
        }

        totalAcceptedLines += binIndices.size();
        const float binY0 = y0 + static_cast<float>(b) * dy;

        output.emplace_back(dx, dy, subX0, binY0);
        auto &leaf = output.back();
        leaf.indices() = std::move(binIndices);
        leaf.setHistory(phiSplitMinIndex, section.history(phiSplitMinIndex));
        leaf.setHistory(phiSplitWidthIndex,
                        section.history(phiSplitWidthIndex));
        leaf.setHistory(zSplitMinIndex, section.history(zSplitMinIndex));
        leaf.setHistory(zSplitWidthIndex, section.history(zSplitWidthIndex));
        leaf.setHistory(cotThetaSplitMinIndex,
                        section.history(cotThetaSplitMinIndex));
        leaf.setHistory(cotThetaSplitWidthIndex,
                        section.history(cotThetaSplitWidthIndex));
        leaf.setDivisionLevel(totalLevels);
      }
    }

    if (dumpThisSection && totalLevels > 0) {
      const std::size_t leafCount = output.size() - sectionOutputBegin;
      const std::size_t nSamples =
          std::min<std::size_t>(dumper->maxPhase1PerBucket, leafCount);
      for (int level = 1; level <= totalLevels && nSamples > 0; ++level) {
        const int levelNx = 1 << std::min(level, kx + extraDivs);
        const int levelNy = 1 << std::min(level, ky + extraDivs);
        const float levelDx = xSize0 / static_cast<float>(levelNx);
        const float levelDy = ySize0 / static_cast<float>(levelNy);
        std::vector<std::pair<int, int>> sampledCells;
        sampledCells.reserve(nSamples);

        for (std::size_t sample = 0; sample < nSamples; ++sample) {
          const std::size_t leafOffset =
              nSamples == 1 ? 0 : sample * (leafCount - 1) / (nSamples - 1);
          const auto &leaf = output[sectionOutputBegin + leafOffset];
          const int leafX = std::clamp(
              static_cast<int>(std::lround((leaf.xBegin() - x0) / dx)), 0,
              nx - 1);
          const int leafY = std::clamp(
              static_cast<int>(std::lround((leaf.yBegin() - y0) / dy)), 0,
              ny - 1);
          const std::pair<int, int> cell = {leafX / (nx / levelNx),
                                            leafY / (ny / levelNy)};
          if (std::ranges::find(sampledCells, cell) == sampledCells.end()) {
            sampledCells.push_back(cell);
          }
        }

        for (const auto &[cellX, cellY] : sampledCells) {
          const float cellXMin = x0 + static_cast<float>(cellX) * levelDx;
          const float cellYMin = y0 + static_cast<float>(cellY) * levelDy;
          Acts::Experimental::HoughAccumulatorSection sampleSection(
              levelDx, levelDy, cellXMin, cellYMin);
          for (unsigned measIdx : section.indices()) {
            const auto &measurement = measurements[measIdx];
            if (sampleSection.isLineInside(std::bind_front(
                    m_qOverPtPhiLineParams, std::cref(measurement)))) {
              sampleSection.indices().push_back(measIdx);
            }
          }
          dumper->dumpPhase1Section(
              "analytical_phase1", level, cellXMin, cellXMin + levelDx,
              cellYMin, cellYMin + levelDy, section.history(zSplitMinIndex),
              section.history(zSplitMinIndex) +
                  section.history(zSplitWidthIndex),
              section.history(cotThetaSplitMinIndex),
              section.history(cotThetaSplitMinIndex) +
                  section.history(cotThetaSplitWidthIndex),
              sampleSection.indices(), "AnalyticalLevel");
        }
      }
    }
  }

  if (!output.empty()) {
    ACTS_VERBOSE("Phi size: " << output[0].xSize() << " | "
                              << "Q/Pt size: " << output[0].ySize());
  }
  ACTS_VERBOSE("Phi - qOverPt analytical scan finds "
               << output.size() << " solutions, included measurements "
               << totalAcceptedLines);
}

// Phase 1 cluster extraction in (phi, q/pT) parameter space: Here the
// horizontal axis is x = phi and the vertical axis is y = q/pT. Track
// trajectories follow: phi = phi_meas + (q/pT) * r * A. Because the field
// factor A is small, lines in this plane are nearly vertical (steep slope in
// q/pT vs phi). Slicing horizontally at fixed y = q/pT (checkPoints) and
// evaluating intersections along x = phi (xVals) therefore yields sharp cluster
// localization. After sorting xVals, a greedy two-pointer sliding window
// collects the first dense bundle of at least `threshold` lines within
// `maxSpread` and packages all participating measurement indices into a
// Phase1Candidate.
void AdaptiveHoughTransformSeeder::findClustersQOverPtPhi(
    const Acts::Experimental::HoughAccumulatorSection &section,
    std::span<const float> checkPoints,
    const std::vector<PreprocessedMeasurement> &measurements,
    const LineFunctor &lineFunctor, float maxSpread,
    std::vector<Phase1Candidate> &output, SectionDumper *dumper) const {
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

  const std::size_t sectionOutputStart = output.size();
  const bool deduplicateWithinSection = checkPoints.size() > 1;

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

        // Avoid sending duplicate identical clusters from multiple check points
        // within the same leaf section into Phase 2.
        if (deduplicateWithinSection) {
          std::sort(clusteredIndices.begin(), clusteredIndices.end());
          bool isDuplicate = false;
          for (std::size_t idx = sectionOutputStart; idx < output.size();
               ++idx) {
            if (output[idx].indices == clusteredIndices) {
              isDuplicate = true;
              break;
            }
          }
          if (isDuplicate) {
            break;
          }
        }

        Phase1Candidate candidate;
        candidate.indices = std::move(clusteredIndices);
        candidate.zMin = section.history(zSplitMinIndex);
        candidate.zWidth = section.history(zSplitWidthIndex);
        candidate.cotThetaMin = section.history(cotThetaSplitMinIndex);
        candidate.cotThetaWidth = section.history(cotThetaSplitWidthIndex);

        if (dumper != nullptr &&
            dumper->canDump("sw_phase1", 0, "phi_qOverPt")) {
          dumper->dumpSection(
              "sw_phase1", 0, "phi_qOverPt", section.xBegin(),
              section.xBegin() + section.xSize(), section.yBegin(),
              section.yBegin() + section.ySize(), section.indices(), "Accept",
              0, 0, checkPoints, true, yCheck, xVals[start].x,
              xVals[start].x + maxSpread, candidate.indices);
        }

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
    const std::vector<PreprocessedMeasurement> &measurements,
    SectionDumper *dumper) const {
  const auto &tuning = getTuning();
  const float maxXSpread = m_cfg.phiMinBinSize * tuning.sw1SpreadFactor;
  const unsigned reqLines = m_cfg.threshold;
  const std::size_t nCheckPoints = tuning.nQOverPtCheckPoints;

  output.reserve(input.size());
  std::vector<float> checkPoints(nCheckPoints);

  for (const auto &section : input) {
    if (section.count() < reqLines) {
      continue;
    }

    const float yBottom = section.yBegin();
    const float yTop = yBottom + section.ySize();

    // Place check points at the midpoints of nCheckPoints equal sub-intervals
    // in q/pT (exact midpoint for nCheckPoints == 1; avoids duplicating shared
    // boundaries with adjacent q/pT leaf sections for nCheckPoints > 1).
    for (std::size_t i = 0; i < nCheckPoints; ++i) {
      const float t =
          (static_cast<float>(i) + 0.5f) / static_cast<float>(nCheckPoints);
      checkPoints[i] = std::lerp(yBottom, yTop, t);
    }

    findClustersQOverPtPhi(section, checkPoints, measurements,
                           m_phiQOverPtLineParams, maxXSpread, output, dumper);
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
//   2. Require total radial span (maxR - minR > 2 * minDeltaR) and at least
//      one intermediate point separated by > minDeltaR from both extremes with
//      collinear r-z slope.
//   3. Canonicalize and deduplicate the resulting 3-index array via Array3Hash.
void AdaptiveHoughTransformSeeder::findClustersZCotTheta(
    const std::vector<unsigned> &indices, std::span<const float> checkPoints,
    float zMin, float zWidth, float cotThetaMin, float cotThetaWidth,
    const std::vector<PreprocessedMeasurement> &measurements,
    const LineFunctor &lineFunctor, float maxSpread,
    std::unordered_set<std::array<unsigned, 3>, Array3Hash> &uniqueClusters,
    std::vector<SeedCandidate> &output, SectionDumper *dumper) const {
  const unsigned cnt = indices.size();
  const unsigned reqLines = m_cfg.threshold;
  const float cotThetaDiffMax = getTuning().cotThetaDiffMax;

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
            if (std::abs(cotTheta01 - cotTheta12) <= cotThetaDiffMax) {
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
          if (dumper != nullptr &&
              dumper->canDump("sw_phase2", 0, "z_cotTheta")) {
            dumper->dumpSection("sw_phase2", 0, "z_cotTheta", zMin,
                                zMin + zWidth, cotThetaMin,
                                cotThetaMin + cotThetaWidth, indices, "Accept",
                                0, 0, checkPoints, true, xCheck, baseY,
                                baseY + maxSpread, clusteredIndices);
          }
          output.push_back({clusteredIndices});
        }
      }
    }
  }
}

void AdaptiveHoughTransformSeeder::processStackZCotTheta(
    std::vector<Phase1Candidate> &input, std::vector<SeedCandidate> &output,
    const std::vector<PreprocessedMeasurement> &measurements,
    SectionDumper *dumper) const {
  // Acts::ScopedTimer st("processStackZCotTheta", logger());

  // Hash set to root out duplicate triplets across candidates and check points
  std::unordered_set<std::array<unsigned, 3>, Array3Hash> uniqueClusters;

  const auto &tuning = getTuning();
  const float maxYSpread = m_cfg.cotThetaMinBinSize * tuning.sw2SpreadFactor;
  const unsigned reqLines = m_cfg.threshold;
  const std::size_t nCheckPoints = tuning.nZCheckPoints;
  std::vector<float> checkPoints(nCheckPoints);

  for (const auto &candidate : input) {
    if (candidate.indices.size() < reqLines) {
      continue;
    }

    if (dumper != nullptr &&
        dumper->canDump("sw_phase2_input", 0, "z_cotTheta")) {
      dumper->dumpSection("sw_phase2_input", 0, "z_cotTheta", candidate.zMin,
                          candidate.zMin + candidate.zWidth,
                          candidate.cotThetaMin,
                          candidate.cotThetaMin + candidate.cotThetaWidth,
                          candidate.indices, "BeforeTripletSearch");
    }

    const float xLeft = candidate.zMin;
    const float xRight = xLeft + candidate.zWidth;

    // Sweeping across evenly spaced z check points ensures we sample close to
    // the true track vertex z, where lines converge tightly in cot(theta).
    constexpr float kWarpAlpha = 0.4f;
    const bool warpAroundZero = std::abs(xLeft + xRight) < 1e-3f;
    for (std::size_t i = 0; i < nCheckPoints; ++i) {
      float t = 0.5f;
      if (warpAroundZero) {
        const float u = 2.0f * (static_cast<float>(i) + 0.5f) /
                            static_cast<float>(nCheckPoints) -
                        1.0f;
        const float s = (1.0f - kWarpAlpha) * u + kWarpAlpha * u * u * u;
        t = 0.5f * (1.0f + s);
      } else if (nCheckPoints > 1) {
        t = static_cast<float>(i) / static_cast<float>(nCheckPoints - 1);
      }
      checkPoints[i] = std::lerp(xLeft, xRight, t);
    }

    // Perform 1D cluster search in z - cot(theta) space
    findClustersZCotTheta(candidate.indices, checkPoints, candidate.zMin,
                          candidate.zWidth, candidate.cotThetaMin,
                          candidate.cotThetaWidth, measurements,
                          m_zCotThetaLineParams, maxYSpread, uniqueClusters,
                          output, dumper);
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
    const std::vector<PreprocessedMeasurement> &measurements,
    SectionDumper *dumper) const {
  output.clear();
  const auto &tuning = getTuning();
  ExplorationOptions opt;
  opt.xMinBinSize = tuning.zCoarseBinSize * Acts::UnitConstants::mm;
  opt.yMinBinSize = tuning.cotThetaCoarseBinSize;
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

  std::vector<Acts::Experimental::HoughAccumulatorSection> toExplore;
  toExplore.reserve(input.size());
  for (auto &section : input) {
    if (section.count() < m_cfg.threshold) {
      continue;
    }
    if (section.xSize() <= opt.xMinBinSize &&
        section.ySize() <= opt.yMinBinSize) {
      output.push_back(std::move(section));
    } else {
      toExplore.push_back(std::move(section));
    }
  }

  if (!toExplore.empty()) {
    exploreHoughParametersSpace(toExplore, measurements, opt, output);
  }

  const unsigned nl = std::accumulate(
      output.begin(), output.end(), 0,
      [](unsigned sum, const Acts::Experimental::HoughAccumulatorSection &s) {
        return sum + s.count();
      });
  ACTS_DEBUG("Z - cotTheta split scan finds "
             << output.size() << " included measurements " << nl);

  if (dumper != nullptr && dumper->enabled) {
    for (const auto &sec : output) {
      if (dumper->hasTargetPhi &&
          std::abs(sec.history(phiSplitMinIndex) - dumper->targetPhiMin) >
              1e-5f) {
        continue;
      }
      dumper->dumpSection("zCotSplit", 0, "z_cotTheta", sec.xBegin(),
                          sec.xBegin() + sec.xSize(), sec.yBegin(),
                          sec.yBegin() + sec.ySize(), sec.indices());
      if (!dumper->canDump("zCotSplit", 0, "z_cotTheta")) {
        break;
      }
    }
  }
}

void AdaptiveHoughTransformSeeder::makeSeeds(
    SeedContainer &seeds, const std::vector<SeedCandidate> &solutions,
    const std::vector<PreprocessedMeasurement> &measurements) const {
  const SpacePointContainer &spacePoints = seeds.spacePointContainer();
  const float cotThetaDiffMax = getTuning().cotThetaDiffMax;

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
    if (std::abs(cotThetaEstimate01 - cotThetaEstimate12) > cotThetaDiffMax) {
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