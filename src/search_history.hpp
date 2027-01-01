#pragma once

#include "nnue.hpp"
#include "runner.hpp"

#include <algorithm>
#include <memory>

namespace aegis {

using HistoryRow = std::array<std::int16_t, 768>;

template<int Limit>
void update_history(std::int16_t& entry, int bonus) {
    bonus = std::clamp(bonus, -Limit, Limit);
    entry = std::int16_t(entry + bonus - entry * std::abs(bonus) / Limit);
}

struct SearchHistory {
    static constexpr int NullRow = 768;
    static constexpr int PawnRows = 8192;
    static constexpr int CorrectionSize = 65536;

    std::array<std::array<std::array<std::array<std::int16_t, 4096>, 2>, 2>, 2> quiet;
    std::array<std::array<std::int16_t, 4096>, 5> opening;
    std::array<std::array<std::array<std::array<std::int16_t, 2>, 6>, 64>, 12> capture;
    std::array<std::array<std::array<HistoryRow, NullRow + 1>, 2>, 2> continuation;
    std::array<HistoryRow, PawnRows> pawn;
    std::array<std::array<std::int16_t, CorrectionSize>, 2> pawnCorrection, minorCorrection;
    std::array<std::array<std::array<std::int16_t, CorrectionSize>, 2>, 2> nonPawnCorrection;
    std::array<HistoryRow, NullRow + 1> continuationCorrection;
    std::int16_t hashMove;

    SearchHistory() { clear(); }
    void clear();

    std::int16_t& quiet_entry(Color side, Bitboard threats, Move m) {
        return quiet[side][(threats & bit(from_sq(m))) != 0][(threats & bit(to_sq(m))) != 0][m & 4095];
    }
};

class SearchMemory {
public:
    struct Worker {
        SearchHistory history;
        NeuralEvaluator neural;
        Runner runner;
    };

    void prepare(int threads);
    void clear();
    Worker& operator[](int thread) { return *workers[std::size_t(thread)]; }

private:
    std::vector<std::unique_ptr<Worker>> workers;
};

}
