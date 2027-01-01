#pragma once

#include "board.hpp"
#include "search_history.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <string>

namespace aegis {

constexpr int Infinity = 32000;
constexpr int MateScore = 31000;
constexpr int MateThreshold = MateScore - MaxPly;
constexpr int NoEvaluation = -8192;

enum Bound { NoBound, Upper, Lower, Exact };

struct TTData {
    Move move = NoMove;
    int score = 0, depth = -1, generation = 0;
    Bound bound = NoBound;
    int evaluation = NoEvaluation;
    bool pv = false;
};

class TranspositionTable {
    struct Entry {
        std::atomic<std::uint64_t> key{0}, data{0};
    };
    struct alignas(64) Bucket { std::array<Entry, 4> entries; };
    std::unique_ptr<Bucket[]> buckets_;
    std::size_t size_ = 0;
    std::atomic<unsigned> generation_{0};

    Bucket& bucket(std::uint64_t key) const;

public:
    explicit TranspositionTable(std::size_t megabytes);
    void clear();
    void new_search();
    TTData probe(std::uint64_t key) const;
    void store(std::uint64_t key, Move move, int score, int depth, Bound bound, int evaluation, bool pv);
    void weaken(std::uint64_t key);
    void prefetch(std::uint64_t key) const;
    int hashfull() const;
};

struct SearchResult {
    Move move = NoMove;
    int score = 0;
    int depth = 0;
    std::uint64_t nodes = 0;
    std::vector<Move> pv;
};

constexpr int MaxLevel = 8;

struct SearchLimits {
    int depth = MaxPly - 2;
    std::int64_t softMs = 0, hardMs = 0;
    std::uint64_t nodes = 0;
    int multiPV = 1;
    int threads = 1;
    bool infinite = false;
    bool ponder = false;
    bool restricted = false;
    bool silent = false;
    int level = MaxLevel;
    std::vector<Move> searchMoves;
    std::function<void(const SearchResult&)> progress; // called after every finished depth
};

struct SearchControl {
    std::atomic<bool> stop{false}, pondering{false}, ripe{false};
    std::atomic<std::uint64_t> nodes{0};
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};

void output(const std::string& line);
int to_centipawns(int score);
SearchResult run_search(const Board& board, const std::vector<std::uint64_t>& history, const SearchLimits& limits,
                TranspositionTable& table, SearchControl& control, SearchMemory* memory = nullptr);

}
