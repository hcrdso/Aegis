#pragma once

#include "board.hpp"

#include <filesystem>
#include <memory>

namespace aegis {

constexpr int NetworkKingBuckets = 32;
constexpr int NetworkInputs = NetworkKingBuckets * 768;
constexpr int NetworkLinks = 61296;
constexpr int NetworkHidden = 1024;
constexpr int NetworkSecond = 32;
constexpr int NetworkThird = 32;
constexpr int NetworkOutputs = 8;
constexpr int NetworkInputScale = 255;
constexpr int NetworkWeightScale = 64;
constexpr int NetworkScoreScale = 400;
constexpr int NetworkMixedScale = 4096;
constexpr int NetworkMixedWeightScale = 1024;
constexpr int NetworkSquareScale = 4096;


struct Accumulator {
    alignas(64) std::array<std::int16_t, NetworkHidden> values;
    alignas(32) std::array<std::int32_t, NetworkOutputs> square;
};

struct PieceLinks {
    alignas(32) std::array<std::uint8_t, 64> piece;
    alignas(32) std::array<Bitboard, 64> targets;
};
static_assert(alignof(Accumulator) >= 64 && alignof(PieceLinks) >= 32);

struct LinkChanges {
    struct alignas(8) Link { std::uint8_t piece, from, victim, to; bool same; };
    struct List { std::array<std::array<Link, 256>, 2> links; std::array<int, 2> sizes; };
    List lost, gained;
};

class NeuralEvaluator {
    struct alignas(64) Frame {
        std::array<Accumulator, 2> values;
        PieceLinks links;
        PieceChanges changes;
        std::array<std::uint8_t, 2> configuration{};
        std::array<bool, 2> computed{};
        bool linked = false;
        const Board* board = nullptr;
    };
    struct alignas(64) CacheEntry {
        Accumulator values;
        std::array<Bitboard, 12> pieces{};
        PieceLinks links;
        bool valid = false;
    };
    std::unique_ptr<Frame[]> frames;
    std::unique_ptr<CacheEntry[]> cache;
    std::unique_ptr<LinkChanges> changes;
    std::uint64_t generation = 0;

    const PieceLinks& links(Frame& frame);
    void prepare(int ply);
    void refresh(Frame& frame, Color perspective);

public:
    NeuralEvaluator();
    void start(const Board& board);
    void push(const Board& child, int ply);
    int evaluate(const Board& board, int ply, int optimism = 0);
};

void piece_links(const Board& board, PieceLinks& links);
bool load_network(const std::filesystem::path& path, std::string& error);
bool initialize_network(std::string& error);
bool network_loaded();
bool network_enabled();
void set_network_enabled(bool enabled);
void set_network_mix(int percentage);
int network_mix();
std::string network_name();
int network_evaluate(const Board& board);
int evaluate(const Board& board, NeuralEvaluator& neural, int ply, int optimism = 0);

}
