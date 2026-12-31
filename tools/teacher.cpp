#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#define private public
#include "engine.h"
#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#undef private
#include "attacks.h"
#include "evaluate.h"
#include "position.h"
using namespace Stockfish;
using namespace Stockfish::Eval::NNUE;
extern "C" __declspec(dllexport) int teach_width() { return 264; }
extern "C" __declspec(dllexport) void teach(const unsigned char* records, long long size, short* output) {
    static Engine* engine = [] { Attacks::init(); Position::init(); auto* e = new Engine(); return e; }();
    static const Network& net = *engine->network;
    auto stack = std::make_unique<AccumulatorStack>();
    auto caches = std::make_unique<AccumulatorCaches>(net);
    alignas(64) TransformedFeatureType features[FeatureTransformer::BufferSize];
    alignas(64) decltype(NetworkArchitecture::fc_0)::OutputBuffer hidden;
    char fen[128];
    for (long long i = 0; i < size; ++i, records += 32, output += 264) {
        std::uint64_t occupied;
        std::memcpy(&occupied, records, 8);
        char board[64] = {};
        for (int index = 0; occupied; ++index, occupied &= occupied - 1)
            board[__builtin_ctzll(occupied)] = "PNBRQK??pnbrqk??"[(records[8 + index / 2] >> (index % 2 * 4)) & 15];
        char* p = fen;
        for (int r = 7; r >= 0; --r) {
            int empty = 0;
            for (int f = 0; f < 8; ++f) {
                const char c = board[r * 8 + f];
                if (!c) { ++empty; continue; }
                if (empty) *p++ = char('0' + empty);
                empty = 0;
                *p++ = c;
            }
            if (empty) *p++ = char('0' + empty);
            if (r) *p++ = '/';
        }
        std::memcpy(p, " w - - 0 1", 11);
        StateInfo st;
        Position pos;
        pos.set(fen, false, &st);
        stack->reset();
        NNZInfo<L1> info;
        const int bucket = (pos.count<ALL_PIECES>() - 1) / 4;
        net.featureTransformer.transform(pos, *stack, *caches, features, bucket, info);
        const auto& square = stack->latest().psqtAccumulation;
        auto fit = [](int v) { return short(std::clamp(v, -32767, 32767)); };
        for (int b = 0; b < 8; ++b) {
            net.network[b].fc_0.propagate(features, hidden, info);
            for (int k = 0; k < 32; ++k) output[b * 33 + k] = fit(hidden[k] / 4);
            output[b * 33 + 32] = fit((square[WHITE][b] - square[BLACK][b]) / 2 / OutputScale);
        }
    }
}
