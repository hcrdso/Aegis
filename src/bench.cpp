#include "commands.hpp"
#include "search.hpp"

#include <algorithm>
#include <array>
#include <chrono>

namespace aegis {

Board start_board() {
    Board board;
    std::string error;
    Board::from_fen(StartFen, board, error);
    return board;
}

void perft_command(const Board& board, int depth) {
    auto start = std::chrono::steady_clock::now();
    std::uint64_t nodes = depth == 0 ? 1 : 0;
    if (depth > 0) {
        MoveList moves;
        board.generate(moves);
        for (Move m : moves) {
            Board child = board;
            if (!child.make(m)) continue;
            auto n = perft(child, depth - 1);
            nodes += n;
            output(move_name(m) + ": " + std::to_string(n));
        }
    }
    auto us = std::max<std::int64_t>(1, std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
    output("Nodes searched: " + std::to_string(nodes));
    output("Time: " + std::to_string(us / 1000.0) + " ms");
    output("Nodes per second: " + std::to_string(nodes * 1000000 / std::uint64_t(us)));
}

void benchmark(int depth) {
    constexpr std::array<std::string_view, 8> fens = {
        StartFen,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "5rk1/1p3ppp/p1nq4/3p4/3P1B2/2P2Q2/PP3PPP/R5K1 w - - 0 1",
        "8/5pk1/3p2p1/2pP3p/2P1P2P/5PP1/5K2/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"
    };
    auto begin = std::chrono::steady_clock::now();
    TranspositionTable tt(32);
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < fens.size(); ++i) {
        Board board;
        std::string error;
        if (!Board::from_fen(fens[i], board, error)) { output("Invalid benchmark FEN: " + error); continue; }
        tt.clear();
        SearchControl control;
        SearchLimits limits;
        limits.depth = depth;
        output("info string Benchmark position " + std::to_string(i + 1));
        run_search(board, {board.key}, limits, tt, control);
        total += control.nodes.load(std::memory_order_relaxed);
    }
    auto ms = std::max<std::int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin).count());
    output("Total nodes: " + std::to_string(total));
    output("Total time: " + std::to_string(ms) + " ms");
    output("Nodes per second: " + std::to_string(total * 1000 / std::uint64_t(ms)));
}

}
