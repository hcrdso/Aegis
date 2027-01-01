#include "commands.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tuning.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <sstream>
#include <thread>

namespace aegis {

bool selftest() {
    struct Case { std::string_view fen; std::array<std::uint64_t, 4> expected; };
    constexpr std::array<Case, 6> positions = {{
        {StartFen, {20, 400, 8902, 197281}},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {48, 2039, 97862, 4085603}},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", {14, 191, 2812, 43238}},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", {6, 264, 9467, 422333}},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", {44, 1486, 62379, 2103487}},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", {46, 2079, 89890, 3894594}}
    }};
    bool success = true;
    std::string error;
    auto legal_generation_matches = [](const Board& board, bool captures, bool quiets, bool evasions) {
        MoveList pseudo, generated;
        board.generate(pseudo,captures,quiets,evasions);
        board.generate(generated,captures,quiets,evasions,true);
        std::vector<Move> expected, actual;
        for (Move move : pseudo) if (board.legal(move)) expected.push_back(move);
        for (Move move : generated) actual.push_back(move);
        std::sort(expected.begin(),expected.end());
        std::sort(actual.begin(),actual.end());
        return expected == actual;
    };
    for (std::size_t i = 0; i < positions.size(); ++i) {
        Board b;
        if (!Board::from_fen(positions[i].fen, b, error)) { output("FAIL FEN: " + error); success = false; continue; }
        bool generated = b.in_check() ? legal_generation_matches(b,false,false,true)
            : legal_generation_matches(b,false,false,false) && legal_generation_matches(b,true,false,false) && legal_generation_matches(b,false,true,false);
        if (!generated) { output("FAIL legal generation " + b.fen()); success = false; }
        for (int d = 1; d <= 4; ++d) {
            auto actual = perft(b, d);
            auto expected = positions[i].expected[d - 1];
            bool pass = actual == expected;
            success &= pass;
            output(std::string(pass ? "PASS" : "FAIL") + " perft position " + std::to_string(i + 1) + " depth " + std::to_string(d)
                + " expected " + std::to_string(expected) + " actual " + std::to_string(actual));
        }
        MoveList moves;
        b.generate(moves);
        for (Move m : moves) {
            Board next = b, rebuilt;
            if (!next.make(m)) continue;
            if (b.gives_check(m,b.check_info()) != next.in_check()) { success = false; output("FAIL check detection " + b.fen() + " " + move_name(m)); }
            if (!Board::from_fen(next.fen(), rebuilt, error) || rebuilt.key != next.key || rebuilt.pawnKey != next.pawnKey
                || rebuilt.nonPawnKeys != next.nonPawnKeys || rebuilt.minorKey != next.minorKey || rebuilt.checkers != next.checkers || rebuilt.pinned != next.pinned
                || rebuilt.pieces != next.pieces || rebuilt.squares != next.squares) {
                output("FAIL incremental position state " + move_name(m));
                success = false;
            }
        }
    }
    Board checkmate, stalemate, epPinned, epAbsent;
    success &= Board::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 100 1", checkmate, error) && checkmate.in_check() && !checkmate.has_legal_move();
    success &= Board::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", stalemate, error) && !stalemate.in_check() && !stalemate.has_legal_move();
    success &= Board::from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", epPinned, error) && !epPinned.parse_move("e5d6");
    success &= Board::from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 1", epAbsent, error) && epPinned.key == epAbsent.key;
    auto check = [&](const char* name, bool passed) { if (!passed) { success = false; output(std::string("FAIL ") + name); } };
    auto position = [&](std::string_view fen) { Board b; if (!Board::from_fen(fen, b, error)) { success = false; output("FAIL FEN: " + error); } return b; };
    Board rejected;
    check("castling rights without their rook", position("4k3/8/8/8/8/8/4P3/4K3 w KQkq - 0 1").castling == 0);
    check("en passant square without its pawn", position("4k3/8/8/8/4P3/8/8/4K3 w - e3 0 1").ep == NoSquare);
    check("move number zero", position("4k3/8/8/8/8/8/4P3/4K3 w - - 0 0").fullmove == 1);
    check("side not to move in check", !Board::from_fen("7k/8/8/8/8/8/8/K6R w - - 0 1", rejected, error));
    for (std::size_t megabytes : {1, 3, 5}) {
        TranspositionTable table(megabytes);
        std::mt19937_64 random(megabytes);
        bool stored = true;
        for (int i = 0; i < 20000; ++i) {
            const std::uint64_t key = random();
            table.store(key, move_of(12, 28), i % 1000, i % 60, Exact, 25, false);
            const TTData found = table.probe(key);
            stored &= found.move == move_of(12, 28) && found.score == i % 1000 && found.depth == i % 60 && found.bound == Exact && found.evaluation == 25;
        }
        check("hash table", stored);
    }
    check("no empty move", !rejected.make(NoMove));
    check("illegal pawn move", !position(StartFen).make(move_of(12,36)));
    check("adjacent empty counts", !Board::from_fen("4k3/44/8/8/8/8/8/4K3 w - - 0 1", rejected, error));
    for (std::string_view fen : {StartFen, positions[1].fen, positions[3].fen,
                                 std::string_view("4k3/8/8/3pP3/8/8/8/4K3 w - d6 24 1"),
                                 std::string_view("4k3/8/8/8/3p4/8/4P3/4K3 w - - 23 1"),
                                 std::string_view("4k3/8/8/8/8/8/4P3/4K2R w - - 24 1"),
                                 std::string_view("4k3/8/8/8/8/8/4P3/4K2R w - - 99 1"),
                                 std::string_view("4k1n1/8/8/8/8/5N2/8/4K3 w - - 2147483647 1")}) {
        const Board b = position(fen);
        MoveList moves;
        b.generate(moves);
        for (Move m : moves) {
            Board next = b;
            if (next.make(m)) {
                check("early hash key", b.tt_key_after(m) == next.tt_key());
                check("move notation", b.parse_move(move_name(m)) == m);
            }
        }
    }
    int seeCases = 0;
    for (std::string_view fen : {std::string_view("4k3/4n3/8/3p4/2B5/8/8/4R1K1 w - - 0 1"),
                                 std::string_view("3r3k/8/8/3p4/2P5/8/8/3R3K w - - 0 1"),
                                 positions[3].fen,
                                 std::string_view("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")}) {
        const Board b = position(fen);
        MoveList moves;
        b.generate(moves);
        for (Move m : moves) if (b.legal(m) && b.tactical(m)) {
            bool previous = false;
            for (int threshold : {1600,1200,800,400,0,-400,-800,-1200,-1600}) {
                const bool current = b.see(m,threshold);
                check("see threshold monotonicity", !previous || current);
                previous = current;
            }
            ++seeCases;
        }
    }
    const Board pinnedSee = position("4k3/4n3/8/3p4/2B5/8/8/4R1K1 w - - 0 1");
    const Move pinnedCapture = pinnedSee.parse_move("c4d5");
    check("see excludes a pinned recapture", pinnedCapture && pinnedSee.see(pinnedCapture,208) && !pinnedSee.see(pinnedCapture,209));
    output("Verified " + std::to_string(seeCases) + " SEE threshold sequences");
    auto worth = [&](std::string_view fen) { const Board b = position(fen); const int value = evaluate(b); return b.turn == White ? value : -value; };
    check("promoting is progress", worth("8/3P4/8/5k2/8/8/3R4/4K3 w - - 0 1") < worth("3Q4/8/8/5k2/8/8/3R4/4K3 b - - 0 1"));
    check("taking the last pawn is progress", worth("8/8/8/4k3/7p/8/3Q4/4K3 w - - 0 1") < worth("8/8/8/4k3/7Q/8/8/4K3 b - - 0 1"));
    check("the bishop's corner is better", worth("k7/8/1K6/8/8/3B4/8/5N2 w - - 0 1") > worth("7k/8/6K1/8/8/3B4/8/5N2 w - - 0 1"));
    check("stalemate is a draw", worth("k7/2Q5/8/8/8/8/8/4K3 b - - 0 1") == 0);
    if (network_loaded()) {
        const Board ahead = position("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        const int classic = evaluate_classic(ahead), learned = network_evaluate(ahead);
        check("the handwritten evaluation shares the scale of the network", classic * 2 > learned && classic < learned * 2);
    }
    int reversible = 0;
    for (int p = 0; p < 12; ++p) if (type_of(p) != Pawn) for (int a = 0; a < 64; ++a) for (int z = a + 1; z < 64; ++z) {
        Bitboard reach = type_of(p) == Knight ? tables.knights[a] : type_of(p) == King ? tables.kings[a]
            : (type_of(p) != Bishop ? tables.rook(a,0) : 0) | (type_of(p) != Rook ? tables.bishop(a,0) : 0);
        Move found = tables.reversible(tables.zobrist[p][a] ^ tables.zobrist[p][z] ^ tables.turnKey);
        bool expected = (reach & bit(z)) != 0;
        if ((found == move_of(a,z)) != expected) { success = false; output("FAIL reversible move table"); }
        reversible += expected;
    }
    success &= reversible == 3668;
    if (network_loaded()) {
        Board nullBoard = start_board();
        NeuralEvaluator nullNeural;
        nullNeural.start(nullBoard);
        static_cast<void>(nullNeural.evaluate(nullBoard,0));
        nullBoard.make_null();
        nullNeural.push(nullBoard,1);
        check("null move reuses the previous NNUE frame", nullNeural.evaluate(nullBoard,1) == network_evaluate(nullBoard));
        std::mt19937_64 random(202619);
        int verified = 0;
        int evasions = 0;
        int legalSets = 0;
        for (int game = 0; game < 30; ++game) {
            std::vector<Board> line(121,start_board());
            NeuralEvaluator neural;
            neural.start(line[0]);
            for (int ply = 0; ply < 120; ++ply) {
                Board& b = line[std::size_t(ply + 1)] = line[std::size_t(ply)];
                const bool legalSet = b.in_check() ? legal_generation_matches(b,false,false,true)
                    : legal_generation_matches(b,false,false,false) && legal_generation_matches(b,true,false,false) && legal_generation_matches(b,false,true,false);
                if (!legalSet) { success = false; output("FAIL legal generation " + b.fen()); break; }
                ++legalSets;
                MoveList moves;
                MoveList legal;
                b.generate(moves);
                for (Move m : moves) {
                    if (!b.pseudo_legal(m)) { success = false; output("FAIL pseudo-legal move validation"); break; }
                    Board child = b;
                    if (!child.make(m)) continue;
                    legal.add(m);
                    if (b.gives_check(m,b.check_info()) != child.in_check()) { success = false; output("FAIL check detection " + b.fen() + " " + move_name(m)); }
                }
                if (b.in_check()) {
                    MoveList replies;
                    b.generate(replies,false,false,true);
                    int legalReplies = 0;
                    for (Move m : replies) {
                        Board child = b;
                        if (!child.make(m)) continue;
                        ++legalReplies;
                        if (std::find(legal.begin(),legal.end(),m)==legal.end()) success = false;
                    }
                    if (legalReplies != legal.size) { success = false; output("FAIL staged evasions"); break; }
                    ++evasions;
                }
                if (!legal.size) break;
                b.make(legal.moves[random() % std::uint64_t(legal.size)]);
                neural.push(b,ply + 1);
                if (random() % 3 == 0) continue;
                const int incremental = neural.evaluate(b,ply + 1), fresh = network_evaluate(b);
                if (incremental != fresh) { success = false; output("FAIL NNUE incremental accumulator " + b.fen() + " " + std::to_string(incremental) + " " + std::to_string(fresh)); break; }
                ++verified;
            }
        }
        output("Verified " + std::to_string(verified) + " incremental NNUE positions");
        output("Verified " + std::to_string(evasions) + " evasions against full move generation");
        output("Verified " + std::to_string(legalSets) + " selective legal move sets");
    }
    output(success ? "All tests passed" : "Self-test failed");
    return success;
}

}
