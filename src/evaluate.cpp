#include "board.hpp"
#include "nnue.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace aegis {

namespace {

struct Score {
    int mg = 0, eg = 0;
    Score& operator+=(Score s) { mg += s.mg; eg += s.eg; return *this; }
};

struct PawnEntry {
    std::uint64_t key = 0;
    bool valid = false;
    std::array<Bitboard, 2> attacks{}, passed{};
    std::array<Score, 2> score{};
};

constexpr Bitboard notA = 0xfefefefefefefefeULL;
constexpr Bitboard notH = 0x7f7f7f7f7f7f7f7fULL;
constexpr std::array<int, 8> passedMG = {0, 0, 8, 15, 30, 57, 96, 0};
constexpr std::array<int, 8> passedEG = {0, 0, 12, 25, 52, 92, 165, 0};
constexpr std::array<int, 6> mobilityMG = {0, 5, 4, 3, 2, 0};
constexpr std::array<int, 6> mobilityEG = {0, 4, 4, 4, 3, 0};
constexpr std::array<int, 6> mobilityBase = {0, 4, 5, 7, 13, 0};
constexpr std::array<int, 6> attackWeight = {1, 3, 3, 4, 6, 0};

Bitboard pawn_attacks(Color c, Bitboard b) {
    if (c == White) return ((b & notA) << 7) | ((b & notH) << 9);
    return ((b & notA) >> 9) | ((b & notH) >> 7);
}

Score material(const Board& board) {
    Score score;
    for (int p = 0; p < 12; ++p) for (Bitboard b = board.pieces[p]; b;) {
        int s = pop_lsb(b);
        score += {tables.middle[p][s], tables.ending[p][s]};
    }
    return score;
}

int distance(int a, int b) { return std::max(std::abs(file_of(a) - file_of(b)), std::abs(rank_of(a) - rank_of(b))); }

const PawnEntry& pawn_evaluation(const Board& board) {
    thread_local std::array<PawnEntry, 8192> cache{};
    PawnEntry& entry = cache[board.pawnKey & (cache.size() - 1)];
    if (entry.valid && entry.key == board.pawnKey) return entry;
    entry = {};
    entry.valid = true;
    entry.key = board.pawnKey;
    for (Color c : {White, Black}) entry.attacks[c] = pawn_attacks(c, board.bb(c, Pawn));
    for (Color c : {White, Black}) {
        Color them = opposite(c);
        Bitboard own = board.bb(c, Pawn), rival = board.bb(them, Pawn);
        Score& score = entry.score[c];
        for (int f = 0; f < 8; ++f) {
            int n = count(own & tables.files[f]);
            if (n > 1) score += {-13 * (n - 1), -19 * (n - 1)};
        }
        Bitboard remaining = own;
        while (remaining) {
            int s = pop_lsb(remaining), f = file_of(s), r = relative_rank(c, s);
            bool supported = (tables.pawns[them][s] & own) != 0;
            bool isolated = !(tables.adjacentFiles[f] & own);
            bool phalanx = (own & tables.adjacentFiles[f] & (0xffULL << (rank_of(s) * 8))) != 0;
            if (isolated) score += {-13, -12};
            if (supported) score += {7 + 2 * r, 8 + 3 * r};
            if (phalanx) score += {5 + r * 2, 4 + r * 2};
            if (!(rival & tables.passedMask[c][s]) && !(own & tables.forwardFile[c][s])) {
                entry.passed[c] |= bit(s);
                score += {passedMG[r], passedEG[r]};
            } else if (!isolated && !supported && !phalanx) {
                int front = s + (c == White ? 8 : -8);
                Bitboard behind = tables.adjacentFiles[f] & ~tables.passedMask[c][s];
                if (!(own & behind) && (entry.attacks[them] & bit(front))) score += {-10, -9};
            }
        }
    }
    return entry;
}

}

int evaluate_classic(const Board& board) {
    if (board.insufficient()) return 0;
    int specialized = 0;
    if (count(board.occupied()) <= 6 && endgame_evaluate(board, specialized)) return specialized;
    const PawnEntry& pawns = pawn_evaluation(board);
    Bitboard occ = board.occupied();
    std::array<Score, 2> side = pawns.score;
    std::array<Bitboard, 2> allAttacks{}, doubleAttacks{};
    std::array<std::array<Bitboard, 6>, 2> attacks{};
    std::array<int, 2> kingUnits{}, kingAttackers{};
    std::array<int, 2> kings = {board.king(White), board.king(Black)};
    std::array<Bitboard, 2> zones{};
    for (Color c : {White, Black}) {
        Bitboard ring = tables.kings[kings[c]] | bit(kings[c]);
        zones[c] = ring | (c == White ? ring << 8 : ring >> 8);
        attacks[c][Pawn] = pawns.attacks[c];
        attacks[c][King] = tables.kings[kings[c]];
        allAttacks[c] = attacks[c][Pawn] | attacks[c][King];
        doubleAttacks[c] = attacks[c][Pawn] & attacks[c][King];
    }
    for (Color c : {White, Black}) {
        Color enemy = opposite(c);
        Score& score = side[c];
        Bitboard ownPawns = board.bb(c, Pawn), enemyPawns = board.bb(enemy, Pawn);
        if (count(board.bb(c, Bishop)) >= 2) score += {31, 52};
        Bitboard mobilityArea = ~(board.colors[c] | pawns.attacks[enemy]);
        kingUnits[c] = count(pawns.attacks[c] & zones[enemy]);
        for (int kind = Knight; kind <= Queen; ++kind) {
            Bitboard pieces = board.bb(c, PieceType(kind));
            while (pieces) {
                int s = pop_lsb(pieces), f = file_of(s), r = relative_rank(c, s);
                Bitboard hit = kind == Knight ? tables.knights[s] : kind == Bishop ? tables.bishop(s, occ) : kind == Rook ? tables.rook(s, occ) : tables.queen(s, occ);
                attacks[c][kind] |= hit;
                doubleAttacks[c] |= allAttacks[c] & hit;
                allAttacks[c] |= hit;
                int mobility = count(hit & mobilityArea) - mobilityBase[kind];
                score += {mobility * mobilityMG[kind], mobility * mobilityEG[kind]};
                if (hit & zones[enemy]) {
                    kingUnits[c] += attackWeight[kind] * count(hit & zones[enemy]);
                    ++kingAttackers[c];
                }
                if ((kind == Knight || kind == Bishop) && r >= 3 && r <= 5 && (pawns.attacks[c] & bit(s)) && !(enemyPawns & tables.passedMask[c][s] & tables.adjacentFiles[f])) {
                    score += kind == Knight ? Score{28, 16} : Score{14, 10};
                }
                if (kind == Rook) {
                    if (!(ownPawns & tables.files[f])) score += enemyPawns & tables.files[f] ? Score{18, 9} : Score{32, 17};
                    if (r == 6 && relative_rank(c, kings[enemy]) >= 6) score += {20, 36};
                    if (ownPawns & pawns.passed[c] & tables.forwardFile[c][s]) score += {8, 22};
                }
                if (kind == Bishop) {
                    constexpr Bitboard light = 0x55aa55aa55aa55aaULL;
                    Bitboard same = bit(s) & light ? light : ~light;
                    int badPawns = count(ownPawns & same & 0x3c3c3c3c3c3c3c3cULL);
                    score += {-3 * badPawns, -5 * badPawns};
                }
                if (kind == Queen && (pawns.attacks[enemy] & bit(s))) score += {-25, -14};
            }
        }
        Bitboard passers = pawns.passed[c];
        while (passers) {
            int s = pop_lsb(passers), r = relative_rank(c, s), front = s + (c == White ? 8 : -8);
            int kingAdvantage = distance(kings[enemy], front) - distance(kings[c], front);
            score.eg += kingAdvantage * (r + 1) * 2;
            if (board.squares[front] != Empty) score += {-r * 3, -r * 6};
            else if (!(pawns.attacks[enemy] & bit(front))) score += {r * 3, r * 6};
        }
        int kf = file_of(kings[c]), kr = rank_of(kings[c]);
        int shelter = 0;
        for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); ++f) {
            Bitboard shield = ownPawns & tables.files[f];
            int nearest = 8;
            while (shield) {
                int s = pop_lsb(shield);
                int d = (rank_of(s) - kr) * (c == White ? 1 : -1);
                if (d >= 0) nearest = std::min(nearest, d);
            }
            shelter += nearest == 1 ? 16 : nearest == 2 ? 8 : nearest == 0 ? 3 : -13;
            Bitboard storm = enemyPawns & tables.files[f];
            if (storm) {
                int s = c == White ? std::countr_zero(storm) : 63 - std::countl_zero(storm);
                int d = std::abs(rank_of(s) - kr);
                if (d <= 3) shelter -= (4 - d) * (nearest != 8 ? 5 : 9);
            }
        }
        if (!board.bb(enemy, Queen)) shelter /= 2;
        score.mg += shelter;
    }
    for (Color c : {White, Black}) {
        Color enemy = opposite(c);
        Score& score = side[c];
        int units = kingUnits[c] + count(doubleAttacks[c] & zones[enemy]) * 2;
        int pressure = std::min(240, units * units / 10 + units * 2);
        if (kingAttackers[c] < 2) pressure /= 3;
        if (!board.bb(c, Queen)) pressure /= 2;
        score.mg += pressure;
        Bitboard enemyNonPawn = board.colors[enemy] & ~(board.bb(enemy, Pawn) | board.bb(enemy, King));
        Bitboard weak = enemyNonPawn & allAttacks[c] & ~pawns.attacks[enemy];
        Bitboard hanging = weak & (~allAttacks[enemy] | (doubleAttacks[c] & ~doubleAttacks[enemy]));
        score += {count(hanging) * 20, count(hanging) * 17};
        Bitboard pawnThreats = enemyNonPawn & pawns.attacks[c];
        score += {count(pawnThreats) * 24, count(pawnThreats) * 19};
        Bitboard major = board.bb(enemy, Queen) | board.bb(enemy, Rook);
        score.mg += count(major & (attacks[c][Knight] | attacks[c][Bishop])) * 16;
        Bitboard minors = board.bb(enemy, Knight) | board.bb(enemy, Bishop);
        score += {count(minors & weak) * 6, count(minors & weak) * 9};
    }
    Score base = material(board);
    int mg = base.mg + side[White].mg - side[Black].mg;
    int eg = base.eg + side[White].eg - side[Black].eg;
    int phase = std::min(board.phase(), 24);
    int score = (mg * phase + eg * (24 - phase)) / 24;
    if (phase <= 2 && count(board.bb(White, Bishop)) == 1 && count(board.bb(Black, Bishop)) == 1) {
        int a = std::countr_zero(board.bb(White, Bishop)), b = std::countr_zero(board.bb(Black, Bishop));
        if (((file_of(a) + rank_of(a)) ^ (file_of(b) + rank_of(b))) & 1) score = score * 3 / 5;
    }
    if (board.halfmove > 50) score = score * std::max(0, 100 - board.halfmove) / 50;
    return std::clamp((board.turn == White ? score : -score) + 13, -20000, 20000);
}

int evaluate_base(const Board& board) {
    int phase = std::min(board.phase(), 24);
    Score base = material(board);
    int score = (base.mg * phase + base.eg * (24 - phase)) / 24;
    return (board.turn == White ? score : -score) + 13;
}

int evaluate(const Board& board, NeuralEvaluator& neural, int ply, int optimism) {
    if (!network_enabled()) return evaluate_classic(board);
    int specialized = 0;
    if (count(board.occupied()) <= 5 && endgame_evaluate(board, specialized)) return specialized;
    int score = neural.evaluate(board, ply, optimism);
    score -= score * std::min(board.halfmove, 100) / 200;
    int mix = network_mix();
    if (mix < 100) score = (score * mix + evaluate_classic(board) * (100 - mix)) / 100;
    return std::clamp(score, -8000, 8000);
}

int evaluate(const Board& board) {
    if (!network_enabled()) return evaluate_classic(board);
    if (board.insufficient()) return 0;
    thread_local NeuralEvaluator neural;
    neural.start(board);
    return evaluate(board, neural, 0);
}

}
