#include "board.hpp"

#include <algorithm>
#include <cmath>

namespace aegis {

namespace {

constexpr int KpkSize = 24 * 64 * 64 * 2;
constexpr std::uint8_t Invalid = 255;

int index_of(int pawn, int white, int black, Color turn) {
    return (((rank_of(pawn) - 1) * 4 + file_of(pawn)) * 64 * 64 + white * 64 + black) * 2 + turn;
}

int distance(int a, int b) { return std::max(std::abs(file_of(a) - file_of(b)), std::abs(rank_of(a) - rank_of(b))); }

bool valid(int p, int w, int b, Color turn) {
    return p != w && p != b && w != b && !(tables.kings[w] & bit(b)) &&
           (turn == Black || !(tables.pawns[White][p] & bit(b)));
}

bool promotion_wins(int p, int w, int b) {
    if ((tables.kings[b] & bit(p)) && !(tables.kings[w] & bit(p))) return false;
    for (PieceType kind : {Queen, Rook}) {
        Bitboard occ = bit(w) | bit(p) | bit(b);
        Bitboard hit = kind == Queen ? tables.queen(p, occ) : tables.rook(p, occ);
        if (hit & bit(b)) return true;
        Bitboard candidates = tables.kings[b] & ~(tables.kings[w] | bit(w) | bit(p));
        while (candidates) {
            int to = pop_lsb(candidates);
            Bitboard next = bit(w) | bit(p) | bit(to);
            Bitboard attacked = kind == Queen ? tables.queen(p, next) : tables.rook(p, next);
            if (!(attacked & bit(to))) return true;
        }
    }
    return false;
}

class KpkTable {
    std::array<std::uint8_t, KpkSize> values{};

    int classify(int p, int w, int b, Color turn) const {
        if (turn == White) {
            Bitboard moves = tables.kings[w] & ~(tables.kings[b] | bit(b) | bit(p));
            while (moves) {
                int status = values[index_of(p, pop_lsb(moves), b, Black)];
                if (status && status != Invalid) return 1;
            }
            int destination = p + 8;
            if (destination != w && destination != b) {
                if (rank_of(p) == 6) return promotion_wins(destination, w, b);
                int status = values[index_of(destination, w, b, Black)];
                if (status && status != Invalid) return 1;
                if (rank_of(p) == 1 && destination + 8 != w && destination + 8 != b) {
                    status = values[index_of(destination + 8, w, b, Black)];
                    if (status && status != Invalid) return 1;
                }
            }
            return 0;
        }
        Bitboard moves = tables.kings[b] & ~(tables.kings[w] | bit(w) | tables.pawns[White][p]);
        if (!moves) return (tables.pawns[White][p] & bit(b)) != 0;
        if (moves & bit(p)) return 0;
        while (moves) {
            int status = values[index_of(p, w, pop_lsb(moves), White)];
            if (!status || status == Invalid) return 0;
        }
        return 1;
    }

public:
    KpkTable() {
        for (int p = 8; p < 56; ++p) {
            if (file_of(p) >= 4) continue;
            for (int w = 0; w < 64; ++w) for (int b = 0; b < 64; ++b) for (Color c : {White, Black}) {
                if (!valid(p, w, b, c)) values[index_of(p, w, b, c)] = Invalid;
            }
        }
        std::array<std::uint8_t, KpkSize> next{};
        for (int pass = 1; pass < Invalid; ++pass) {
            next = values;
            bool changed = false;
            for (int p = 8; p < 56; ++p) {
                if (file_of(p) >= 4) continue;
                for (int w = 0; w < 64; ++w) for (int b = 0; b < 64; ++b) for (Color c : {White, Black}) {
                    int index = index_of(p, w, b, c);
                    if (values[index] == 0 && classify(p, w, b, c)) {
                        next[index] = std::uint8_t(pass);
                        changed = true;
                    }
                }
            }
            values = next;
            if (!changed) break;
        }
    }

    int probe(int p, int w, int b, Color turn) const {
        if (file_of(p) >= 4) { p ^= 7; w ^= 7; b ^= 7; }
        int result = values[index_of(p, w, b, turn)];
        return result == Invalid ? 0 : result;
    }
};

const KpkTable& kpk() {
    static const KpkTable table;
    return table;
}

int edge_distance(int s) { return std::min({file_of(s), 7 - file_of(s), rank_of(s), 7 - rank_of(s)}); }

}

void init_endgames() { static_cast<void>(kpk()); }

bool endgame_evaluate(const Board& board, int& score) {
    int total = count(board.occupied());
    if (total == 3) {
        Color strong = count(board.colors[White]) == 2 ? White : Black;
        Color weak = opposite(strong);
        if (board.bb(strong, Pawn)) {
            int p = std::countr_zero(board.bb(strong, Pawn)), w = board.king(strong), b = board.king(weak);
            if (strong == Black) { p ^= 56; w ^= 56; b ^= 56; }
            Color turn = board.turn == strong ? White : Black;
            int result = kpk().probe(p, w, b, turn);
            score = result ? 4500 - result * 7 + rank_of(p) * 12 : 0;
            if (board.turn != strong) score = -score;
            return true;
        }
    }
    for (Color strong : {White, Black}) {
        Color weak = opposite(strong);
        if (count(board.colors[weak]) != 1 || board.bb(strong, Pawn)) continue;
        int w = board.king(strong), b = board.king(weak);
        int knights = count(board.bb(strong, Knight)), bishops = count(board.bb(strong, Bishop));
        int rooks = count(board.bb(strong, Rook)), queens = count(board.bb(strong, Queen));
        if (!rooks && !queens && knights == 2 && !bishops) { score = 0; return true; }
        if (board.turn == weak && !board.in_check() && !board.has_legal_move()) { score = 0; return true; }
        if (!rooks && !queens && bishops == 1 && knights == 1) {
            int bishop = std::countr_zero(board.bb(strong, Bishop));
            bool dark = ((file_of(bishop) + rank_of(bishop)) & 1) == 0;
            int corner = std::abs(dark ? 7 - rank_of(b) - file_of(b) : rank_of(b) - file_of(b));
            score = 5500 + corner * 160 + (7 - distance(w, b)) * 20;
        } else if (rooks || queens || bishops >= 2 || knights >= 3) {
            int material = 320 * knights + 340 * bishops + 520 * rooks + 1000 * queens;
            score = 5500 + material / 2 + (3 - edge_distance(b)) * 72 + (7 - distance(w, b)) * 26;
        } else continue;
        if (board.turn != strong) score = -score;
        return true;
    }
    return false;
}

}
