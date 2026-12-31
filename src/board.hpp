#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
namespace aegis {

using Bitboard = std::uint64_t;
using Move = std::uint16_t;

enum Color { White, Black };
enum PieceType { Pawn, Knight, Bishop, Rook, Queen, King };
enum MoveFlag { Normal, DoublePush, Castle, EnPassant, PromoteKnight, PromoteBishop, PromoteRook, PromoteQueen };

constexpr int Empty = 12;
constexpr int NoSquare = 64;
constexpr Move NoMove = 0;
constexpr int MaxPly = 128;
constexpr std::string_view StartFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr std::array<int, 7> ExchangeValue = {208, 781, 825, 1276, 2538, 0, 0};

constexpr Bitboard bit(int square) { return Bitboard{1} << square; }
constexpr int file_of(int square) { return square & 7; }
constexpr int rank_of(int square) { return square >> 3; }
constexpr int piece(Color color, PieceType type) { return int(color) * 6 + int(type); }
constexpr Color color_of(int p) { return Color(p / 6); }
constexpr PieceType type_of(int p) { return PieceType(p % 6); }
constexpr Color opposite(Color color) { return Color(color ^ 1); }
constexpr int relative_rank(Color color, int square) { return color == White ? rank_of(square) : 7 - rank_of(square); }
constexpr Move move_of(int from, int to, MoveFlag flag = Normal) { return Move(from | (to << 6) | (int(flag) << 12)); }
constexpr int from_sq(Move m) { return m & 63; }
constexpr int to_sq(Move m) { return (m >> 6) & 63; }
constexpr MoveFlag flag_of(Move m) { return MoveFlag(m >> 12); }
constexpr bool promotion(Move m) { return flag_of(m) >= PromoteKnight; }
constexpr PieceType promotion_type(Move m) { return PieceType(int(Knight) + int(flag_of(m)) - int(PromoteKnight)); }

inline int pop_lsb(Bitboard& b) {
    int s = std::countr_zero(b);
    b &= b - 1;
    return s;
}

inline int count(Bitboard b) { return std::popcount(b); }

inline void prefetch(const void* address) {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
#else
    static_cast<void>(address);
#endif
}

struct MoveList {
    std::array<Move, 256> moves;
    int size = 0;
    void add(Move m) { moves[size++] = m; }
    const Move* begin() const { return moves.data(); }
    const Move* end() const { return moves.data() + size; }
};

struct SliderTable {
    std::array<Bitboard, 64> mask{};
    std::array<const Bitboard*, 64> attacks{};
};

struct Tables {
    std::array<std::array<Bitboard, 64>, 2> pawns{};
    std::array<Bitboard, 64> knights{}, kings{};
    SliderTable rooks, bishops;
    std::array<std::array<Bitboard, 64>, 8> rays{};
    std::array<std::array<Bitboard, 64>, 64> between{}, line{};
    std::array<Bitboard, 8> files{}, adjacentFiles{};
    std::array<std::array<Bitboard, 64>, 2> passedMask{}, forwardFile{};
    std::array<std::array<std::uint64_t, 64>, 12> zobrist{};
    std::array<std::uint64_t, 16> castleKeys{};
    std::array<std::uint64_t, 8> epKeys{};
    std::uint64_t turnKey = 0;
    std::array<std::array<int, 64>, 12> middle{}, ending{};
    std::array<int, 64> castleMask{};
    std::array<std::uint64_t, 8192> reversibleKeys{};
    std::array<Move, 8192> reversibleMoves{};
    std::vector<Bitboard> sliderStorage;
    bool bmi2 = false;

    Tables();
    Bitboard rook(int s, Bitboard occupied) const { return slide(rooks, s, occupied, 0); }
    Bitboard bishop(int s, Bitboard occupied) const { return slide(bishops, s, occupied, 4); }
    Bitboard queen(int s, Bitboard occupied) const { return rook(s, occupied) | bishop(s, occupied); }
    Bitboard rays_attack(int s, Bitboard occupied, int first, int last) const;
    Move reversible(std::uint64_t difference) const {
        std::size_t first = difference & 8191, second = (difference >> 16) & 8191;
        return reversibleKeys[first] == difference ? reversibleMoves[first] : reversibleKeys[second] == difference ? reversibleMoves[second] : NoMove;
    }

private:
    Bitboard slide(const SliderTable& table, int s, Bitboard occupied, int first) const {
        return slide_portable(table, s, occupied, first);
    }
    Bitboard slide_portable(const SliderTable& table, int s, Bitboard occupied, int first) const;
};

extern const Tables tables;

struct PieceChanges {
    struct Change { std::uint8_t square, piece; bool add; };
    std::array<Change, 4> list;
    int count = 0;
    void add(int square, int p, bool added) { list[count++] = {std::uint8_t(square), std::uint8_t(p), added}; }
};

struct CheckInfo {
    std::array<Bitboard, 6> squares{};
    Bitboard discoverers = 0;
    int king = NoSquare;
};

struct Board {
    std::array<Bitboard, 12> pieces{};
    std::array<Bitboard, 2> colors{};
    std::array<std::uint8_t, 64> squares{};
    std::uint64_t key = 0, pawnKey = 0, minorKey = 0;
    std::array<std::uint64_t,2> nonPawnKeys{};
    Bitboard checkers = 0, pinned = 0, pinners = 0;
    Color turn = White;
    int castling = 0, ep = NoSquare, halfmove = 0, fullmove = 1;
    PieceChanges changes;

    Board();
    static bool from_fen(std::string_view fen, Board& result, std::string& error);
    std::string fen() const;
    Bitboard occupied() const { return colors[White] | colors[Black]; }
    Bitboard bb(Color c, PieceType t) const { return pieces[piece(c, t)]; }
    Bitboard both(PieceType t) const { return pieces[t] | pieces[t + 6]; }
    int king(Color c) const { return std::countr_zero(bb(c, King)); }
    int phase() const { return count(both(Knight) | both(Bishop)) + 2 * count(both(Rook)) + 4 * count(both(Queen)); }
    bool tactical(Move m) const { return squares[to_sq(m)] != Empty || flag_of(m) == EnPassant || promotion(m); }
    int victim(Move m) const { return flag_of(m) == EnPassant ? piece(opposite(turn), Pawn) : squares[to_sq(m)]; }
    Bitboard attackers(int s, Bitboard occ) const;
    bool attacked(int s, Color by, Bitboard occ) const;
    bool attacked(int s, Color by) const { return attacked(s, by, occupied()); }
    std::array<Bitboard, 6> threats(Color by) const;
    bool in_check() const { return checkers != 0; }
    bool has_non_pawn(Color c) const { return (colors[c] & ~(bb(c, Pawn) | bb(c, King))) != 0; }
    bool insufficient() const;
    bool has_legal_move() const;
    bool legal(Move m) const;
    void xor_piece(int s, int p);
    void apply(Move m);
    bool make(Move m);
    void make_null();
    void generate(MoveList& list, bool tacticalOnly = false, bool quietOnly = false, bool evasions = false, bool legalOnly = false) const;
    bool pseudo_legal(Move move) const;
    Move parse_move(std::string_view notation) const;
    bool see(Move m, int threshold) const;
    CheckInfo check_info() const;
    bool gives_check(Move m, const CheckInfo& info) const;
    std::uint64_t tt_key() const;
    std::uint64_t tt_key_after(Move m) const;
    bool ep_capturable() const;

private:
    void put(int s, int p);
    void remove(int s);
    void refresh_checks();
};

std::string square_name(int s);
std::string move_name(Move m);
std::uint64_t perft(const Board& board, int depth);
int evaluate(const Board& board);
int evaluate_classic(const Board& board);
int evaluate_base(const Board& board);
void init_endgames();
bool endgame_evaluate(const Board& board, int& score);

}
