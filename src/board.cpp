#include "board.hpp"

// The legal move filter follows movegen.cpp from Stockfish 19 (GPLv3, the Stockfish developers).

#include <algorithm>
#include <charconv>
#include <cmath>
#include <sstream>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

namespace aegis {

namespace {

constexpr std::array<int, 8> df = {0, 1, 0, -1, 1, -1, 1, -1};
constexpr std::array<int, 8> dr = {1, 0, -1, 0, 1, 1, -1, -1};
constexpr std::array<bool, 8> increasing = {true, true, false, false, true, true, false, false};
constexpr std::string_view pieceNames = "PNBRQKpnbrqk";
constexpr std::array<int, 6> mgValue = {100, 325, 340, 515, 1000, 0};
constexpr std::array<int, 6> egValue = {125, 315, 345, 540, 1000, 0};

bool inside(int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }

std::uint64_t mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

bool cpu_bmi2() {
#if defined(_M_X64) && defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 8)) != 0;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("bmi2");
#else
    return false;
#endif
}

Bitboard deposit(unsigned index, Bitboard mask) {
    Bitboard result = 0;
    for (unsigned i = 0; mask; ++i) {
        Bitboard b = mask & (0 - mask);
        if (index & (1u << i)) result |= b;
        mask ^= b;
    }
    return result;
}

#if defined(__x86_64__) && !defined(_MSC_VER)
__attribute__((target("bmi2")))
#endif
unsigned extract(Bitboard occ, Bitboard mask) {
#if defined(_M_X64) || defined(__x86_64__)
    return unsigned(_pext_u64(occ, mask));
#else
    unsigned result = 0;
    for (unsigned i = 0; mask; ++i) {
        Bitboard b = mask & (0 - mask);
        if (occ & b) result |= 1u << i;
        mask ^= b;
    }
    return result;
#endif
}

int mg_square(PieceType p, int f, int r) {
    int center = 14 - std::abs(2 * f - 7) - std::abs(2 * r - 7);
    int fileCenter = 7 - std::abs(2 * f - 7);
    switch (p) {
        case Pawn: return r * 5 + fileCenter * 2 + (r >= 3 ? fileCenter * 2 : 0) - (r == 1 && (f == 3 || f == 4) ? 12 : 0);
        case Knight: return center * 6 - 35 - (r == 0 ? 14 : 0);
        case Bishop: return center * 3 - 14 + (r > 0 ? 10 : -6);
        case Rook: return r * 2 + (r == 6 ? 14 : 0) + fileCenter;
        case Queen: return center * 2 - 12 - (r > 2 ? 6 : 0);
        case King: return -center * 5 - r * 9 + (r == 0 && (f == 1 || f == 6) ? 30 : 0);
    }
    return 0;
}

int eg_square(PieceType p, int f, int r) {
    int center = 14 - std::abs(2 * f - 7) - std::abs(2 * r - 7);
    switch (p) {
        case Pawn: return r * r * 3 + (7 - std::abs(2 * f - 7));
        case Knight: return center * 5 - 25;
        case Bishop: return center * 3 - 10;
        case Rook: return center + r * 2;
        case Queen: return center * 3 - 15;
        case King: return center * 7 - 30;
    }
    return 0;
}

bool number(std::string_view s, int minimum, int& n) {
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    return !s.empty() && ec == std::errc{} && end == s.data() + s.size() && n >= minimum;
}

}

const Tables tables;

Tables::Tables() {
    bmi2 = cpu_bmi2();
    castleMask.fill(15);
    castleMask[4] = 12;
    castleMask[0] = 13;
    castleMask[7] = 14;
    castleMask[60] = 3;
    castleMask[56] = 7;
    castleMask[63] = 11;
    for (int f = 0; f < 8; ++f) files[f] = 0x0101010101010101ULL << f;
    for (int f = 0; f < 8; ++f) {
        if (f > 0) adjacentFiles[f] |= files[f - 1];
        if (f < 7) adjacentFiles[f] |= files[f + 1];
    }
    std::uint64_t seed = 0x8e5c6d0219a47b3fULL;
    auto random = [&] { return mix(seed += 0x9e3779b97f4a7c15ULL); };
    for (auto& row : zobrist) for (auto& k : row) k = random();
    for (auto& k : castleKeys) k = random();
    for (auto& k : epKeys) k = random();
    turnKey = random();
    for (int s = 0; s < 64; ++s) {
        int f = file_of(s), r = rank_of(s);
        for (int direction = 0; direction < 8; ++direction) {
            int x = f + df[direction], y = r + dr[direction];
            if (inside(x, y)) kings[s] |= bit(y * 8 + x);
            Bitboard relevant = 0;
            while (inside(x, y)) {
                rays[direction][s] |= bit(y * 8 + x);
                if (inside(x + df[direction], y + dr[direction])) relevant |= bit(y * 8 + x);
                x += df[direction];
                y += dr[direction];
            }
            (direction < 4 ? rooks : bishops).mask[s] |= relevant;
        }
        for (int x = -2; x <= 2; ++x) for (int y = -2; y <= 2; ++y) {
            if (std::abs(x * y) == 2 && inside(f + x, r + y)) knights[s] |= bit((r + y) * 8 + f + x);
        }
        for (Color c : {White, Black}) {
            int step = c == White ? 1 : -1;
            for (int x : {-1, 1}) if (inside(f + x, r + step)) pawns[c][s] |= bit((r + step) * 8 + f + x);
            for (int y = r + step; y >= 0 && y < 8; y += step) {
                forwardFile[c][s] |= bit(y * 8 + f);
                passedMask[c][s] |= (files[f] | adjacentFiles[f]) & (0xffULL << (y * 8));
            }
            int sign = c == White ? 1 : -1;
            int rr = relative_rank(c, s);
            for (int p = Pawn; p <= King; ++p) {
                middle[piece(c, PieceType(p))][s] = sign * (mgValue[p] + mg_square(PieceType(p), f, rr));
                ending[piece(c, PieceType(p))][s] = sign * (egValue[p] + eg_square(PieceType(p), f, rr));
            }
        }
    }
    for (int a = 0; a < 64; ++a) for (int d = 0; d < 8; ++d) {
        Bitboard ray = rays[d][a];
        while (ray) {
            int b = pop_lsb(ray);
            between[a][b] = rays[d][a] & ~(rays[d][b] | bit(b));
            line[a][b] = rays[d][a] | rays[(d & 4) | ((d & 3) ^ (d < 4 ? 2 : 3))][a] | bit(a);
        }
    }
    for (int p = 0; p < 12; ++p) {
        PieceType kind = type_of(p);
        if (kind == Pawn) continue;
        for (int a = 0; a < 64; ++a) {
            Bitboard reach = kind == Knight ? knights[a] : kind == King ? kings[a] : kind == Rook ? rays_attack(a, 0, 0, 4) : kind == Bishop ? rays_attack(a, 0, 4, 8) : rays_attack(a, 0, 0, 8);
            for (int b = a + 1; b < 64; ++b) if (reach & bit(b)) {
                Move m = move_of(a, b);
                std::uint64_t difference = zobrist[p][a] ^ zobrist[p][b] ^ turnKey;
                for (std::size_t slot = difference & 8191;;) {
                    std::swap(reversibleKeys[slot], difference);
                    std::swap(reversibleMoves[slot], m);
                    if (!m) break;
                    std::size_t first = difference & 8191;
                    slot = slot == first ? (difference >> 16) & 8191 : first;
                }
            }
        }
    }
    if (!bmi2) return;
    std::size_t total = 0;
    for (const auto* table : {&rooks, &bishops}) for (Bitboard mask : table->mask) total += std::size_t{1} << count(mask);
    sliderStorage.resize(total);
    std::size_t offset = 0;
    for (auto* table : {&rooks, &bishops}) for (int s = 0; s < 64; ++s) {
        table->attacks[s] = sliderStorage.data() + offset;
        int first = table == &rooks ? 0 : 4;
        unsigned size = 1u << count(table->mask[s]);
        for (unsigned i = 0; i < size; ++i) sliderStorage[offset + i] = rays_attack(s, deposit(i, table->mask[s]), first, first + 4);
        offset += size;
    }
}

Bitboard Tables::rays_attack(int s, Bitboard occupied, int first, int last) const {
    Bitboard result = 0;
    for (int d = first; d < last; ++d) {
        Bitboard ray = rays[d][s];
        Bitboard blockers = ray & occupied;
        if (blockers) {
            int b = increasing[d] ? std::countr_zero(blockers) : 63 - std::countl_zero(blockers);
            ray ^= rays[d][b];
        }
        result |= ray;
    }
    return result;
}

Bitboard Tables::slide_portable(const SliderTable& table, int s, Bitboard occupied, int first) const {
    return bmi2 ? table.attacks[s][extract(occupied, table.mask[s])] : rays_attack(s, occupied, first, first + 4);
}

Board::Board() { squares.fill(Empty); }

void Board::xor_piece(int s, int p) {
    Color c = color_of(p);
    PieceType kind = type_of(p);
    std::uint64_t hash = tables.zobrist[p][s];
    pieces[p] ^= bit(s);
    colors[c] ^= bit(s);
    key ^= hash;
    if (kind == Pawn) pawnKey ^= hash;
    else {
        nonPawnKeys[c] ^= hash;
        if (kind == Knight || kind == Bishop || kind == King) minorKey ^= hash;
    }
}

void Board::put(int s, int p) {
    xor_piece(s,p);
    squares[s] = std::uint8_t(p);
}

void Board::remove(int s) {
    int p = squares[s];
    xor_piece(s,p);
    squares[s] = Empty;
}

void Board::refresh_checks() {
    int k = king(turn);
    Color enemy = opposite(turn);
    Bitboard occ = occupied();
    checkers = attackers(k, occ) & colors[enemy];
    pinned = pinners = 0;
    Bitboard snipers = (tables.rook(k, 0) & (bb(enemy, Rook) | bb(enemy, Queen))) | (tables.bishop(k, 0) & (bb(enemy, Bishop) | bb(enemy, Queen)));
    while (snipers) {
        int sniper = pop_lsb(snipers);
        Bitboard blockers = tables.between[k][sniper] & occ;
        if (!blockers || (blockers & (blockers - 1)) || !(blockers & colors[turn])) continue;
        pinned |= blockers;
        pinners |= bit(sniper);
    }
}

CheckInfo Board::check_info() const {
    Color enemy = opposite(turn);
    CheckInfo info;
    int k = info.king = king(enemy);
    Bitboard occ = occupied();
    info.squares[Pawn] = tables.pawns[enemy][k];
    info.squares[Knight] = tables.knights[k];
    info.squares[Bishop] = tables.bishop(k, occ);
    info.squares[Rook] = tables.rook(k, occ);
    info.squares[Queen] = info.squares[Bishop] | info.squares[Rook];
    Bitboard snipers = (tables.rook(k, 0) & (bb(turn, Rook) | bb(turn, Queen))) | (tables.bishop(k, 0) & (bb(turn, Bishop) | bb(turn, Queen)));
    while (snipers) {
        Bitboard blockers = tables.between[k][pop_lsb(snipers)] & occ;
        if (blockers && !(blockers & (blockers - 1))) info.discoverers |= blockers & colors[turn];
    }
    return info;
}

bool Board::gives_check(Move m, const CheckInfo& info) const {
    int from = from_sq(m), to = to_sq(m);
    MoveFlag flag = flag_of(m);
    if (!promotion(m) && (info.squares[type_of(squares[from])] & bit(to))) return true;
    if ((info.discoverers & bit(from)) && !(tables.line[from][info.king] & bit(to))) return true;
    if (flag <= DoublePush) return false;
    Bitboard occ = occupied() ^ bit(from);
    if (flag == Castle) {
        int home = rank_of(from) * 8, rook = to > from ? home + 5 : home + 3, corner = to > from ? home + 7 : home;
        return (tables.rook(rook, (occ ^ bit(corner)) | bit(to) | bit(rook)) & bit(info.king)) != 0;
    }
    if (flag == EnPassant) {
        occ = (occ ^ bit(to ^ 8)) | bit(to);
        return (tables.rook(info.king, occ) & (bb(turn, Rook) | bb(turn, Queen))) || (tables.bishop(info.king, occ) & (bb(turn, Bishop) | bb(turn, Queen)));
    }
    switch (promotion_type(m)) {
        case Knight: return (tables.knights[to] & bit(info.king)) != 0;
        case Bishop: return (tables.bishop(to, occ) & bit(info.king)) != 0;
        case Rook: return (tables.rook(to, occ) & bit(info.king)) != 0;
        default: return (tables.queen(to, occ) & bit(info.king)) != 0;
    }
}

Bitboard Board::attackers(int s, Bitboard occ) const {
    return (tables.pawns[Black][s] & bb(White, Pawn)) | (tables.pawns[White][s] & bb(Black, Pawn)) |
           (tables.knights[s] & (bb(White, Knight) | bb(Black, Knight))) |
           (tables.kings[s] & (bb(White, King) | bb(Black, King))) |
           (tables.bishop(s, occ) & (bb(White, Bishop) | bb(Black, Bishop) | bb(White, Queen) | bb(Black, Queen))) |
           (tables.rook(s, occ) & (bb(White, Rook) | bb(Black, Rook) | bb(White, Queen) | bb(Black, Queen)));
}

bool Board::attacked(int s, Color by, Bitboard occ) const {
    if (tables.pawns[opposite(by)][s] & bb(by, Pawn)) return true;
    if (tables.knights[s] & bb(by, Knight)) return true;
    if (tables.kings[s] & bb(by, King)) return true;
    if (tables.bishop(s, occ) & (bb(by, Bishop) | bb(by, Queen))) return true;
    return (tables.rook(s, occ) & (bb(by, Rook) | bb(by, Queen))) != 0;
}

std::array<Bitboard, 6> Board::threats(Color by) const {
    constexpr Bitboard notA = 0xfefefefefefefefeULL, notH = 0x7f7f7f7f7f7f7f7fULL;
    const Bitboard occ = occupied(), p = bb(by, Pawn);
    std::array<Bitboard, 6> result{};
    result[Knight] = result[Bishop] = by == White ? ((p & notA) << 7) | ((p & notH) << 9) : ((p & notA) >> 9) | ((p & notH) >> 7);
    result[Rook] = result[Bishop];
    for (Bitboard b = bb(by, Knight); b;) result[Rook] |= tables.knights[pop_lsb(b)];
    for (Bitboard b = bb(by, Bishop); b;) result[Rook] |= tables.bishop(pop_lsb(b), occ);
    result[Queen] = result[Rook];
    for (Bitboard b = bb(by, Rook); b;) result[Queen] |= tables.rook(pop_lsb(b), occ);
    result[King] = result[Queen] | tables.kings[king(by)];
    for (Bitboard b = bb(by, Queen); b;) result[King] |= tables.queen(pop_lsb(b), occ);
    return result;
}

bool Board::ep_capturable() const {
    if (ep == NoSquare) return false;
    Bitboard candidates = tables.pawns[opposite(turn)][ep] & bb(turn, Pawn);
    if (!candidates) return false;
    int captured = ep + (turn == White ? -8 : 8);
    Color enemy = opposite(turn);
    int k = king(turn);
    while (candidates) {
        int source = pop_lsb(candidates);
        Bitboard occ = (occupied() ^ bit(source) ^ bit(captured)) | bit(ep);
        Bitboard threats = attackers(k, occ) & colors[enemy] & occ;
        if (!threats) return true;
    }
    return false;
}

bool Board::from_fen(std::string_view fen, Board& result, std::string& error) {
    std::istringstream input{std::string(fen)};
    std::string placement, stm, rights, eps, hm, fm, extra;
    if (!(input >> placement >> stm >> rights >> eps)) { error = "FEN requires at least four fields"; return false; }
    if (!(input >> hm)) hm = "0";
    if (!(input >> fm)) fm = "1";
    if (input >> extra) { error = "Unexpected FEN field"; return false; }
    Board b;
    int rank = 7, file = 0;
    bool previousDigit = false;
    for (char ch : placement) {
        if (ch == '/') {
            if (file != 8 || rank == 0) { error = "Invalid FEN rank"; return false; }
            --rank;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            if (previousDigit) { error = "Adjacent empty square counts in FEN"; return false; }
            file += ch - '0';
        } else {
            auto p = pieceNames.find(ch);
            if (p == std::string_view::npos || file >= 8) { error = "Invalid FEN piece"; return false; }
            if (type_of(int(p)) == Pawn && (rank == 0 || rank == 7)) { error = "Pawn on first or eighth rank"; return false; }
            b.put(rank * 8 + file, int(p));
            ++file;
        }
        previousDigit = ch >= '1' && ch <= '8';
        if (file > 8) { error = "FEN rank is too long"; return false; }
    }
    if (rank != 0 || file != 8) { error = "Incomplete FEN board"; return false; }
    for (Color c : {White, Black}) {
        if (count(b.bb(c, King)) != 1 || count(b.bb(c, Pawn)) > 8 || count(b.colors[c]) > 16) {
            error = "Invalid piece counts"; return false;
        }
        int promotions = std::max(0, count(b.bb(c, Queen)) - 1);
        for (PieceType p : {Knight, Bishop, Rook}) promotions += std::max(0, count(b.bb(c, p)) - 2);
        if (promotions + count(b.bb(c, Pawn)) > 8) { error = "Impossible promotion count"; return false; }
    }
    if (stm != "w" && stm != "b") { error = "Invalid side to move"; return false; }
    b.turn = stm == "w" ? White : Black;
    if (b.turn == Black) b.key ^= tables.turnKey;
    if (rights != "-") {
        for (char c : rights) {
            auto index = std::string_view("KQkq").find(c);
            if (index == std::string_view::npos || (b.castling & (1 << index))) { error = "Invalid castling rights"; return false; }
            int k = index < 2 ? 4 : 60;
            int r = k + (index % 2 == 0 ? 3 : -4);
            Color color = index < 2 ? White : Black;
            if (b.squares[k] == piece(color, King) && b.squares[r] == piece(color, Rook)) b.castling |= 1 << index;
        }
    }
    b.key ^= tables.castleKeys[b.castling];
    if (eps != "-") {
        if (eps.size() != 2 || eps[0] < 'a' || eps[0] > 'h' || (eps[1] != '3' && eps[1] != '6')) { error = "Invalid en passant square"; return false; }
        b.ep = (eps[1] - '1') * 8 + eps[0] - 'a';
        int captured = b.ep + (b.turn == White ? -8 : 8);
        int origin = b.ep + (b.turn == White ? 8 : -8);
        if (rank_of(b.ep) != (b.turn == White ? 5 : 2) || b.squares[b.ep] != Empty || b.squares[origin] != Empty || b.squares[captured] != piece(opposite(b.turn), Pawn)) b.ep = NoSquare;
    }
    if ((hm != "-" && !number(hm, 0, b.halfmove)) || (fm != "-" && !number(fm, 0, b.fullmove))) { error = "Invalid FEN clock"; return false; }
    b.fullmove = std::max(b.fullmove, 1);
    if (b.attacked(b.king(opposite(b.turn)), b.turn)) { error = "The side not to move is in check"; return false; }
    b.refresh_checks();
    if (b.ep_capturable()) b.key ^= tables.epKeys[file_of(b.ep)];
    result = b;
    return true;
}

std::string Board::fen() const {
    std::string out;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int p = squares[r * 8 + f];
            if (p == Empty) ++empty;
            else {
                if (empty) out += char('0' + empty);
                empty = 0;
                out += pieceNames[p];
            }
        }
        if (empty) out += char('0' + empty);
        if (r) out += '/';
    }
    out += turn == White ? " w " : " b ";
    if (!castling) out += '-';
    else for (int i = 0; i < 4; ++i) if (castling & (1 << i)) out += "KQkq"[i];
    out += ' ';
    out += ep == NoSquare ? "-" : square_name(ep);
    out += ' ' + std::to_string(halfmove) + ' ' + std::to_string(fullmove);
    return out;
}

bool Board::legal(Move m) const {
    int from = from_sq(m), to = to_sq(m);
    Color them = opposite(turn);
    if (squares[to] == piece(them, King)) return false;
    if (type_of(squares[from]) == King) {
        if (flag_of(m) == Castle) return !checkers && !attacked((from + to) / 2, them) && !attacked(to, them);
        return !attacked(to, them, occupied() ^ bit(from));
    }
    int k = king(turn);
    if (flag_of(m) == EnPassant) {
        int captured = to + (turn == White ? -8 : 8);
        Bitboard occ = (occupied() ^ bit(from) ^ bit(captured)) | bit(to);
        return !(attackers(k, occ) & colors[them] & ~bit(captured));
    }
    if (checkers) {
        if (checkers & (checkers - 1)) return false;
        if (!((tables.between[k][std::countr_zero(checkers)] | checkers) & bit(to))) return false;
    }
    return !(pinned & bit(from)) || (tables.line[k][from] & bit(to));
}

void Board::apply(Move m) {
    Color us = turn, them = opposite(us);
    int from = from_sq(m), to = to_sq(m), p = squares[from];
    int capture = flag_of(m) == EnPassant ? to + (us == White ? -8 : 8) : to;
    int captured = squares[capture];
    changes.count = 0;
    if (ep != NoSquare && ep_capturable()) key ^= tables.epKeys[file_of(ep)];
    key ^= tables.castleKeys[castling];
    ep = NoSquare;
    if (captured != Empty) { changes.add(capture, captured, false); remove(capture); }
    int placed = promotion(m) ? piece(us, promotion_type(m)) : p;
    changes.add(from, p, false);
    changes.add(to, placed, true);
    remove(from);
    put(to, placed);
    if (flag_of(m) == Castle) {
        int rookFrom = to > from ? from + 3 : from - 4;
        int rookTo = to > from ? from + 1 : from - 1;
        changes.add(rookFrom, piece(us, Rook), false);
        changes.add(rookTo, piece(us, Rook), true);
        remove(rookFrom);
        put(rookTo, piece(us, Rook));
    }
    if (flag_of(m) == DoublePush) ep = (from + to) / 2;
    castling &= tables.castleMask[from] & tables.castleMask[to];
    key ^= tables.castleKeys[castling];
    halfmove = type_of(p) == Pawn || captured != Empty ? 0 : std::min(halfmove, 10000) + 1;
    if (us == Black) fullmove = std::min(fullmove, 1000000) + 1;
    turn = them;
    key ^= tables.turnKey;
    refresh_checks();
    if (ep != NoSquare && ep_capturable()) key ^= tables.epKeys[file_of(ep)];
}

bool Board::make(Move m) {
    if (!pseudo_legal(m) || !legal(m)) return false;
    apply(m);
    return true;
}

void Board::make_null() {
    changes.count = 0;
    if (ep_capturable()) key ^= tables.epKeys[file_of(ep)];
    ep = NoSquare;
    turn = opposite(turn);
    key ^= tables.turnKey;
    halfmove = std::min(halfmove, 10000) + 1;
    refresh_checks();
}

void Board::generate(MoveList& list, bool tacticalOnly, bool quietOnly, bool evasions, bool legalOnly) const {
    list.size = 0;
    Color us = turn, them = opposite(us);
    Bitboard occ = occupied(), enemy = colors[them] & ~bb(them, King);
    Bitboard targets = tacticalOnly ? enemy : quietOnly ? ~occ : ~(colors[us] | bb(them, King));
    Bitboard evasionTargets = ~Bitboard{0};
    if (evasions) {
        if (checkers & (checkers - 1)) evasionTargets = 0;
        else if (checkers) evasionTargets = checkers | tables.between[king(us)][std::countr_zero(checkers)];
    }
    if (evasionTargets) {
        constexpr Bitboard NotA = 0xfefefefefefefefeULL, NotH = 0x7f7f7f7f7f7f7f7fULL;
        constexpr Bitboard LastRanks = 0xff000000000000ffULL;
        const bool white = us == White;
        const int step = white ? 8 : -8;
        Bitboard pawns = bb(us, Pawn), empty = ~occ;
        auto forward = [&](Bitboard b) { return white ? b << 8 : b >> 8; };
        auto emit = [&](Bitboard destinations, int offset, MoveFlag flag) {
            while (destinations) { int to = pop_lsb(destinations); list.add(move_of(to - offset, to, flag)); }
        };
        auto promote = [&](Bitboard destinations, int offset) {
            while (destinations) {
                int to = pop_lsb(destinations);
                for (int f = PromoteQueen; f >= PromoteKnight; --f) list.add(move_of(to - offset, to, MoveFlag(f)));
            }
        };
        Bitboard single = forward(pawns) & empty;
        if (!quietOnly) {
            Bitboard victims = enemy & evasionTargets;
            Bitboard west = (white ? (pawns & NotA) << 7 : (pawns & NotA) >> 9) & victims;
            Bitboard east = (white ? (pawns & NotH) << 9 : (pawns & NotH) >> 7) & victims;
            promote(west & LastRanks, step - 1);
            promote(east & LastRanks, step + 1);
            promote(single & LastRanks & evasionTargets, step);
            emit(west & ~LastRanks, step - 1, Normal);
            emit(east & ~LastRanks, step + 1, Normal);
            if (ep != NoSquare) for (Bitboard capturers = tables.pawns[them][ep] & pawns; capturers;) list.add(move_of(pop_lsb(capturers), ep, EnPassant));
        }
        if (!tacticalOnly) {
            Bitboard twice = forward(single & (white ? 0xff0000ULL : 0xff0000000000ULL)) & empty;
            emit(single & ~LastRanks & evasionTargets, step, Normal);
            emit(twice & evasionTargets, 2 * step, DoublePush);
        }
    }
    for (int p = Knight; p <= King; ++p) {
        Bitboard bbp = bb(us, PieceType(p));
        while (bbp) {
            int from = pop_lsb(bbp);
            Bitboard dest = 0;
            switch (p) {
                case Knight: dest = tables.knights[from]; break;
                case Bishop: dest = tables.bishop(from, occ); break;
                case Rook: dest = tables.rook(from, occ); break;
                case Queen: dest = tables.queen(from, occ); break;
                case King: dest = tables.kings[from]; break;
            }
            dest &= targets & (p == King ? ~Bitboard{0} : evasionTargets);
            while (dest) list.add(move_of(from, pop_lsb(dest)));
        }
    }
    int rights = (castling >> (us == White ? 0 : 2)) & 3;
    if (!tacticalOnly && !evasions && rights) {
        int k = king(us);
        if (!checkers) {
            if ((rights & 1) && squares[k + 1] == Empty && squares[k + 2] == Empty && !attacked(k + 1, them)) list.add(move_of(k, k + 2, Castle));
            if ((rights & 2) && squares[k - 1] == Empty && squares[k - 2] == Empty && squares[k - 3] == Empty && !attacked(k - 1, them)) list.add(move_of(k, k - 2, Castle));
        }
    }
    if (legalOnly) {
        const Bitboard sensitive = pinned | bb(us,King);
        int kept = 0;
        for (int i = 0; i < list.size; ++i) {
            const Move move = list.moves[std::size_t(i)];
            if (((sensitive & bit(from_sq(move))) || flag_of(move) == EnPassant) && !legal(move)) continue;
            list.moves[std::size_t(kept++)] = move;
        }
        list.size = kept;
    }
}

bool Board::pseudo_legal(Move m) const {
    if (!m || flag_of(m) > PromoteQueen) return false;
    int from = from_sq(m), to = to_sq(m);
    int p = squares[from], target = squares[to];
    if (p == Empty || color_of(p) != turn || (target != Empty && (color_of(target) == turn || type_of(target) == King))) return false;
    PieceType kind = type_of(p);
    MoveFlag flag = flag_of(m);
    Bitboard destination = bit(to), occ = occupied();
    if (flag == Castle) {
        if (kind != King || (to != from + 2 && to != from - 2) || in_check()) return false;
        int rights = (castling >> (turn == White ? 0 : 2)) & 3;
        if (to > from) return (rights & 1) && squares[from + 1] == Empty && squares[to] == Empty && !attacked(from + 1, opposite(turn));
        return (rights & 2) && squares[from - 1] == Empty && squares[to] == Empty && squares[from - 3] == Empty && !attacked(from - 1, opposite(turn));
    }
    if (kind == Pawn) {
        int step = turn == White ? 8 : -8;
        if (flag == EnPassant) return to == ep && (tables.pawns[turn][from] & destination);
        if (flag == DoublePush) return relative_rank(turn,from) == 1 && to == from + 2 * step && target == Empty && squares[from + step] == Empty;
        if (promotion(m) != (relative_rank(turn,to) == 7)) return false;
        if (target != Empty) return (tables.pawns[turn][from] & destination) != 0;
        return to == from + step;
    }
    if (flag != Normal) return false;
    switch (kind) {
        case Knight: return (tables.knights[from] & destination) != 0;
        case Bishop: return (tables.bishop(from,occ) & destination) != 0;
        case Rook: return (tables.rook(from,occ) & destination) != 0;
        case Queen: return (tables.queen(from,occ) & destination) != 0;
        case King: return (tables.kings[from] & destination) != 0;
        default: return false;
    }
}

Move Board::parse_move(std::string_view notation) const {
    if (notation.size() != 4 && notation.size() != 5) return NoMove;
    const int from = (notation[1] - '1') * 8 + notation[0] - 'a';
    const int to = (notation[3] - '1') * 8 + notation[2] - 'a';
    if (notation[0] < 'a' || notation[0] > 'h' || notation[2] < 'a' || notation[2] > 'h' ||
        unsigned(from) >= 64 || unsigned(to) >= 64) return NoMove;
    MoveFlag flag = Normal;
    if (notation.size() == 5) {
        const auto index = std::string_view("nbrq").find(notation[4]);
        if (index == std::string_view::npos) return NoMove;
        flag = MoveFlag(PromoteKnight + index);
    } else if (type_of(squares[from]) == Pawn) {
        if (to == ep) flag = EnPassant;
        else if (std::abs(to - from) == 16) flag = DoublePush;
    } else if (type_of(squares[from]) == King && std::abs(to - from) == 2) flag = Castle;
    const Move move = move_of(from, to, flag);
    return pseudo_legal(move) && legal(move) ? move : NoMove;
}

bool Board::has_legal_move() const {
    if (!checkers) {
        const Bitboard pawns = bb(turn, Pawn) & ~pinned;
        if ((turn == White ? pawns << 8 : pawns >> 8) & ~occupied()) return true;
        const Bitboard targets = ~colors[turn];
        for (Bitboard candidates = bb(turn, Knight) & ~pinned; candidates;)
            if (tables.knights[pop_lsb(candidates)] & targets) return true;
        for (Bitboard candidates = (bb(turn, Bishop) | bb(turn, Queen)) & ~pinned; candidates;)
            if (tables.bishop(pop_lsb(candidates), occupied()) & targets) return true;
        for (Bitboard candidates = (bb(turn, Rook) | bb(turn, Queen)) & ~pinned; candidates;)
            if (tables.rook(pop_lsb(candidates), occupied()) & targets) return true;
        for (Bitboard candidates = tables.kings[king(turn)] & targets; candidates;)
            if (!attacked(pop_lsb(candidates), opposite(turn), occupied() ^ bb(turn, King))) return true;
        if (!(colors[turn] & pinned) && !pawns) return false;
    }
    MoveList list;
    generate(list,false,false,checkers != 0);
    for (Move m : list) if (legal(m)) return true;
    return false;
}

bool Board::insufficient() const {
    if (bb(White, Pawn) | bb(Black, Pawn) | bb(White, Rook) | bb(Black, Rook) | bb(White, Queen) | bb(Black, Queen)) return false;
    Bitboard knights = bb(White, Knight) | bb(Black, Knight);
    Bitboard bishops = bb(White, Bishop) | bb(Black, Bishop);
    if (count(knights | bishops) <= 1) return true;
    constexpr Bitboard light = 0x55aa55aa55aa55aaULL;
    return !knights && (!(bishops & light) || !(bishops & ~light));
}

std::uint64_t Board::tt_key() const {
    return halfmove < 24 ? key : key ^ mix(std::uint64_t((halfmove - 16) / 8) + 0xd5864fe2ULL);
}

std::uint64_t Board::tt_key_after(Move m) const {
    if (flag_of(m) != Normal || ep != NoSquare) {
        Board child = *this;
        child.apply(m);
        return child.tt_key();
    }
    const int from = from_sq(m), to = to_sq(m), p = squares[from], captured = squares[to];
    std::uint64_t next = key ^ tables.turnKey ^ tables.zobrist[p][from] ^ tables.zobrist[p][to];
    const int rights = castling & tables.castleMask[from] & tables.castleMask[to];
    if (rights != castling) next ^= tables.castleKeys[castling] ^ tables.castleKeys[rights];
    if (captured != Empty) return next ^ tables.zobrist[captured][to];
    const int clock = type_of(p) == Pawn ? 0 : std::min(halfmove, 10000) + 1;
    return clock < 24 ? next : next ^ mix(std::uint64_t((clock - 16) / 8) + 0xd5864fe2ULL);
}

bool Board::see(Move m, int threshold) const {
    if (flag_of(m) == Castle) return threshold <= 0;
    int from = from_sq(m), to = to_sq(m), captured = victim(m);
    int moving = type_of(squares[from]);
    int balance = (captured == Empty ? 0 : ExchangeValue[type_of(captured)]) - threshold;
    if (promotion(m)) {
        moving = promotion_type(m);
        balance += ExchangeValue[moving] - ExchangeValue[Pawn];
    }
    if (balance < 0) return false;
    balance -= moving == King ? 0 : ExchangeValue[moving];
    if (balance >= 0) return true;
    Bitboard occ = (occupied() ^ bit(from)) | bit(to);
    if (flag_of(m) == EnPassant) occ ^= bit(to + (turn == White ? -8 : 8));
    Bitboard diagonal = both(Bishop) | both(Queen), straight = both(Rook) | both(Queen);
    Bitboard remaining = attackers(to, occ) & occ;
    Color side = opposite(turn);
    if (!(remaining & colors[side])) return true;
    Bitboard bound = pinned & ~tables.line[king(turn)][to];
    Bitboard rival = 0, holders = 0;
    {
        const int k = king(side);
        const Bitboard all = occupied();
        Bitboard snipers = (tables.rook(k, 0) & (bb(turn, Rook) | bb(turn, Queen))) | (tables.bishop(k, 0) & (bb(turn, Bishop) | bb(turn, Queen)));
        while (snipers) {
            const int sniper = pop_lsb(snipers);
            const Bitboard blockers = tables.between[k][sniper] & all;
            if (!blockers || (blockers & (blockers - 1)) || !(blockers & colors[side])) continue;
            rival |= blockers;
            holders |= bit(sniper);
        }
        rival &= ~tables.line[k][to];
    }
    while (true) {
        Bitboard own = remaining & colors[side];
        if (side == turn && (pinners & occ)) own &= ~bound;
        if (side != turn && (holders & occ)) own &= ~rival;
        if (!own) break;
        int kind = Pawn;
        while (kind < King && !(own & bb(side, PieceType(kind)))) ++kind;
        const Color attacker = side;
        side = opposite(attacker);
        if (kind == King) {
            if (remaining & colors[side]) side = opposite(side);
            break;
        }
        occ ^= bit(std::countr_zero(own & bb(attacker, PieceType(kind))));
        if (kind == Pawn || kind == Bishop || kind == Queen) remaining |= tables.bishop(to, occ) & diagonal;
        if (kind == Rook || kind == Queen) remaining |= tables.rook(to, occ) & straight;
        remaining &= occ;
        balance = -balance - 1 - ExchangeValue[kind];
        if (balance >= 0) break;
    }
    return side != turn;
}

std::string square_name(int s) { return {char('a' + file_of(s)), char('1' + rank_of(s))}; }

std::string move_name(Move m) {
    if (!m) return "0000";
    std::string name = square_name(from_sq(m)) + square_name(to_sq(m));
    if (promotion(m)) name += "nbrq"[promotion_type(m) - Knight];
    return name;
}

std::uint64_t perft(const Board& board, int depth) {
    if (depth <= 0) return 1;
    MoveList list;
    board.generate(list);
    std::uint64_t nodes = 0;
    for (Move m : list) {
        Board next = board;
        if (next.make(m)) nodes += depth == 1 ? 1 : perft(next, depth - 1);
    }
    return nodes;
}

}
