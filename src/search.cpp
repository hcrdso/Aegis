#include "search.hpp"
#include "move_picker.hpp"
#include "nnue.hpp"
#include "tuning.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <syncstream>
#include <optional>
#include <random>
#include <thread>
#include <utility>

namespace aegis {

namespace {

constexpr int WinThreshold = 10000;
constexpr int PvImprovementDepthMin = 3, PvImprovementDepthMax = 12, PvImprovementReduction = 3;
constexpr int RootEffortScale = 64, RootShareMinimum = 12, RootShareMaximum = 24;
constexpr int RootSpreadLimit = 16, RootAverageWindow = 32;
constexpr std::uint64_t RootTieBreakMask = 14;

AEGIS_PARAMETER(RazorScale, 545, 200, 900);
AEGIS_PARAMETER(ReverseUnit, 89, 45, 160);
AEGIS_PARAMETER(ReverseSlope, 6, 0, 12);
AEGIS_PARAMETER(ReverseFloor, 37, 15, 110);
AEGIS_PARAMETER(ReverseMiss, 24, 0, 50);
AEGIS_PARAMETER(ReverseImproving, 2349, 1000, 4500);
AEGIS_PARAMETER(ReverseWorsening, 233, 0, 1000);
AEGIS_PARAMETER(NullDepth, 14, 0, 40);
AEGIS_PARAMETER(NullImproving, 62, 0, 140);
AEGIS_PARAMETER(NullBase, 279, 100, 700);
AEGIS_PARAMETER(NullDivisor, 271, 120, 500);
AEGIS_PARAMETER(CutMargin, 224, 100, 420);
AEGIS_PARAMETER(CutImproving, 67, 0, 160);
AEGIS_PARAMETER(CutStored, 508, 200, 800);
AEGIS_PARAMETER(CaptureBase, 244, 60, 500);
AEGIS_PARAMETER(CaptureScale, 259, 80, 450);
AEGIS_PARAMETER(CaptureExchange, 202, 60, 320);
AEGIS_PARAMETER(HistoryCut, 4601, 1500, 8000);
AEGIS_PARAMETER(HistoryDepth, 3300, 1500, 6000);
AEGIS_PARAMETER(QuietBase, 179, 40, 350);
AEGIS_PARAMETER(QuietScale, 119, 50, 220);
AEGIS_PARAMETER(QuietAlpha, 109, 0, 200);
AEGIS_PARAMETER(QuietExchange, 24, 8, 60);
AEGIS_PARAMETER(SingularScale, 58, 25, 120);
AEGIS_PARAMETER(SingularTrail, 92, 0, 150);
AEGIS_PARAMETER(DoubleMargin, 7, -40, 60);
AEGIS_PARAMETER(TripleMargin, 71, 10, 180);
AEGIS_PARAMETER(ReductionLog, 2839, 2000, 3800);
AEGIS_PARAMETER(ReductionWorse, 194, 60, 400);
AEGIS_PARAMETER(ReductionBase, 1869, 700, 2700);
AEGIS_PARAMETER(ReductionTrail, 888, 0, 2000);
AEGIS_PARAMETER(ReductionPv, 3324, 1500, 4500);
AEGIS_PARAMETER(ReductionCount, 58, 10, 130);
AEGIS_PARAMETER(ReductionCut, 4070, 1500, 6000);
AEGIS_PARAMETER(ReductionCapture, 1029, 200, 2400);
AEGIS_PARAMETER(ReductionHash, 2446, 800, 3600);
AEGIS_PARAMETER(ReductionHistory, 363, 150, 900);
AEGIS_PARAMETER(ReductionAlpha, 66, 0, 110);
AEGIS_PARAMETER(QuiescenceBase, 318, 120, 600);
AEGIS_PARAMETER(BonusScale, 129, 50, 300);
AEGIS_PARAMETER(BonusLimit, 1511, 600, 3000);
AEGIS_PARAMETER(MalusScale, 1084, 200, 1600);
AEGIS_PARAMETER(MalusLimit, 2134, 700, 3500);
AEGIS_PARAMETER(CorrectionWeight, 131, 30, 260);
AEGIS_PARAMETER(CorrectionBonus, 123, 40, 260);
AEGIS_PARAMETER(AspirationBase, 18, 3, 30);

int to_tt(int score, int ply) {
    if (score >= MateThreshold) return score + ply;
    if (score <= -MateThreshold) return score - ply;
    return score;
}

int from_tt(int score, int ply) {
    if (score >= MateThreshold) return score - ply;
    if (score <= -MateThreshold) return score + ply;
    return score;
}

bool decisive(int score) { return std::abs(score) >= WinThreshold; }

std::int64_t elapsed(const SearchControl& control) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - control.start).count();
}

struct ReductionTable {
    std::array<int, 256> values{};
    ReductionTable() { for (int i = 1; i < 256; ++i) values[i] = int(1024 * std::log(double(i))); }
};

const ReductionTable reductions;

constexpr std::array<int, 16> Divisors = {3637, 2787, 2761, 2939, 3171, 3347, 3147, 2762, 2772, 3106, 3107, 3060, 3112, 2991, 3090, 3542};

struct RootMove {
    Move move = NoMove;
    int score = -Infinity, previous = -Infinity;
    std::uint64_t nodes = 0;
    std::vector<Move> pv;
    int selDepth = 0, average = -Infinity;
    std::int64_t spread = 0;
};

struct RootLine {
    Move move = NoMove;
    int score = -Infinity, depth = 0;
    std::vector<Move> pv;
    int selDepth = 0;
};

// Below full strength every legal move is searched to a small depth, and the scores are blurred before the best one is picked.
struct LevelSettings { int depth; double blur; };
constexpr std::array<LevelSettings, MaxLevel - 1> Levels = {{{1, 150}, {2, 110}, {3, 75}, {4, 55}, {5, 34}, {6, 26}, {7, 18}}};

struct Node {
    Board board;
    HistoryRow* continuation = nullptr;
    HistoryRow* correction = nullptr;
    Bitboard threats = 0;
    int staticEval = NoEvaluation, statScore = 0, cutoffs = 0, reduction = 0, moveCount = 0, target = -1;
    Move move = NoMove, excluded = NoMove;
    bool check = false, ttPv = false, tactical = false, hit = false, followsPv = false;
    int captured = Empty;
};

enum NodeType { NonPV, PV, Root };

class Searcher {
    TranspositionTable& tt;
    SearchControl& control;
    const SearchLimits& limits;
    int worker;
    std::vector<std::uint64_t> history;
    int rootIndex;
    int repetitionFloor = 0;
    std::uint64_t nodes = 0, reported = 0;
    std::uint64_t checkMask;
    int selDepth = 0, rootDepth = 0, rootDelta = 1, nullFloor = 0;
    int multiIndex = 0;
    bool aborted = false;
    std::array<int, 2> optimism{};
    std::vector<Move> lastPv;
    SearchHistory& stats;
    NeuralEvaluator& neural;
    std::vector<RootMove> roots;
    std::unique_ptr<Node[]> storage = std::make_unique<Node[]>(MaxPly + 16);
    Node* const stack = storage.get() + 8;
    std::array<std::array<Move, MaxPly + 1>, MaxPly + 2> pv{};
    std::array<int, MaxPly + 2> pvLength{};

    void flush_nodes() {
        control.nodes.fetch_add(nodes - reported, std::memory_order_relaxed);
        reported = nodes;
    }

    void tally() {
        if (++nodes & checkMask) return;
        flush_nodes();
        if (control.stop.load(std::memory_order_relaxed) || (limits.nodes && control.nodes.load(std::memory_order_relaxed) >= limits.nodes) ||
            (limits.hardMs && !control.pondering.load(std::memory_order_relaxed) && elapsed(control) >= limits.hardMs)) {
            control.stop.store(true, std::memory_order_relaxed);
            aborted = true;
        }
    }

    bool visit(int ply) {
        selDepth = std::max(selDepth, ply + 1);
        return !aborted;
    }

    bool repeated(const Board& b) const {
        int end = int(history.size()) - 1;
        int start = std::max(repetitionFloor, end - b.halfmove);
        int matches = 0;
        for (int i = end - 4; i >= start; i -= 2) if (history[i] == b.key && (i > rootIndex || ++matches >= 2)) return true;
        return false;
    }

    bool shuffling(int ply, Move m) const {
        const Board& b = stack[ply].board;
        if (b.tactical(m) || b.halfmove < 10 || ply < 20) return false;
        const Move first = stack[ply - 2].move, second = stack[ply - 4].move;
        return first && second && from_sq(m) == to_sq(first) && from_sq(first) == to_sq(second);
    }

    bool draw(const Board& b) const {
        if (b.halfmove >= 4 && repeated(b)) return true;
        if (b.halfmove >= 100 && (!b.checkers || b.has_legal_move())) return true;
        return b.insufficient() && (!b.checkers || b.has_legal_move());
    }

    bool repetition_ahead(const Board& b) const {
        int end = int(history.size()) - 1;
        int start = std::max(repetitionFloor, end - b.halfmove);
        if (end - start < 3) return false;
        std::uint64_t other = history[end] ^ history[end - 1] ^ tables.turnKey;
        for (int i = end - 3; i >= start; i -= 2) {
            other ^= history[i + 1] ^ history[i] ^ tables.turnKey;
            if (other) continue;
            Move m = tables.reversible(history[end] ^ history[i]);
            if (!m || (tables.between[from_sq(m)][to_sq(m)] & b.occupied())) continue;
            if (i > rootIndex) return true;
            for (int k = i - 4; k >= start; k -= 2) if (history[k] == history[i]) return true;
        }
        return false;
    }

    int draw_score() const { return int(nodes & 2) - 1; }

    void set_pv(int ply, Move m) {
        pv[ply][0] = m;
        int length = std::min(pvLength[ply + 1], MaxPly - 1);
        std::copy_n(pv[ply + 1].begin(), length, pv[ply].begin() + 1);
        pvLength[ply] = length + 1;
    }

    int correction(const Board& b, int ply) const {
        int us = b.turn;
        int value = 120 * stats.pawnCorrection[us][b.pawnKey & (SearchHistory::CorrectionSize - 1)] + 83 * stats.minorCorrection[us][b.minorKey & (SearchHistory::CorrectionSize - 1)] +
            101 * (stats.nonPawnCorrection[us][White][b.nonPawnKeys[White] & (SearchHistory::CorrectionSize - 1)]
                + stats.nonPawnCorrection[us][Black][b.nonPawnKeys[Black] & (SearchHistory::CorrectionSize - 1)]);
        const Node& last = stack[ply - 1];
        value += last.target >= 0 ? 68 * ((*stack[ply - 2].correction)[last.target] + (*stack[ply - 4].correction)[last.target]) : 500;
        return value * CorrectionWeight / 131072;
    }

    void update_correction(const Board& b, int ply, int bonus) {
        int us = b.turn;
        bonus = std::clamp(bonus * CorrectionBonus / 128, -256, 256);
        update_history<1024>(stats.pawnCorrection[us][b.pawnKey & (SearchHistory::CorrectionSize - 1)], bonus);
        update_history<1024>(stats.minorCorrection[us][b.minorKey & (SearchHistory::CorrectionSize - 1)], bonus * 150 / 128);
        for (Color c : {White, Black}) update_history<1024>(stats.nonPawnCorrection[us][c][b.nonPawnKeys[c] & (SearchHistory::CorrectionSize - 1)], bonus * 186 / 128);
        const Node& last = stack[ply - 1];
        if (last.target >= 0) {
            update_history<1024>((*stack[ply - 2].correction)[last.target], bonus * 130 / 128);
            update_history<1024>((*stack[ply - 4].correction)[last.target], bonus * 70 / 128);
        }
    }

    int static_evaluation(const Board& b, int ply) {
        return evaluate(b, neural, ply, optimism[b.turn]);
    }

    int corrected(const Board& b, int raw, int ply) const { return std::clamp(raw + correction(b, ply), -WinThreshold + 1, WinThreshold - 1); }

    void update_continuation(int ply, int target, int bonus) {
        constexpr std::array<std::pair<int, int>, 6> weights = {{{1, 520}, {2, 390}, {3, 145}, {4, 251}, {5, 66}, {6, 209}}};
        constexpr std::array<int, 7> agreement = {94, 103, 110, 106, 119, 126, 121};
        int positive = 0;
        for (auto [distance, weight] : weights) {
            if (stack[ply].check && distance > 2) break;
            Node& previous = stack[ply - distance];
            if (previous.target < 0) continue;
            std::int16_t& entry = (*previous.continuation)[target];
            positive += entry > 0;
            update_history<30000>(entry, int(std::int64_t(bonus) * weight * agreement[positive] / 65536) + 73 * (distance < 2));
        }
    }

    void update_quiet(const OrderingContext& context, Move m, int bonus) {
        update_history<8192>(const_cast<std::int16_t&>(context.quiet_entry(m)), bonus);
        if (context.ply < 5) update_history<8192>(stats.opening[context.ply][m & 4095], bonus * 712 / 1024);
        int target = context.piece_to(m);
        update_continuation(context.ply, target, bonus * 3 / 4);
        update_history<8192>(stats.pawn[context.board.pawnKey & (SearchHistory::PawnRows - 1)][target], bonus * (bonus > -4 ? 1104 : 459) / 1024);
    }

    void update_capture(const OrderingContext& context, Move m, int bonus) { update_history<10692>(const_cast<std::int16_t&>(context.capture_entry(m)), bonus); }

    OrderingContext ordering(int ply, const std::array<Bitboard, 6>& threats, bool checks = true) const {
        OrderingContext context{stack[ply].board, stats, {}, threats, ply, checks ? stack[ply].board.check_info() : CheckInfo{}};
        for (int i = 0; i < 6; ++i) context.rows[i] = stack[ply - 1 - i].continuation;
        return context;
    }

    void enter(int ply, Move m) {
        Node& node = stack[ply];
        const Board& b = node.board;
        bool tactical = b.tactical(m);
        const bool early = flag_of(m) == Normal && b.ep == NoSquare;
        if (early) tt.prefetch(b.tt_key_after(m));
        Board& child = stack[ply + 1].board;
        child = b;
        child.apply(m);
        if (!early) tt.prefetch(child.tt_key());
        const std::size_t mask = SearchHistory::CorrectionSize - 1;
        prefetch(&stats.pawnCorrection[child.turn][child.pawnKey & mask]);
        prefetch(&stats.minorCorrection[child.turn][child.minorKey & mask]);
        for (Color c : {White, Black}) prefetch(&stats.nonPawnCorrection[child.turn][c][child.nonPawnKeys[c] & mask]);
        node.move = m;
        node.tactical = tactical;
        node.captured = b.victim(m);
        node.target = child.squares[to_sq(m)] * 64 + to_sq(m);
        node.continuation = &stats.continuation[b.checkers != 0][tactical][node.target];
        node.correction = &stats.continuationCorrection[node.target];
        neural.push(child, ply + 1);
        history.push_back(child.key);
        tally();
    }

    void leave() { history.pop_back(); }

    void sentinel(Node& node) {
        node.continuation = &stats.continuation[0][0][SearchHistory::NullRow];
        node.correction = &stats.continuationCorrection[SearchHistory::NullRow];
        node.target = -1;
        node.move = NoMove;
        node.tactical = false;
    }

    int reduction(bool improving, int depth, int moves, int delta) const {
        int scale = int(std::int64_t(reductions.values[std::min(depth, 255)]) * reductions.values[std::min(moves, 255)] / 1024 * ReductionLog / 5839);
        return scale - delta * 577 / rootDelta + !improving * scale * ReductionWorse / 512 + ReductionBase - 697;
    }

    template<bool PvNode>
    int qsearch(int alpha, int beta, int ply) {
        Node& node = stack[ply];
        const Board& b = node.board;
        pvLength[ply] = 0;
        if (!visit(ply)) return 0;
        if (draw(b)) return draw_score();
        if (!b.in_check() && !b.has_legal_move()) return 0;
        if (alpha < 0 && repetition_ahead(b)) {
            alpha = draw_score();
            if (alpha >= beta) return alpha;
        }
        node.check = b.checkers != 0;
        if (ply >= MaxPly - 2) {
            if (node.check) return b.has_legal_move() ? 0 : -MateScore + ply;
            return b.has_legal_move() ? static_evaluation(b, ply) : 0;
        }
        std::uint64_t key = b.tt_key();
        TTData entry = tt.probe(key);
        int ttScore = from_tt(entry.score, ply);
        if (!PvNode && entry.bound != NoBound && (entry.bound == Exact || (entry.bound == Lower ? ttScore >= beta : ttScore <= alpha))) return ttScore;
        const bool ttPv = entry.pv;

        int raw = NoEvaluation, best = -Infinity, futility = -Infinity;
        if (!node.check) {
            raw = entry.evaluation != NoEvaluation ? entry.evaluation : static_evaluation(b, ply);
            node.staticEval = best = corrected(b, raw, ply);
            if (entry.bound != NoBound && !decisive(ttScore) && (entry.bound == Exact || (entry.bound == Lower ? ttScore > best : ttScore < best))) best = ttScore;
            if (best >= beta) {
                if (!decisive(best)) best = (best + beta) / 2;
                if (entry.bound == NoBound) tt.store(key, NoMove, to_tt(best, ply), 0, Lower, raw, false);
                return best;
            }
            alpha = std::max(alpha, best);
            futility = node.staticEval + QuiescenceBase;
        } else node.staticEval = NoEvaluation;

        OrderingContext context = ordering(ply, {}, false);
        MovePicker picker(context, entry.move, node.check ? PickMode::Evasions : PickMode::Tactical);
        int moveCount = 0;
        bool haveChecks = false;
        Move bestMove = NoMove;
        for (Move m; (m = picker.next(false));) {
            ++moveCount;
            const bool tactical = b.tactical(m);
            if (best > -WinThreshold) {
                const bool recapture = stack[ply - 1].target >= 0 && to_sq(m) == (stack[ply - 1].target & 63);
                const bool prune = !recapture && futility > -WinThreshold && !promotion(m);
                if (prune && !haveChecks) {
                    context.checks = b.check_info();
                    haveChecks = true;
                }
                if (prune && !b.gives_check(m, context.checks)) {
                    if (moveCount > 2) continue;
                    int captured = b.victim(m), value = futility + (captured == Empty ? 0 : ExchangeValue[type_of(captured)]);
                    if (value <= alpha) { best = std::max(best, value); continue; }
                    if (!b.see(m, alpha - futility)) { best = std::max(best, std::min(alpha, futility)); continue; }
                }
                if (!tactical || !b.see(m, -74)) continue;
            }
            enter(ply, m);
            int score = -qsearch<PvNode>(-beta, -alpha, ply + 1);
            leave();
            if (aborted) return 0;
            if (score > best) {
                best = score;
                if (score > alpha) {
                    bestMove = m;
                    if (PvNode) set_pv(ply, m);
                    if (score >= beta) break;
                    alpha = score;
                }
            }
        }
        if (node.check && !moveCount) return -MateScore + ply;
        if (best > beta && !decisive(best)) best = (best + beta) / 2;
        tt.store(key, bestMove, to_tt(best, ply), 0, best >= beta ? Lower : Upper, raw, ttPv);
        return best;
    }

    template<NodeType Type>
    int search(int depth, int alpha, int beta, int ply, bool cutNode) {
        constexpr bool PvNode = Type != NonPV, RootNode = Type == Root;
        const bool allNode = !PvNode && !cutNode;
        if (depth <= 0) return qsearch<PvNode>(alpha, beta, ply);
        depth = std::min(depth, MaxPly - 1);
        Node& node = stack[ply];
        const Board& b = node.board;
        pvLength[ply] = 0;
        if (!visit(ply)) return 0;
        node.check = b.checkers != 0;
        if (!RootNode) {
            if (draw(b)) return draw_score();
            if (ply >= MaxPly - 2) {
                if (node.check) return b.has_legal_move() ? 0 : -MateScore + ply;
                return b.has_legal_move() ? static_evaluation(b, ply) : 0;
            }
            if (alpha < 0 && repetition_ahead(b)) {
                alpha = draw_score();
                if (alpha >= beta) return alpha;
            }
            alpha = std::max(alpha, -MateScore + ply);
            beta = std::min(beta, MateScore - ply - 1);
            if (alpha >= beta) return !node.check && !b.has_legal_move() ? 0 : alpha;
        }
        const Move excluded = node.excluded;
        const int priorReduction = std::exchange(stack[ply - 1].reduction, 0);
        node.moveCount = 0;
        node.statScore = 0;
        stack[ply + 2].cutoffs = 0;
        node.cutoffs = RootNode ? 0 : node.cutoffs;

        const std::uint64_t key = b.tt_key();
        const TTData entry = tt.probe(key);
        const bool hit = entry.bound != NoBound;
        const int ttScore = hit ? from_tt(entry.score, ply) : NoEvaluation;
        const Move ttMove = RootNode ? roots[multiIndex].move : entry.move;
        const bool ttCapture = ttMove && b.tactical(ttMove);
        const Node& previous = stack[ply - 1];
        const bool present = hit || entry.evaluation != NoEvaluation;
        node.hit = present;
        node.followsPv = RootNode || (previous.followsPv && std::size_t(ply - 1) < lastPv.size() && previous.move == lastPv[std::size_t(ply - 1)]);
        if (!excluded) node.ttPv = PvNode || (present && entry.pv);

        int raw = NoEvaluation, eval = NoEvaluation;
        const int adjustment = correction(b, ply);
        if (node.check) node.staticEval = eval = stack[ply - 2].staticEval;
        else if (excluded) eval = node.staticEval;
        else {
            raw = entry.evaluation != NoEvaluation ? entry.evaluation : static_evaluation(b, ply);
            node.staticEval = eval = std::clamp(raw + adjustment, -WinThreshold + 1, WinThreshold - 1);
            if (!present) tt.store(key, NoMove, 0, 0, NoBound, raw, node.ttPv);
            else if (hit && (entry.bound == Exact || (entry.bound == Lower ? ttScore > eval : ttScore < eval))) eval = ttScore;
        }
        bool improving = node.staticEval > stack[ply - 2].staticEval;
        const bool worsening = node.staticEval > -previous.staticEval;
        if (priorReduction >= 3 && !worsening) ++depth;
        if (priorReduction >= 2 && depth >= 2 && node.staticEval + previous.staticEval > 166) --depth;

        if (!PvNode && !excluded && hit && entry.depth > depth - (ttScore <= beta) && (cutNode == (ttScore >= beta) || depth > 4) &&
            (entry.bound == Exact || (entry.bound == Lower ? ttScore >= beta : ttScore <= alpha))) {
            if (!node.check && !b.has_legal_move()) return 0;
            const bool playable = ttMove && b.pseudo_legal(ttMove);
            if (playable && ttScore >= beta) {
                if (!ttCapture) update_quiet(ordering(ply, b.threats(opposite(b.turn)), false), ttMove, std::min(112 * depth, 695));
                if (previous.target >= 0 && previous.moveCount < 5 && !previous.tactical) update_continuation(ply - 1, previous.target, -2210);
            }
            if (b.halfmove < 90) {
                if (depth < 7 || !playable || decisive(ttScore) || !b.legal(ttMove)) return ttScore;
                Board next = b;
                next.apply(ttMove);
                const TTData reply = tt.probe(next.tt_key());
                if (reply.bound == NoBound || (ttScore >= beta) == (-from_tt(reply.score, ply + 1) >= beta)) return ttScore;
            }
        }

        else if (!PvNode && !excluded && hit && entry.bound != Exact && depth > 5 && entry.depth > depth - (ttScore <= beta) && (entry.bound == (ttScore >= beta ? Upper : Lower))) tt.weaken(key);

        if (!node.check && previous.target >= 0 && !previous.check && !previous.tactical) {
            int swing = std::clamp(-(previous.staticEval + node.staticEval), -189, 194) + 60;
            const Board& before = previous.board;
            update_history<8192>(stats.quiet_entry(before.turn, previous.threats, previous.move), swing * 11);
            if (!present && type_of(previous.target / 64) != Pawn) update_history<8192>(stats.pawn[b.pawnKey & (SearchHistory::PawnRows - 1)][previous.target], swing * 13);
        }

        if (!node.check && !PvNode) {
            if (!decisive(alpha) && eval < alpha - RazorScale * depth * depth) return qsearch<false>(alpha, beta, ply);

            if (!node.ttPv && depth < 19 && eval >= beta && (!ttMove || ttCapture) && beta > -WinThreshold && eval < WinThreshold) {
                int unit = std::min(ReverseFloor + depth * ReverseSlope, int(ReverseUnit)) - ReverseMiss * !present;
                int margin = unit * depth - (ReverseImproving * improving + ReverseWorsening * worsening) * unit / 1024 + std::abs(adjustment) * 2 / 3;
                if (eval - margin >= beta) return b.has_legal_move() ? beta + (eval - beta) * 363 / 1024 : 0;
            }
        }
        if (!node.check) {
            const int nullBeta = beta - NullDepth * depth - NullImproving * improving + NullBase;
            if (cutNode && !excluded && previous.target >= 0 && node.staticEval >= nullBeta && b.has_non_pawn(b.turn) && ply >= nullFloor && beta > -2000) {
                if (!b.has_legal_move()) return 0;
                int r = 7 + depth / 3 + std::max((node.staticEval - beta) / NullDivisor, 0);
                sentinel(node);
                Board& child = stack[ply + 1].board;
                child = b;
                child.make_null();
                tt.prefetch(child.tt_key());
                neural.push(child, ply + 1);
                history.push_back(child.key);
                int floor = std::exchange(repetitionFloor, int(history.size()) - 1);
                int score = -search<NonPV>(depth - r, -beta, -beta + 1, ply + 1, false);
                repetitionFloor = floor;
                leave();
                if (aborted) return 0;
                if (score >= beta && score < WinThreshold) {
                    if (nullFloor || depth < 16) return score;
                    nullFloor = ply + 3 * (depth - r) / 4;
                    int verified = search<NonPV>(depth - r, beta - 1, beta, ply, false);
                    nullFloor = 0;
                    if (aborted) return 0;
                    if (verified >= beta) return score;
                }
            }
        }

        const OrderingContext context = ordering(ply, b.threats(opposite(b.turn)));
        node.threats = context.threats[King];

        if (!node.check) {
            improving |= node.staticEval >= beta;
            if (!node.followsPv && !allNode && depth >= 6 && !ttMove) --depth;

            const int limit = beta + CutMargin - CutImproving * improving;
            if (depth >= 3 && !decisive(beta) && !(hit && ttScore < limit)) {
                MovePicker picker(context, ttMove, PickMode::ProbCut, limit - node.staticEval);
                const int reduced = depth - (improving ? 5 : 3);
                for (Move m; (m = picker.next(true));) {
                    if (m == excluded || !b.legal(m)) continue;
                    enter(ply, m);
                    int score = -qsearch<false>(-limit, -limit + 1, ply + 1);
                    if (score >= limit && reduced > 0 && !aborted) score = -search<NonPV>(reduced, -limit, -limit + 1, ply + 1, !cutNode);
                    leave();
                    if (aborted) return 0;
                    if (score >= limit) {
                        tt.store(key, m, to_tt(score, ply), std::max(reduced, 0) + 1, Lower, raw, node.ttPv);
                        if (!decisive(score)) return score - (limit - beta);
                    }
                }
            }
        }
        if (!RootNode && hit && (entry.bound & Lower) && entry.depth >= depth - 4 && ttScore >= beta + CutStored && !decisive(beta) && !decisive(ttScore))
            return !node.check && !b.has_legal_move() ? 0 : beta + CutStored;

        int best = -Infinity, moveCount = 0;
        const int originalAlpha = alpha;
        Move bestMove = NoMove;
        bool skipQuiets = false;
        std::array<Move, 32> triedQuiets, triedCaptures;
        int quietCount = 0, captureCount = 0;
        MovePicker picker(context, ttMove, node.check ? PickMode::Evasions : PickMode::Full);
        auto next_move = [&]() -> Move {
            if constexpr (RootNode) {
                Move m;
                while ((m = picker.next(false)) && std::none_of(roots.begin() + multiIndex, roots.end(), [&](const RootMove& item) { return item.move == m; })) {}
                return m;
            }
            else return picker.next(skipQuiets);
        };
        for (Move m; (m = next_move());) {
            if (m == excluded) continue;
            node.moveCount = ++moveCount;
            const bool tactical = b.tactical(m);
            const int target = context.piece_to(m);
            int newDepth = depth - 1, extension = 0;
            const int delta = beta - alpha;
            int r = reduction(improving, depth, moveCount, delta);
            if (node.ttPv) r += ReductionTrail;

            if (!RootNode && best > -WinThreshold && b.has_non_pawn(b.turn)) {
                if (moveCount >= (3 + depth * depth) / (2 - improving)) skipQuiets = true;
                int lmrDepth = newDepth - r / 1024;
                const bool checking = b.gives_check(m, context.checks);
                if (tactical || checking) {
                    int captured = b.victim(m), learned = context.capture_entry(m);
                    int value = captured == Empty ? 0 : ExchangeValue[type_of(captured)];
                    if (!checking && lmrDepth < 8 && node.staticEval + CaptureBase + CaptureScale * lmrDepth + value + learned * 134 / 1024 <= alpha) continue;
                    const PieceType kind = type_of(b.squares[from_sq(m)]);
                    const bool last = b.colors[b.turn] == (b.bb(b.turn, Pawn) | b.bb(b.turn, King) | bit(from_sq(m))) && kind != Pawn && kind != King;
                    if ((alpha >= 0 || !last) && !b.see(m, -(CaptureExchange * depth + learned * 34 / 1024))) continue;
                } else if (!node.followsPv || !PvNode) {
                    int learned = (*context.rows[0])[target] + (*context.rows[1])[target] + stats.pawn[b.pawnKey & (SearchHistory::PawnRows - 1)][target];
                    if (learned < -HistoryCut * depth) continue;
                    learned += context.quiet_entry(m) * 69 / 32;
                    lmrDepth += learned / (Divisors[std::size_t(std::min(depth, 16) - 1)] * HistoryDepth / 3050);
                    int futility = node.staticEval + QuietBase + QuietScale * lmrDepth + QuietAlpha * (node.staticEval > alpha);
                    if (!node.check && lmrDepth < 12 && futility <= alpha) {
                        if (best <= futility && !decisive(best) && futility < WinThreshold) best = futility;
                        continue;
                    }
                    lmrDepth = std::max(lmrDepth, 0);
                    if (!b.see(m, -QuietExchange * lmrDepth * lmrDepth)) continue;
                }
            }

            if (!RootNode && !excluded && m == ttMove && depth >= 6 + node.ttPv && hit && !decisive(ttScore) && (entry.bound & Lower) && entry.depth >= depth - 3 && !shuffling(ply, m)) {
                const int singularBeta = ttScore - (SingularScale + SingularTrail * (node.ttPv && !PvNode)) * depth / 63, singularDepth = newDepth / 2;
                node.excluded = m;
                int score = search<NonPV>(singularDepth, singularBeta - 1, singularBeta, ply, cutNode);
                node.excluded = NoMove;
                if (aborted) return 0;
                if (score < singularBeta) {
                    const int corrections = std::abs(adjustment) * 2 / 3, beyond = ply > rootDepth;
                    const int twice = -DoubleMargin + 204 * PvNode - 152 * !ttCapture - corrections - 1175 * stats.hashMove / 114178 - beyond * 38;
                    const int thrice = TripleMargin + 279 * PvNode - 188 * !ttCapture + 81 * node.ttPv - corrections - beyond * 43;
                    extension = 1 + (score < singularBeta - twice) + (score < singularBeta - thrice);
                    ++depth;
                } else if (score >= beta && !decisive(score)) {
                    update_history<8192>(stats.hashMove, -421 - 110 * depth);
                    if (!node.check && score > node.staticEval) update_correction(b, ply, std::clamp((score - node.staticEval) * singularDepth * 177 / 1024, -256, 256));
                    return score;
                } else if (ttScore >= beta || cutNode) extension = -3;
                node.moveCount = moveCount;
            }

            const std::uint64_t before = nodes;
            const int captured = b.victim(m);
            node.statScore = tactical ? 873 * (captured == Empty ? 0 : ExchangeValue[type_of(captured)]) / 128 + context.capture_entry(m)
                : (2252 * context.quiet_entry(m) + 1126 * (*context.rows[0])[target] + 1093 * (*context.rows[1])[target]) / 1024;
            enter(ply, m);
            newDepth += extension;
            if (node.ttPv) r -= ReductionPv + PvNode * 1004 + (hit && ttScore > alpha) * 885 + (hit && entry.depth >= depth) * (816 + cutNode * 940);
            r += 697 - moveCount * ReductionCount - std::abs(adjustment) * 5;
            if (cutNode) r += ReductionCut + 933 * !ttMove;
            if (ttCapture) r += ReductionCapture;
            if (stack[ply + 1].cutoffs > 1) r += 264 + 1095 * (stack[ply + 1].cutoffs > 2) + 1138 * allNode;
            else if (m == ttMove) r -= ReductionHash;
            r -= node.statScore * ReductionHistory / 4096;
            if (!tactical && !decisive(alpha)) r += std::clamp(alpha - eval, -64, 96) * ReductionAlpha / 16;
            if (allNode) r += r * 276 / (256 * depth + 268);

            int score = -Infinity;
            if (depth >= 2 && moveCount > 1) {
                const int reduced = std::max(1, std::min(newDepth - r / 1024, newDepth + 2)) + PvNode;
                node.reduction = newDepth - reduced;
                score = -search<NonPV>(reduced, -alpha - 1, -alpha, ply + 1, true);
                node.reduction = 0;
                if (score > alpha && !aborted) {
                    newDepth += (reduced < newDepth && score > best + 53) - (score < best + 8);
                    if (newDepth > reduced) score = -search<NonPV>(newDepth, -alpha - 1, -alpha, ply + 1, !cutNode);
                    update_continuation(ply, target, 1334);
                }
            } else if (!PvNode || moveCount > 1) {
                if (!ttMove) r += 1127;
                score = -search<NonPV>(newDepth - (r > 5234) - (r > 5487 && newDepth > 2), -alpha - 1, -alpha, ply + 1, !cutNode);
            }
            if (PvNode && !aborted && (moveCount == 1 || score > alpha)) {
                if (m == ttMove && hit && ((decisive(ttScore) && entry.depth > 0) || entry.depth > 1)) newDepth = std::max(newDepth, 1);
                score = -search<PV>(newDepth, -beta, -alpha, ply + 1, false);
            }
            leave();
            if (aborted) return 0;

            if constexpr (RootNode) {
                RootMove& root = *std::find_if(roots.begin(), roots.end(), [&](const RootMove& item) { return item.move == m; });
                root.nodes += nodes - before;
                const std::uint64_t effort = nodes - before, earlier = std::max<std::uint64_t>(1, root.nodes - effort);
                const int share = int(std::clamp<std::uint64_t>(RootEffortScale * effort / (2 * effort + 3 * earlier), RootShareMinimum, RootShareMaximum));
                const int part = std::min(share, RootSpreadLimit);
                const std::int64_t square = std::int64_t(score) * std::abs(score);
                root.spread = root.average == -Infinity ? square : (square * part + root.spread * (RootAverageWindow - part)) / RootAverageWindow;
                root.average = root.average == -Infinity ? score : (score * share + root.average * (RootAverageWindow - share)) / RootAverageWindow;
                if (moveCount == 1 || score > alpha) {
                    root.score = score;
                    root.selDepth = selDepth;
                    root.pv = {m};
                    root.pv.insert(root.pv.end(), pv[1].begin(), pv[1].begin() + pvLength[1]);
                } else root.score = -Infinity;
            }

            const int nudge = score == best && ply + 2 >= rootDepth && (nodes & RootTieBreakMask) == 0 && std::abs(score) + 1 < WinThreshold;
            if (score + nudge > best) {
                best = score;
                if (score + nudge > alpha) {
                    bestMove = m;
                    if (PvNode) set_pv(ply, m);
                    if (score >= beta) {
                        node.cutoffs += extension < 2 || PvNode;
                        break;
                    }
                    // reduce remaining moves after a pv improvement
                    if (depth > PvImprovementDepthMin && depth < PvImprovementDepthMax && !decisive(score)) depth -= PvImprovementReduction;
                    alpha = score;
                }
            }
            if (m != bestMove) {
                if (tactical) { if (captureCount < 32) triedCaptures[captureCount++] = m; }
                else if (quietCount < 32) triedQuiets[quietCount++] = m;
            }
        }

        if (!moveCount) return excluded ? originalAlpha : node.check ? -MateScore + ply : 0;
        if (best >= beta && !decisive(best) && !decisive(alpha)) best = (best * depth + beta) / (depth + 1);
        if (bestMove) {
            int bonus = std::min(BonusScale * depth - 81, int(BonusLimit)) + 364 * (bestMove == ttMove) + previous.statScore / 28;
            const int malus = std::min(MalusScale * depth - 235, int(MalusLimit));
            if (!PvNode) bonus += bonus * (quietCount + captureCount) / 256;
            if (!b.tactical(bestMove)) {
                update_quiet(context, bestMove, bonus * 899 / 1024);
                int penalty = malus * 1159 / 1024;
                for (int i = 0; i < quietCount; ++i) {
                    penalty = penalty * 921 / 1024;
                    update_quiet(context, triedQuiets[i], -penalty);
                }
            } else update_capture(context, bestMove, bonus * 1427 / 1024);
            if (previous.target >= 0 && previous.moveCount == 1 + previous.hit && !previous.tactical) update_continuation(ply - 1, previous.target, -malus * 713 / 1024);
            for (int i = 0; i < captureCount; ++i) update_capture(context, triedCaptures[i], -malus * 1489 / 1024);
            if (!PvNode) update_history<8192>(stats.hashMove, bestMove == ttMove ? 918 : -747);
        } else if (previous.target >= 0 && !previous.tactical) {
            int weight = -241 - previous.statScore / 98 + std::min(59 * depth, 420) + 186 * (previous.moveCount > 9);
            weight += 142 * (!node.check && best <= node.staticEval - 106) + 159 * (!previous.check && best <= -previous.staticEval - 68);
            const int bonus = std::min(150 * depth - 85, 1337) * std::max(weight, 0);
            const Board& before = previous.board;
            update_continuation(ply - 1, previous.target, int(std::int64_t(bonus) * 263 / 16384));
            update_history<8192>(stats.quiet_entry(before.turn, previous.threats, previous.move), int(std::int64_t(bonus) * 215 / 32768));
            if (type_of(previous.target / 64) != Pawn) update_history<8192>(stats.pawn[b.pawnKey & (SearchHistory::PawnRows - 1)][previous.target], int(std::int64_t(bonus) * 324 / 8192));
        } else if (previous.target >= 0 && previous.captured != Empty) {
            const Board& before = previous.board;
            update_history<10692>(stats.capture[before.squares[from_sq(previous.move)]][to_sq(previous.move)][type_of(previous.captured)][(previous.threats & bit(to_sq(previous.move))) != 0], 892);
        }

        if (best <= originalAlpha) node.ttPv = node.ttPv || previous.ttPv;
        Bound bound = best >= beta ? Lower : PvNode && bestMove ? Exact : Upper;
        if (!excluded && !(RootNode && multiIndex)) tt.store(key, bestMove, to_tt(best, ply), depth, bound, raw, node.ttPv);
        if (!node.check && !excluded && !(bestMove && b.tactical(bestMove)) && (best > node.staticEval) == (bestMove != NoMove)) {
            const int error = (best - node.staticEval) * depth * (bestMove ? 12 : 18) / 128;
            update_correction(b, ply, std::clamp(error, -256, 256));
        }
        return best;
    }

    void report(const std::vector<RootLine>& lines) {
        flush_nodes();
        auto total = control.nodes.load(std::memory_order_relaxed);
        auto ms = std::max<std::int64_t>(1, elapsed(control));
        std::ostringstream s;
        for (std::size_t i = 0; i < lines.size(); ++i) {
            const RootLine& line = lines[i];
            const int score = line.score;
            if (i) s << '\n';
            s << "info depth " << line.depth << " seldepth " << line.selDepth << " multipv " << i + 1 << " score ";
            if (std::abs(score) >= MateThreshold) s << "mate " << (score > 0 ? (MateScore - score + 1) / 2 : -(MateScore + score) / 2);
            else s << "cp " << to_centipawns(score);
            s << " nodes " << total << " nps " << total * 1000 / std::uint64_t(ms) << " hashfull " << tt.hashfull() << " time " << ms << " pv";
            for (Move m : line.pv) s << ' ' << move_name(m);
        }
        output(s.str());
    }

public:
    Searcher(TranspositionTable& table, SearchControl& shared, const SearchLimits& lim, const std::vector<std::uint64_t>& past, int id, SearchMemory::Worker& memory)
        : tt(table), control(shared), limits(lim), worker(id), history(past), rootIndex(int(past.size()) - 1), stats(memory.history), neural(memory.neural) {
        checkMask = limits.nodes ? (limits.nodes < 2000 ? 0 : limits.nodes < 100000 ? 15 : 127) : 255;
        history.reserve(history.size() + MaxPly + 8);
        for (int i = -8; i < MaxPly + 8; ++i) { sentinel(stack[i]); stack[i].staticEval = Infinity; }
    }

    RootLine blurred(const RootLine& best) const {
        static thread_local std::mt19937_64 random(std::random_device{}());
        const double blur = Levels[std::size_t(limits.level - 1)].blur;
        RootLine choice = best;
        double highest = -1e9;
        for (const RootMove& root : roots) {
            const double luck = std::uniform_real_distribution<double>(1e-9, 1 - 1e-9)(random);
            // a search cut short has the scores of its last finished depth in previous
            const double value = std::clamp(to_centipawns(aborted ? root.previous : root.score), -3000, 3000) - blur * std::log(-std::log(luck));
            if (value > highest) { highest = value; choice = {root.move, root.score, best.depth, root.pv, root.selDepth}; }
        }
        return choice;
    }

    RootLine iterate(const Board& board, const std::vector<Move>& moves) {
        for (Move m : moves) roots.push_back({m, -Infinity, -Infinity, 0, {m}});
        stack[0].board = board;
        neural.start(board);
        for (auto& row : stats.opening) row.fill(102);
        for (auto& side : stats.quiet) for (auto& from : side) for (auto& to : from) for (auto& value : to) value = std::int16_t(value * 3 / 4);
        RootLine result{roots[0].move, 0, 0, roots[0].pv};
        int lines = worker ? 1 : std::min(limits.multiPV, int(roots.size()));
        std::vector<RootLine> completed;
        int stable = 0, average = 0, previousScore = 0;
        double instability = 0;
        for (int depth = 1; depth <= limits.depth && !control.stop.load(std::memory_order_relaxed); ++depth) {
            rootDepth = depth;
            for (RootMove& root : roots) root.previous = root.score;
            for (multiIndex = 0; multiIndex < lines && !aborted; ++multiIndex) {
                selDepth = 0;
                int center = lines == 1 ? average : roots[multiIndex].previous == -Infinity ? 0 : roots[multiIndex].previous;
                if (roots[multiIndex].average != -Infinity) center = roots[multiIndex].average;
                int window = depth < 3 || decisive(center) ? Infinity : AspirationBase + int(std::min<std::int64_t>(std::abs(roots[multiIndex].spread) / 10193, 1000)) + worker % 8;
                optimism[board.turn] = 114 * center / (std::abs(center) + 85);
                optimism[opposite(board.turn)] = -optimism[board.turn];
                lastPv = roots[multiIndex].pv;
                int alpha = std::max(center - window, -Infinity), beta = std::min(center + window, Infinity);
                int failures = 0;
                while (true) {
                    rootDelta = std::max(1, beta - alpha);
                    int score = search<Root>(std::max(1, depth - failures), alpha, beta, 0, false);
                    std::stable_sort(roots.begin() + multiIndex, roots.end(), [](const RootMove& a, const RootMove& b) { return a.score != b.score ? a.score > b.score : a.previous > b.previous; });
                    if (aborted) break;
                    if (score <= alpha && alpha > -Infinity) {
                        beta = alpha;
                        alpha = std::max(score - window, -Infinity);
                        failures = 0;
                    } else if (score >= beta && beta < Infinity) {
                        alpha = std::max(beta - window, alpha);
                        beta = std::min(score + window, Infinity);
                        ++failures;
                    } else break;
                    window += window * 47 / 128;
                    if (window > 1500) { alpha = -Infinity; beta = Infinity; window = Infinity; }
                }
                std::stable_sort(roots.begin(), roots.begin() + multiIndex + 1, [](const RootMove& a, const RootMove& b) { return a.score > b.score; });
            }
            if (aborted) {
                // a partial search can miss a defense that saves the game
                if (lines == 1 && depth > 1 && roots[0].score > -MateThreshold && std::abs(result.score) < MateThreshold)
                    result = {roots[0].move, roots[0].score, depth - 1, roots[0].pv, roots[0].selDepth};
                break;
            }
            instability = instability * 0.5 + (roots[0].move != result.move);
            stable = roots[0].move == result.move ? stable + 1 : 0;
            result = {roots[0].move, roots[0].score, depth, roots[0].pv, roots[0].selDepth};
            average = depth == 1 ? result.score : (average + result.score) / 2;
            if (!worker) {
                if (limits.progress) {
                    flush_nodes();
                    limits.progress({result.move, result.score, depth, control.nodes.load(std::memory_order_relaxed), result.pv});
                }
                if (!limits.silent) {
                    completed.resize(lines);
                    for (int i = 0; i < lines; ++i) {
                        const RootMove& line = roots[i];
                        completed[i] = {line.move, line.score, depth, line.pv, line.selDepth};
                    }
                    report(completed);
                }
                if (limits.softMs) {
                    double share = double(roots[0].nodes) / double(std::max<std::uint64_t>(1, nodes));
                    const double effort = std::clamp(1.45 - 0.8 * share, 0.66, 1.35);
                    const double stability = std::clamp(1.34 - 0.066 * stable, 0.62, 1.25);
                    const double trend = std::clamp(1.0 + (previousScore - result.score) / 200.0, 0.8, 1.5);
                    const double target = double(limits.softMs) * effort * stability * trend * (1 + 0.65 * instability);
                    if (double(elapsed(control)) >= target || (roots.size() == 1 && depth >= 8)) {
                        // announce it before looking, so a ponderhit in between is not missed
                        control.ripe.store(true);
                        if (!control.pondering.load()) break;
                    }
                }
                previousScore = result.score;
                if (!limits.infinite && std::abs(result.score) >= MateThreshold && 2 * (MateScore - std::abs(result.score)) + 4 <= depth) break;
            }
        }
        flush_nodes();
        if (!completed.empty() && aborted) {
            completed[0] = result;
            report(completed);
        }
        if (limits.level < MaxLevel && result.depth) return blurred(result);
        return result;
    }
};

}

void output(const std::string& line) { std::osyncstream(std::cout) << line << '\n' << std::flush; }

int to_centipawns(int score) { return score * 100 / 390; }

SearchResult run_search(const Board& board, const std::vector<std::uint64_t>& history, const SearchLimits& asked,
                TranspositionTable& shared, SearchControl& control, SearchMemory* memory) {
    SearchLimits limits = asked;
    std::optional<TranspositionTable> small;
    const bool weakened = limits.level < MaxLevel;
    if (weakened) {
        // a table of its own, so that what a stronger search found earlier doesn't leak in
        small.emplace(1);
        limits.depth = std::min(limits.depth, Levels[std::size_t(limits.level - 1)].depth);
        limits.threads = 1;
        limits.multiPV = 256;
        limits.silent = true;
    }
    TranspositionTable& table = small ? *small : shared;
    MoveList generated;
    board.generate(generated);
    std::vector<Move> moves;
    for (Move m : generated) {
        if (limits.restricted && std::find(limits.searchMoves.begin(), limits.searchMoves.end(), m) == limits.searchMoves.end()) continue;
        if (board.legal(m)) moves.push_back(m);
    }
    auto wait = [&] {
        while ((limits.infinite || control.pondering.load(std::memory_order_relaxed)) && !control.stop.load(std::memory_order_relaxed)) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    };
    if (moves.empty()) {
        if (!asked.silent) {
            if (!limits.restricted) output(board.in_check() ? "info depth 0 score mate 0" : "info depth 0 score cp 0");
            wait();
            output("bestmove 0000");
        }
        return {NoMove, board.in_check() ? -MateScore : 0, 0, 0, {}};
    }
    SearchMemory localMemory;
    if (!memory) memory = &localMemory;
    int threads = std::max(1, limits.threads);
    memory->prepare(threads);
    table.new_search();
    std::vector<RootLine> lines(std::size_t(threads), RootLine{});
    auto work = [&](int i) {
        auto searcher = std::make_unique<Searcher>(table, control, limits, history, i, (*memory)[i]);
        lines[std::size_t(i)] = searcher->iterate(board, moves);
    };
    for (int i = 1; i < threads; ++i) (*memory)[i].runner.start([&work, i] { work(i); });
    work(0);
    wait();
    control.stop.store(true, std::memory_order_relaxed);
    for (int i = 1; i < threads; ++i) (*memory)[i].runner.wait();
    RootLine best = lines[0];
    if (limits.multiPV == 1 && threads > 1) {
        int lowest = Infinity;
        for (const auto& line : lines) if (line.depth) lowest = std::min(lowest, line.score);
        auto votes = [&](Move move) {
            std::int64_t total = 0;
            for (const auto& line : lines) if (line.move == move && line.depth) total += std::int64_t(line.score - lowest + 14) * line.depth;
            return total;
        };
        for (const auto& line : lines) {
            if (!line.depth || line.move == NoMove) continue;
            if (std::abs(best.score) >= MateThreshold || line.score >= MateThreshold) { if (line.score > best.score) best = line; }
            else if (votes(line.move) > votes(best.move) || (line.move == best.move && line.depth > best.depth)) best = line;
        }
    }
    if (!asked.silent && (weakened || best.move != lines[0].move)) {
        std::ostringstream info;
        info << "info depth " << best.depth << " score ";
        if (std::abs(best.score) >= MateThreshold) info << "mate " << (best.score < 0 ? -1 : 1) * ((MateScore - std::abs(best.score) + 1) / 2);
        else info << "cp " << to_centipawns(best.score);
        info << " nodes " << control.nodes.load(std::memory_order_relaxed) << " pv";
        for (Move move : best.pv) info << ' ' << move_name(move);
        output(info.str());
    }
    std::string response = "bestmove " + move_name(best.move);
    if (best.pv.size() >= 2) response += " ponder " + move_name(best.pv[1]);
    if (!asked.silent) output(response);
    return {best.move, best.score, best.depth, control.nodes.load(std::memory_order_relaxed), best.pv};
}

}
