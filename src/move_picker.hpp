#pragma once

#include "search_history.hpp"

#include <algorithm>

namespace aegis {

struct ScoredMove { Move move; int score; };
enum class PickMode { Full, Tactical, Evasions, ProbCut };

struct OrderingContext {
    const Board& board;
    const SearchHistory& stats;
    std::array<const HistoryRow*, 6> rows{};
    std::array<Bitboard, 6> threats{};
    int ply = 0;
    CheckInfo checks{};

    int piece_to(Move m) const { return board.squares[from_sq(m)] * 64 + to_sq(m); }

    const std::int16_t& quiet_entry(Move m) const {
        return stats.quiet[board.turn][(threats[King] & bit(from_sq(m))) != 0][(threats[King] & bit(to_sq(m))) != 0][m & 4095];
    }

    const std::int16_t& capture_entry(Move m) const {
        int captured = board.victim(m);
        return stats.capture[board.squares[from_sq(m)]][to_sq(m)][captured == Empty ? Pawn : type_of(captured)][(threats[King] & bit(to_sq(m))) != 0];
    }

    int capture_score(Move m) const {
        int captured = board.victim(m);
        int score = (captured == Empty ? 0 : ExchangeValue[type_of(captured)] * 7) + capture_entry(m);
        if (promotion(m)) score += promotion_type(m) == Queen ? 14000 : -20000;
        return score;
    }
};

class MovePicker {
    enum class Stage { Hash, GenerateCaptures, GoodCaptures, GenerateQuiets, GoodQuiets, BadCaptures, BadQuiets, GenerateEvasions, Evasions, Done };
    const OrderingContext& context;
    const Board& board;
    Move hash;
    PickMode mode;
    int threshold;
    Stage stage = Stage::Hash;
    std::array<ScoredMove, 256> list;
    std::array<Move, 64> bad;
    int captureEnd = 0, end = 0, index = 0, badCount = 0, badIndex = 0;

    ScoredMove pick(int last) {
        int best = index;
        for (int i = index + 1; i < last; ++i) if (list[i].score > list[best].score) best = i;
        std::swap(list[index],list[best]);
        return list[index];
    }

    void score_quiets(int first) {
        const auto& checks = context.checks.squares;
        const auto& lesser = context.threats;
        const HistoryRow& pawnRow = context.stats.pawn[board.pawnKey & (SearchHistory::PawnRows - 1)];
        for (int i = first; i < end; ++i) {
            Move m = list[i].move;
            int from = from_sq(m), to = to_sq(m), target = context.piece_to(m);
            PieceType kind = type_of(board.squares[from]);
            int score = 2 * context.quiet_entry(m) + 2 * pawnRow[target];
            score += (*context.rows[0])[target] + (*context.rows[1])[target] + (*context.rows[2])[target] + (*context.rows[3])[target] + (*context.rows[5])[target];
            if (context.ply < 5) score += 8 * context.stats.opening[context.ply][m & 4095] / (1 + context.ply);
            if ((checks[kind] & bit(to)) && board.see(m,-75)) score += 16000;
            if (kind >= Knight && kind <= Queen) score += ExchangeValue[kind] * 20 * (int((lesser[kind] & bit(from)) != 0) - int((lesser[kind] & bit(to)) != 0));
            list[i].score = score;
        }
    }

public:
    MovePicker(const OrderingContext& order, Move ttMove, PickMode selection, int seeThreshold = 0)
        : context(order), board(order.board), hash(ttMove), mode(selection), threshold(seeThreshold) {
        if (!hash || !board.pseudo_legal(hash) || !board.legal(hash) || ((mode == PickMode::Tactical || mode == PickMode::ProbCut) && !board.tactical(hash)) ||
            (mode == PickMode::ProbCut && !board.see(hash,threshold))) {
            hash = NoMove;
            stage = mode == PickMode::Evasions ? Stage::GenerateEvasions : Stage::GenerateCaptures;
        }
    }

    Move next(bool skipQuiets) {
        while (true) switch (stage) {
            case Stage::Hash:
                stage = mode == PickMode::Evasions ? Stage::GenerateEvasions : Stage::GenerateCaptures;
                return hash;
            case Stage::GenerateCaptures: {
                MoveList moves;
                board.generate(moves,true,false,false,true);
                for (Move m : moves) if (m != hash) list[end++] = {m,context.capture_score(m)};
                captureEnd = end;
                stage = Stage::GoodCaptures;
                break;
            }
            case Stage::GoodCaptures:
                if (index < captureEnd) {
                    ScoredMove best = pick(captureEnd);
                    ++index;
                    if (mode == PickMode::Tactical) return best.move;
                    if (mode == PickMode::ProbCut) {
                        if (board.see(best.move,threshold)) return best.move;
                        break;
                    }
                    if (board.see(best.move,-best.score / 18)) return best.move;
                    if (badCount < int(bad.size())) bad[badCount++] = best.move;
                    break;
                }
                stage = mode == PickMode::Full ? Stage::GenerateQuiets : Stage::Done;
                break;
            case Stage::GenerateQuiets:
                index = end = 0;
                if (!skipQuiets) {
                    MoveList moves;
                    board.generate(moves,false,true,false,true);
                    for (Move m : moves) if (m != hash) list[end++].move = m;
                    score_quiets(0);
                }
                stage = Stage::GoodQuiets;
                break;
            case Stage::GoodQuiets:
                if (!skipQuiets && index < end) {
                    ScoredMove best = pick(end);
                    if (best.score > -14000) { ++index; return best.move; }
                }
                stage = Stage::BadCaptures;
                break;
            case Stage::BadCaptures:
                if (badIndex < badCount) return bad[badIndex++];
                stage = Stage::BadQuiets;
                break;
            case Stage::BadQuiets:
                if (!skipQuiets && index < end) { ScoredMove best = pick(end); ++index; return best.move; }
                stage = Stage::Done;
                break;
            case Stage::GenerateEvasions: {
                MoveList moves;
                board.generate(moves,false,false,true,true);
                const HistoryRow& reply = *context.rows[0];
                for (Move m : moves) if (m != hash)
                    list[end++] = {m,board.tactical(m) ? (1 << 24) + context.capture_score(m) : context.quiet_entry(m) + reply[context.piece_to(m)]};
                stage = Stage::Evasions;
                break;
            }
            case Stage::Evasions:
                while (index < end) {
                    ScoredMove best = pick(end);
                    ++index;
                    return best.move;
                }
                stage = Stage::Done;
                break;
            case Stage::Done: return NoMove;
        }
    }
};

}
