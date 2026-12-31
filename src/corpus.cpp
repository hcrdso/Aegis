#include "corpus.hpp"
#include "neural_features.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_set>

namespace aegis {

Move parse_san(const Board& board, std::string_view san) {
    while (!san.empty() && (san.back() == '+' || san.back() == '#' || san.back() == '!' || san.back() == '?')) san.remove_suffix(1);
    MoveList list;
    board.generate(list);
    if (san == "O-O" || san == "0-0" || san == "O-O-O" || san == "0-0-0") {
        bool kingSide = san.size() == 3;
        for (Move m : list) if (flag_of(m) == Castle && (to_sq(m) > from_sq(m)) == kingSide) {
            Board next = board;
            if (next.make(m)) return m;
        }
        return NoMove;
    }
    std::string_view names = "PNBRQK";
    PieceType kind = Pawn, promoted = Pawn;
    if (!san.empty() && san.front() >= 'A' && san.front() <= 'Z') {
        auto index = names.find(san.front());
        if (index == std::string_view::npos) return NoMove;
        kind = PieceType(index);
        san.remove_prefix(1);
    }
    if (san.size() >= 3 && san[san.size()-2] == '=') {
        auto index = names.find(san.back());
        if (index == std::string_view::npos || index < Knight || index > Queen) return NoMove;
        promoted = PieceType(index);
        san.remove_suffix(2);
    }
    if (san.size() < 2) return NoMove;
    char file = san[san.size()-2], rank = san.back();
    if (file < 'a' || file > 'h' || rank < '1' || rank > '8') return NoMove;
    int target = (rank-'1')*8 + file-'a';
    san.remove_suffix(2);
    int requiredFile = -1, requiredRank = -1;
    bool capture = false;
    for (char c : san) {
        if (c == 'x') capture = true;
        else if (c >= 'a' && c <= 'h') requiredFile = c-'a';
        else if (c >= '1' && c <= '8') requiredRank = c-'1';
        else return NoMove;
    }
    Move found = NoMove;
    for (Move m : list) {
        int source = from_sq(m);
        if (to_sq(m) != target || board.squares[source] != piece(board.turn, kind)) continue;
        if (requiredFile >= 0 && file_of(source) != requiredFile) continue;
        if (requiredRank >= 0 && rank_of(source) != requiredRank) continue;
        if ((board.victim(m) != Empty) != capture) continue;
        if (promoted != Pawn ? (!promotion(m) || promotion_type(m) != promoted) : promotion(m)) continue;
        Board next = board;
        if (!next.make(m)) continue;
        if (found) return NoMove;
        found = m;
    }
    return found;
}

namespace {

struct Game {
    int result = -1;
    bool standard = true;
    std::string moves;
};

std::string_view tag_value(std::string_view line) {
    auto first = line.find('"'), last = line.rfind('"');
    return first != std::string_view::npos && last > first ? line.substr(first+1,last-first-1) : std::string_view{};
}

std::uint64_t mix(std::uint64_t value) {
    value ^= value >> 30; value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27; value *= 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

bool parse_game(const Game& game, std::vector<Board>& positions) {
    if (game.result < 0 || !game.standard || game.moves.empty()) return false;
    Board board;
    std::string error;
    if (!Board::from_fen(StartFen, board, error)) return false;
    std::string token;
    int comment = 0, variation = 0, ply = 0;
    std::istringstream stream(game.moves);
    while (stream >> token) {
        std::string clean;
        for (char c : token) {
            if (c == '{') { ++comment; continue; }
            if (c == '}' && comment) { --comment; continue; }
            if (comment) continue;
            if (c == '(') { ++variation; continue; }
            if (c == ')' && variation) { --variation; continue; }
            if (!variation) clean += c;
        }
        if (clean.empty() || clean.front() == '$' || clean == "e.p.") continue;
        if (clean == "1-0" || clean == "0-1" || clean == "1/2-1/2" || clean == "*") break;
        auto dot = clean.rfind('.');
        if (dot != std::string::npos) clean.erase(0, dot+1);
        if (clean.empty()) continue;
        Move move = parse_san(board, clean);
        if (!move || !board.make(move)) return false;
        ++ply;
        if (ply >= 12 && board.halfmove < 80 && count(board.occupied()) >= 5 && !board.in_check() && !board.insufficient() && board.has_legal_move()) positions.push_back(board);
    }
    return ply >= 20 && !positions.empty();
}

}

int build_corpus(const std::string& pgn, const std::string& output, std::uint64_t limit, int shards) {
    std::ifstream input(pgn);
    if (!input) { std::cerr << "Unable to open PGN source\n"; return 1; }
    std::filesystem::create_directories(output);
    std::vector<std::ofstream> files;
    for (int i = 0; i < shards; ++i) files.emplace_back(std::filesystem::path(output) / ("elite-" + std::to_string(i) + ".tsv"), std::ios::binary);
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(std::size_t(limit));
    std::uint64_t gameId = 0, accepted = 0, rejected = 0;
    Game game;
    auto finish = [&] {
        if (game.moves.empty()) return;
        ++gameId;
        std::vector<Board> positions;
        if (!parse_game(game, positions)) { ++rejected; return; }
        ++accepted;
        for (std::size_t i = 0; i < positions.size(); ++i) {
            Board& b = positions[i];
            if (seen.size() >= limit) break;
            if (mix(b.key ^ gameId) % 100 >= 74) continue;
            if (!seen.insert(b.key).second) continue;
            int outcome = b.turn == White ? game.result : 2 - game.result;
            auto& file = files[seen.size() % std::uint64_t(shards)];
            file << gameId << '\t' << outcome << '\t' << evaluate_base(b) << '\t' << evaluate_classic(b) << '\t' << b.fen() << '\n';
        }
        if (gameId % 5000 == 0) std::cout << "Corpus: " << seen.size() << " unique positions from " << accepted << " accepted games\n" << std::flush;
    };
    std::string line;
    while (seen.size() < limit && std::getline(input, line)) {
        if (line.starts_with("\xef\xbb\xbf")) line.erase(0,3);
        if (line.starts_with("[Event ")) { finish(); game = {}; }
        if (line.starts_with("[Result ")) {
            auto value = tag_value(line);
            game.result = value == "1-0" ? 2 : value == "0-1" ? 0 : value == "1/2-1/2" ? 1 : -1;
        } else if (line.starts_with("[FEN ") || line.starts_with("[Variant ") && tag_value(line) != "Standard") game.standard = false;
        else if (!line.empty() && line.front() != '[') { game.moves += line; game.moves += ' '; }
    }
    if (seen.size() < limit) finish();
    std::cout << "Corpus complete: " << seen.size() << " unique positions, " << accepted << " games, " << rejected << " skipped games\n";
    return seen.size() >= limit ? 0 : 2;
}

}
