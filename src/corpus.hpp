#pragma once

#include "board.hpp"

namespace aegis {

Move parse_san(const Board& board, std::string_view san);
int build_corpus(const std::string& pgn, const std::string& output, std::uint64_t limit, int shards);

}
