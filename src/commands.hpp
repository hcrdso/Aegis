#pragma once

#include "board.hpp"

#include <charconv>
#include <string>

namespace aegis {

template<typename T>
bool parse_number(const std::string& s, T& value) {
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    return error == std::errc{} && end == s.data() + s.size();
}

Board start_board();
bool selftest();
void benchmark(int depth);
void perft_command(const Board& board, int depth);
void run_uci(const std::string& networkError);

}
