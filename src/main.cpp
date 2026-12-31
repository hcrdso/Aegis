#include "commands.hpp"
#include "nnue.hpp"
#include "search.hpp"

#include <iostream>

int main(int argc, char** argv) {
    aegis::init_endgames();
    std::string networkError;
    aegis::initialize_network(networkError);
    if (argc > 1) {
        std::string command = argv[1];
        if (command == "label") {
            std::string fen;
            while (std::getline(std::cin, fen)) {
                aegis::Board board;
                std::string error;
                if (!aegis::Board::from_fen(fen, board, error)) { std::cout << "invalid\n"; continue; }
                std::cout << aegis::evaluate_base(board) << '\t' << aegis::evaluate_classic(board) << '\t' << (aegis::network_loaded() ? aegis::network_evaluate(board) : 0) << '\n';
            }
            return 0;
        }
        if (command == "selftest" || command == "--selftest") return aegis::selftest() ? 0 : 1;
        if (command == "bench" || command == "--bench") {
            int depth = 9;
            if (argc > 2 && (!aegis::parse_number(std::string(argv[2]), depth) || depth < 1 || depth > 20)) return 1;
            aegis::benchmark(depth);
            return 0;
        }
        aegis::output("Usage: aegis [selftest | bench [depth]]");
        return 1;
    }
    aegis::run_uci(networkError);
}
