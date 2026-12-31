#include "commands.hpp"
#include "nnue.hpp"
#include "search.hpp"

int main(int argc, char** argv) {
    aegis::init_endgames();
    std::string networkError;
    aegis::initialize_network(networkError);
    if (argc > 1) {
        std::string command = argv[1];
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
