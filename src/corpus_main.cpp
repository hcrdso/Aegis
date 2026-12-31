#include "corpus.hpp"
#include "commands.hpp"

#include <iostream>

int main(int argc, char** argv) {
    std::uint64_t limit = 0;
    int shards = 0;
    if (argc != 5 || !aegis::parse_number(argv[3], limit) || !aegis::parse_number(argv[4], shards) || !limit || shards < 1 || shards > 64) {
        std::cerr << "usage: aegis-corpus <games.pgn> <output folder> <positions> <shards>\n";
        return 1;
    }
    return aegis::build_corpus(argv[1], argv[2], limit, shards);
}
