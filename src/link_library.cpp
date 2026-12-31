#include "nnue.hpp"

#include <cstring>

#ifdef _WIN32
#define AEGIS_EXPORT extern "C" __declspec(dllexport)
#else
#define AEGIS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

AEGIS_EXPORT int aegis_links_width() { return 128; }

AEGIS_EXPORT void aegis_links(const unsigned char* records, long long size, unsigned char* output) {
    using namespace aegis;
    if (!records || !output || size <= 0) return;
    for (long long i = 0; i < size; ++i, records += 32, output += 128) {
        std::memset(output, 0, 128);
        Bitboard occupied;
        std::memcpy(&occupied, records, 8);
        if (count(occupied) > 32) continue;
        Board board;
        PieceLinks links;
        const Bitboard pieces = occupied;
        bool valid = true;
        board.pieces = {};
        board.colors = {};
        for (int index = 0; occupied; ++index) {
            int square = pop_lsb(occupied), code = (records[8 + index / 2] >> (index % 2 * 4)) & 15;
            if ((code & 7) >= 6) { valid = false; break; }
            const int piece = (code >> 3) * 6 + (code & 7);
            board.pieces[piece] |= bit(square);
            board.colors[code >> 3] |= bit(square);
            board.squares[std::size_t(square)] = std::uint8_t(piece);
        }
        if (!valid) continue;
        piece_links(board, links);
        int index = 0;
        for (Bitboard b = pieces; b; ++index) {
            int square = pop_lsb(b);
            std::uint32_t targets = 0;
            for (Bitboard t = links.targets[std::size_t(square)]; t;) targets |= 1u << count(pieces & (bit(pop_lsb(t)) - 1));
            std::memcpy(output + index * 4, &targets, 4);
        }
    }
}
