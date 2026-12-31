#include "neural_features.hpp"

#include <algorithm>

namespace aegis {

namespace {

constexpr Bitboard NotA = 0xfefefefefefefefeULL;
constexpr Bitboard NotH = 0x7f7f7f7f7f7f7f7fULL;

Bitboard pawn_attacks(Color c, Bitboard b) {
    return c == White ? ((b & NotA) << 7) | ((b & NotH) << 9) : ((b & NotA) >> 9) | ((b & NotH) >> 7);
}

int oriented_square(int square, Color c, int config) { return square ^ (c == Black ? 56 : 0) ^ (config & 1 ? 7 : 0); }

}

int neural_configuration(const Board& board, Color perspective) {
    int square = board.king(perspective) ^ (perspective == Black ? 56 : 0);
    int mirror = file_of(square) >= 4 ? 1 : 0;
    if (mirror) square ^= 7;
    int rank = rank_of(square);
    int bucket = rank == 0 ? (file_of(square) < 2 ? 0 : 1) : rank <= 2 ? 2 : 3;
    return bucket * 2 + mirror;
}

int neural_piece_feature(int square, int p, Color perspective, int config) {
    int relativePiece = perspective == Black ? (p < 6 ? p + 6 : p - 6) : p;
    return relativePiece * 64 + oriented_square(square, perspective, config);
}

int neural_bucket_feature(int feature, int config) { return 768 + (config / 2) * 768 + feature; }

int neural_pawn_feature(int square, Color owner, int pattern, Color perspective, int config) {
    return NeuralPieceFeatures + ((owner == perspective ? 0 : 4) + pattern) * 64 + oriented_square(square, perspective, config);
}

int neural_output_bucket(const Board& board) { return std::clamp((count(board.occupied()) - 1) / 8, 0, NNUEBuckets - 1); }

PawnPatterns neural_pawn_patterns(const Board& board) {
    PawnPatterns patterns{};
    for (Color color : {White, Black}) {
        Bitboard own = board.bb(color, Pawn), enemy = board.bb(opposite(color), Pawn);
        int offset = int(color) * 4;
        patterns[offset] = own & pawn_attacks(color, own);
        patterns[offset + 1] = own & (((own & NotH) << 1) | ((own & NotA) >> 1));
        patterns[offset + 2] = own & (color == White ? enemy >> 8 : enemy << 8);
        patterns[offset + 3] = own & pawn_attacks(opposite(color), enemy);
    }
    return patterns;
}

FeatureVector neural_features(const Board& board, Color perspective, const PawnPatterns& pawnPatterns) {
    FeatureVector result;
    result.fill(NNUEFeatures);
    int config = neural_configuration(board, perspective), size = 0;
    for (int p = 0; p < 12; ++p) {
        Bitboard pieces = board.pieces[p];
        while (pieces) {
            int feature = neural_piece_feature(pop_lsb(pieces), p, perspective, config);
            result[size++] = std::uint16_t(feature);
            result[size++] = std::uint16_t(neural_bucket_feature(feature, config));
        }
    }
    for (int i = 0; i < 8; ++i) {
        Bitboard pawns = pawnPatterns[i];
        while (pawns) result[size++] = std::uint16_t(neural_pawn_feature(pop_lsb(pawns), Color(i / 4), i % 4, perspective, config));
    }
    return result;
}

}
