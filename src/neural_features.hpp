#pragma once

#include "board.hpp"

namespace aegis {

constexpr int NeuralPieceFeatures = 3840;
constexpr int NNUEFeatures = 4352;
constexpr int NeuralFeatureSlots = 128;
constexpr int NNUEBuckets = 4;
constexpr int CorpusWidth = 128;
using PawnPatterns = std::array<Bitboard, 8>;
using FeatureVector = std::array<std::uint16_t, NeuralFeatureSlots>;

int neural_configuration(const Board& board, Color perspective);
int neural_piece_feature(int square, int p, Color perspective, int config);
int neural_bucket_feature(int feature, int config);
int neural_pawn_feature(int square, Color owner, int pattern, Color perspective, int config);
int neural_output_bucket(const Board& board);
PawnPatterns neural_pawn_patterns(const Board& board);
FeatureVector neural_features(const Board& board, Color perspective, const PawnPatterns& pawnPatterns);

}
