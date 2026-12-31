#include "search.hpp"

#include <algorithm>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace aegis {

namespace {

std::uint64_t pack(TTData e) {
    int evaluation = e.evaluation > -8192 && e.evaluation < 8192 ? e.evaluation : NoEvaluation;
    return std::uint64_t(e.move) | (std::uint64_t(std::uint16_t(e.score)) << 16) |
           (std::uint64_t(std::clamp(e.depth, 0, 255)) << 32) | (std::uint64_t(e.bound) << 40) |
           (std::uint64_t(e.generation & 127) << 42) | (std::uint64_t(e.pv) << 49) | (std::uint64_t(evaluation & 16383) << 50);
}

TTData unpack(std::uint64_t v) {
    int evaluation = int(v >> 50);
    if (evaluation & 8192) evaluation -= 16384;
    return {Move(v), std::int16_t(v >> 16), int((v >> 32) & 255), int((v >> 42) & 127), Bound((v >> 40) & 3), evaluation, ((v >> 49) & 1) != 0};
}

}

TranspositionTable::TranspositionTable(std::size_t megabytes) {
    size_ = std::max<std::size_t>(1, megabytes * 1024 * 1024 / sizeof(Bucket));
    buckets_ = std::make_unique<Bucket[]>(size_);
}

TranspositionTable::Bucket& TranspositionTable::bucket(std::uint64_t key) const {
#if defined(_MSC_VER) && defined(_M_X64)
    return buckets_[__umulh(key, size_)];
#elif defined(__SIZEOF_INT128__)
    __extension__ using Wide = unsigned __int128;
    return buckets_[std::size_t((Wide(key) * size_) >> 64)];
#else
    return buckets_[key % size_];
#endif
}

void TranspositionTable::clear() {
    for (std::size_t i = 0; i < size_; ++i) for (auto& entry : buckets_[i].entries) {
        entry.data.store(0, std::memory_order_relaxed);
        entry.key.store(0, std::memory_order_relaxed);
    }
    generation_.store(0, std::memory_order_relaxed);
}

void TranspositionTable::prefetch(std::uint64_t key) const {
    aegis::prefetch(&bucket(key));
}

void TranspositionTable::new_search() { generation_.fetch_add(1, std::memory_order_relaxed); }

TTData TranspositionTable::probe(std::uint64_t key) const {
    for (const auto& entry : bucket(key).entries) {
        auto data = entry.data.load(std::memory_order_relaxed);
        if (data && (entry.key.load(std::memory_order_relaxed) ^ data) == key) return unpack(data);
    }
    return {};
}

void TranspositionTable::store(std::uint64_t key, Move move, int score, int depth, Bound bound, int evaluation, bool pv) {
    auto& entries = bucket(key).entries;
    int generation = int(generation_.load(std::memory_order_relaxed) & 127);
    Entry* target = &entries[0];
    int weakest = 100000;
    for (auto& entry : entries) {
        auto data = entry.data.load(std::memory_order_relaxed);
        TTData old = unpack(data);
        if (!data) { target = &entry; break; }
        if ((entry.key.load(std::memory_order_relaxed) ^ data) == key) {
            if (!move) move = old.move;
            if (bound != Exact && depth + 4 + 2 * pv <= old.depth && old.generation == generation) {
                const bool settled = old.depth >= 5 && old.bound != Exact && std::abs(old.score) >= 10000;
                if (move != old.move || settled) {
                    old.move = move;
                    old.depth -= settled;
                    data = pack(old);
                    entry.data.store(data, std::memory_order_relaxed);
                    entry.key.store(key ^ data, std::memory_order_relaxed);
                }
                return;
            }
            if (evaluation == NoEvaluation) evaluation = old.evaluation;
            target = &entry;
            break;
        }
        int age = (generation - old.generation) & 127;
        int quality = old.depth + (old.bound == Exact ? 3 : 0) - (old.bound == NoBound ? 4 : 0) - age * 8;
        if (quality < weakest) { target = &entry; weakest = quality; }
    }
    auto data = pack({move, score, depth, generation, bound, evaluation, pv});
    target->data.store(data, std::memory_order_relaxed);
    target->key.store(key ^ data, std::memory_order_relaxed);
}

void TranspositionTable::weaken(std::uint64_t key) {
    for (auto& entry : bucket(key).entries) {
        auto data = entry.data.load(std::memory_order_relaxed);
        if (!data || (entry.key.load(std::memory_order_relaxed) ^ data) != key) continue;
        TTData old = unpack(data);
        --old.depth;
        data = pack(old);
        entry.data.store(data, std::memory_order_relaxed);
        entry.key.store(key ^ data, std::memory_order_relaxed);
        return;
    }
}

int TranspositionTable::hashfull() const {
    int filled = 0;
    auto sample = std::min<std::size_t>(size_, 250);
    int generation = int(generation_.load(std::memory_order_relaxed) & 127);
    for (std::size_t i = 0; i < sample; ++i) for (const auto& entry : buckets_[i].entries) {
        TTData e = unpack(entry.data.load(std::memory_order_relaxed));
        if (e.bound != NoBound && e.generation == generation) ++filled;
    }
    return int(filled * 1000 / (sample * 4));
}

}
