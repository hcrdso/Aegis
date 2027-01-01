#include "nnue.hpp"

#include <cmath>
#include <algorithm>
#include <array>
#include <cstring>
#include <bit>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#define AEGIS_X64 1
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#define AEGIS_AVX2
#else
#define AEGIS_AVX2 __attribute__((target("avx2,fma")))
#endif
#endif

namespace aegis {

namespace {

constexpr int Hidden = NetworkHidden, Half = NetworkHidden / 2;
constexpr int Mixed = NetworkSecond;
static_assert(NetworkSecond % 16 == 0 && NetworkThird == 32);
constexpr float MixedUnit = 1.0f / (float(NetworkMixedScale) * NetworkMixedWeightScale);
constexpr float SumScale = 1.0f / (float(NetworkWeightScale) * float(NetworkInputScale * NetworkInputScale) / 512.0f);

template<class Value>
struct alignas(32) Row {
    std::array<Value, NetworkHidden> values;
    std::array<std::int32_t, NetworkOutputs> square;
};
static_assert(sizeof(Row<std::int8_t>) == NetworkHidden + 32 && sizeof(Row<std::int16_t>) == NetworkHidden * 2 + 32);

struct Payload {
    alignas(64) std::array<Row<std::int16_t>, NetworkInputs> feature;
    alignas(64) std::array<Row<std::int8_t>, NetworkLinks> links;
    alignas(64) std::array<std::int16_t, NetworkHidden> bias;
    alignas(64) std::array<std::array<std::array<std::int8_t, NetworkSecond * 4>, Hidden / 4>, NetworkOutputs> first;
    alignas(64) std::array<std::array<std::int32_t, NetworkSecond>, NetworkOutputs> firstBias;
    alignas(64) std::array<std::array<std::array<std::int16_t, NetworkThird * 2>, Mixed>, NetworkOutputs> second;
    alignas(64) std::array<std::array<float, NetworkThird>, NetworkOutputs> secondBias;
    alignas(64) std::array<std::array<float, NetworkThird>, NetworkOutputs> third;
    alignas(64) std::array<std::array<float, NetworkThird>, NetworkOutputs> thirdSquare;
    alignas(64) std::array<std::array<float, Mixed * 2>, NetworkOutputs> direct;
    alignas(64) std::array<std::array<float, Mixed>, NetworkOutputs> plain;
    alignas(64) std::array<float, 16> thirdBias;
};

struct Header {
    std::array<char, 8> magic;
    std::array<std::uint32_t, 8> shape;
    std::uint64_t checksum;
    std::uint32_t links;
    std::array<std::uint32_t, 3> reserved;
};
static_assert(sizeof(Header) == 64 && sizeof(Header) % alignof(Payload) == 0);
static_assert(alignof(Payload) >= 64);

class MappedFile {
    const std::uint8_t* address = nullptr;
    std::size_t length = 0;

public:
    MappedFile() = default;
    explicit MappedFile(const std::filesystem::path& path) {
#ifdef _WIN32
        HANDLE file = CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ | FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if (file == INVALID_HANDLE_VALUE) return;
        LARGE_INTEGER size;
        if (GetFileSizeEx(file,&size) && size.QuadPart > 0) {
            if (HANDLE mapping = CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr)) {
                address = static_cast<const std::uint8_t*>(MapViewOfFile(mapping,FILE_MAP_READ,0,0,0));
                length = address ? std::size_t(size.QuadPart) : 0;
                CloseHandle(mapping);
            }
        }
        CloseHandle(file);
#else
        int file = open(path.c_str(),O_RDONLY);
        if (file < 0) return;
        struct stat info{};
        if (!fstat(file,&info) && info.st_size > 0) {
            void* result = mmap(nullptr,std::size_t(info.st_size),PROT_READ,MAP_SHARED,file,0);
            if (result != MAP_FAILED) { address = static_cast<const std::uint8_t*>(result); length = std::size_t(info.st_size); }
        }
        close(file);
#endif
    }
    ~MappedFile() {
        if (!address) return;
#ifdef _WIN32
        UnmapViewOfFile(address);
#else
        munmap(const_cast<std::uint8_t*>(address),length);
#endif
    }
    MappedFile(MappedFile&& other) noexcept : address(std::exchange(other.address,nullptr)), length(std::exchange(other.length,0)) {}
    MappedFile& operator=(MappedFile&& other) noexcept { std::swap(address,other.address); std::swap(length,other.length); return *this; }
    const std::uint8_t* data() const { return address; }
    std::size_t size() const { return length; }
};

struct Network {
    MappedFile file;
    const Payload* weights = nullptr;
    std::uint64_t generation = 1;
    bool enabled = true, avx2 = false;
    int mix = 100;
    std::string name;
};

Network net;

constexpr std::array<Bitboard, 64> pawnBand = [] {
    std::array<Bitboard, 64> band{};
    for (int s = 8; s < 56; ++s) for (int t = s + 1; t < 56; ++t) if (s % 8 - t % 8 <= 1 && t % 8 - s % 8 <= 1) band[std::size_t(s)] |= Bitboard(1) << t;
    return band;
}();

constexpr std::array<Bitboard, 64> pawnsBelow = [] {
    std::array<Bitboard, 64> below{};
    for (std::size_t s = 0; s < 64; ++s) for (std::size_t t = 0; t < 64; ++t) if (pawnBand[s] >> t & 1) below[t] |= Bitboard(1) << s;
    return below;
}();

struct LinkTable {
    static constexpr std::array<int, 5> Stride = {4,10,8,8,10};
    static constexpr std::size_t PawnPair = 12;
    // rows 10 and 11 are the pairs of pawns on neighbouring files, own and enemy
    std::array<std::array<Bitboard, 64>, 12> reach{};
    std::array<std::array<std::uint16_t, 64>, 12> base{};
    std::array<std::array<std::uint8_t, 16>, 12> column{};
    std::array<std::uint8_t, 16> stride{};
    std::array<std::array<std::uint8_t, 16>, 2> relative{};
    std::array<std::array<Bitboard, 64>, 16> steps{};

    static bool linked(int kind, int victim) {
        if (kind == Pawn) return victim == Knight || victim == Rook;
        return victim <= Queen && !((kind == Bishop || kind == Rook) && victim == Queen);
    }
    void build() {
        for (int c = 0; c < 2; ++c) for (int p = 0; p < 12; ++p) relative[std::size_t(c)][std::size_t(p)] = std::uint8_t(p % 6 + (p / 6 == c ? 0 : 5));
        relative[White][PawnPair] = relative[Black][PawnPair + 1] = 10;
        relative[White][PawnPair + 1] = relative[Black][PawnPair] = 11;
        for (std::size_t s = 0; s < 64; ++s) for (Color c : {White, Black}) {
            steps[std::size_t(piece(c,Pawn))][s] = tables.pawns[c][s];
            steps[std::size_t(piece(c,Knight))][s] = tables.knights[s];
        }
        int total = 0;
        for (int p = 0; p < 10; ++p) {
            const Color side = p < 5 ? White : Black;
            const int kind = p % 5;
            stride[std::size_t(p)] = std::uint8_t(Stride[std::size_t(kind)]);
            for (int v = 0, next = 0; v < 10; ++v) if (linked(kind,v % 5)) column[std::size_t(p)][std::size_t(v)] = std::uint8_t(next++);
            for (int s = 0; s < 64; ++s) {
                Bitboard b = kind == Pawn ? (rank_of(s) % 7 ? tables.pawns[side][s] : 0) : kind == Knight ? tables.knights[s] :
                    kind == Bishop ? tables.bishop(s,0) : kind == Rook ? tables.rook(s,0) : tables.queen(s,0);
                reach[std::size_t(p)][std::size_t(s)] = b;
                base[std::size_t(p)][std::size_t(s)] = std::uint16_t(total);
                total += count(b) * Stride[std::size_t(kind)];
            }
        }
        for (std::size_t p : {10, 11}) {
            stride[p] = 4;
            reach[p] = pawnBand;
            for (std::size_t v : {10, 11}) column[p][v] = std::uint8_t((p - 10) * 2 + v - 10);
        }
        for (std::size_t s = 0; s < 64; ++s) {
            base[10][s] = base[11][s] = std::uint16_t(total);
            total += count(pawnBand[s]) * 4;
        }
    }
    std::size_t index(unsigned piece, unsigned from, unsigned victim, unsigned to, bool same) const {
        const unsigned swap = 0u - unsigned(same & (from > to)), both = (piece ^ victim) & swap, squares = (from ^ to) & swap;
        piece ^= both; victim ^= both; from ^= squares; to ^= squares;
        return std::size_t(base[piece][from]) + unsigned(count(reach[piece][from] & (bit(int(to)) - 1))) * stride[piece] + column[piece][victim];
    }
};
LinkTable linkTable;

bool cpu_avx2() {
#if defined(_M_X64) && defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    if ((regs[2] & (1 << 12)) == 0 || (regs[2] & (1 << 27)) == 0 || (regs[2] & (1 << 28)) == 0 || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(__x86_64__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

std::uint64_t checksum(const std::uint8_t* data, std::size_t size) {
    constexpr std::uint64_t Prime = 1099511628211ULL, Offset = 14695981039346656037ULL;
    constexpr std::size_t Lanes = 1024;
    std::vector<std::uint64_t> lanes(Lanes), row(Lanes);
    for (std::size_t i = 0; i < Lanes; ++i) lanes[i] = Offset + i * 0x9e3779b97f4a7c15ULL;
    for (std::size_t offset = 0; offset < size; offset += Lanes * 8) {
        std::size_t length = std::min(size - offset,Lanes * 8);
        if (length < Lanes * 8) std::fill(row.begin(),row.end(),0);
        std::memcpy(row.data(),data + offset,length);
        for (std::size_t i = 0; i < Lanes; ++i) lanes[i] = (lanes[i] ^ row[i]) * Prime;
    }
    std::uint64_t hash = Offset;
    for (std::uint64_t lane : lanes) hash = (hash ^ lane) * Prime;
    return hash;
}

std::string readable(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return {text.begin(),text.end()};
}

std::filesystem::path executable_folder() {
#ifdef _WIN32
    std::wstring name(32768,L'\0');
    name.resize(GetModuleFileNameW(nullptr,name.data(),DWORD(name.size())));
    return std::filesystem::path(name).parent_path();
#else
    std::error_code error;
    return std::filesystem::read_symlink("/proc/self/exe",error).parent_path();
#endif
}

std::uint8_t configuration(const Board& board, Color perspective) {
    int square = board.king(perspective) ^ (perspective == Black ? 56 : 0);
    int flip = file_of(square) >= 4 ? 7 : 0;
    square ^= flip;
    return std::uint8_t((rank_of(square) * 4 + file_of(square)) * 2 + (flip ? 1 : 0));
}

int feature_index(int square, int p, Color perspective, int config) {
    int relative = perspective == Black ? (p < 6 ? p + 6 : p - 6) : p;
    return (config >> 1) * 768 + relative * 64 + (square ^ (perspective == Black ? 56 : 0) ^ (config & 1 ? 7 : 0));
}

struct Delta {
    std::array<const Row<std::int16_t>*, 32> added, removed;
    std::array<const Row<std::int8_t>*, 320> gained, lost;
    int adds = 0, removes = 0, gains = 0, losses = 0;
    bool empty() const { return !(adds | removes | gains | losses); }
};

Bitboard different_pieces(const PieceLinks& a, const PieceLinks& b) {
    Bitboard result = 0;
#ifdef AEGIS_X64
    for (int i = 0; i < 64; i += 16) {
        __m128i equal = _mm_cmpeq_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(a.piece.data() + i)),_mm_load_si128(reinterpret_cast<const __m128i*>(b.piece.data() + i)));
        result |= Bitboard(std::uint16_t(~_mm_movemask_epi8(equal))) << i;
    }
#else
    for (int i = 0; i < 64; ++i) if (a.piece[std::size_t(i)] != b.piece[std::size_t(i)]) result |= bit(i);
#endif
    return result;
}

Bitboard different_targets(const PieceLinks& a, const PieceLinks& b, Bitboard changed) {
    Bitboard result = changed;
#ifdef AEGIS_X64
    if (net.avx2) {
        auto wide = [&]() AEGIS_AVX2 {
            const __m256i pieces = _mm256_set1_epi64x(std::int64_t(changed)), zero = _mm256_setzero_si256();
            for (int i = 0; i < 64; i += 4) {
                const __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.targets.data() + i)), y = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.targets.data() + i));
                const __m256i d = _mm256_or_si256(_mm256_xor_si256(x,y),_mm256_and_si256(x,pieces));
                result |= Bitboard(15 & ~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(d,zero)))) << i;
            }
        };
        wide();
        return result;
    }
#endif
    for (std::size_t i = 0; i < 64; ++i) if ((a.targets[i] ^ b.targets[i]) | (a.targets[i] & changed)) result |= bit(int(i));
    return result;
}

constexpr std::array<std::uint8_t, 16> kindOf = {0,1,2,3,4,5,0,1,2,3,4,5,5,5,5,5};

void collect_links(const std::array<std::uint8_t, 64>& pieces, int s, Bitboard targets, LinkChanges::List& list) {
    const unsigned piece = pieces[std::size_t(s)], kind = kindOf[piece];
    while (targets) {
        const int t = pop_lsb(targets);
        const unsigned victim = pieces[std::size_t(t)];
        const bool same = kind == kindOf[victim], pawns = same & (kind == Pawn);
        const unsigned code = LinkTable::PawnPair;
        list.links[std::size_t(list.size++)] = {std::uint8_t(pawns ? code + piece / 6 : piece),std::uint8_t(s),std::uint8_t(pawns ? code + victim / 6 : victim),std::uint8_t(t),same};
    }
}

void link_changes(const PieceLinks& before, const PieceLinks& after, LinkChanges& changes) {
    changes.lost.size = changes.gained.size = 0;
    const Bitboard changed = different_pieces(before,after);
    for (Bitboard b = different_targets(before,after,changed); b;) {
        const int s = pop_lsb(b);
        Bitboard old = before.targets[std::size_t(s)], now = after.targets[std::size_t(s)];
        if (!(changed & bit(s))) {
            const Bitboard kept = old & now & ~changed;
            old &= ~kept;
            now &= ~kept;
        }
        collect_links(before.piece,s,old,changes.lost);
        collect_links(after.piece,s,now,changes.gained);
    }
}

const Row<std::int8_t>* link_row(const Payload& w, const LinkChanges::Link& link, Color perspective, int flip) {
    const auto& relative = linkTable.relative[perspective];
    const Row<std::int8_t>* row = &w.links[linkTable.index(relative[link.piece],unsigned(link.from ^ flip),relative[link.victim],unsigned(link.to ^ flip),link.same)];
    prefetch(row->square.data());
    prefetch(row->values.data());
    prefetch(row->values.data() + 128);
    prefetch(row->values.data() + 256);
    return row;
}

int square_flip(Color perspective, int config) { return (perspective == Black ? 56 : 0) ^ (config & 1 ? 7 : 0); }

void link_delta(const Payload& w, const LinkChanges& changes, Color perspective, int config, Delta& delta) {
    const int flip = square_flip(perspective,config);
    auto collect = [&](const LinkChanges::List& list, auto& rows, int& size) {
        for (int i = 0; i < list.size; ++i) rows[std::size_t(size++)] = link_row(w,list.links[std::size_t(i)],perspective,flip);
    };
    collect(changes.lost,delta.lost,delta.losses);
    collect(changes.gained,delta.gained,delta.gains);
}

void link_deltas(const Payload& w, const LinkChanges& changes, const std::array<std::uint8_t, 2>& config, std::array<Delta, 2>& deltas) {
    const int white = square_flip(White,config[White]), black = square_flip(Black,config[Black]);
    auto collect = [&](const LinkChanges::List& list, auto& whiteRows, auto& blackRows) {
        for (std::size_t i = 0; i < std::size_t(list.size); ++i) {
            whiteRows[i] = link_row(w,list.links[i],White,white);
            blackRows[i] = link_row(w,list.links[i],Black,black);
        }
        return list.size;
    };
    deltas[White].losses = deltas[Black].losses = collect(changes.lost,deltas[White].lost,deltas[Black].lost);
    deltas[White].gains = deltas[Black].gains = collect(changes.gained,deltas[White].gained,deltas[Black].gained);
}

#ifdef AEGIS_X64
AEGIS_AVX2 inline __m256i load(const std::int16_t* p) { return _mm256_load_si256(reinterpret_cast<const __m256i*>(p)); }
AEGIS_AVX2 inline __m256i widen(const std::int8_t* p) { return _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p))); }
AEGIS_AVX2 inline void store(std::int16_t* p, __m256i v) { _mm256_store_si256(reinterpret_cast<__m256i*>(p),v); }

template<int Adds, int Removes>
AEGIS_AVX2 void combine_avx2(std::int16_t* target, const std::int16_t* source, const Delta& delta) {
    constexpr int Lanes = 8, Block = Lanes * 16;
    const int adds = Adds < 0 ? delta.adds : Adds, removes = Removes < 0 ? delta.removes : Removes;
    for (int offset = 0; offset < Hidden; offset += Block) {
        __m256i lanes[Lanes];
        for (int i = 0; i < Lanes; ++i) lanes[i] = load(source + offset + i * 16);
        for (int k = 0; k < adds; ++k) for (int i = 0; i < Lanes; ++i) lanes[i] = _mm256_add_epi16(lanes[i],load(delta.added[k]->values.data() + offset + i * 16));
        for (int k = 0; k < removes; ++k) for (int i = 0; i < Lanes; ++i) lanes[i] = _mm256_sub_epi16(lanes[i],load(delta.removed[k]->values.data() + offset + i * 16));
        for (int k = 0; k < delta.gains; ++k) for (int i = 0; i < Lanes; ++i) lanes[i] = _mm256_add_epi16(lanes[i],widen(delta.gained[k]->values.data() + offset + i * 16));
        for (int k = 0; k < delta.losses; ++k) for (int i = 0; i < Lanes; ++i) lanes[i] = _mm256_sub_epi16(lanes[i],widen(delta.lost[k]->values.data() + offset + i * 16));
        for (int i = 0; i < Lanes; ++i) store(target + offset + i * 16,lanes[i]);
    }
}

AEGIS_AVX2 void apply_avx2(Accumulator& accumulator, const Accumulator& origin, const Delta& delta) {
    auto whole = [](const std::int32_t* p) AEGIS_AVX2 { return _mm256_load_si256(reinterpret_cast<const __m256i*>(p)); };
    __m256i square = whole(origin.square.data());
    for (int k = 0; k < delta.adds; ++k) square = _mm256_add_epi32(square,whole(delta.added[k]->square.data()));
    for (int k = 0; k < delta.removes; ++k) square = _mm256_sub_epi32(square,whole(delta.removed[k]->square.data()));
    for (int k = 0; k < delta.gains; ++k) square = _mm256_add_epi32(square,whole(delta.gained[k]->square.data()));
    for (int k = 0; k < delta.losses; ++k) square = _mm256_sub_epi32(square,whole(delta.lost[k]->square.data()));
    _mm256_store_si256(reinterpret_cast<__m256i*>(accumulator.square.data()),square);
    std::int16_t* target = accumulator.values.data();
    const std::int16_t* source = origin.values.data();
    if (delta.adds == 1 && delta.removes == 1) return combine_avx2<1,1>(target,source,delta);
    if (delta.adds == 1 && delta.removes == 2) return combine_avx2<1,2>(target,source,delta);
    return combine_avx2<-1,-1>(target,source,delta);
}

AEGIS_AVX2 float propagate_avx2(const Payload& w, const std::int16_t* us, const std::int16_t* them, int bucket) {
    alignas(32) std::array<std::uint8_t, Hidden> input;
    std::array<Bitboard, Hidden / 256> active{};
    const __m256i zero = _mm256_setzero_si256(), limit = _mm256_set1_epi16(NetworkInputScale);
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* values = side ? them : us;
        std::uint8_t* output = input.data() + side * Half;
        for (int i = 0; i < Half; i += 32) {
            auto product = [&](int k) AEGIS_AVX2 {
                __m256i a = _mm256_min_epi16(limit,_mm256_max_epi16(zero,load(values + k)));
                __m256i b = _mm256_min_epi16(limit,load(values + Half + k));
                return _mm256_mulhi_epi16(_mm256_slli_epi16(a,7),b);
            };
            __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(product(i),product(i + 16)),0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(output + i),packed);
            const int group = (side * Half + i) / 4;
            active[std::size_t(group / 64)] |= Bitboard(unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(packed,zero))))) << (group % 64);
        }
    }
    constexpr int Sums = NetworkSecond / 8, Mixes = Mixed / 8, Lanes = Mixes + 4;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i sum[Sums];
    for (int k = 0; k < Sums; ++k) sum[k] = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.firstBias[bucket].data() + k * 8));
    const auto& first = w.first[bucket];
    for (int base = 0; base < Hidden / 4; base += 64) for (Bitboard groups = active[std::size_t(base / 64)]; groups;) {
        const int index = base + pop_lsb(groups);
        std::int32_t group;
        std::memcpy(&group,input.data() + index * 4,4);
        const __m256i x = _mm256_set1_epi32(group);
        const __m256i* row = reinterpret_cast<const __m256i*>(first[index].data());
        for (int k = 0; k < Sums; ++k) sum[k] = _mm256_add_epi32(sum[k],_mm256_madd_epi16(_mm256_maddubs_epi16(x,_mm256_load_si256(row + k)),ones));
    }
    const __m256 scale = _mm256_set1_ps(SumScale), one = _mm256_set1_ps(1), none = _mm256_setzero_ps();
    __m256 mixed[Lanes];
    for (int k = 0; k < Sums; ++k) mixed[k] = _mm256_mul_ps(_mm256_cvtepi32_ps(sum[k]),scale);
    for (int k = 0; k < 4; ++k) mixed[Mixes + k] = _mm256_load_ps(w.secondBias[bucket].data() + k * 8);
    alignas(32) std::array<std::int16_t, Mixed * 2> hidden;
    const __m256 precision = _mm256_set1_ps(NetworkMixedScale);
    auto quantize = [&](__m256 a, __m256 b) AEGIS_AVX2 {
        return _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a,precision)),_mm256_cvtps_epi32(_mm256_mul_ps(b,precision))),0xD8);
    };
    for (int i = 0; i < Mixes; i += 2) {
        const __m256 a = mixed[i], b = mixed[i + 1];
        _mm256_store_si256(reinterpret_cast<__m256i*>(hidden.data() + i * 8),quantize(_mm256_min_ps(one,_mm256_mul_ps(a,a)),_mm256_min_ps(one,_mm256_mul_ps(b,b))));
        _mm256_store_si256(reinterpret_cast<__m256i*>(hidden.data() + Mixed + i * 8),quantize(_mm256_min_ps(one,_mm256_max_ps(none,a)),_mm256_min_ps(one,_mm256_max_ps(none,b))));
    }
    __m256i product[4] = {zero,zero,zero,zero};
    for (int i = 0; i < Mixed; ++i) {
        std::int32_t pair;
        std::memcpy(&pair,hidden.data() + i * 2,4);
        const __m256i x = _mm256_set1_epi32(pair);
        const __m256i* row = reinterpret_cast<const __m256i*>(w.second[bucket][i].data());
        for (int k = 0; k < 4; ++k) product[k] = _mm256_add_epi32(product[k],_mm256_madd_epi16(x,_mm256_load_si256(row + k)));
    }
    __m256* sums = mixed + Mixes;
    const __m256 shrink = _mm256_set1_ps(MixedUnit);
    for (int k = 0; k < 4; ++k) sums[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(product[k]),shrink,sums[k]);
    __m256 total = none;
    for (int k = 0; k < 4; ++k) {
        total = _mm256_fmadd_ps(_mm256_min_ps(one,_mm256_max_ps(none,sums[k])),_mm256_load_ps(w.third[bucket].data() + k * 8),total);
        total = _mm256_fmadd_ps(_mm256_min_ps(one,_mm256_mul_ps(sums[k],sums[k])),_mm256_load_ps(w.thirdSquare[bucket].data() + k * 8),total);
    }
    for (int k = 0; k < Mixes; ++k) {
        total = _mm256_fmadd_ps(_mm256_min_ps(one,_mm256_mul_ps(mixed[k],mixed[k])),_mm256_load_ps(w.direct[bucket].data() + k * 8),total);
        total = _mm256_fmadd_ps(_mm256_min_ps(one,_mm256_max_ps(none,mixed[k])),_mm256_load_ps(w.direct[bucket].data() + Mixed + k * 8),total);
        total = _mm256_fmadd_ps(mixed[k],_mm256_load_ps(w.plain[bucket].data() + k * 8),total);
    }
    alignas(32) std::array<float, 8> lanes;
    _mm256_store_ps(lanes.data(),total);
    float result = w.thirdBias[bucket];
    for (float lane : lanes) result += lane;
    return result;
}
#endif

void apply(Accumulator& target, const Accumulator& source, const Delta& delta) {
#ifdef AEGIS_X64
    if (net.avx2) return apply_avx2(target,source,delta);
#endif
    if (&target != &source) target = source;
    auto change = [&](const auto& rows, int size, int sign) {
        for (int k = 0; k < size; ++k) {
            for (std::size_t i = 0; i < Hidden; ++i) target.values[i] = std::int16_t(target.values[i] + sign * rows[std::size_t(k)]->values[i]);
            for (std::size_t i = 0; i < NetworkOutputs; ++i) target.square[i] += sign * rows[std::size_t(k)]->square[i];
        }
    };
    change(delta.added,delta.adds,1);
    change(delta.removed,delta.removes,-1);
    change(delta.gained,delta.gains,1);
    change(delta.lost,delta.losses,-1);
}

float propagate(const Payload& w, const std::array<std::int16_t, Hidden>& us, const std::array<std::int16_t, Hidden>& them, int bucket) {
#ifdef AEGIS_X64
    if (net.avx2) return propagate_avx2(w,us.data(),them.data(),bucket);
#endif
    std::array<std::int32_t, NetworkSecond> sum = w.firstBias[bucket];
    for (int side = 0; side < 2; ++side) for (int i = 0; i < Half; ++i) {
        const auto& values = side ? them : us;
        int x = std::clamp(int(values[i]),0,NetworkInputScale) * std::clamp(int(values[i + Half]),0,NetworkInputScale) >> 9;
        int index = side * Half + i;
        if (x) for (int k = 0; k < NetworkSecond; ++k) sum[k] += x * w.first[bucket][index / 4][k * 4 + index % 4];
    }
    std::array<float, Mixed + NetworkThird> mixed;
    for (int i = 0; i < NetworkSecond; ++i) mixed[i] = float(sum[i]) * SumScale;
    for (int i = 0; i < NetworkThird; ++i) mixed[Mixed + i] = w.secondBias[bucket][i];
    std::array<int, Mixed * 2> hidden;
    for (int i = 0; i < Mixed; ++i) {
        hidden[i] = int(std::lrint(std::min(1.0f,mixed[i] * mixed[i]) * NetworkMixedScale));
        hidden[i + Mixed] = int(std::lrint(std::clamp(mixed[i],0.0f,1.0f) * NetworkMixedScale));
    }
    std::array<int, NetworkThird> product{};
    for (int i = 0; i < Mixed * 2; ++i) for (int k = 0; k < NetworkThird; ++k) product[k] += hidden[i] * w.second[bucket][i / 2][k * 2 + i % 2];
    std::array<float, NetworkThird> values;
    for (int k = 0; k < NetworkThird; ++k) values[k] = mixed[Mixed + k] + float(product[k]) * MixedUnit;
    float result = w.thirdBias[bucket];
    for (int k = 0; k < NetworkThird; ++k) result += std::clamp(values[k],0.0f,1.0f) * w.third[bucket][k] + std::min(1.0f,values[k] * values[k]) * w.thirdSquare[bucket][k];
    for (int i = 0; i < Mixed; ++i) result += std::min(1.0f,mixed[i] * mixed[i]) * w.direct[bucket][i] + std::clamp(mixed[i],0.0f,1.0f) * w.direct[bucket][i + Mixed] + mixed[i] * w.plain[bucket][i];
    return result;
}

}

void piece_links(const Board& board, PieceLinks& links) {
    links.piece = board.squares;
    links.targets = {};
    const Bitboard occupied = board.occupied();
    std::array<Bitboard, 5> kinds;
    for (int k = Pawn; k <= Queen; ++k) kinds[std::size_t(k)] = board.bb(White,PieceType(k)) | board.bb(Black,PieceType(k));
    const Bitboard minor = kinds[Pawn] | kinds[Knight] | kinds[Bishop] | kinds[Rook], major = minor | kinds[Queen];
    auto each = [&](Bitboard pieces, Bitboard victims, auto reach) {
        while (pieces) {
            const int s = pop_lsb(pieces);
            links.targets[std::size_t(s)] = reach(s) & (victims | pieces);
        }
    };
    for (Color c : {White, Black}) for (Bitboard b = board.bb(c,Pawn); b;) {
        const std::size_t s = std::size_t(pop_lsb(b));
        links.targets[s] = (tables.pawns[c][s] & (kinds[Knight] | kinds[Rook])) | (pawnBand[s] & kinds[Pawn]);
    }
    each(kinds[Knight],major & ~kinds[Knight],[](int s) { return tables.knights[s]; });
    each(kinds[Bishop],minor & ~kinds[Bishop],[&](int s) { return tables.bishop(s,occupied); });
    each(kinds[Rook],minor & ~kinds[Rook],[&](int s) { return tables.rook(s,occupied); });
    each(kinds[Queen],major & ~kinds[Queen],[&](int s) { return tables.queen(s,occupied); });
}

namespace {

struct LinkView {
    const Board& board;
    Bitboard occupied;
    std::array<Bitboard, 6> kinds{}, victims{};

    explicit LinkView(const Board& b) : board(b), occupied(b.occupied()) {
        for (int k = Pawn; k <= Queen; ++k) kinds[std::size_t(k)] = b.both(PieceType(k));
        const Bitboard minor = kinds[Pawn] | kinds[Knight] | kinds[Bishop] | kinds[Rook], major = minor | kinds[Queen];
        victims = {kinds[Knight] | kinds[Rook],major,minor,minor,major,0};
    }

    // Empty squares and kings have no links. Pieces of the same kind see each other, so only the lower square keeps the link.
    Bitboard targets(int s) const {
        const std::size_t p = board.squares[std::size_t(s)], k = kindOf[p];
        const Bitboard seen = victims[k] & ~(kinds[k] & (bit(s) - 1));
        if (k == King) return 0;
        if (k >= Bishop) return (k == Bishop ? tables.bishop(s,occupied) : k == Rook ? tables.rook(s,occupied) : tables.queen(s,occupied)) & seen;
        return (linkTable.steps[p][std::size_t(s)] & seen) | (k == Pawn ? pawnBand[std::size_t(s)] & kinds[Pawn] : 0);
    }

    Bitboard watchers(int s) const {
        return (tables.pawns[Black][std::size_t(s)] & board.bb(White,Pawn)) | (tables.pawns[White][std::size_t(s)] & board.bb(Black,Pawn)) |
               (pawnsBelow[std::size_t(s)] & kinds[Pawn]) | (tables.knights[std::size_t(s)] & kinds[Knight]) |
               (tables.bishop(s,occupied) & (kinds[Bishop] | kinds[Queen])) | (tables.rook(s,occupied) & (kinds[Rook] | kinds[Queen]));
    }
};

// what a move changes: every link of the squares it touched, and the links of the pieces that were looking at them
void move_links(const Board& before, const Board& after, const PieceChanges& move, LinkChanges& changes) {
    changes.lost.size = changes.gained.size = 0;
    const LinkView old(before), now(after);
    Bitboard changed = 0, watchers = 0;
    for (int k = 0; k < move.count; ++k) changed |= bit(move.list[std::size_t(k)].square);
    for (Bitboard b = changed; b;) watchers |= old.watchers(pop_lsb(b));
    for (Bitboard b = changed; b;) {
        const int s = pop_lsb(b);
        collect_links(before.squares,s,old.targets(s),changes.lost);
        collect_links(after.squares,s,now.targets(s),changes.gained);
    }
    for (Bitboard b = watchers & ~changed; b;) {
        const int s = pop_lsb(b);
        const Bitboard lost = old.targets(s), gained = now.targets(s), kept = lost & gained & ~changed;
        collect_links(before.squares,s,lost & ~kept,changes.lost);
        collect_links(after.squares,s,gained & ~kept,changes.gained);
    }
}

}

NeuralEvaluator::NeuralEvaluator() : frames(std::make_unique<Frame[]>(MaxPly + 4)), cache(std::make_unique<CacheEntry[]>(2 * 2 * NetworkKingBuckets)), changes(std::make_unique<LinkChanges>()) {}

void NeuralEvaluator::refresh(Frame& frame, Color perspective) {
    const Board& board = *frame.board;
    int config = frame.configuration[perspective];
    CacheEntry& entry = cache[perspective * 2 * NetworkKingBuckets + config];
    if (!entry.valid) {
        entry.values = {net.weights->bias,{}};
        entry.pieces = {};
        entry.links.targets = {};
        entry.links.piece = board.squares;
        entry.valid = true;
    }
    Delta delta;
    auto flush = [&] {
        if (!delta.empty()) apply(entry.values,entry.values,delta);
        delta.adds = delta.removes = delta.gains = delta.losses = 0;
    };
    for (int p = 0; p < 12; ++p) {
        Bitboard added = board.pieces[p] & ~entry.pieces[p], removed = entry.pieces[p] & ~board.pieces[p];
        while (added) {
            if (delta.adds == 32) flush();
            delta.added[delta.adds++] = &net.weights->feature[feature_index(pop_lsb(added),p,perspective,config)];
        }
        while (removed) {
            if (delta.removes == 32) flush();
            delta.removed[delta.removes++] = &net.weights->feature[feature_index(pop_lsb(removed),p,perspective,config)];
        }
    }
    piece_links(board,current);
    link_changes(entry.links,current,*changes);
    link_delta(*net.weights,*changes,perspective,config,delta);
    flush();
    entry.pieces = board.pieces;
    entry.links = current;
    frame.values[perspective] = entry.values;
    frame.computed[perspective] = true;
}

void NeuralEvaluator::prepare(int ply) {
    std::array<int, 2> source;
    for (Color c : {White, Black}) {
        int& s = source[c] = ply;
        while (s > 0 && !frames[s].computed[c] && frames[s - 1].configuration[c] == frames[ply].configuration[c]) --s;
        if (!frames[s].computed[c]) refresh(frames[s],c);
    }
    for (int i = std::min(source[White],source[Black]) + 1; i <= ply; ++i) {
        Frame& frame = frames[i];
        move_links(*frames[i - 1].board,*frame.board,frame.changes,*changes);
        std::array<Delta, 2> deltas;
        for (Color c : {White, Black}) if (i > source[c]) {
            const int config = frame.configuration[c];
            Delta& delta = deltas[c];
            for (int k = 0; k < frame.changes.count; ++k) {
                const auto& change = frame.changes.list[k];
                const Row<std::int16_t>* row = &net.weights->feature[feature_index(change.square,change.piece,c,config)];
                prefetch(row->square.data());
                prefetch(row->values.data());
                prefetch(row->values.data() + 64);
                prefetch(row->values.data() + 128);
                if (change.add) delta.added[delta.adds++] = row;
                else delta.removed[delta.removes++] = row;
            }
            if (i <= source[opposite(c)]) link_delta(*net.weights,*changes,c,config,delta);
        }
        if (i > std::max(source[White],source[Black])) link_deltas(*net.weights,*changes,frame.configuration,deltas);
        for (Color c : {White, Black}) if (i > source[c]) {
            apply(frame.values[c],frames[i - 1].values[c],deltas[c]);
            frame.computed[c] = true;
        }
    }
}

void NeuralEvaluator::start(const Board& board) {
    if (generation != net.generation) {
        for (int i = 0; i < 4 * NetworkKingBuckets; ++i) cache[i].valid = false;
        generation = net.generation;
    }
    push(board,0);
    frames[0].changes.count = 0;
}

void NeuralEvaluator::push(const Board& child, int ply) {
    Frame& frame = frames[ply];
    frame.board = &child;
    frame.changes = child.changes;
    frame.configuration = {configuration(child,White),configuration(child,Black)};
    frame.computed = {};
}

int NeuralEvaluator::evaluate(const Board& board, int ply, int optimism) {
    // null moves reuse the previous feature frame
    if (ply && frames[ply].changes.count == 0) --ply;
    prepare(ply);
    const Frame& frame = frames[ply];
    int bucket = std::clamp((count(board.occupied()) - 1) / 4,0,NetworkOutputs - 1);
    const Accumulator& us = frame.values[board.turn];
    const Accumulator& them = frame.values[opposite(board.turn)];
    const float positional = propagate(*net.weights,us.values,them.values,bucket);
    const float square = float(us.square[std::size_t(bucket)] - them.square[std::size_t(bucket)]) * (0.5f / NetworkSquareScale);
    float material = 0;
    constexpr std::array<float, 5> Worth = {534,781,825,1276,2538};
    for (int k = Pawn; k <= Queen; ++k) material += Worth[std::size_t(k)] * float(count(board.bb(White,PieceType(k)) | board.bb(Black,PieceType(k))));
    const float gap = std::min(30.0f,std::abs(square - positional));
    float value = square + positional;
    value -= value * gap * (380.0f / 18236.0f);
    return int(value * (1.0f + material / 91000.0f) * NetworkScoreScale + float(optimism) * (1.0f + gap * (380.0f / 476.0f)) * (7675.0f / 91000.0f));
}

bool load_network(const std::filesystem::path& path, std::string& error) {
    MappedFile file(path);
    if (!file.data() && path.is_relative()) file = MappedFile(executable_folder() / path);
    if (!file.data()) { error = "Could not open network " + readable(path); return false; }
    Header header{};
    if (file.size() >= sizeof(header)) std::memcpy(&header,file.data(),sizeof(header));
    constexpr std::array<std::uint32_t, 8> Shape = {NetworkInputs,NetworkHidden,NetworkSecond,NetworkThird,NetworkOutputs,NetworkInputScale,NetworkWeightScale,NetworkScoreScale};
    if (file.size() != sizeof(header) + sizeof(Payload) || std::string_view(header.magic.data(),header.magic.size()) != "AEGISN13" || header.shape != Shape || header.links != NetworkLinks) {
        error = "Incompatible network architecture"; return false;
    }
    if (checksum(file.data() + sizeof(header),sizeof(Payload)) != header.checksum) { error = "Invalid network checksum"; return false; }
    const auto* payload = file.data() + sizeof(header);
    if (reinterpret_cast<std::uintptr_t>(payload) % alignof(Payload)) { error = "Misaligned network payload"; return false; }
    net.file = std::move(file);
    net.weights = reinterpret_cast<const Payload*>(payload);
    ++net.generation;
    net.avx2 = cpu_avx2();
    linkTable.build();
    net.name = readable(path.filename());
    return true;
}

bool initialize_network(std::string& error) {
    std::array paths = {executable_folder() / "aegis.nnue", std::filesystem::path("networks/aegis.nnue"), std::filesystem::path("aegis.nnue")};
    std::error_code missing;
    for (const auto& path : paths) if (std::filesystem::exists(path,missing)) return load_network(path,error);
    error = "Network file aegis.nnue is missing";
    return false;
}

bool network_loaded() { return net.weights != nullptr; }
bool network_enabled() { return net.weights && net.enabled && net.mix > 0; }
void set_network_enabled(bool enabled) { net.enabled = enabled; }
void set_network_mix(int percentage) { net.mix = std::clamp(percentage,0,100); }
int network_mix() { return net.mix; }
std::string network_name() { return net.name; }

int network_evaluate(const Board& board) {
    if (!network_loaded()) return 0;
    thread_local NeuralEvaluator neural;
    neural.start(board);
    return neural.evaluate(board,0);
}

}
