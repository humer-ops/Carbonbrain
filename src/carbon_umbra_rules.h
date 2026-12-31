#pragma once
// =============================================================================
// CarbonUmbra — Pure C++17 / CUDA 11x11 Blocked 8-Queens ("Umbra") Game Engine
// 100% Original | 0% Python | 128-bit Bitboard | Exact D4 Symmetry
//
// Exact Rules (verified 121/121 squares against @cirnosad Umbra screenshot):
//   - Board: 11x11 (121 squares, A1..K11, center F6 = cell 60 = (5,5)).
//   - Every stone casts 8-directional chess-queen rays that STOP at any piece
//     (friendly or enemy), casting a shadow ("Umbra") behind the blocker.
//   - Placement Legality: On your turn, place one stone of your color on any
//     empty square NOT seen by any of your OWN queens.
//       * Bright Legal = not seen by self AND seen by enemy (exclusive to you;
//                        cuts an enemy ray & casts a shadow/Umbra!)
//       * Dark Legal   = not seen by self AND not seen by enemy (shared dark square)
//   - Supports configurable WinMode (default LAST_MOVE; also MOST_STONES and
//     CENTER_OR_LAST) so Day 1 official rule tweaks flip with a single CLI flag.
// =============================================================================
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace umbra {

static constexpr int N = 11;
static constexpr int CELLS = N * N; // 121
static constexpr int CENTER_CELL = 5 * N + 5; // F6 = 60
static constexpr int PASS_MOVE = CELLS;

enum class WinMode : int {
    LAST_MOVE = 0,       // Normal-play blocking: no legal move -> immediate loss (0 draws!)
    MOST_STONES = 1,     // Pass when stuck; game ends when both pass; more stones wins (F6 tiebreak)
    CENTER_OR_LAST = 2   // Placing on F6 wins immediately, else last legal move wins
};

struct Bit121 {
    uint64_t lo = 0, hi = 0; // lo: bits 0..63, hi: bits 64..120 (57 bits)

    static constexpr uint64_t HI_MASK = (1ULL << (CELLS - 64)) - 1ULL;

    inline bool get(int sq) const {
        return (sq < 64) ? ((lo >> sq) & 1ULL) : ((hi >> (sq - 64)) & 1ULL);
    }
    inline void set(int sq) {
        if (sq < 64) lo |= (1ULL << sq);
        else         hi |= (1ULL << (sq - 64));
    }
    inline void clear(int sq) {
        if (sq < 64) lo &= ~(1ULL << sq);
        else         hi &= ~(1ULL << (sq - 64));
    }
    inline bool empty() const { return (lo | hi) == 0ULL; }
    inline int popcount() const { return __builtin_popcountll(lo) + __builtin_popcountll(hi); }

    inline Bit121 operator|(const Bit121& o) const { return {lo | o.lo, hi | o.hi}; }
    inline Bit121 operator&(const Bit121& o) const { return {lo & o.lo, hi & o.hi}; }
    inline Bit121 operator~() const { return {~lo, (~hi) & HI_MASK}; }
    inline Bit121 andnot(const Bit121& o) const { return {lo & ~o.lo, (hi & ~o.hi) & HI_MASK}; }

    template <typename Fn>
    inline void for_each_bit(Fn&& fn) const {
        uint64_t x = lo;
        while (x) {
            int b = __builtin_ctzll(x);
            fn(b);
            x &= x - 1ULL;
        }
        uint64_t y = hi;
        while (y) {
            int b = __builtin_ctzll(y);
            fn(64 + b);
            y &= y - 1ULL;
        }
    }
};

// Precomputed 8-directional ray step lists for every cell 0..120
struct RayTable {
    int8_t ray_len[CELLS][8];
    int8_t ray_sq[CELLS][8][10]; // max ray length on 11x11 is 10
    uint64_t zob[2][CELLS];
    uint64_t zob_side;
    uint8_t d4_map[8][CELLS];    // 8 dihedral symmetries of 11x11 square

    RayTable() {
        static const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
        static const int dy[8] = {-1,-1,-1,  0, 0,  1, 1, 1};
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                int s = y * N + x;
                for (int d = 0; d < 8; ++d) {
                    int len = 0;
                    int cx = x + dx[d], cy = y + dy[d];
                    while (cx >= 0 && cx < N && cy >= 0 && cy < N) {
                        ray_sq[s][d][len++] = (int8_t)(cy * N + cx);
                        cx += dx[d];
                        cy += dy[d];
                    }
                    ray_len[s][d] = (int8_t)len;
                }
                // 8 D4 symmetries
                for (int sym = 0; sym < 8; ++sym) {
                    int rx = x, ry = y;
                    if (sym & 4) std::swap(rx, ry);
                    int rot = sym & 3;
                    for (int r = 0; r < rot; ++r) {
                        int nx = N - 1 - ry;
                        int ny = rx;
                        rx = nx; ry = ny;
                    }
                    d4_map[sym][s] = (uint8_t)(ry * N + rx);
                }
            }
        }
        // Deterministic SplitMix64 Zobrist keys
        uint64_t z = 0x9E3779B97F4A7C15ULL;
        auto nxt = [&]() -> uint64_t {
            z += 0x9E3779B97F4A7C15ULL;
            uint64_t v = z;
            v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
            v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
            return v ^ (v >> 31);
        };
        for (int c = 0; c < 2; ++c)
            for (int s = 0; s < CELLS; ++s)
                zob[c][s] = nxt();
        zob_side = nxt();
    }
};

inline const RayTable& rays() {
    static const RayTable rt;
    return rt;
}

// Compute all empty squares visible along queen rays from `pieces` stopped by `occ`
inline Bit121 compute_visibility(const Bit121& pieces, const Bit121& occ) {
    const auto& rt = rays();
    Bit121 vis;
    pieces.for_each_bit([&](int s) {
        for (int d = 0; d < 8; ++d) {
            int len = rt.ray_len[s][d];
            const int8_t* sqs = rt.ray_sq[s][d];
            for (int k = 0; k < len; ++k) {
                int t = sqs[k];
                if (occ.get(t)) break; // Blocked! Casts an Umbra behind t!
                vis.set(t);
            }
        }
    });
    return vis;
}

// Count ray-blocked pairs of same color (must always be 0 under Umbra rules!)
inline int count_self_attacks(const Bit121& pieces, const Bit121& occ) {
    const auto& rt = rays();
    int hits = 0;
    pieces.for_each_bit([&](int s) {
        for (int d = 0; d < 8; ++d) {
            int len = rt.ray_len[s][d];
            const int8_t* sqs = rt.ray_sq[s][d];
            for (int k = 0; k < len; ++k) {
                int t = sqs[k];
                if (occ.get(t)) {
                    if (pieces.get(t)) hits++;
                    break;
                }
            }
        }
    });
    return hits;
}

// Color convention: 0 = White (moves first), 1 = Black
struct UmbraState {
    Bit121 stones[2];    // stones[0]=White, stones[1]=Black
    Bit121 vis[2];       // cached queen visibility (empty squares seen by each color)
    int side = 0;        // 0=White, 1=Black
    int last_move = -1;
    int ply = 0;
    int consec_pass = 0;
    uint64_t hash = 0;
    WinMode mode = WinMode::LAST_MOVE;

    inline Bit121 occ() const { return stones[0] | stones[1]; }

    inline void recompute_vis() {
        Bit121 o = occ();
        vis[0] = compute_visibility(stones[0], o);
        vis[1] = compute_visibility(stones[1], o);
    }

    inline Bit121 legal_mask(int c) const {
        Bit121 empty = ~occ();
        return empty.andnot(vis[c]);
    }

    inline Bit121 bright_mask(int c) const {
        return legal_mask(c) & vis[1 - c];
    }

    inline Bit121 dark_mask(int c) const {
        return legal_mask(c).andnot(vis[1 - c]);
    }

    inline bool is_legal(int sq) const {
        if (sq < 0 || sq >= CELLS) return false;
        return legal_mask(side).get(sq);
    }

    inline int get_legal_moves(int* out_moves) const {
        int n = 0;
        legal_mask(side).for_each_bit([&](int s) { out_moves[n++] = s; });
        return n;
    }

    // Returns: -1 = ongoing, 0 = White wins, 1 = Black wins
    inline int winner() const {
        if (mode == WinMode::CENTER_OR_LAST) {
            if (stones[0].get(CENTER_CELL)) return 0;
            if (stones[1].get(CENTER_CELL)) return 1;
        }
        Bit121 lm = legal_mask(side);
        if (!lm.empty()) return -1;
        if (mode == WinMode::LAST_MOVE || mode == WinMode::CENTER_OR_LAST) {
            return 1 - side; // Current player cannot move -> opponent wins!
        }
        // WinMode::MOST_STONES: check if opponent also has no moves
        if (!legal_mask(1 - side).empty() && consec_pass < 2) return -1;
        int w_cnt = stones[0].popcount();
        int b_cnt = stones[1].popcount();
        if (w_cnt != b_cnt) return (w_cnt > b_cnt) ? 0 : 1;
        // Tiebreak: center control, else second player (komi)
        if (stones[0].get(CENTER_CELL)) return 0;
        if (stones[1].get(CENTER_CELL)) return 1;
        return 1;
    }

    inline bool is_terminal() const { return winner() >= 0; }

    inline void play(int sq) {
        const auto& rt = rays();
        if (sq == PASS_MOVE) {
            consec_pass++;
            last_move = -1;
        } else {
            stones[side].set(sq);
            hash ^= rt.zob[side][sq];
            consec_pass = 0;
            last_move = sq;
        }
        side ^= 1;
        hash ^= rt.zob_side;
        ply++;
        recompute_vis();
    }

    inline void set_stone_raw(int c, int sq) {
        stones[c].set(sq);
        hash ^= rays().zob[c][sq];
    }

    static inline int parse_coord(const std::string& s) {
        if (s.size() < 2) return -1;
        char col = (char)std::toupper((unsigned char)s[0]);
        if (col < 'A' || col >= 'A' + N) return -1;
        int row = std::atoi(s.c_str() + 1) - 1;
        if (row < 0 || row >= N) return -1;
        return row * N + (col - 'A');
    }

    static inline std::string format_coord(int sq) {
        if (sq < 0 || sq >= CELLS) return "pass";
        char buf[8];
        std::snprintf(buf, sizeof(buf), "%c%d", 'A' + (sq % N), (sq / N) + 1);
        return buf;
    }

    // Extract 10 spatial input planes [10 x 121] from side-to-move perspective!
    //   0: my stones
    //   1: enemy stones
    //   2: my legal moves (bright + dark)
    //   3: my bright legal moves (seen by enemy -> cuts enemy ray / casts Umbra!)
    //   4: my dark legal moves (unseen by both -> shared dark squares!)
    //   5: enemy legal moves
    //   6: my visibility rays
    //   7: enemy visibility rays
    //   8: last move one-hot
    //   9: center F6 + radial distance field
    inline void extract_planes(float* out10x121) const {
        int me = side, op = 1 - side;
        Bit121 my_leg = legal_mask(me);
        Bit121 my_bri = bright_mask(me);
        Bit121 my_drk = dark_mask(me);
        Bit121 op_leg = legal_mask(op);

        std::memset(out10x121, 0, sizeof(float) * 10 * CELLS);
        stones[me].for_each_bit([&](int s) { out10x121[0 * CELLS + s] = 1.0f; });
        stones[op].for_each_bit([&](int s) { out10x121[1 * CELLS + s] = 1.0f; });
        my_leg.for_each_bit([&](int s)     { out10x121[2 * CELLS + s] = 1.0f; });
        my_bri.for_each_bit([&](int s)     { out10x121[3 * CELLS + s] = 1.0f; });
        my_drk.for_each_bit([&](int s)     { out10x121[4 * CELLS + s] = 1.0f; });
        op_leg.for_each_bit([&](int s)     { out10x121[5 * CELLS + s] = 1.0f; });
        vis[me].for_each_bit([&](int s)    { out10x121[6 * CELLS + s] = 1.0f; });
        vis[op].for_each_bit([&](int s)    { out10x121[7 * CELLS + s] = 1.0f; });
        if (last_move >= 0 && last_move < CELLS) out10x121[8 * CELLS + last_move] = 1.0f;
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                float dx = (float)(x - 5) / 5.0f;
                float dy = (float)(y - 5) / 5.0f;
                out10x121[9 * CELLS + y * N + x] = 1.0f - 0.5f * (dx * dx + dy * dy);
            }
        }
    }
};

} // namespace umbra
