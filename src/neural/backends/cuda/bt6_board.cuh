/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

// The board of a BT6 network's position: the attack graph and the values that
// the pair and edge streams have for a pair of squares.
#pragma once

#include <cstdint>

#include "cuda_common.h"
// It needs copyAs() of winograd_helper.inc, which has to be included before.

namespace lczero {
namespace NS_BACKEND {

// ---------------------------------------------------------------------------
// Attack graph and static pair stream (NETWORK_ATTENTIONBODY_V2).
//
// The attack graph E [kAttackGraphChannels, 64, 64] holds binary channels over
// square pairs (i, j), computed from the piece planes of the position and of
// the position before it. It is stored as one uint64 per (position, i, j):
// bit c < 17 is base channel c at (i, j), bit 17 + c is base channel c at
// (j, i) (the "_T" channels). The base channels, in the order of
// NetworkFormat.attention_body.edge_channel: attacks_stm, attacks_opp,
// defends_stm, defends_opp, xray_stm, xray_opp, pinray_stm, pinray_opp,
// kingring1_opp, kingring1_own, kingring2_opp, kingring2_own, blockescape,
// gained_stm, gained_opp, lost_stm, lost_opp.

namespace {
__device__ __forceinline__ uint64_t SquareBit(int r, int c) {
  return (r >= 0 && r < 8 && c >= 0 && c < 8) ? (1ull << (8 * r + c)) : 0ull;
}

__device__ uint64_t KnightAttacks(int s) {
  const int r = s >> 3, c = s & 7;
  return SquareBit(r + 1, c + 2) | SquareBit(r + 2, c + 1) |
         SquareBit(r - 1, c + 2) | SquareBit(r - 2, c + 1) |
         SquareBit(r + 1, c - 2) | SquareBit(r + 2, c - 1) |
         SquareBit(r - 1, c - 2) | SquareBit(r - 2, c - 1);
}

__device__ uint64_t KingAttacks(int s) {
  const int r = s >> 3, c = s & 7;
  return SquareBit(r + 1, c) | SquareBit(r - 1, c) | SquareBit(r, c + 1) |
         SquareBit(r, c - 1) | SquareBit(r + 1, c + 1) |
         SquareBit(r + 1, c - 1) | SquareBit(r - 1, c + 1) |
         SquareBit(r - 1, c - 1);
}

// The squares at king distance exactly 2 from s.
__device__ uint64_t KingRing2(int s) {
  const int r = s >> 3, c = s & 7;
  uint64_t m = 0;
  for (int dr = -2; dr <= 2; ++dr) {
    for (int dc = -2; dc <= 2; ++dc) {
      if (max(abs(dr), abs(dc)) == 2) m |= SquareBit(r + dr, c + dc);
    }
  }
  return m;
}

// The directions are those of (rank, file) = (1, 1), (1, -1), (-1, 1), (-1, -1),
// (1, 0), (-1, 0), (0, 1), (0, -1); kOppositeDir[d] points back.
__constant__ int kOppositeDir[8] = {3, 2, 1, 0, 5, 4, 7, 6};

// The squares from s to the edge of the board.
__device__ __forceinline__ uint64_t Ray(int s, int d) {
  const int c = s & 7;
  constexpr uint64_t kFile = 0x0101010101010101ull;
  const uint64_t right = kFile * (0xfeu << c & 0xffu);
  const uint64_t left = kFile * ((1u << c) - 1);
  switch (d) {
    case 0:
      return 0x8040201008040200ull << s & right;
    case 1:
      return 0x0002040810204080ull << s & left;
    case 2:
      return 0x0102040810204000ull >> (63 - s) & right;
    case 3:
      return 0x0040201008040201ull >> (63 - s) & left;
    case 4:
      return 0x0101010101010100ull << s;
    case 5:
      return 0x0080808080808080ull >> (63 - s);
    case 6:
      return (0xfeull << c & 0xffull) << (s & 56);
    default:
      return ((1ull << c) - 1) << (s & 56);
  }
}

struct SquareRays {
  uint64_t reach[8];  // up to and including the first occupied square
  uint64_t xray[8];   // beyond it, up to and including the second
  uint64_t first[8];  // the first occupied square (or 0)
};

__device__ __forceinline__ void ComputeSquareRays(int s, uint64_t occ,
                                                  SquareRays& out) {
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    const uint64_t ray = Ray(s, d);
    const uint64_t blockers = ray & occ;
    uint64_t first, second, reach, xray;
    if (d == 0 || d == 1 || d == 4 || d == 6) {
      // To higher squares: the lowest bit is the nearest. Without one the masks
      // are all ones.
      first = blockers & (0 - blockers);
      reach = ray & ((first << 1) - 1);
      const uint64_t rest = blockers ^ first;
      second = rest & (0 - rest);
      xray = ray & ~reach & ((second << 1) - 1);
    } else {
      first = blockers ? 1ull << (63 - __clzll(blockers)) : 0;
      reach = first ? ray & (0 - first) : ray;
      const uint64_t rest = blockers ^ first;
      second = rest ? 1ull << (63 - __clzll(rest)) : 0;
      xray = ray & ~reach & (second ? 0 - second : ~0ull);
    }
    out.reach[d] = reach;
    out.xray[d] = xray;
    out.first[d] = first;
  }
}

// The squares attacked from s by the side whose pieces are the six planes
// m[base .. base + 5] (pawn, knight, bishop, rook, queen, king).
__device__ uint64_t SideAttacksFrom(int s, const uint64_t* m, int base,
                                    bool us, uint64_t diag, uint64_t orth) {
  const uint64_t b = 1ull << s;
  const int r = s >> 3, c = s & 7;
  uint64_t a = 0;
  if (m[base + 0] & b) {
    a |= us ? (SquareBit(r + 1, c - 1) | SquareBit(r + 1, c + 1))
            : (SquareBit(r - 1, c - 1) | SquareBit(r - 1, c + 1));
  }
  if (m[base + 1] & b) a |= KnightAttacks(s);
  if (m[base + 5] & b) a |= KingAttacks(s);
  if ((m[base + 2] | m[base + 4]) & b) a |= diag;
  if ((m[base + 3] | m[base + 4]) & b) a |= orth;
  return a;
}
}  // namespace

// The attack graph's base channels of one square i: own[c] has the squares j
// with channel c at (i, j). m: planes 0 to 11 are the position's pieces and 13
// to 24 those of the position before it.
constexpr int kAttackGraphBase = 17;
constexpr int kAttackGraphPlanes = 25;
__device__ __forceinline__ void AttackGraphRows(
    int i, const uint64_t (&m)[kAttackGraphPlanes],
    uint64_t (&own)[kAttackGraphBase]) {
  const uint64_t bi = 1ull << i;

  // The position (planes 0-11).
  uint64_t occ_us = 0, occ_them = 0;
  for (int k = 0; k < 6; ++k) occ_us |= m[k];
  for (int k = 6; k < 12; ++k) occ_them |= m[k];
  const uint64_t occ = occ_us | occ_them;
  SquareRays ry;
  ComputeSquareRays(i, occ, ry);
  const uint64_t diag = ry.reach[0] | ry.reach[1] | ry.reach[2] | ry.reach[3];
  const uint64_t orth = ry.reach[4] | ry.reach[5] | ry.reach[6] | ry.reach[7];
  const uint64_t xdiag = ry.xray[0] | ry.xray[1] | ry.xray[2] | ry.xray[3];
  const uint64_t xorth = ry.xray[4] | ry.xray[5] | ry.xray[6] | ry.xray[7];
  const uint64_t a_stm = SideAttacksFrom(i, m, 0, true, diag, orth);
  const uint64_t a_opp = SideAttacksFrom(i, m, 6, false, diag, orth);
  uint64_t x_stm = 0, x_opp = 0;
  if ((m[2] | m[4]) & bi) x_stm |= xdiag;
  if ((m[3] | m[4]) & bi) x_stm |= xorth;
  if ((m[8] | m[10]) & bi) x_opp |= xdiag;
  if ((m[9] | m[10]) & bi) x_opp |= xorth;

  // pinray (i, t): a slider of the matching kind is the first piece behind i
  // (seen from i in the opposite direction) and t is the first piece beyond.
  uint64_t pin_stm = 0, pin_opp = 0;
  if (occ & bi) {
    for (int d = 0; d < 8; ++d) {
      const uint64_t f = ry.first[d];
      const uint64_t g = ry.first[kOppositeDir[d]];
      if (!f || !g) continue;
      const bool diagonal = d < 4;
      const uint64_t s_us = diagonal ? (m[2] | m[4]) : (m[3] | m[4]);
      const uint64_t s_them = diagonal ? (m[8] | m[10]) : (m[9] | m[10]);
      if (s_us & g) pin_stm |= f;
      if (s_them & g) pin_opp |= f;
    }
  }

  // King rings: attacker -> king when the attacker covers a ring square.
  uint64_t kr1_opp = 0, kr1_own = 0, kr2_opp = 0, kr2_own = 0;
  for (uint64_t k = m[11]; k; k &= k - 1) {
    const int ks = __ffsll(static_cast<long long>(k)) - 1;
    if (a_stm & KingAttacks(ks)) kr1_opp |= 1ull << ks;
    if (a_stm & KingRing2(ks)) kr2_opp |= 1ull << ks;
  }
  for (uint64_t k = m[5]; k; k &= k - 1) {
    const int ks = __ffsll(static_cast<long long>(k)) - 1;
    if (a_opp & KingAttacks(ks)) kr1_own |= 1ull << ks;
    if (a_opp & KingRing2(ks)) kr2_own |= 1ull << ks;
  }
  const uint64_t blockescape =
      (occ & bi) ? (KingAttacks(i) & (m[5] | m[11])) : 0;

  // The position before (planes 13-24): attacks only.
  const uint64_t* mp = m + 13;
  uint64_t occ_p = 0;
  for (int k = 0; k < 12; ++k) occ_p |= mp[k];
  SquareRays rp;
  ComputeSquareRays(i, occ_p, rp);
  const uint64_t diag_p =
      rp.reach[0] | rp.reach[1] | rp.reach[2] | rp.reach[3];
  const uint64_t orth_p =
      rp.reach[4] | rp.reach[5] | rp.reach[6] | rp.reach[7];
  const uint64_t ap_stm = SideAttacksFrom(i, mp, 0, true, diag_p, orth_p);
  const uint64_t ap_opp = SideAttacksFrom(i, mp, 6, false, diag_p, orth_p);

  const uint64_t rows[kAttackGraphBase] = {
      a_stm, a_opp, a_stm & occ_us, a_opp & occ_them, x_stm, x_opp, pin_stm,
      pin_opp, kr1_opp, kr1_own, kr2_opp, kr2_own, blockescape,
      a_stm & ~ap_stm, a_opp & ~ap_opp, ap_stm & ~a_stm, ap_opp & ~a_opp};
#pragma unroll
  for (int c = 0; c < kAttackGraphBase; ++c) own[c] = rows[c];
}

// What a pair of squares with the offset `rel` has in the pair stream or as the
// seed of the edge stream: rms(sum over the set bits c of p_in[c, :] +
// t_off[rel, :]), eps 1e-6, in float.
template <int kDe>
__device__ __forceinline__ void PairStreamValue(uint64_t bits, int rel,
                                                const float* p_in,
                                                const float* t_off,
                                                float (&v)[kDe]) {
#pragma unroll
  for (int d = 0; d < kDe; d += 4) {
    copyAs<uint4>(&v[d], t_off + rel * kDe + d);
  }
  for (uint64_t b = bits; b; b &= b - 1) {
    const int c = __ffsll(static_cast<long long>(b)) - 1;
#pragma unroll
    for (int d = 0; d < kDe; d += 4) {
      float p[4];
      copyAs<uint4>(p, p_in + c * kDe + d);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[d + i] += p[i];
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (int d = 0; d < kDe; ++d) ss += v[d] * v[d];
  const float scale = rsqrtf(ss / kDe + 1e-6f);
#pragma unroll
  for (int d = 0; d < kDe; ++d) v[d] *= scale;
}

}  // namespace NS_BACKEND
}  // namespace lczero
