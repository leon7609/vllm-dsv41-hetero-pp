// SPDX-License-Identifier: Apache-2.0
// Modified from humming-kernels 0.1.19 (vllm-project/humming) by vllm-dsv41-hetero-pp contributors.
#pragma once

#include <humming/datatype/base_conversion.cuh>
#include <humming/datatype/dtypes.cuh>
#include <humming/utils/all.cuh>


template <class TargetType>
CUDA_INLINE uint2 fused_dequant_single_for_mxfp4(const uint32_t qb, const uint32_t exp_offset) {
  static_assert(std::is_same<TargetType, Float8E4M3>::value || std::is_same<TargetType, Int8>::value);
  return {0, 0};
}


template <>
CUDA_INLINE uint2 fused_dequant_single_for_mxfp4<Float8E4M3>(const uint32_t qb, const uint32_t exp_offset) {
  uint32_t exp_offset_buffer1 = (exp_offset * 0x08080800) + ((0x03020100 << 2) - 0x00000400);
  uint32_t exp_offset_buffer2 = (exp_offset * 0x08080808) + (0x07060504 << 2);

  uint32_t qb_selectors = qb & 0x77777777;
  uint32_t exp_offsets[2] = {
      prmt(exp_offset_buffer1, exp_offset_buffer2, qb_selectors),
      prmt(exp_offset_buffer1, exp_offset_buffer2, qb_selectors >> 16)};

  uint32_t res[2] = {
      lop3_and_or(qb << 4, 0x80808080, exp_offsets[0]),
      lop3_and_or(qb, 0x80808080, exp_offsets[1])};

  return *reinterpret_cast<uint2 *>(res);
}



#if defined(HUMMING_NEON_IADD3) && HUMMING_NEON_IADD3
// dsv41 neon-moe: full-nibble relayout (0,2,4,6 | 1,3,5,7), 2^e scales, branchless pos/neg prmt + IADD3
template <>
CUDA_INLINE uint2 fused_dequant_single_for_mxfp4<Int8>(const uint32_t qb, const uint32_t exp_mult) {
  uint32_t buffer1 = 0x03020100u * exp_mult;
  uint32_t buffer2 = 0x0C080604u * exp_mult;
  uint32_t qb_flip = qb ^ 0x88888888u;
  uint32_t pos0 = prmt(buffer1, buffer2, qb);
  uint32_t neg0 = prmt(buffer1, buffer2, qb_flip);
  uint32_t pos1 = prmt(buffer1, buffer2, qb >> 16);
  uint32_t neg1 = prmt(buffer1, buffer2, qb_flip >> 16);
  uint32_t res0 = ((0x80808080u + pos0) - neg0) ^ 0x80808080u;
  uint32_t res1 = ((0x80808080u + pos1) - neg1) ^ 0x80808080u;
  return {res0, res1};
}
#elif defined(HUMMING_DSV41_L10) && HUMMING_DSV41_L10
// dsv41 1027 L10: the loader (transform.py) stores each group's shift e as the multiplier 2^e and orders the magnitude
// fields of every word as nibbles (0, 2, 4, 6 | 1, 3, 5, 7), sign bits left in place.  The table is then built with
// IMAD (FMA pipe) instead of SHF and the two interleave PRMTs go away; the int8 bytes, including the borrow of a
// shifted -0 into its neighbour, equal the original specialisation below for every word and e (l10/l10_proof.c).
template <>
CUDA_INLINE uint2 fused_dequant_single_for_mxfp4<Int8>(const uint32_t qb, const uint32_t exp_mult) {
  uint32_t buffer1 = 0x03020100 * exp_mult;
  uint32_t buffer2 = 0x0C080604 * exp_mult;

  uint32_t res[2];
  uint32_t signs[2] = {qb >> 3, qb >> 7};
  uint32_t qb_selectors = qb & 0x77777777;
  uint32_t vals[2] = {
      prmt(buffer1, buffer2, qb_selectors),
      prmt(buffer1, buffer2, qb_selectors >> 16)};

  PRAGMA_UNROLL
  for (uint32_t i = 0; i < 2; i++) {
    uint32_t flag = signs[i] & 0x01010101;
    uint32_t mask = flag * 0xFF;
    res[i] = (vals[i] - flag) ^ mask;
  }

  return *reinterpret_cast<uint2 *>(res);
}
#else
template <>
CUDA_INLINE uint2 fused_dequant_single_for_mxfp4<Int8>(const uint32_t qb, const uint32_t exp_offset) {
  uint32_t buffer1 = 0x03020100 << exp_offset;
  uint32_t buffer2 = 0x0C080604 << exp_offset;

  uint32_t res[2];
  uint32_t signs[2] = {qb >> 3, qb >> 7};
  uint32_t qb_selectors = qb & 0x77777777;
  uint32_t int8s[2] = {
      prmt(buffer1, buffer2, qb_selectors),
      prmt(buffer1, buffer2, qb_selectors >> 16)};

  PRAGMA_UNROLL
  for (uint32_t i = 0; i < 2; i++) {
    uint32_t val = prmt(int8s[0], int8s[1], 0x6420 + 0x1111 * i);
    uint32_t flag = signs[i] & 0x01010101;
    uint32_t mask = flag * 0xFF;
    res[i] = (val - flag) ^ mask;
  }

  return *reinterpret_cast<uint2 *>(res);
}
#endif

template <class TargetType, uint32_t kCount, bool kUseWgmma>
CUDA_INLINE void fused_dequant_for_mxfp4(const uint32_t *qb_ptrs, uint32_t *res_ptrs, uint32_t *scales_ptr) {
  PRAGMA_UNROLL
  for (uint32_t i = 0; i < kCount * 2; i++) {
    uint32_t scale_word = scales_ptr[i / 4];
    uint32_t byte_selector = 1u << (8 * (i % 4));
    uint32_t exp_offset = __dp4a(scale_word, byte_selector, 0u);
    uint2 res = fused_dequant_single_for_mxfp4<TargetType>(qb_ptrs[i], exp_offset);
    res_ptrs[i * 2] = res.x;
    res_ptrs[i * 2 + 1] = res.y;
  }

  if constexpr (kUseWgmma) {
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < kCount; i++) {
      uint32_t tmp = res_ptrs[i * 4 + 1];
      res_ptrs[i * 4 + 1] = res_ptrs[i * 4 + 2];
      res_ptrs[i * 4 + 2] = tmp;
    }
  }
}
