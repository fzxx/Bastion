//! Bastion SIMD 硬件加速（aarch64 NEON）
//! NEON 为 aarch64 必选特性，无需运行时检测；N 块的同一状态字并排进同一向量寄存器，一次处理 N 块

// SIMD 批量函数需要操作 8 个并行向量寄存器，参数数量超出常规限制
#![allow(clippy::too_many_arguments)]

use core::arch::aarch64::*;

use crate::{BlockCipher, BLOCK_SIZE, MAX_ROUND_KEYS};

// NEON 在 aarch64 平台必选，与 SSE2 同为 128 位宽度，级别恒为 1（无 8 块的更宽路径）
const SIMD_LEVEL: i32 = 1;

fn get_simd_level() -> i32 {
    SIMD_LEVEL
}

// ===== NEON 旋转辅助（宏生成各旋转量的独立函数） =====

macro_rules! define_rotr32_neon {
    ($($name:ident = $r:expr),* $(,)?) => {
        $(
            #[inline]
            unsafe fn $name(x: uint32x4_t) -> uint32x4_t {
                vorrq_u32(vshrq_n_u32(x, $r), vshlq_n_u32(x, 32 - $r))
            }
        )*
    }
}
macro_rules! define_rotl32_neon {
    ($($name:ident = $r:expr),* $(,)?) => {
        $(
            #[inline]
            unsafe fn $name(x: uint32x4_t) -> uint32x4_t {
                vorrq_u32(vshlq_n_u32(x, $r), vshrq_n_u32(x, 32 - $r))
            }
        )*
    }
}

define_rotr32_neon! {
    rotr32_neon_r5 = 7,  rotr32_neon_r6 = 11, rotr32_neon_r7 = 5,  rotr32_neon_r8 = 15,
    rotr32_neon_r1 = 13, rotr32_neon_r2 = 19, rotr32_neon_r3 = 23, rotr32_neon_r4 = 29,
    rotr32_neon_r9 = 17,
    rotr32_neon_hr5 = 3, rotr32_neon_hr6 = 11, rotr32_neon_hr7 = 7, rotr32_neon_hr8 = 13,
    rotr32_neon_hr1 = 9, rotr32_neon_hr2 = 17, rotr32_neon_hr3 = 21, rotr32_neon_hr4 = 27,
    rotr32_neon_hr9 = 25,
}
define_rotl32_neon! {
    rotl32_neon_r1 = 13, rotl32_neon_r2 = 19, rotl32_neon_r3 = 23, rotl32_neon_r4 = 29,
    rotl32_neon_hr1 = 9, rotl32_neon_hr2 = 17, rotl32_neon_hr3 = 21, rotl32_neon_hr4 = 27,
}

// ===== NEON G_Mix / H_Mix =====

#[inline]
unsafe fn g_mix_neon(
    r0: &mut uint32x4_t, r1: &mut uint32x4_t, r2: &mut uint32x4_t, r3: &mut uint32x4_t,
    r4: &mut uint32x4_t, r5: &mut uint32x4_t, r6: &mut uint32x4_t, r7: &mut uint32x4_t,
) {
    *r0 = vaddq_u32(*r0, rotr32_neon_r5(*r2));
    *r1 = vaddq_u32(*r1, rotr32_neon_r5(*r3));
    *r6 = veorq_u32(*r6, *r0);
    *r7 = veorq_u32(*r7, *r1);
    *r6 = rotr32_neon_r1(*r6); *r7 = rotr32_neon_r1(*r7);
    *r4 = vaddq_u32(*r4, rotr32_neon_r6(*r6));
    *r5 = vaddq_u32(*r5, rotr32_neon_r6(*r7));
    *r2 = veorq_u32(*r2, *r4); *r3 = veorq_u32(*r3, *r5);
    *r2 = rotr32_neon_r2(*r2); *r3 = rotr32_neon_r2(*r3);
    *r0 = veorq_u32(*r0, rotr32_neon_r9(*r4));
    *r1 = veorq_u32(*r1, rotr32_neon_r9(*r5));
    *r0 = vaddq_u32(*r0, rotr32_neon_r7(*r2));
    *r1 = vaddq_u32(*r1, rotr32_neon_r7(*r3));
    *r6 = veorq_u32(*r6, *r0); *r7 = veorq_u32(*r7, *r1);
    *r6 = rotr32_neon_r3(*r6); *r7 = rotr32_neon_r3(*r7);
    *r4 = vaddq_u32(*r4, rotr32_neon_r8(*r6));
    *r5 = vaddq_u32(*r5, rotr32_neon_r8(*r7));
    *r2 = veorq_u32(*r2, *r4); *r3 = veorq_u32(*r3, *r5);
    *r2 = rotr32_neon_r4(*r2); *r3 = rotr32_neon_r4(*r3);
}

#[inline]
unsafe fn h_mix_neon(
    r0: &mut uint32x4_t, r1: &mut uint32x4_t, r2: &mut uint32x4_t, r3: &mut uint32x4_t,
    r4: &mut uint32x4_t, r5: &mut uint32x4_t, r6: &mut uint32x4_t, r7: &mut uint32x4_t,
) {
    *r0 = vaddq_u32(*r0, rotr32_neon_hr5(*r2));
    *r1 = vaddq_u32(*r1, rotr32_neon_hr5(*r3));
    *r6 = veorq_u32(*r6, *r0); *r7 = veorq_u32(*r7, *r1);
    *r6 = rotr32_neon_hr1(*r6); *r7 = rotr32_neon_hr1(*r7);
    *r4 = vaddq_u32(*r4, rotr32_neon_hr6(*r6));
    *r5 = vaddq_u32(*r5, rotr32_neon_hr6(*r7));
    *r2 = veorq_u32(*r2, *r4); *r3 = veorq_u32(*r3, *r5);
    *r2 = rotr32_neon_hr2(*r2); *r3 = rotr32_neon_hr2(*r3);
    *r0 = veorq_u32(*r0, rotr32_neon_hr9(*r4));
    *r1 = veorq_u32(*r1, rotr32_neon_hr9(*r5));
    *r0 = vaddq_u32(*r0, rotr32_neon_hr7(*r2));
    *r1 = vaddq_u32(*r1, rotr32_neon_hr7(*r3));
    *r6 = veorq_u32(*r6, *r0); *r7 = veorq_u32(*r7, *r1);
    *r6 = rotr32_neon_hr3(*r6); *r7 = rotr32_neon_hr3(*r7);
    *r4 = vaddq_u32(*r4, rotr32_neon_hr8(*r6));
    *r5 = vaddq_u32(*r5, rotr32_neon_hr8(*r7));
    *r2 = veorq_u32(*r2, *r4); *r3 = veorq_u32(*r3, *r5);
    *r2 = rotr32_neon_hr4(*r2); *r3 = rotr32_neon_hr4(*r3);
}

// ===== NEON 逆 G_Mix / H_Mix =====

#[inline]
unsafe fn inv_g_mix_neon(
    r0: &mut uint32x4_t, r1: &mut uint32x4_t, r2: &mut uint32x4_t, r3: &mut uint32x4_t,
    r4: &mut uint32x4_t, r5: &mut uint32x4_t, r6: &mut uint32x4_t, r7: &mut uint32x4_t,
) {
    *r2 = veorq_u32(rotl32_neon_r4(*r2), *r4);
    *r3 = veorq_u32(rotl32_neon_r4(*r3), *r5);
    *r4 = vsubq_u32(*r4, rotr32_neon_r8(*r6));
    *r5 = vsubq_u32(*r5, rotr32_neon_r8(*r7));
    *r6 = veorq_u32(rotl32_neon_r3(*r6), *r0);
    *r7 = veorq_u32(rotl32_neon_r3(*r7), *r1);
    *r0 = vsubq_u32(*r0, rotr32_neon_r7(*r2));
    *r1 = vsubq_u32(*r1, rotr32_neon_r7(*r3));
    *r0 = veorq_u32(*r0, rotr32_neon_r9(*r4));
    *r1 = veorq_u32(*r1, rotr32_neon_r9(*r5));
    *r2 = veorq_u32(rotl32_neon_r2(*r2), *r4);
    *r3 = veorq_u32(rotl32_neon_r2(*r3), *r5);
    *r4 = vsubq_u32(*r4, rotr32_neon_r6(*r6));
    *r5 = vsubq_u32(*r5, rotr32_neon_r6(*r7));
    *r6 = veorq_u32(rotl32_neon_r1(*r6), *r0);
    *r7 = veorq_u32(rotl32_neon_r1(*r7), *r1);
    *r0 = vsubq_u32(*r0, rotr32_neon_r5(*r2));
    *r1 = vsubq_u32(*r1, rotr32_neon_r5(*r3));
}

#[inline]
unsafe fn inv_h_mix_neon(
    r0: &mut uint32x4_t, r1: &mut uint32x4_t, r2: &mut uint32x4_t, r3: &mut uint32x4_t,
    r4: &mut uint32x4_t, r5: &mut uint32x4_t, r6: &mut uint32x4_t, r7: &mut uint32x4_t,
) {
    *r2 = veorq_u32(rotl32_neon_hr4(*r2), *r4);
    *r3 = veorq_u32(rotl32_neon_hr4(*r3), *r5);
    *r4 = vsubq_u32(*r4, rotr32_neon_hr8(*r6));
    *r5 = vsubq_u32(*r5, rotr32_neon_hr8(*r7));
    *r6 = veorq_u32(rotl32_neon_hr3(*r6), *r0);
    *r7 = veorq_u32(rotl32_neon_hr3(*r7), *r1);
    *r0 = vsubq_u32(*r0, rotr32_neon_hr7(*r2));
    *r1 = vsubq_u32(*r1, rotr32_neon_hr7(*r3));
    *r0 = veorq_u32(*r0, rotr32_neon_hr9(*r4));
    *r1 = veorq_u32(*r1, rotr32_neon_hr9(*r5));
    *r2 = veorq_u32(rotl32_neon_hr2(*r2), *r4);
    *r3 = veorq_u32(rotl32_neon_hr2(*r3), *r5);
    *r4 = vsubq_u32(*r4, rotr32_neon_hr6(*r6));
    *r5 = vsubq_u32(*r5, rotr32_neon_hr6(*r7));
    *r6 = veorq_u32(rotl32_neon_hr1(*r6), *r0);
    *r7 = veorq_u32(rotl32_neon_hr1(*r7), *r1);
    *r0 = vsubq_u32(*r0, rotr32_neon_hr5(*r2));
    *r1 = vsubq_u32(*r1, rotr32_neon_hr5(*r3));
}

// ===== NEON 4x4 转置 =====

#[inline]
unsafe fn transpose4x4_neon(
    r0: uint32x4_t, r1: uint32x4_t, r2: uint32x4_t, r3: uint32x4_t,
    o0: &mut uint32x4_t, o1: &mut uint32x4_t, o2: &mut uint32x4_t, o3: &mut uint32x4_t,
) {
    let t0 = vzip1q_u32(r0, r1);
    let t1 = vzip2q_u32(r0, r1);
    let t2 = vzip1q_u32(r2, r3);
    let t3 = vzip2q_u32(r2, r3);
    *o0 = vcombine_u32(vget_low_u32(t0), vget_low_u32(t2));
    *o1 = vcombine_u32(vget_high_u32(t0), vget_high_u32(t2));
    *o2 = vcombine_u32(vget_low_u32(t1), vget_low_u32(t3));
    *o3 = vcombine_u32(vget_high_u32(t1), vget_high_u32(t3));
}

// ===== NEON 16 轮批量加密核心 =====

#[inline]
unsafe fn neon_rounds_encrypt(
    r0: &mut uint32x4_t, r1: &mut uint32x4_t, r2: &mut uint32x4_t, r3: &mut uint32x4_t,
    r4: &mut uint32x4_t, r5: &mut uint32x4_t, r6: &mut uint32x4_t, r7: &mut uint32x4_t,
    keys: &[u32; MAX_ROUND_KEYS * 2], rounds: usize,
) {
    // 输入白化，与 SSE2/AVX2/标量路径一致，用 keys[0..8] 异或
    *r0 = veorq_u32(*r0, vdupq_n_u32(keys[0]));
    *r1 = veorq_u32(*r1, vdupq_n_u32(keys[1]));
    *r2 = veorq_u32(*r2, vdupq_n_u32(keys[2]));
    *r3 = veorq_u32(*r3, vdupq_n_u32(keys[3]));
    *r4 = veorq_u32(*r4, vdupq_n_u32(keys[4]));
    *r5 = veorq_u32(*r5, vdupq_n_u32(keys[5]));
    *r6 = veorq_u32(*r6, vdupq_n_u32(keys[6]));
    *r7 = veorq_u32(*r7, vdupq_n_u32(keys[7]));

    let mut ki = 4usize;
    for r in 0..rounds {
        if (r & 1) == 0 {
            g_mix_neon(r0, r1, r2, r3, r4, r5, r6, r7);
        } else {
            h_mix_neon(r0, r1, r2, r3, r4, r5, r6, r7);
        }
        // ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
        let t = *r0; *r0 = *r2; *r2 = *r7; *r7 = *r1;
        *r1 = *r5; *r5 = *r4; *r4 = *r3; *r3 = *r6; *r6 = t;
        // AddRoundKey（SubConstants 已预合并进轮密钥）
        *r0 = veorq_u32(*r0, vdupq_n_u32(keys[2 * ki]));
        *r1 = veorq_u32(*r1, vdupq_n_u32(keys[2 * ki + 1]));
        *r2 = veorq_u32(*r2, vdupq_n_u32(keys[2 * (ki + 1)]));
        *r3 = veorq_u32(*r3, vdupq_n_u32(keys[2 * (ki + 1) + 1]));
        *r4 = veorq_u32(*r4, vdupq_n_u32(keys[2 * (ki + 2)]));
        *r5 = veorq_u32(*r5, vdupq_n_u32(keys[2 * (ki + 2) + 1]));
        *r6 = veorq_u32(*r6, vdupq_n_u32(keys[2 * (ki + 3)]));
        *r7 = veorq_u32(*r7, vdupq_n_u32(keys[2 * (ki + 3) + 1]));
        ki += 4;
    }
    let ki_out = 4 + rounds * 4;
    *r0 = veorq_u32(*r0, vdupq_n_u32(keys[2 * ki_out]));
    *r1 = veorq_u32(*r1, vdupq_n_u32(keys[2 * ki_out + 1]));
    *r2 = veorq_u32(*r2, vdupq_n_u32(keys[2 * (ki_out + 1)]));
    *r3 = veorq_u32(*r3, vdupq_n_u32(keys[2 * (ki_out + 1) + 1]));
    *r4 = veorq_u32(*r4, vdupq_n_u32(keys[2 * (ki_out + 2)]));
    *r5 = veorq_u32(*r5, vdupq_n_u32(keys[2 * (ki_out + 2) + 1]));
    *r6 = veorq_u32(*r6, vdupq_n_u32(keys[2 * (ki_out + 3)]));
    *r7 = veorq_u32(*r7, vdupq_n_u32(keys[2 * (ki_out + 3) + 1]));
}

// ===== NEON 16 轮批量解密核心 =====

#[inline]
unsafe fn neon_rounds_decrypt(
    r0: &mut uint32x4_t, r1: &mut uint32x4_t, r2: &mut uint32x4_t, r3: &mut uint32x4_t,
    r4: &mut uint32x4_t, r5: &mut uint32x4_t, r6: &mut uint32x4_t, r7: &mut uint32x4_t,
    keys: &[u32; MAX_ROUND_KEYS * 2], rounds: usize,
) {
    let ki = 4 + rounds * 4;
    *r0 = veorq_u32(*r0, vdupq_n_u32(keys[2 * ki]));
    *r1 = veorq_u32(*r1, vdupq_n_u32(keys[2 * ki + 1]));
    *r2 = veorq_u32(*r2, vdupq_n_u32(keys[2 * (ki + 1)]));
    *r3 = veorq_u32(*r3, vdupq_n_u32(keys[2 * (ki + 1) + 1]));
    *r4 = veorq_u32(*r4, vdupq_n_u32(keys[2 * (ki + 2)]));
    *r5 = veorq_u32(*r5, vdupq_n_u32(keys[2 * (ki + 2) + 1]));
    *r6 = veorq_u32(*r6, vdupq_n_u32(keys[2 * (ki + 3)]));
    *r7 = veorq_u32(*r7, vdupq_n_u32(keys[2 * (ki + 3) + 1]));

    for r in (0..rounds).rev() {
        let ki = 4 + r * 4;
        *r0 = veorq_u32(*r0, vdupq_n_u32(keys[2 * ki]));
        *r1 = veorq_u32(*r1, vdupq_n_u32(keys[2 * ki + 1]));
        *r2 = veorq_u32(*r2, vdupq_n_u32(keys[2 * (ki + 1)]));
        *r3 = veorq_u32(*r3, vdupq_n_u32(keys[2 * (ki + 1) + 1]));
        *r4 = veorq_u32(*r4, vdupq_n_u32(keys[2 * (ki + 2)]));
        *r5 = veorq_u32(*r5, vdupq_n_u32(keys[2 * (ki + 2) + 1]));
        *r6 = veorq_u32(*r6, vdupq_n_u32(keys[2 * (ki + 3)]));
        *r7 = veorq_u32(*r7, vdupq_n_u32(keys[2 * (ki + 3) + 1]));
        // 逆 ShiftRows：8-循环置换的逆
        let t = *r0; *r0 = *r6; *r6 = *r3; *r3 = *r4;
        *r4 = *r5; *r5 = *r1; *r1 = *r7; *r7 = *r2; *r2 = t;
        if (r & 1) == 0 {
            inv_g_mix_neon(r0, r1, r2, r3, r4, r5, r6, r7);
        } else {
            inv_h_mix_neon(r0, r1, r2, r3, r4, r5, r6, r7);
        }
    }
    *r0 = veorq_u32(*r0, vdupq_n_u32(keys[0]));
    *r1 = veorq_u32(*r1, vdupq_n_u32(keys[1]));
    *r2 = veorq_u32(*r2, vdupq_n_u32(keys[2]));
    *r3 = veorq_u32(*r3, vdupq_n_u32(keys[3]));
    *r4 = veorq_u32(*r4, vdupq_n_u32(keys[4]));
    *r5 = veorq_u32(*r5, vdupq_n_u32(keys[5]));
    *r6 = veorq_u32(*r6, vdupq_n_u32(keys[6]));
    *r7 = veorq_u32(*r7, vdupq_n_u32(keys[7]));
}

// ===== NEON CTR 批量加密（4块） =====

unsafe fn encrypt_blocks_batch4_neon(
    keys: &[u32; MAX_ROUND_KEYS * 2], rounds: usize,
    dst: &mut [u8], src: &[u8], counter: &[u8; 32],
) {
    let n = src.len() / BLOCK_SIZE;
    if n < 4 {
        return;
    }

    let n0 = u32::from_le_bytes([counter[0], counter[1], counter[2], counter[3]]);
    let n1 = u32::from_le_bytes([counter[4], counter[5], counter[6], counter[7]]);
    let n2 = u32::from_le_bytes([counter[8], counter[9], counter[10], counter[11]]);
    let n3 = u32::from_le_bytes([counter[12], counter[13], counter[14], counter[15]]);
    let n4 = u32::from_le_bytes([counter[16], counter[17], counter[18], counter[19]]);
    let n5 = u32::from_le_bytes([counter[20], counter[21], counter[22], counter[23]]);
    let base_ctr = u64::from_le_bytes([counter[24], counter[25], counter[26], counter[27],
                                       counter[28], counter[29], counter[30], counter[31]]);

    let v_n0 = vdupq_n_u32(n0);
    let v_n1 = vdupq_n_u32(n1);
    let v_n2 = vdupq_n_u32(n2);
    let v_n3 = vdupq_n_u32(n3);
    let v_n4 = vdupq_n_u32(n4);
    let v_n5 = vdupq_n_u32(n5);

    let mut i = 0usize;
    while i + 3 < n {
        // 回绕加法与标量路径无符号溢出语义一致，counter 接近 u64 上限时 debug 构建不会 panic
        let ctr_i = base_ctr.wrapping_add(i as u64);
        let c0 = ctr_i;
        let c1 = ctr_i.wrapping_add(1);
        let c2 = ctr_i.wrapping_add(2);
        let c3 = ctr_i.wrapping_add(3);

        let mut r0 = v_n0; let mut r1 = v_n1;
        let mut r2 = v_n2; let mut r3 = v_n3;
        let mut r4 = v_n4; let mut r5 = v_n5;
        // s6 = 计数器低 32 位，s7 = 计数器高 32 位（lane0 对应块0）
        let ctr_lo: [u32; 4] = [c0 as u32, c1 as u32, c2 as u32, c3 as u32];
        let ctr_hi: [u32; 4] = [(c0 >> 32) as u32, (c1 >> 32) as u32,
                                 (c2 >> 32) as u32, (c3 >> 32) as u32];
        let mut r6 = vld1q_u32(ctr_lo.as_ptr());
        let mut r7 = vld1q_u32(ctr_hi.as_ptr());

        neon_rounds_encrypt(&mut r0, &mut r1, &mut r2, &mut r3,
                            &mut r4, &mut r5, &mut r6, &mut r7, keys, rounds);

        let mut out0_lo = vdupq_n_u32(0);
        let mut out1_lo = vdupq_n_u32(0);
        let mut out2_lo = vdupq_n_u32(0);
        let mut out3_lo = vdupq_n_u32(0);
        transpose4x4_neon(r0, r1, r2, r3, &mut out0_lo, &mut out1_lo, &mut out2_lo, &mut out3_lo);
        let mut out0_hi = vdupq_n_u32(0);
        let mut out1_hi = vdupq_n_u32(0);
        let mut out2_hi = vdupq_n_u32(0);
        let mut out3_hi = vdupq_n_u32(0);
        transpose4x4_neon(r4, r5, r6, r7, &mut out0_hi, &mut out1_hi, &mut out2_hi, &mut out3_hi);

        let s = src.as_ptr().add(i * BLOCK_SIZE) as *const u32;
        let d = dst.as_mut_ptr().add(i * BLOCK_SIZE) as *mut u32;

        // 与 src 异或后写入 dst，每块 2 个 16 字节（前 16B = lo，后 16B = hi）
        let d0 = vld1q_u32(s);
        vst1q_u32(d, veorq_u32(d0, out0_lo));
        let d0 = vld1q_u32(s.add(4));
        vst1q_u32(d.add(4), veorq_u32(d0, out0_hi));
        let d0 = vld1q_u32(s.add(8));
        vst1q_u32(d.add(8), veorq_u32(d0, out1_lo));
        let d0 = vld1q_u32(s.add(12));
        vst1q_u32(d.add(12), veorq_u32(d0, out1_hi));
        let d0 = vld1q_u32(s.add(16));
        vst1q_u32(d.add(16), veorq_u32(d0, out2_lo));
        let d0 = vld1q_u32(s.add(20));
        vst1q_u32(d.add(20), veorq_u32(d0, out2_hi));
        let d0 = vld1q_u32(s.add(24));
        vst1q_u32(d.add(24), veorq_u32(d0, out3_lo));
        let d0 = vld1q_u32(s.add(28));
        vst1q_u32(d.add(28), veorq_u32(d0, out3_hi));

        i += 4;
    }
}

// ===== NEON 从输入加载的批量加密（4块，XTS 加密用） =====

unsafe fn encrypt_blocks_from_input_batch4_neon(
    keys: &[u32; MAX_ROUND_KEYS * 2], rounds: usize,
    dst: &mut [u8], src: &[u8],
) {
    let n = src.len() / BLOCK_SIZE;
    if n < 4 { return; }

    let in32 = src.as_ptr() as *const u32;
    let out32 = dst.as_mut_ptr() as *mut u32;

    let mut i = 0usize;
    while i + 3 < n {
        let a0 = vld1q_u32(in32.add(i * 8));
        let a1 = vld1q_u32(in32.add((i + 1) * 8));
        let a2 = vld1q_u32(in32.add((i + 2) * 8));
        let a3 = vld1q_u32(in32.add((i + 3) * 8));
        let mut r0 = vdupq_n_u32(0);
        let mut r1 = vdupq_n_u32(0);
        let mut r2 = vdupq_n_u32(0);
        let mut r3 = vdupq_n_u32(0);
        transpose4x4_neon(a0, a1, a2, a3, &mut r0, &mut r1, &mut r2, &mut r3);

        let b0 = vld1q_u32(in32.add(i * 8 + 4));
        let b1 = vld1q_u32(in32.add((i + 1) * 8 + 4));
        let b2 = vld1q_u32(in32.add((i + 2) * 8 + 4));
        let b3 = vld1q_u32(in32.add((i + 3) * 8 + 4));
        let mut r4 = vdupq_n_u32(0);
        let mut r5 = vdupq_n_u32(0);
        let mut r6 = vdupq_n_u32(0);
        let mut r7 = vdupq_n_u32(0);
        transpose4x4_neon(b0, b1, b2, b3, &mut r4, &mut r5, &mut r6, &mut r7);

        neon_rounds_encrypt(&mut r0, &mut r1, &mut r2, &mut r3,
                            &mut r4, &mut r5, &mut r6, &mut r7, keys, rounds);

        write_blocks_transposed(out32, i, r0, r1, r2, r3, r4, r5, r6, r7);

        i += 4;
    }
}

// ===== NEON 通用批量解密（4块，从输入加载，CBC/XTS 解密用） =====

unsafe fn decrypt_blocks_batch4_neon(
    keys: &[u32; MAX_ROUND_KEYS * 2], rounds: usize,
    dst: &mut [u8], src: &[u8],
) {
    let n = src.len() / BLOCK_SIZE;
    if n < 4 { return; }

    let in32 = src.as_ptr() as *const u32;
    let out32 = dst.as_mut_ptr() as *mut u32;

    let mut i = 0usize;
    while i + 3 < n {
        let a0 = vld1q_u32(in32.add(i * 8));
        let a1 = vld1q_u32(in32.add((i + 1) * 8));
        let a2 = vld1q_u32(in32.add((i + 2) * 8));
        let a3 = vld1q_u32(in32.add((i + 3) * 8));
        let mut r0 = vdupq_n_u32(0);
        let mut r1 = vdupq_n_u32(0);
        let mut r2 = vdupq_n_u32(0);
        let mut r3 = vdupq_n_u32(0);
        transpose4x4_neon(a0, a1, a2, a3, &mut r0, &mut r1, &mut r2, &mut r3);

        let b0 = vld1q_u32(in32.add(i * 8 + 4));
        let b1 = vld1q_u32(in32.add((i + 1) * 8 + 4));
        let b2 = vld1q_u32(in32.add((i + 2) * 8 + 4));
        let b3 = vld1q_u32(in32.add((i + 3) * 8 + 4));
        let mut r4 = vdupq_n_u32(0);
        let mut r5 = vdupq_n_u32(0);
        let mut r6 = vdupq_n_u32(0);
        let mut r7 = vdupq_n_u32(0);
        transpose4x4_neon(b0, b1, b2, b3, &mut r4, &mut r5, &mut r6, &mut r7);

        neon_rounds_decrypt(&mut r0, &mut r1, &mut r2, &mut r3,
                            &mut r4, &mut r5, &mut r6, &mut r7, keys, rounds);

        write_blocks_transposed(out32, i, r0, r1, r2, r3, r4, r5, r6, r7);

        i += 4;
    }
}

// 状态字序转回块序并写出 4 块（每块 2 个 16 字节：lo + hi）
#[inline]
unsafe fn write_blocks_transposed(
    out32: *mut u32, i: usize,
    r0: uint32x4_t, r1: uint32x4_t, r2: uint32x4_t, r3: uint32x4_t,
    r4: uint32x4_t, r5: uint32x4_t, r6: uint32x4_t, r7: uint32x4_t,
) {
    let mut o0_lo = vdupq_n_u32(0);
    let mut o1_lo = vdupq_n_u32(0);
    let mut o2_lo = vdupq_n_u32(0);
    let mut o3_lo = vdupq_n_u32(0);
    transpose4x4_neon(r0, r1, r2, r3, &mut o0_lo, &mut o1_lo, &mut o2_lo, &mut o3_lo);
    let mut o0_hi = vdupq_n_u32(0);
    let mut o1_hi = vdupq_n_u32(0);
    let mut o2_hi = vdupq_n_u32(0);
    let mut o3_hi = vdupq_n_u32(0);
    transpose4x4_neon(r4, r5, r6, r7, &mut o0_hi, &mut o1_hi, &mut o2_hi, &mut o3_hi);

    let o = out32.add(i * 8);
    vst1q_u32(o, o0_lo);
    vst1q_u32(o.add(4), o0_hi);
    vst1q_u32(o.add(8), o1_lo);
    vst1q_u32(o.add(12), o1_hi);
    vst1q_u32(o.add(16), o2_lo);
    vst1q_u32(o.add(20), o2_hi);
    vst1q_u32(o.add(24), o3_lo);
    vst1q_u32(o.add(28), o3_hi);
}

// ===== XTS 辅助（NEON 版） =====

// GF(2^256) 乘 2 寄存器版：tweak 保持在 lo/hi 寄存器中，预计算 tweak 链时省掉每次 load
// 逻辑与 x86_64 版 gf_mul2_reg 一致：16 位移位换成字节移位 + 掩码，进位用无分支掩码异或
unsafe fn gf_mul2_reg_neon(lo: &mut uint8x16_t, hi: &mut uint8x16_t) {
    let mask_fe = vdupq_n_u8(0xFE);
    let mask_01 = vdupq_n_u8(0x01);
    // 多项式掩码：x[30] ^= 0x04, x[31] ^= 0x25（hi 的 byte14/byte15）
    let hi_bytes: [u8; 8] = [0, 0, 0, 0, 0, 0, 0x04, 0x25];
    let poly_mask = vcombine_u8(vdup_n_u8(0), vld1_u8(hi_bytes.as_ptr()));
    // 跨 128 位边界掩码：x[16] 的高位放到 lo 的 byte15（x[15]）
    let lo_bytes: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 1];
    let cross_mask = vcombine_u8(vdup_n_u8(0), vld1_u8(lo_bytes.as_ptr()));

    // byte0 的最高位（vshrq_n_u8 后每字节为 0/1）
    let carry = vgetq_lane_u8(vshrq_n_u8(*lo, 7), 0) & 1;
    let cross = vgetq_lane_u8(vshrq_n_u8(*hi, 7), 0) & 1;

    let shifts_lo = vandq_u8(vshlq_n_u8(*lo, 1), mask_fe);
    let shifts_hi = vandq_u8(vshlq_n_u8(*hi, 1), mask_fe);
    let carries_lo = vandq_u8(vshrq_n_u8(*lo, 7), mask_01);
    let carries_hi = vandq_u8(vshrq_n_u8(*hi, 7), mask_01);
    // 进位向低地址移 1 字节：byte i = 旧 byte i+1，byte15 = 0
    let zeros = vdupq_n_u8(0);
    let carries_lo_shifted = vextq_u8(carries_lo, zeros, 1);
    let carries_hi_shifted = vextq_u8(carries_hi, zeros, 1);

    let cross_sel = vdupq_n_u8(cross.wrapping_neg());
    *lo = vorrq_u8(shifts_lo, vorrq_u8(carries_lo_shifted, vandq_u8(cross_sel, cross_mask)));
    *hi = vorrq_u8(shifts_hi, carries_hi_shifted);
    let carry_sel = vdupq_n_u8(carry.wrapping_neg());
    *hi = veorq_u8(*hi, vandq_u8(carry_sel, poly_mask));
}

// NEON 加速的 32 字节块 XOR，用两条 128 位 XOR 替代逐字节循环
unsafe fn xor_block32_neon(blk: &mut [u8], tweak: &[u8; BLOCK_SIZE]) {
    let v0 = vld1q_u8(blk.as_ptr());
    let t0 = vld1q_u8(tweak.as_ptr());
    let v1 = vld1q_u8(blk.as_ptr().add(16));
    let t1 = vld1q_u8(tweak.as_ptr().add(16));
    vst1q_u8(blk.as_mut_ptr(), veorq_u8(v0, t0));
    vst1q_u8(blk.as_mut_ptr().add(16), veorq_u8(v1, t1));
}

// ===== 调度器函数 =====

/// CTR 加密调度器：NEON → 标量 4 路 ILP
pub fn encrypt_blocks_dispatched(
    cipher: &BlockCipher, dst: &mut [u8], src: &[u8], counter: &[u8; BLOCK_SIZE],
) {
    let len = src.len();
    if len == 0 { return; }
    assert!(dst.len() >= len);
    let level = get_simd_level();
    let keys = &cipher.round_keys;
    let rounds = cipher.rounds;

    unsafe {
        if level >= 1 && len >= 4 * BLOCK_SIZE {
            let n4 = (len / (4 * BLOCK_SIZE)) * 4;
            let simd_len = n4 * BLOCK_SIZE;
            encrypt_blocks_batch4_neon(keys, rounds, &mut dst[..simd_len], &src[..simd_len], counter);
            if simd_len < len {
                let ctr = counter_from(simd_len, counter);
                crate::encrypt_blocks_batch4(cipher, &mut dst[simd_len..], &src[simd_len..], &ctr);
            }
        } else {
            crate::encrypt_blocks_batch4(cipher, dst, src, counter);
        }
    }
}

fn counter_from(offset: usize, base: &[u8; BLOCK_SIZE]) -> [u8; BLOCK_SIZE] {
    let mut ctr = *base;
    let base_ctr = u64::from_le_bytes([base[24], base[25], base[26], base[27],
                                        base[28], base[29], base[30], base[31]]);
    ctr[24..32].copy_from_slice(&base_ctr.wrapping_add((offset / BLOCK_SIZE) as u64).to_le_bytes());
    ctr
}

/// 从输入加载的批量加密调度器：NEON → 标量
pub fn encrypt_blocks_from_input_dispatched(
    cipher: &BlockCipher, dst: &mut [u8], src: &[u8],
) {
    let len = src.len();
    if len == 0 { return; }
    assert!(dst.len() >= len);
    let level = get_simd_level();
    let keys = &cipher.round_keys;
    let rounds = cipher.rounds;

    unsafe {
        if level >= 1 && len >= 4 * BLOCK_SIZE {
            let n4 = (len / (4 * BLOCK_SIZE)) * 4;
            let simd_len = n4 * BLOCK_SIZE;
            encrypt_blocks_from_input_batch4_neon(keys, rounds, &mut dst[..simd_len], &src[..simd_len]);
            if simd_len < len {
                for i in (n4 * BLOCK_SIZE..len).step_by(BLOCK_SIZE) {
                    let enc = cipher.encrypt_block(&src[i..i + BLOCK_SIZE]);
                    dst[i..i + BLOCK_SIZE].copy_from_slice(&enc);
                }
            }
        } else {
            for i in (0..len).step_by(BLOCK_SIZE) {
                let enc = cipher.encrypt_block(&src[i..i + BLOCK_SIZE]);
                dst[i..i + BLOCK_SIZE].copy_from_slice(&enc);
            }
        }
    }
}

/// 批量解密调度器：NEON → 标量
pub fn decrypt_blocks_dispatched(
    cipher: &BlockCipher, dst: &mut [u8], src: &[u8],
) {
    let len = src.len();
    if len == 0 { return; }
    assert!(dst.len() >= len);
    let level = get_simd_level();
    let keys = &cipher.round_keys;
    let rounds = cipher.rounds;

    unsafe {
        if level >= 1 && len >= 4 * BLOCK_SIZE {
            let n4 = (len / (4 * BLOCK_SIZE)) * 4;
            let simd_len = n4 * BLOCK_SIZE;
            decrypt_blocks_batch4_neon(keys, rounds, &mut dst[..simd_len], &src[..simd_len]);
            if simd_len < len {
                for i in (n4 * BLOCK_SIZE..len).step_by(BLOCK_SIZE) {
                    let dec = cipher.decrypt_block(&src[i..i + BLOCK_SIZE]);
                    dst[i..i + BLOCK_SIZE].copy_from_slice(&dec);
                }
            }
        } else {
            for i in (0..len).step_by(BLOCK_SIZE) {
                let dec = cipher.decrypt_block(&src[i..i + BLOCK_SIZE]);
                dst[i..i + BLOCK_SIZE].copy_from_slice(&dec);
            }
        }
    }
}

/// XTS 段处理调度器（SIMD 加速）：NEON 4 块批 → 标量单块
pub fn xts_process_segment_dispatched(
    cipher: &BlockCipher, result: &mut [u8], blocks: usize,
    start_tweak: &[u8; BLOCK_SIZE], encrypt: bool,
) {
    if blocks == 0 { return; }
    let level = get_simd_level();

    unsafe {
        // 用寄存器版 GF 乘 2 预计算 tweak 链
        let mut t_lo = vld1q_u8(start_tweak.as_ptr());
        let mut t_hi = vld1q_u8(start_tweak.as_ptr().add(16));

        let mut b = 0usize;
        // 整批处理
        while b < blocks {
            let remain = blocks - b;
            let cur_batch;
            if level >= 1 && remain >= 4 { cur_batch = 4; }
            else { cur_batch = 1; }

            // 预计算 cur_batch 个 tweak
            let mut tweaks = [[0u8; BLOCK_SIZE]; 4];
            let mut lt = t_lo;
            let mut ht = t_hi;
            for tweak in tweaks.iter_mut().take(cur_batch) {
                vst1q_u8(tweak.as_mut_ptr(), lt);
                vst1q_u8(tweak.as_mut_ptr().add(16), ht);
                gf_mul2_reg_neon(&mut lt, &mut ht);
            }
            // 推进到下一个 tweak
            t_lo = lt;
            t_hi = ht;

            let off = b * BLOCK_SIZE;

            // 原地 XOR tweak
            for j in 0..cur_batch {
                xor_block32_neon(&mut result[off + j * BLOCK_SIZE..off + (j + 1) * BLOCK_SIZE], &tweaks[j]);
            }

            // 批量加解密（in-place：拷贝一份 src，加密到 dst 覆盖原数据）
            let blk_len = cur_batch * BLOCK_SIZE;
            let src_copy = result[off..off + blk_len].to_vec();
            if encrypt {
                encrypt_blocks_from_input_dispatched(cipher, &mut result[off..off + blk_len], &src_copy);
            } else {
                decrypt_blocks_dispatched(cipher, &mut result[off..off + blk_len], &src_copy);
            }

            // 原地 XOR tweak
            for j in 0..cur_batch {
                xor_block32_neon(&mut result[off + j * BLOCK_SIZE..off + (j + 1) * BLOCK_SIZE], &tweaks[j]);
            }

            b += cur_batch;
        }
    }
}
