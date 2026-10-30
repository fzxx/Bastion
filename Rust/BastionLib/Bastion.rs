//! Bastion 棱堡加密算法库（Rust 实现）
//! 跟 Go 版逐行对应翻译，保证测试向量一致

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::{self, Cursor, Read, Write};
use std::marker::PhantomData;
use std::mem;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

// 基础常量

const BLOCK_SIZE: usize = 32;
const KEY_SIZE: usize = 32;
const HASH_SIZE: usize = 32;
const HMAC_BLOCK_SIZE: usize = 64; // HMAC 密钥块等于哈希压缩块长度
const KDF_HASH_LEN: usize = 32;
const CTR_COUNTER_SIZE: usize = 24;
const NONCE_SIZE: usize = 24;
const GCM_TAG_SIZE: usize = 16;
const DEFAULT_ROUNDS: usize = 16;
const MAX_ROUND_KEYS: usize = (DEFAULT_ROUNDS + 2) * 4; // 72 个 uint64，这个数够装所有轮密钥了

// GM/HM 列混淆用的旋转位数
pub(crate) const GM_R1: u32 = 13;
pub(crate) const GM_R2: u32 = 19;
pub(crate) const GM_R3: u32 = 23;
pub(crate) const GM_R4: u32 = 29;
pub(crate) const GM_R5: u32 = 7;
pub(crate) const GM_R6: u32 = 11;
pub(crate) const GM_R7: u32 = 5;
pub(crate) const GM_R8: u32 = 15;
pub(crate) const GM_R9: u32 = 17;

pub(crate) const HM_R1: u32 = 9;
pub(crate) const HM_R2: u32 = 17;
pub(crate) const HM_R3: u32 = 21;
pub(crate) const HM_R4: u32 = 27;
pub(crate) const HM_R5: u32 = 3;
pub(crate) const HM_R6: u32 = 11;
pub(crate) const HM_R7: u32 = 7;
pub(crate) const HM_R8: u32 = 13;
pub(crate) const HM_R9: u32 = 25;

// SIMD 加速模块：x86_64 用 SSE2/AVX2（simd.rs），aarch64 用 NEON（simd_arm.rs），
// 统一挂到 simd 模块名下，调用点无需区分架构
#[cfg(target_arch = "x86_64")]
#[path = "simd.rs"]
pub(crate) mod simd;

#[cfg(target_arch = "aarch64")]
#[path = "simd_arm.rs"]
pub(crate) mod simd;

// 安全随机数模块：独立文件的 DRBG 实现，库内外统一从这里取随机
mod random;

use random::{get_random, run_health_test};

// 流式处理缓冲大小，跟 C++/Go/闪旋 对齐（4MB）
const STREAM_BUFFER: usize = 4 << 20;

// 流式缓冲按线程复用：几 MB 的临时缓冲只建一次，之后同一线程反复用，
// 省掉每次调用重新分配并清零几 MB 的开销，小消息时这块比加解密本身还费时间
thread_local! {
    static STREAM_BUF_A: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

// 借出 A 缓冲，哈希流式读取用它
fn with_stream_buf_a<R>(f: impl FnOnce(&mut [u8]) -> R) -> R {
    STREAM_BUF_A.with(|a| {
        let mut a = a.borrow_mut();
        if a.len() < STREAM_BUFFER {
            a.resize(STREAM_BUFFER, 0);
        }
        f(&mut a[..])
    })
}

// GF(2^8) 与 S 盒

const GF8_POLY: u8 = 0x2D;

#[inline]
const fn gf8_mul(a: u8, b: u8) -> u8 {
    let mut p = 0u8;
    let mut a = a;
    let mut b = b;
    let mut i = 0;
    while i < 8 {
        if b & 1 != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= GF8_POLY;
        }
        b >>= 1;
        i += 1;
    }
    p
}

#[inline]
const fn gf8_inv(b: u8) -> u8 {
    if b == 0 {
        return 0;
    }
    // 用 Fermat 小定理求逆：a^254 = a^(-1)，因为 GF(2^8) 里 a^255 = 1
    let mut result = 1u8;
    let mut base = b;
    let mut exp = 254u8;
    while exp > 0 {
        if exp & 1 != 0 {
            result = gf8_mul(result, base);
        }
        base = gf8_mul(base, base);
        exp >>= 1;
    }
    result
}

#[inline]
const fn affine_bastion(x: u8) -> u8 {
    let b0 = x & 1;
    let b1 = (x >> 1) & 1;
    let b2 = (x >> 2) & 1;
    let b3 = (x >> 3) & 1;
    let b4 = (x >> 4) & 1;
    let b5 = (x >> 5) & 1;
    let b6 = (x >> 6) & 1;
    let b7 = (x >> 7) & 1;

    let y0 = b7 ^ b5 ^ b4 ^ b3 ^ b1 ^ 1;
    let y1 = b7 ^ b6 ^ b4 ^ b3 ^ b2;
    let y2 = b6 ^ b5 ^ b3 ^ b2 ^ b1 ^ 1;
    let y3 = b5 ^ b4 ^ b2 ^ b1 ^ b0 ^ 1;
    let y4 = b7 ^ b4 ^ b3 ^ b1 ^ b0;
    let y5 = b7 ^ b6 ^ b3 ^ b2 ^ b0 ^ 1;
    let y6 = b6 ^ b5 ^ b2 ^ b1 ^ b0;
    let y7 = b7 ^ b5 ^ b4 ^ b0 ^ 1;

    (y0 & 1)
        | ((y1 & 1) << 1)
        | ((y2 & 1) << 2)
        | ((y3 & 1) << 3)
        | ((y4 & 1) << 4)
        | ((y5 & 1) << 5)
        | ((y6 & 1) << 6)
        | ((y7 & 1) << 7)
}

const SBOX: [u8; 256] = build_sbox();

const fn build_sbox() -> [u8; 256] {
    let mut s = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        s[i] = affine_bastion(gf8_inv(i as u8));
        i += 1;
    }
    s
}

// 旋转

#[inline]
fn rotl32(x: u32, n: usize) -> u32 {
    x.rotate_left(n as u32)
}

#[inline]
fn rotr32(x: u32, n: usize) -> u32 {
    x.rotate_right(n as u32)
}

// S 盒转成 T 表，32 位字查表用

type SBoxTables = ([u32; 256], [u32; 256], [u32; 256], [u32; 256]);

fn build_sbox_tables() -> SBoxTables {
    let mut s0 = [0u32; 256];
    let mut s1 = [0u32; 256];
    let mut s2 = [0u32; 256];
    let mut s3 = [0u32; 256];
    for i in 0..256u32 {
        let b = i as u8;
        let v = SBOX[b as usize] as u32;
        s0[i as usize] = v;
        s1[i as usize] = (v ^ 0x5A) << 8;
        s2[i as usize] = (v ^ 0xB4) << 16;
        s3[i as usize] = (v ^ 0x2D) << 24;
    }
    (s0, s1, s2, s3)
}

static SBOX_TABLES: OnceLock<SBoxTables> = OnceLock::new();

fn sbox_tables() -> &'static SBoxTables {
    SBOX_TABLES.get_or_init(build_sbox_tables)
}

#[inline]
pub(crate) fn sbox_word_apply32(v: u32) -> u32 {
    let (s0, s1, s2, s3) = sbox_tables();
    s3[(v >> 24) as usize]
        | s2[((v >> 16) & 0xFF) as usize]
        | s1[((v >> 8) & 0xFF) as usize]
        | s0[(v & 0xFF) as usize]
}

// 圆周率 π 派生的固定轮常数，取自 π 十六进制小数部分连续截取，每 8 个字符一个 32 位字
const ROUND_CONSTANTS: [[u32; 8]; DEFAULT_ROUNDS] = [
    [0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344, 0xA4093822, 0x299F31D0, 0x082EFA98, 0xEC4E6C89],
    [0x452821E6, 0x38D01377, 0xBE5466CF, 0x34E90C6C, 0xC0AC29B7, 0xC97C50DD, 0x3F84D5B5, 0xB5470917],
    [0x9216D5D9, 0x8979FB1B, 0xD1310BA6, 0x98DFB5AC, 0x2FFD72DB, 0xD01ADFB7, 0xB8E1AFED, 0x6A267E96],
    [0xBA7C9045, 0xF12C7F99, 0x24A19947, 0xB3916CF7, 0x0801F2E2, 0x858EFC16, 0x636920D8, 0x71574E69],
    [0xA458FEA3, 0xF4933D7E, 0x0D95748F, 0x728EB658, 0x718BCD58, 0x82154AEE, 0x7B54A41D, 0xC25A59B5],
    [0x9C30D539, 0x2AF26013, 0xC5D1B023, 0x286085F0, 0xCA417918, 0xB8DB38EF, 0x8E79DCB0, 0x603A180E],
    [0x6C9E0E8B, 0xB01E8A3E, 0xD71577C1, 0xBD314B27, 0x78AF2FDA, 0x55605C60, 0xE65525F3, 0xAA55AB94],
    [0x57489862, 0x63E81440, 0x55CA396A, 0x2AAB10B6, 0xB4CC5C34, 0x1141E8CE, 0xA15486AF, 0x7C72E993],
    [0xB3EE1411, 0x636FBC2A, 0x2BA9C55D, 0x741831F6, 0xCE5C3E16, 0x9B87931E, 0xAFD6BA33, 0x6C24CF5C],
    [0x7A325381, 0x28958677, 0x3B8F4898, 0x6B4BB9AF, 0xC4BFE81B, 0x66282193, 0x61D809CC, 0xFB21A991],
    [0x487CAC60, 0x5DEC8032, 0xEF845D5D, 0xE98575B1, 0xDC262302, 0xEB651B88, 0x23893E81, 0xD396ACC5],
    [0x0F6D6FF3, 0x83F44239, 0x2E0B4482, 0xA4842004, 0x69C8F04A, 0x9E1F9B5E, 0x21C66842, 0xF6E96C9A],
    [0x670C9C61, 0xABD388F0, 0x6A51A0D2, 0xD8542F68, 0x960FA728, 0xAB5133A3, 0x6EEF0B6C, 0x137A3BE4],
    [0xBA3BF050, 0x7EFB2A98, 0xA1F1651D, 0x39AF0176, 0x66CA593E, 0x82430E88, 0x8CEE8619, 0x456F9FB4],
    [0x7D84A5C3, 0x3B8B5EBE, 0xE06F75D8, 0x85C12073, 0x401A449F, 0x56C16AA6, 0x4ED3AA62, 0x363F7706],
    [0x1BFEDF72, 0x429B023D, 0x37D0D724, 0xD00A1248, 0xDB0FEAD3, 0x49F1C09B, 0x075372C9, 0x80991B7B],
];

// 末块封口常数（π 派生的固定常数）
// 末块压缩时加进待加密的链值，标记这是最后一块，阻断长度扩展
const FINAL_CONST: [u32; 8] = [
    0x8F02C1BA, 0xB7ED2F35, 0x61711891, 0xDE7A9041, 0x758EDD75, 0x47708A47, 0x07B0E7A5, 0x4B91FB25,
];

/// 前馈常数：π 十六进制小数第 129–136 个字，异或 (旧链值 + 常数) 阻断不动点
pub(crate) const FEED_CONST: [u32; 8] = [
    0x25D479D8, 0xF6E8DEF7, 0xE3FE501A, 0xB6794C3B,
    0x976CE0BD, 0x04C006BA, 0xC1A94FB6, 0x409F60C4,
];

/// XOR-Multiply-XOR，参考 MurmurHash3 那个 finalizer，用来搅匀 u32
fn xmx_finalize(x: u32) -> u32 {
    let mut x = x;
    x ^= x >> 16;
    x = x.wrapping_mul(0x045D_9F3B);
    x ^= x >> 16;
    x = x.wrapping_mul(0x045D_9F3B);
    x ^= x >> 16;
    x
}

// 字级工具：加载/存储 32 字节块到 8 个 u32

#[inline]
pub(crate) fn load_words(block: &[u8]) -> [u32; 8] {
    let mut w = [0u32; 8];
    for i in 0..8 {
        w[i] = u32::from_le_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    w
}

#[inline]
pub(crate) fn store_words(w: &[u32; 8]) -> [u8; BLOCK_SIZE] {
    let mut out = [0u8; BLOCK_SIZE];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&w[i].to_le_bytes());
    }
    out
}

// GM/HM 列混淆，跟块密码轮函数共用

/// 正向 GM 列混淆，偶数轮用
fn g_mix8(a: &mut [u32; 8]) {
    let s0 = a[0];
    let s1 = a[1];
    let s2 = a[2];
    let s3 = a[3];
    let s4 = a[4];
    let s5 = a[5];

    a[0] = s0.wrapping_add(rotr32(s2, GM_R5 as usize));
    a[1] = s1.wrapping_add(rotr32(s3, GM_R5 as usize));
    a[6] ^= a[0];
    a[7] ^= a[1];
    a[6] = rotr32(a[6], GM_R1 as usize);
    a[7] = rotr32(a[7], GM_R1 as usize);
    a[4] = s4.wrapping_add(rotr32(a[6], GM_R6 as usize));
    a[5] = s5.wrapping_add(rotr32(a[7], GM_R6 as usize));
    a[2] ^= a[4];
    a[3] ^= a[5];
    a[2] = rotr32(a[2], GM_R2 as usize);
    a[3] = rotr32(a[3], GM_R2 as usize);
    a[0] ^= rotr32(a[4], GM_R9 as usize);
    a[1] ^= rotr32(a[5], GM_R9 as usize);
    a[0] = a[0].wrapping_add(rotr32(a[2], GM_R7 as usize));
    a[1] = a[1].wrapping_add(rotr32(a[3], GM_R7 as usize));
    a[6] ^= a[0];
    a[7] ^= a[1];
    a[6] = rotr32(a[6], GM_R3 as usize);
    a[7] = rotr32(a[7], GM_R3 as usize);
    a[4] = a[4].wrapping_add(rotr32(a[6], GM_R8 as usize));
    a[5] = a[5].wrapping_add(rotr32(a[7], GM_R8 as usize));
    a[2] ^= a[4];
    a[3] ^= a[5];
    a[2] = rotr32(a[2], GM_R4 as usize);
    a[3] = rotr32(a[3], GM_R4 as usize);
}

/// 正向 HM 列混淆，奇数轮用
fn h_mix8(a: &mut [u32; 8]) {
    let s0 = a[0];
    let s1 = a[1];
    let s2 = a[2];
    let s3 = a[3];
    let s4 = a[4];
    let s5 = a[5];

    a[0] = s0.wrapping_add(rotr32(s2, HM_R5 as usize));
    a[1] = s1.wrapping_add(rotr32(s3, HM_R5 as usize));
    a[6] ^= a[0];
    a[7] ^= a[1];
    a[6] = rotr32(a[6], HM_R1 as usize);
    a[7] = rotr32(a[7], HM_R1 as usize);
    a[4] = s4.wrapping_add(rotr32(a[6], HM_R6 as usize));
    a[5] = s5.wrapping_add(rotr32(a[7], HM_R6 as usize));
    a[2] ^= a[4];
    a[3] ^= a[5];
    a[2] = rotr32(a[2], HM_R2 as usize);
    a[3] = rotr32(a[3], HM_R2 as usize);
    a[0] ^= rotr32(a[4], HM_R9 as usize);
    a[1] ^= rotr32(a[5], HM_R9 as usize);
    a[0] = a[0].wrapping_add(rotr32(a[2], HM_R7 as usize));
    a[1] = a[1].wrapping_add(rotr32(a[3], HM_R7 as usize));
    a[6] ^= a[0];
    a[7] ^= a[1];
    a[6] = rotr32(a[6], HM_R3 as usize);
    a[7] = rotr32(a[7], HM_R3 as usize);
    a[4] = a[4].wrapping_add(rotr32(a[6], HM_R8 as usize));
    a[5] = a[5].wrapping_add(rotr32(a[7], HM_R8 as usize));
    a[2] ^= a[4];
    a[3] ^= a[5];
    a[2] = rotr32(a[2], HM_R4 as usize);
    a[3] = rotr32(a[3], HM_R4 as usize);
}

// ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
fn shift_rows(a: &mut [u32; 8]) {
    let t = a[0]; a[0] = a[2]; a[2] = a[7]; a[7] = a[1];
    a[1] = a[5]; a[5] = a[4]; a[4] = a[3]; a[3] = a[6]; a[6] = t;
}

// 逆 ShiftRows：8-循环置换的逆
fn inv_shift_rows(a: &mut [u32; 8]) {
    let t = a[0]; a[0] = a[6]; a[6] = a[3]; a[3] = a[4];
    a[4] = a[5]; a[5] = a[1]; a[1] = a[7]; a[7] = a[2]; a[2] = t;
}

// 块密码

struct BlockCipher {
    pub(crate) round_keys: [u32; MAX_ROUND_KEYS * 2], // 72 个 uint64 = 144 个 u32
    pub(crate) rounds: usize,
}

impl BlockCipher {
    fn new(key: &[u8]) -> Self {
        // 密钥必须是 32 字节，短密钥补零会静默派生出与调用方预期不符的轮密钥，直接拒绝
        assert_eq!(
            key.len(),
            KEY_SIZE,
            "bastion: key must be {} bytes, got {}",
            KEY_SIZE,
            key.len()
        );
        let mut rk = [0u32; MAX_ROUND_KEYS * 2];
        expand_key(key, &mut rk);
        BlockCipher {
            round_keys: rk,
            rounds: DEFAULT_ROUNDS,
        }
    }

    /// 取第 k 个 uint64 轮密钥，拆成两个 u32（低 32 位和高 32 位）
    #[inline]
    fn key_at(&self, k: usize) -> (u32, u32) {
        (self.round_keys[2 * k], self.round_keys[2 * k + 1])
    }

    fn encrypt_block(&self, src: &[u8]) -> [u8; BLOCK_SIZE] {
        let mut a = load_words(src);
        self.crypt_core(&mut a, true);
        store_words(&a)
    }

    fn decrypt_block(&self, src: &[u8]) -> [u8; BLOCK_SIZE] {
        let mut a = load_words(src);
        self.crypt_core(&mut a, false);
        store_words(&a)
    }

    // 单块加解密核心，encrypt=true 走正向轮，false 走逆轮
    #[inline]
    fn crypt_core(&self, a: &mut [u32; 8], encrypt: bool) {
        if encrypt {
            // 输入白化，用 round_keys[0..8] 异或
            for (j, aj) in a.iter_mut().enumerate() {
                *aj ^= self.round_keys[j];
            }
            let mut ki = 4usize;
            for r in 0..self.rounds {
                if r % 2 == 0 {
                    g_mix8(a);
                } else {
                    h_mix8(a);
                }
                shift_rows(a);
                // 圆周率派生的固定轮常数在 expand_key 里已经异或到轮密钥里了，这里不用再管 S-box
                let (k0, k1) = self.key_at(ki);
                let (k2, k3) = self.key_at(ki + 1);
                let (k4, k5) = self.key_at(ki + 2);
                let (k6, k7) = self.key_at(ki + 3);
                a[0] ^= k0;
                a[1] ^= k1;
                a[2] ^= k2;
                a[3] ^= k3;
                a[4] ^= k4;
                a[5] ^= k5;
                a[6] ^= k6;
                a[7] ^= k7;
                ki += 4;
            }
            // 输出白化
            ki = 4 + self.rounds * 4;
            let (k0, k1) = self.key_at(ki);
            let (k2, k3) = self.key_at(ki + 1);
            let (k4, k5) = self.key_at(ki + 2);
            let (k6, k7) = self.key_at(ki + 3);
            a[0] ^= k0;
            a[1] ^= k1;
            a[2] ^= k2;
            a[3] ^= k3;
            a[4] ^= k4;
            a[5] ^= k5;
            a[6] ^= k6;
            a[7] ^= k7;
        } else {
            // 输出白化解除，round_keys 里已经合并了圆周率派生的固定轮常数
            let mut ki = 4 + self.rounds * 4;
            let (k0, k1) = self.key_at(ki);
            let (k2, k3) = self.key_at(ki + 1);
            let (k4, k5) = self.key_at(ki + 2);
            let (k6, k7) = self.key_at(ki + 3);
            a[0] ^= k0;
            a[1] ^= k1;
            a[2] ^= k2;
            a[3] ^= k3;
            a[4] ^= k4;
            a[5] ^= k5;
            a[6] ^= k6;
            a[7] ^= k7;
            for r in (0..self.rounds).rev() {
                ki = 4 + r * 4;
                let (k0, k1) = self.key_at(ki);
                let (k2, k3) = self.key_at(ki + 1);
                let (k4, k5) = self.key_at(ki + 2);
                let (k6, k7) = self.key_at(ki + 3);
                a[0] ^= k0;
                a[1] ^= k1;
                a[2] ^= k2;
                a[3] ^= k3;
                a[4] ^= k4;
                a[5] ^= k5;
                a[6] ^= k6;
                a[7] ^= k7;
                // InvShiftRows：奇偶解交织的逆
                inv_shift_rows(a);
                if r % 2 == 0 {
                    g_mix8_inv(a);
                } else {
                    h_mix8_inv(a);
                }
            }
            // 输入白化解除
            for (j, aj) in a.iter_mut().enumerate() {
                *aj ^= self.round_keys[j];
            }
        }
    }

    // 4 路 ILP 批量加解密：4 个独立状态展开成 4 组数组，编译器可以交错指令
    // 4 个块互不依赖，对应 C++ 的 encryptBlocksBatch4 / decryptBlocksBatch4
}

// 平台化安全清零用到的系统 API：
// Windows 的 SecureZeroMemory 无 DLL 导出符号不可 FFI，走 write_volatile 兜底，语义与 SDK 内联一致

// Apple：C11 附录 K 的 memset_s，系统保证写入不被优化
#[cfg(target_vendor = "apple")]
extern "C" {
    fn memset_s(dst: *mut std::ffi::c_void, dst_size: usize, ch: i32, count: usize) -> i32;
}

// Linux/BSD/Android：explicit_bzero，系统保证写入不被优化
#[cfg(all(
    unix,
    not(target_vendor = "apple"),
    any(
        target_os = "linux",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "android"
    )
))]
extern "C" {
    fn explicit_bzero(s: *mut std::ffi::c_void, n: usize);
}

// 平台清零入口：上面声明的 API 各写一份实现

#[cfg(target_vendor = "apple")]
unsafe fn platform_zero(ptr: *mut u8, len: usize) {
    let _ = memset_s(ptr as *mut std::ffi::c_void, len, 0, len);
}

#[cfg(all(
    unix,
    not(target_vendor = "apple"),
    any(
        target_os = "linux",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "android"
    )
))]
unsafe fn platform_zero(ptr: *mut u8, len: usize) {
    explicit_bzero(ptr as *mut std::ffi::c_void, len);
}

// 兜底（含 Windows）：write_volatile 阻止编译器优化掉写入，写完加编译器屏障
#[cfg(not(any(
    target_vendor = "apple",
    all(
        unix,
        not(target_vendor = "apple"),
        any(
            target_os = "linux",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly",
            target_os = "android"
        )
    )
)))]
unsafe fn platform_zero(ptr: *mut u8, len: usize) {
    for i in 0..len {
        std::ptr::write_volatile(ptr.add(i), 0);
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

// 安全清零内存：优先平台 API，没有平台 API 时走 platform_zero 里的 volatile 兜底
fn secure_zero(buf: &mut [u8]) {
    unsafe { platform_zero(buf.as_mut_ptr(), buf.len()) }
}

// Drop 时自动清零轮密钥，不管函数怎么返回都能擦除
impl Drop for BlockCipher {
    fn drop(&mut self) {
        // 轮密钥按字节整体清零，走平台安全清零路径
        unsafe {
            platform_zero(
                self.round_keys.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(&self.round_keys),
            );
        }
        self.rounds = 0;
    }
}

// 逆混合（跟 Go 的 InvG/InvH 轮逐行对应）

fn g_mix8_inv(a: &mut [u32; 8]) {
    let mut s0 = a[0];
    let mut s1 = a[1];
    let mut s2 = a[2];
    let mut s3 = a[3];
    let mut s4 = a[4];
    let mut s5 = a[5];
    let mut s6 = a[6];
    let mut s7 = a[7];

    s2 = rotl32(s2, GM_R4 as usize) ^ s4;
    s3 = rotl32(s3, GM_R4 as usize) ^ s5;
    s4 = s4.wrapping_sub(rotr32(s6, GM_R8 as usize));
    s5 = s5.wrapping_sub(rotr32(s7, GM_R8 as usize));
    s6 = rotl32(s6, GM_R3 as usize) ^ s0;
    s7 = rotl32(s7, GM_R3 as usize) ^ s1;
    s0 = s0.wrapping_sub(rotr32(s2, GM_R7 as usize));
    s1 = s1.wrapping_sub(rotr32(s3, GM_R7 as usize));
    s0 ^= rotr32(s4, GM_R9 as usize);
    s1 ^= rotr32(s5, GM_R9 as usize);
    s2 = rotl32(s2, GM_R2 as usize) ^ s4;
    s3 = rotl32(s3, GM_R2 as usize) ^ s5;
    s4 = s4.wrapping_sub(rotr32(s6, GM_R6 as usize));
    s5 = s5.wrapping_sub(rotr32(s7, GM_R6 as usize));
    s6 = rotl32(s6, GM_R1 as usize) ^ s0;
    s7 = rotl32(s7, GM_R1 as usize) ^ s1;
    s0 = s0.wrapping_sub(rotr32(s2, GM_R5 as usize));
    s1 = s1.wrapping_sub(rotr32(s3, GM_R5 as usize));

    a[0] = s0;
    a[1] = s1;
    a[2] = s2;
    a[3] = s3;
    a[4] = s4;
    a[5] = s5;
    a[6] = s6;
    a[7] = s7;
}

fn h_mix8_inv(a: &mut [u32; 8]) {
    let mut s0 = a[0];
    let mut s1 = a[1];
    let mut s2 = a[2];
    let mut s3 = a[3];
    let mut s4 = a[4];
    let mut s5 = a[5];
    let mut s6 = a[6];
    let mut s7 = a[7];

    s2 = rotl32(s2, HM_R4 as usize) ^ s4;
    s3 = rotl32(s3, HM_R4 as usize) ^ s5;
    s4 = s4.wrapping_sub(rotr32(s6, HM_R8 as usize));
    s5 = s5.wrapping_sub(rotr32(s7, HM_R8 as usize));
    s6 = rotl32(s6, HM_R3 as usize) ^ s0;
    s7 = rotl32(s7, HM_R3 as usize) ^ s1;
    s0 = s0.wrapping_sub(rotr32(s2, HM_R7 as usize));
    s1 = s1.wrapping_sub(rotr32(s3, HM_R7 as usize));
    s0 ^= rotr32(s4, HM_R9 as usize);
    s1 ^= rotr32(s5, HM_R9 as usize);
    s2 = rotl32(s2, HM_R2 as usize) ^ s4;
    s3 = rotl32(s3, HM_R2 as usize) ^ s5;
    s4 = s4.wrapping_sub(rotr32(s6, HM_R6 as usize));
    s5 = s5.wrapping_sub(rotr32(s7, HM_R6 as usize));
    s6 = rotl32(s6, HM_R1 as usize) ^ s0;
    s7 = rotl32(s7, HM_R1 as usize) ^ s1;
    s0 = s0.wrapping_sub(rotr32(s2, HM_R5 as usize));
    s1 = s1.wrapping_sub(rotr32(s3, HM_R5 as usize));

    a[0] = s0;
    a[1] = s1;
    a[2] = s2;
    a[3] = s3;
    a[4] = s4;
    a[5] = s5;
    a[6] = s6;
    a[7] = s7;
}

fn expand_key_words(m: &[u32; 8], rk: &mut [u32; MAX_ROUND_KEYS * 2]) {
    // 8 个密钥字直接铺进轮密钥前 8 个字
    rk[..8].copy_from_slice(m);
    let n = MAX_ROUND_KEYS * 2;
    let mut i = 8usize;
    while i < n {
        let mut temp = rk[i - 1];
        if i.is_multiple_of(8) {
            temp = rotl32(temp, 8);
            temp = sbox_word_apply32(temp);
        } else if i.is_multiple_of(4) {
            temp = sbox_word_apply32(temp);
            temp = rotl32(temp, 16);
            temp = temp.wrapping_add(rotl32(temp, 7));
        } else {
            temp = xmx_finalize(temp);
        }
        rk[i] = rk[i - 8] ^ temp;
        i += 1;
    }
    // 把圆周率派生的固定轮常数异或到每轮基址上
    for (r, sc_row) in ROUND_CONSTANTS.iter().enumerate() {
        let base = (r + 1) * 8;
        for j in 0..8 {
            rk[base + j] ^= sc_row[j];
        }
    }
}

fn expand_key(key: &[u8], rk: &mut [u32; MAX_ROUND_KEYS * 2]) {
    // 装载密钥，小端序 8 个 u32（入口已校验 key 长度为 32 字节）
    let mut kb = [0u8; KEY_SIZE];
    kb.copy_from_slice(key);
    let mut m = [0u32; 8];
    for i in 0..8 {
        m[i] = u32::from_le_bytes([kb[4 * i], kb[4 * i + 1], kb[4 * i + 2], kb[4 * i + 3]]);
    }
    expand_key_words(&m, rk);
    // kb 是主密钥的栈副本，装载完就清掉
    secure_zero(&mut kb);
}

// 哈希压缩

// 轻量密钥映射：8 个消息字经 xmx 掺搅与 S 盒混淆映射成 8 个白化字
// 成本远低于完整密钥扩展，S 盒步骤阻断消息字到白化字的高概率线性/差分通路
fn hash_key_map(out: &mut [u32; 8], m: &[u32; 8]) {
    let mut w = *m;

    // 4 次圆周平移，让每个消息字的影响扩散到全部 8 个白化字
    for _ in 0..4 {
        let mut temp = w[7];
        for i in (1..8).rev() {
            temp = w[i - 1] ^ xmx_finalize(temp);
            w[i - 1] ^= temp;
        }
        w[7] ^= xmx_finalize(temp);
        // 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
        w[3] = sbox_word_apply32(w[3]);
        w[6] = sbox_word_apply32(w[6]);
    }
    *out = w;
}

/// 压缩一个 64 字节消息块：前 32 字节进前 8 轮、后 32 字节进后 8 轮，链值逐轮吸收加密白化字
fn arx_compress(state: &mut [u32; 8], block: &[u8], last: bool) {
    let mut mlo = [0u32; 8];
    let mut mhi = [0u32; 8];
    for i in 0..8 {
        mlo[i] = u32::from_le_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
        mhi[i] = u32::from_le_bytes([
            block[32 + 4 * i],
            block[32 + 4 * i + 1],
            block[32 + 4 * i + 2],
            block[32 + 4 * i + 3],
        ]);
    }

    // 两半消息各自映射成 8 个白化字，分别作为前 8 轮与后 8 轮的密钥材料
    let mut wlo = [0u32; 8];
    let mut whi = [0u32; 8];
    hash_key_map(&mut wlo, &mlo);
    hash_key_map(&mut whi, &mhi);
    arx_compress_with_w64(state, &wlo, &whi, last);
}

// 一轮：Mix → ShiftRows → 白化字复合注入
// 轮号是编译期常量，白化字序号 (3r+j) mod 8 与轮常数行都直接写成常量
macro_rules! hash_round {
    ($r:expr, $a:ident, $w:ident) => {{
        if ($r) % 2 == 0 {
            g_mix8(&mut $a);
        } else {
            h_mix8(&mut $a);
        }
        shift_rows(&mut $a);
        $a[0] = $a[0].wrapping_add($w[(3 * ($r) + 0) & 7] ^ ROUND_CONSTANTS[$r][0]);
        $a[1] = $a[1].wrapping_add($w[(3 * ($r) + 1) & 7] ^ ROUND_CONSTANTS[$r][1]);
        $a[2] = $a[2].wrapping_add($w[(3 * ($r) + 2) & 7] ^ ROUND_CONSTANTS[$r][2]);
        $a[3] = $a[3].wrapping_add($w[(3 * ($r) + 3) & 7] ^ ROUND_CONSTANTS[$r][3]);
        $a[4] = $a[4].wrapping_add($w[(3 * ($r) + 4) & 7] ^ ROUND_CONSTANTS[$r][4]);
        $a[5] = $a[5].wrapping_add($w[(3 * ($r) + 5) & 7] ^ ROUND_CONSTANTS[$r][5]);
        $a[6] = $a[6].wrapping_add($w[(3 * ($r) + 6) & 7] ^ ROUND_CONSTANTS[$r][6]);
        $a[7] = $a[7].wrapping_add($w[(3 * ($r) + 7) & 7] ^ ROUND_CONSTANTS[$r][7]);
    }};
}

// 后半 8 轮：注入序号换成 (5r+j) mod 8
macro_rules! hash_round_hi {
    ($r:expr, $a:ident, $w:ident) => {{
        if ($r) % 2 == 0 {
            g_mix8(&mut $a);
        } else {
            h_mix8(&mut $a);
        }
        shift_rows(&mut $a);
        $a[0] = $a[0].wrapping_add($w[(5 * ($r - 8) + 0) & 7] ^ ROUND_CONSTANTS[$r][0]);
        $a[1] = $a[1].wrapping_add($w[(5 * ($r - 8) + 1) & 7] ^ ROUND_CONSTANTS[$r][1]);
        $a[2] = $a[2].wrapping_add($w[(5 * ($r - 8) + 2) & 7] ^ ROUND_CONSTANTS[$r][2]);
        $a[3] = $a[3].wrapping_add($w[(5 * ($r - 8) + 3) & 7] ^ ROUND_CONSTANTS[$r][3]);
        $a[4] = $a[4].wrapping_add($w[(5 * ($r - 8) + 4) & 7] ^ ROUND_CONSTANTS[$r][4]);
        $a[5] = $a[5].wrapping_add($w[(5 * ($r - 8) + 5) & 7] ^ ROUND_CONSTANTS[$r][5]);
        $a[6] = $a[6].wrapping_add($w[(5 * ($r - 8) + 6) & 7] ^ ROUND_CONSTANTS[$r][6]);
        $a[7] = $a[7].wrapping_add($w[(5 * ($r - 8) + 7) & 7] ^ ROUND_CONSTANTS[$r][7]);
    }};
}

/// 两半白化字已算好时的压缩主体，16 轮按编译期轮号展开
fn arx_compress_with_w64(state: &mut [u32; 8], wlo: &[u32; 8], whi: &[u32; 8], last: bool) {
    // 保存旧状态用于前馈，末块把封口常数加进待加密的链值
    let old = *state;
    let mut a = old;
    if last {
        for i in 0..8 {
            a[i] = a[i].wrapping_add(FINAL_CONST[i]);
        }
    }

    // 输入白化：两半一起异或，后半消息差也进入第 0 轮
    for i in 0..8 {
        a[i] ^= wlo[i] ^ whi[i];
    }

    // 16 轮 G/H Mix + ShiftRows + 白化字注入，无栈上轮密钥、无密钥扩展
    hash_round!(0, a, wlo);
    hash_round!(1, a, wlo);
    hash_round!(2, a, wlo);
    hash_round!(3, a, wlo);
    hash_round!(4, a, wlo);
    hash_round!(5, a, wlo);
    hash_round!(6, a, wlo);
    hash_round!(7, a, wlo);
    hash_round_hi!(8, a, whi);
    hash_round_hi!(9, a, whi);
    hash_round_hi!(10, a, whi);
    hash_round_hi!(11, a, whi);
    hash_round_hi!(12, a, whi);
    hash_round_hi!(13, a, whi);
    hash_round_hi!(14, a, whi);
    hash_round_hi!(15, a, whi);

    // 前馈：加密结果与（旧链值 + 前馈常数）异或，置换输出为 0 不再产生不动点
    for i in 0..8 {
        state[i] = a[i] ^ (old[i].wrapping_add(FEED_CONST[i]));
    }
}

// 树形哈希：1 KiB chunk 内部顺序压缩，chunk 之间用 8 链 SIMD 并行（无 AVX2 时按
// 两个 4 链半区或标量），最后二进制树合并
pub(crate) const HASH_CHUNK_SIZE: usize = 1024;
const HASH_GROUP_CHUNKS: usize = 8;
const HASH_GROUP_SIZE: usize = HASH_CHUNK_SIZE * HASH_GROUP_CHUNKS;
const HASH_TREE_MAX_DEPTH: usize = 64;

// 三个域分离 IV：基础 IV 分别异或 chunk/parent/root 固定常数
const HASH_IV_CHUNK: [u32; 8] = [
    0xF43E9FDE, 0xC42DD290, 0xCFF23312, 0xF9A23D0E,
    0x4A8967EC, 0x579B45DD, 0x9A6813C0, 0x9952632C,
];
const HASH_IV_PARENT: [u32; 8] = [
    0x4E368CEF, 0x3EC4A656, 0x2F77795C, 0xA63F867E,
    0xF5076A5D, 0xB29A595C, 0x17AD2333, 0xB7AEA190,
];
const HASH_IV_ROOT: [u32; 8] = [
    0x2F21C781, 0x83B7BDF2, 0x823A95BD, 0x91A6F956,
    0x91A27BC8, 0x52793851, 0x20070C1E, 0xEEA7C40E,
];

#[derive(Clone, Copy, Default)]
struct HashNode {
    cv: [u32; 8],
    start: u64,
    count: u64,
}

fn hash_cv_to_bytes(cv: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&cv[i].to_le_bytes());
    }
    out
}

// 一个 chunk 的链值：chunk 索引和字节长度异或进 chunk IV，
// 数据按 64 字节块顺序压缩，尾块补零
fn hash_chunk_cv(data: &[u8], index: u64) -> [u32; 8] {
    let mut st = HASH_IV_CHUNK;
    st[0] ^= index as u32;
    st[1] ^= (index >> 32) as u32;
    st[2] ^= data.len() as u32;
    st[3] ^= (data.len() as u64 >> 32) as u32;

    if data.is_empty() {
        arx_compress(&mut st, &[0u8; 64], true);
        return st;
    }

    // 按 64 字节块顺序压缩，尾块补零；真实长度已绑进 chunk IV
    let blocks = data.len().div_ceil(64);
    for b in 0..blocks {
        let off = b * 64;
        let last = b + 1 == blocks;
        if off + 64 <= data.len() {
            arx_compress(&mut st, &data[off..off + 64], last);
        } else {
            let mut tail = [0u8; 64];
            tail[..data.len() - off].copy_from_slice(&data[off..]);
            arx_compress(&mut st, &tail, last);
        }
    }
    st
}

// 4 个完整 chunk 并行算链值，复用 4 链 SIMD 压缩；data 覆盖连续 4 个 chunk（4 KiB）
fn hash_chunk_cv4x(data: &[u8], first_index: u64) -> [[u32; 8]; 4] {
    let mut states = [HASH_IV_CHUNK; 4];
    // chunk 索引和长度异或进各自链的 chunk IV
    for (lane, st) in states.iter_mut().enumerate() {
        let index = first_index + lane as u64;
        st[0] ^= index as u32;
        st[1] ^= (index >> 32) as u32;
        st[2] ^= HASH_CHUNK_SIZE as u32;
    }

    // 4 条链的两半白化字都只依赖消息块，下一块提前算，4 路乘法链与当前块压缩错开；
    // 双缓冲按奇偶下标轮换，免去每块整体复制白化字
    let mut blocks = [[0u8; 64]; 4];
    let mut w_buf_lo = [[[0u32; 4]; 8]; 2];
    let mut w_buf_hi = [[[0u32; 4]; 8]; 2];
    let mut cur = 0usize;
    for (lane, block) in blocks.iter_mut().enumerate() {
        let off = lane * HASH_CHUNK_SIZE;
        block.copy_from_slice(&data[off..off + 64]);
    }
    hash_key_map4x(&blocks, 0, &mut w_buf_lo[cur]);
    hash_key_map4x(&blocks, 32, &mut w_buf_hi[cur]);

    for b in 0..HASH_CHUNK_SIZE / 64 {
        let last = b == HASH_CHUNK_SIZE / 64 - 1;
        if !last {
            for (lane, block) in blocks.iter_mut().enumerate() {
                let off = lane * HASH_CHUNK_SIZE + (b + 1) * 64;
                block.copy_from_slice(&data[off..off + 64]);
            }
            hash_key_map4x(&blocks, 0, &mut w_buf_lo[cur ^ 1]);
            hash_key_map4x(&blocks, 32, &mut w_buf_hi[cur ^ 1]);
        }
        arx_compress4x_with_w(&mut states, &w_buf_lo[cur], &w_buf_hi[cur], last);
        if !last {
            cur ^= 1;
        }
    }
    states
}

// 轻量密钥映射的 8 链版本：8 条链的消息块各自映射成白化字，
// 转置成 [字][链] 布局；映射内部是串行乘法依赖链，交错后 CPU 乱序执行同时调度 8 路
#[cfg(target_arch = "x86_64")]
fn hash_key_map8x(data: &[u8], block_off: usize, w_t: &mut [[u32; 8]; 8]) {
    // 有 AVX2 时乘法链 8 条链一次算完，S 盒仍在标量侧查表
    if simd::hash_avx2_available() {
        unsafe { simd::hash_key_map8x_avx2(data, block_off, w_t); }
        return;
    }

    let mut lane_w = [[0u32; 8]; 8];
    for (lane, row) in lane_w.iter_mut().enumerate() {
        let base = lane * HASH_CHUNK_SIZE + block_off;
        for i in 0..8 {
            let b = &data[base + 4 * i..base + 4 * i + 4];
            row[i] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
    }

    for _ in 0..4 {
        let mut t = [0u32; 8];
        for lane in 0..8 {
            t[lane] = lane_w[lane][7];
        }
        for i in (1..8).rev() {
            for lane in 0..8 {
                t[lane] = lane_w[lane][i - 1] ^ xmx_finalize(t[lane]);
                lane_w[lane][i - 1] ^= t[lane];
            }
        }
        for lane in 0..8 {
            lane_w[lane][7] ^= xmx_finalize(t[lane]);
            // 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
            lane_w[lane][3] = sbox_word_apply32(lane_w[lane][3]);
            lane_w[lane][6] = sbox_word_apply32(lane_w[lane][6]);
        }
    }

    for j in 0..8 {
        for lane in 0..8 {
            w_t[j][lane] = lane_w[lane][j];
        }
    }
}

// 8 个完整 chunk 并行算链值：AVX2 走 8 链压缩，其余平台按两个 4 链半区；
// data 覆盖连续 8 个 chunk（8 KiB）
#[cfg(target_arch = "x86_64")]
fn hash_chunk_cv8x(data: &[u8], first_index: u64) -> [[u32; 8]; 8] {
    let mut cvs = [[0u32; 8]; 8];

    if simd::hash_avx2_available() {
        // 状态按 [字][链] 布局，chunk 索引和长度异或进各自链的 chunk IV
        let mut st_w = [[0u32; 8]; 8];
        for (i, row) in st_w.iter_mut().enumerate() {
            *row = [HASH_IV_CHUNK[i]; 8];
        }
        for (lane, index) in (0u64..8).map(|lane| (lane, first_index + lane)) {
            st_w[0][lane as usize] ^= index as u32;
            st_w[1][lane as usize] ^= (index >> 32) as u32;
            st_w[2][lane as usize] ^= HASH_CHUNK_SIZE as u32;
        }

        // 8 条链的两半白化字只依赖消息块，下一块提前算，与当前块的压缩错开；
        // 双缓冲按奇偶下标轮换，免去每块整体复制白化字
        let mut w_buf_lo = [[[0u32; 8]; 8]; 2];
        let mut w_buf_hi = [[[0u32; 8]; 8]; 2];
        let mut cur = 0usize;
        hash_key_map8x(data, 0, &mut w_buf_lo[cur]);
        hash_key_map8x(data, 32, &mut w_buf_hi[cur]);
        for b in 0..HASH_CHUNK_SIZE / 64 {
            let last = b == HASH_CHUNK_SIZE / 64 - 1;
            if !last {
                hash_key_map8x(data, (b + 1) * 64, &mut w_buf_lo[cur ^ 1]);
                hash_key_map8x(data, (b + 1) * 64 + 32, &mut w_buf_hi[cur ^ 1]);
            }
            // SAFETY: st_w/密钥都是定长数组，长度与 SIMD 实现约定一致
            unsafe { simd::hash_compress8x(&mut st_w, &w_buf_lo[cur], &w_buf_hi[cur], last); }
            if !last {
                cur ^= 1;
            }
        }
        for lane in 0..8 {
            for i in 0..8 {
                cvs[lane][i] = st_w[i][lane];
            }
        }
        return cvs;
    }

    // 无 AVX2：两个 4 链半区（SSE2/NEON 都吃这套）
    let half = hash_chunk_cv4x(&data[..4 * HASH_CHUNK_SIZE], first_index);
    cvs[..4].copy_from_slice(&half);
    let half = hash_chunk_cv4x(&data[4 * HASH_CHUNK_SIZE..], first_index + 4);
    cvs[4..].copy_from_slice(&half);
    cvs
}

// 非 x86_64 平台：aarch64 走两个 NEON 4 链半区，其余架构逐 chunk 标量
#[cfg(not(target_arch = "x86_64"))]
fn hash_chunk_cv8x(data: &[u8], first_index: u64) -> [[u32; 8]; 8] {
    let mut cvs = [[0u32; 8]; 8];
    #[cfg(target_arch = "aarch64")]
    {
        let half = hash_chunk_cv4x(&data[..4 * HASH_CHUNK_SIZE], first_index);
        cvs[..4].copy_from_slice(&half);
        let half = hash_chunk_cv4x(&data[4 * HASH_CHUNK_SIZE..], first_index + 4);
        cvs[4..].copy_from_slice(&half);
        return cvs;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for lane in 0..8 {
            cvs[lane] = hash_chunk_cv(
                &data[lane * HASH_CHUNK_SIZE..(lane + 1) * HASH_CHUNK_SIZE],
                first_index + lane as u64,
            );
        }
        cvs
    }
}

// 父节点：左右链值做域分离压缩，子树起点/块数异或进 parent IV
fn hash_parent_cv(left: &[u32; 8], right: &[u32; 8], start: u64, count: u64) -> [u32; 8] {
    let mut st = HASH_IV_PARENT;
    st[0] ^= start as u32;
    st[1] ^= (start >> 32) as u32;
    st[2] ^= count as u32;
    st[3] ^= (count >> 32) as u32;

    let mut block = [0u8; 64];
    block[..32].copy_from_slice(&hash_cv_to_bytes(left));
    block[32..].copy_from_slice(&hash_cv_to_bytes(right));
    arx_compress(&mut st, &block, true);
    st
}

// 4 对父节点批量合并：4 条链先同拍压左链值再同拍压右链值，
// 各对的两次压缩仍按对内先后依赖，对与对之间相互独立
fn hash_parent_cv4x(
    lefts: &[[u32; 8]; 4],
    rights: &[[u32; 8]; 4],
    first_start: u64,
    count: u64,
) -> [[u32; 8]; 4] {
    let mut states = [[0u32; 8]; 4];
    for (i, st) in states.iter_mut().enumerate() {
        let start = first_start + 2 * i as u64;
        *st = HASH_IV_PARENT;
        st[0] ^= start as u32;
        st[1] ^= (start >> 32) as u32;
        st[2] ^= count as u32;
        st[3] ^= (count >> 32) as u32;
    }

    let mut blocks = [[0u8; 64]; 4];
    for i in 0..4 {
        blocks[i][..32].copy_from_slice(&hash_cv_to_bytes(&lefts[i]));
        blocks[i][32..].copy_from_slice(&hash_cv_to_bytes(&rights[i]));
    }

    arx_compress4x(&mut states, &blocks, true);
    states
}

// 哈希并行批次达到这么多组（即这么多个 8KiB）才值得跨线程分发，
// 小批次线程同步开销超过收益，直接在主线程算完
const HASH_MIN_GROUPS_FOR_PARALLEL: usize = 16;

/// 算哈希，输入走流式，边读边压缩，不整块载入内存
fn hash<R: Read>(input: &mut R) -> io::Result<[u8; HASH_SIZE]> {
    let mut h = HashState::new();
    // 缓冲按线程复用，小输入不必每次开 4MB 再清零
    with_stream_buf_a(|buf| -> io::Result<()> {
        loop {
            let n = input.read(buf)?;
            if n == 0 {
                break;
            }
            // 回调返回的长度超过缓冲容量说明实现有问题，直接按错误返回，避免切片越界
            if n > buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "reader returned more bytes than buffer",
                ));
            }
            h.write(&buf[..n]);
        }
        Ok(())
    })?;
    Ok(h.sum())
}

// HMAC

struct Hmac {
    inner: HashState,
    outer: HashState,
    opad: [u8; HMAC_BLOCK_SIZE],
}

// 树形哈希的增量状态，缓冲区装 4 个 chunk，栈保存已完成的子树
struct HashState {
    buf: [u8; HASH_GROUP_SIZE],
    buf_len: usize,
    total_bytes: u64,
    chunk_index: u64,
    stack: [HashNode; HASH_TREE_MAX_DEPTH],
    stack_len: usize,
}

impl HashState {
    fn new() -> Self {
        HashState {
            buf: [0u8; HASH_GROUP_SIZE],
            buf_len: 0,
            total_bytes: 0,
            chunk_index: 0,
            stack: [HashNode::default(); HASH_TREE_MAX_DEPTH],
            stack_len: 0,
        }
    }

    fn reset(&mut self) {
        self.buf_len = 0;
        self.total_bytes = 0;
        self.chunk_index = 0;
        self.stack_len = 0;
    }
}

// 状态可能含 HMAC 的 ipad/opad 派生值或密钥材料缓冲，丢弃时走平台安全清零
impl Drop for HashState {
    fn drop(&mut self) {
        unsafe {
            platform_zero(self.buf.as_mut_ptr(), self.buf.len());
            platform_zero(
                self.stack.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(&self.stack),
            );
        }
        self.buf_len = 0;
    }
}

impl HashState {
    fn write(&mut self, mut data: &[u8]) {
        self.total_bytes += data.len() as u64;

        // 缓冲区有残留先补成一组；拼满立即吸收，后面还要复用缓冲区装尾部零头
        if self.buf_len > 0 {
            let space = HASH_GROUP_SIZE - self.buf_len;
            let take = space.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == HASH_GROUP_SIZE {
                let cvs = hash_chunk_cv8x(&self.buf, self.chunk_index);
                self.push_group_cvs(&cvs);
                self.chunk_index += HASH_GROUP_CHUNKS as u64;
                self.buf_len = 0;
            }
        }

        // 对齐部分按组切片攒批，攒够并行门槛一次性跨线程分发；
        // 组直接引用输入数据，不再逐组拷贝进组列表
        let mut groups: Vec<&[u8]> = Vec::new();
        while data.len() >= HASH_GROUP_SIZE {
            groups.push(&data[..HASH_GROUP_SIZE]);
            data = &data[HASH_GROUP_SIZE..];

            // 单次 write 攒组上限：超过就先吸收，防止小输入写大块时组列表无限涨
            if groups.len() >= HASH_MIN_GROUPS_FOR_PARALLEL * HASH_GROUP_CHUNKS {
                self.absorb_groups_parallel(&groups);
                groups.clear();
            }
        }

        // 尾部零头进缓冲区；输入耗尽且缓冲区有残留时保持原样不动
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }

        if groups.len() >= HASH_MIN_GROUPS_FOR_PARALLEL {
            self.absorb_groups_parallel(&groups);
        } else {
            for group in &groups {
                self.absorb_slice(group);
            }
        }
    }

    // 吸收一组 8 个完整 chunk：8 链并行算链值，栈顶子树块数足够时组内
    // 批量配对合并，否则退回逐 chunk 压栈（两种节奏都与逐 chunk 参考一致）
    fn absorb_slice(&mut self, data: &[u8]) {
        let cvs = hash_chunk_cv8x(data, self.chunk_index);
        self.push_group_cvs(&cvs);
        self.chunk_index += HASH_GROUP_CHUNKS as u64;
    }

    // 压入一组 chunk 链值：栈顶子树块数足够时组内 4 对批量合并，否则退回逐 chunk 压栈保持树形状一致
    fn push_group_cvs(&mut self, cvs: &[[u32; 8]; 8]) {
        let first_start = self.chunk_index;
        if self.stack_len > 0 && self.stack[self.stack_len - 1].count < HASH_GROUP_CHUNKS as u64 {
            for (lane, cv) in cvs.iter().enumerate() {
                self.push_cv(*cv, first_start + lane as u64);
            }
            return;
        }
        let lefts = [cvs[0], cvs[2], cvs[4], cvs[6]];
        let rights = [cvs[1], cvs[3], cvs[5], cvs[7]];
        let parents = hash_parent_cv4x(&lefts, &rights, first_start, 2);
        for (i, cv) in parents.iter().enumerate() {
            self.push_node(HashNode {
                cv: *cv,
                start: first_start + 2 * i as u64,
                count: 2,
            });
        }
    }

    // 压入 4 个 chunk 链值：栈顶子树块数不小于 4 时 2 对批量合并，否则逐 chunk 压栈（尾部不足一组时用）
    fn push_group_cvs4(&mut self, cvs: &[[u32; 8]; 4]) {
        let first_start = self.chunk_index;
        if self.stack_len > 0 && self.stack[self.stack_len - 1].count < 4 {
            for (lane, cv) in cvs.iter().enumerate() {
                self.push_cv(*cv, first_start + lane as u64);
            }
            return;
        }
        let lefts = [cvs[0], cvs[2], cvs[0], cvs[0]];
        let rights = [cvs[1], cvs[3], cvs[0], cvs[0]];
        let parents = hash_parent_cv4x(&lefts, &rights, first_start, 2);
        for (i, cv) in parents.iter().take(2).enumerate() {
            self.push_node(HashNode {
                cv: *cv,
                start: first_start + 2 * i as u64,
                count: 2,
            });
        }
    }

    // 并行处理 groups：每段覆盖 2 的幂个组，worker 本地折叠出单根再按段顺序 push，
    // 树形状与逐 chunk 串行一致；段长受栈顶子树块数约束，余数组在主线程串行处理
    fn absorb_groups_parallel(&mut self, groups: &[&[u8]]) {
        if groups.is_empty() {
            return;
        }
        let base_index = self.chunk_index;
        // 段长不超过栈顶子树块数，否则逐 chunk 压栈会在段中途与栈顶合并；栈顶不足一组时整批退回串行
        let top_count = if self.stack_len > 0 {
            self.stack[self.stack_len - 1].count
        } else {
            u64::MAX
        };
        let max_gpw = (top_count as usize) / HASH_GROUP_CHUNKS;
        if max_gpw == 0 {
            for group in groups {
                self.absorb_slice(group);
            }
            return;
        }
        // 段大小 gpw 保持 2 的幂，段数不超过线程池容量（parallel_for 超容量
        // 时多出的索引不会执行，任务数必须预先压进容量内）
        let spawned = pool().spawned.load(Ordering::Relaxed);
        let mut gpw = 1usize;
        while gpw * 2 <= groups.len() && groups.len() / gpw > spawned && gpw * 2 <= max_gpw {
            gpw *= 2;
        }
        // 栈顶块数约束压住的段数仍超出线程池容量时，部分段不会执行，
        // 整批退回串行逐组吸收
        if groups.len() / gpw > spawned {
            for group in groups {
                self.absorb_slice(group);
            }
            return;
        }
        let full_groups = groups.len() / gpw * gpw;
        if full_groups > 0 {
            let segments = full_groups / gpw;
            let mut roots: Vec<HashNode> = vec![HashNode::default(); segments];
            // 各 worker 只写自己下标的槽位，区间互不重叠，批次屏障保证写完才返回
            struct RootsPtr(*mut HashNode);
            unsafe impl Send for RootsPtr {}
            unsafe impl Sync for RootsPtr {}
            impl RootsPtr {
                // 按下标直接写槽位，不构造整个 Vec 的可变引用
                unsafe fn set(&self, idx: usize, node: HashNode) {
                    std::ptr::write(self.0.add(idx), node);
                }
            }
            let roots_ptr = RootsPtr(roots.as_mut_ptr());
            parallel_for(segments, &|s| {
                let first = s * gpw;
                let mut local = HashState::new();
                local.chunk_index = base_index + first as u64 * HASH_GROUP_CHUNKS as u64;
                for group in &groups[first..first + gpw] {
                    local.absorb_slice(group);
                }
                unsafe { roots_ptr.set(s, local.stack[0]) };
            });

            for node in &roots {
                self.push_node(*node);
            }
            self.chunk_index = base_index + full_groups as u64 * HASH_GROUP_CHUNKS as u64;
        }

        // 余数组走原串行路径
        for group in &groups[full_groups..] {
            self.absorb_slice(group);
        }
    }

    // 压入一个已完成子树节点，凑满同高度的两棵子树就合并
    fn push_node(&mut self, node: HashNode) {
        self.stack[self.stack_len] = node;
        self.stack_len += 1;

        while self.stack_len >= 2 {
            let left = self.stack[self.stack_len - 2];
            let right = self.stack[self.stack_len - 1];
            if left.count != right.count {
                break;
            }
            let parent = hash_parent_cv(&left.cv, &right.cv, left.start, left.count + right.count);
            self.stack[self.stack_len - 2].cv = parent;
            self.stack[self.stack_len - 2].count = left.count + right.count;
            self.stack_len -= 1;
        }
    }

    // 压入一个 chunk 链值，凑满同高度的两棵子树就合并
    fn push_cv(&mut self, cv: [u32; 8], start: u64) {
        self.push_node(HashNode {
            cv,
            start,
            count: 1,
        });
    }

    // 从栈顶向右折叠成根，再做根域分离
    fn tree_root(&self) -> [u8; HASH_SIZE] {
        let mut root = self.stack[self.stack_len - 1];
        let mut len = self.stack_len - 1;
        while len > 0 {
            let left = self.stack[len - 1];
            let parent = hash_parent_cv(&left.cv, &root.cv, left.start, left.count + root.count);
            root.cv = parent;
            root.count += left.count;
            root.start = left.start;
            len -= 1;
        }

        // 从栈顶向右折叠成根，再做根域分离（chunk 总数和总字节数异或进 root IV）
        let mut st = HASH_IV_ROOT;
        st[0] ^= self.chunk_index as u32;
        st[1] ^= (self.chunk_index >> 32) as u32;
        st[2] ^= self.total_bytes as u32;
        st[3] ^= (self.total_bytes >> 32) as u32;

        // 根块 = 根链值 32 字节 + 32 字节零；零半的白化字是固定常量
        let mut root_block = [0u8; 64];
        root_block[..32].copy_from_slice(&hash_cv_to_bytes(&root.cv));
        arx_compress(&mut st, &root_block, true);
        hash_cv_to_bytes(&st)
    }

    fn sum(&self) -> [u8; HASH_SIZE] {
        let mut c = self.clone_state();

        // 缓冲区里的完整 chunk 每 4 个一批并行算链值（不足一组最多 7 个，余 1-3 个串行），
        // 短输入整体落在缓冲区时这条路径就是主热点
        let mut off = 0usize;
        while c.buf_len - off >= 4 * HASH_CHUNK_SIZE {
            let cvs = hash_chunk_cv4x(&c.buf[off..off + 4 * HASH_CHUNK_SIZE], c.chunk_index);
            c.push_group_cvs4(&cvs);
            c.chunk_index += 4;
            off += 4 * HASH_CHUNK_SIZE;
        }

        while c.buf_len - off >= HASH_CHUNK_SIZE {
            let cv = hash_chunk_cv(&c.buf[off..off + HASH_CHUNK_SIZE], c.chunk_index);
            c.push_cv(cv, c.chunk_index);
            c.chunk_index += 1;
            off += HASH_CHUNK_SIZE;
        }

        if off < c.buf_len {
            let cv = hash_chunk_cv(&c.buf[off..c.buf_len], c.chunk_index);
            c.push_cv(cv, c.chunk_index);
            c.chunk_index += 1;
        } else if c.chunk_index == 0 {
            // 空输入也占一个长度 0 的 chunk
            let cv = hash_chunk_cv(&[], 0);
            c.push_cv(cv, 0);
            c.chunk_index = 1;
        }

        c.tree_root()
    }

    fn clone_state(&self) -> HashState {
        HashState {
            buf: self.buf,
            buf_len: self.buf_len,
            total_bytes: self.total_bytes,
            chunk_index: self.chunk_index,
            stack: self.stack,
            stack_len: self.stack_len,
        }
    }
}

impl Hmac {
    fn new(key: &[u8]) -> Self {
        let mut k = [0u8; HMAC_BLOCK_SIZE];
        if key.len() > HMAC_BLOCK_SIZE {
            // 密钥超块长先哈希截短，Cursor 只是适配流式哈希，不会出错
            let h = hash(&mut Cursor::new(key)).unwrap_or_default();
            k[..HASH_SIZE].copy_from_slice(&h);
        } else {
            k[..key.len()].copy_from_slice(key);
        }

        let mut ipad = [0u8; HMAC_BLOCK_SIZE];
        let mut opad = [0u8; HMAC_BLOCK_SIZE];
        for i in 0..HMAC_BLOCK_SIZE {
            ipad[i] = k[i] ^ 0x36;
            opad[i] = k[i] ^ 0x5C;
        }

        let mut inner = HashState::new();
        inner.write(&ipad);
        let mut outer = HashState::new();
        outer.write(&opad);

        secure_zero(&mut k);
        secure_zero(&mut ipad);
        Hmac { inner, outer, opad }
    }

    fn write(&mut self, data: &[u8]) {
        self.inner.write(data);
    }

    fn sum(&self) -> [u8; HASH_SIZE] {
        let inner_hash = self.inner.sum();
        let mut outer = self.outer.clone_state();
        outer.reset();
        outer.write(&self.opad);
        outer.write(&inner_hash);
        outer.sum()
    }
}

impl Drop for Hmac {
    fn drop(&mut self) {
        secure_zero(&mut self.opad);
    }
}

// 内存版 HMAC，供 HKDF/PBKDF2 等高频小数据内部调用
fn hmac_slice(key: &[u8], data: &[u8]) -> [u8; HASH_SIZE] {
    let mut h = Hmac::new(key);
    h.write(data);
    h.sum()
}

// HKDF

fn hkdf_extract(ikm: &[u8], salt: &[u8]) -> [u8; KDF_HASH_LEN] {
    // 空 salt 经 HMAC 密钥规范化（补零到块长）后等价于标准缺省的全零 salt，无需特判
    hmac_slice(salt, ikm)
}

fn hkdf_expand(prk: &[u8; KDF_HASH_LEN], info: &[u8], length: usize) -> Vec<u8> {
    // 输出长度上限 255 块：块计数器是 u8，超限会回绕导致派生输入重复，与 Go/C++ 一致直接拒绝
    if length > 255 * KDF_HASH_LEN {
        panic!(
            "bastion HKDF expand: length {} exceeds max {}",
            length,
            255 * KDF_HASH_LEN
        );
    }
    let mut result = Vec::with_capacity(length);
    let mut prev = Vec::new();
    let mut counter: u8 = 1;
    while result.len() < length {
        let mut h = Hmac::new(prk);
        if !prev.is_empty() {
            h.write(&prev);
        }
        h.write(info);
        h.write(&[counter]);
        prev = h.sum().to_vec();
        result.extend_from_slice(&prev);
        // 长度上限正好 255 块，最后一轮后计数到 256，用回绕加法避免调试构建的溢出 panic
        counter = counter.wrapping_add(1);
    }
    result.truncate(length);
    result
}

fn hkdf(ikm: &[u8], salt: &[u8], info: &[u8], length: usize) -> Vec<u8> {
    let prk = hkdf_extract(ikm, salt);
    hkdf_expand(&prk, info, length)
}

// PBKDF2

// 4 条链的消息块各自做轻量密钥映射，转置成 [字][链] 布局
// 4 条链交错执行：映射内部是串行乘法依赖链，交错后 CPU 乱序执行同时调度 4 路
fn hash_key_map4x(blocks: &[[u8; 64]; 4], off: usize, w: &mut [[u32; 4]; 8]) {
    let mut m = [[0u32; 8]; 4];
    for lane in 0..4 {
        for i in 0..8 {
            let b = &blocks[lane][off + 4 * i..off + 4 * i + 4];
            m[lane][i] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
    }
    let mut lane_w = m;

    for _ in 0..4 {
        let mut t = [lane_w[0][7], lane_w[1][7], lane_w[2][7], lane_w[3][7]];
        for i in (1..8).rev() {
            for lane in 0..4 {
                t[lane] = lane_w[lane][i - 1] ^ xmx_finalize(t[lane]);
                lane_w[lane][i - 1] ^= t[lane];
            }
        }
        for lane in 0..4 {
            lane_w[lane][7] ^= xmx_finalize(t[lane]);
            // 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
            lane_w[lane][3] = sbox_word_apply32(lane_w[lane][3]);
            lane_w[lane][6] = sbox_word_apply32(lane_w[lane][6]);
        }
    }

    for j in 0..8 {
        for lane in 0..4 {
            w[j][lane] = lane_w[lane][j];
        }
    }
}

// 4 条链并行压缩，每条链一个 64 字节块
fn arx_compress4x(states: &mut [[u32; 8]; 4], blocks: &[[u8; 64]; 4], last: bool) {
    let mut w_lo = [[0u32; 4]; 8];
    let mut w_hi = [[0u32; 4]; 8];
    hash_key_map4x(blocks, 0, &mut w_lo);
    hash_key_map4x(blocks, 32, &mut w_hi);
    arx_compress4x_with_w(states, &w_lo, &w_hi, last);
}

// 两半白化字已算好时的 4 链压缩，逐链调用标量主体
fn arx_compress4x_with_w(
    states: &mut [[u32; 8]; 4],
    w_lo: &[[u32; 4]; 8],
    w_hi: &[[u32; 4]; 8],
    last: bool,
) {
    for lane in 0..4 {
        let mut wl = [0u32; 8];
        let mut wh = [0u32; 8];
        for j in 0..8 {
            wl[j] = w_lo[j][lane];
            wh[j] = w_hi[j][lane];
        }
        arx_compress_with_w64(&mut states[lane], &wl, &wh, last);
    }
}

// 4 条链 HMAC 上下文：密钥相关映射与根域分离 IV 只算一次，迭代热点每次只做 6 次链压缩，供 PBKDF2 高频调用
struct Hmac4xCtx {
    ipad_key_lo: [u32; 8],
    ipad_key_hi: [u32; 8],
    opad_key_lo: [u32; 8],
    opad_key_hi: [u32; 8],
    zero_key: [u32; 8],
    chunk_base: [u32; 8],
    root_base: [u32; 8],
}

// 把 8 字密钥广播到 4 条链，得到 [字][链] 布局
fn broadcast4x(dst: &mut [[u32; 4]; 8], src: &[u32; 8]) {
    for (j, row) in dst.iter_mut().enumerate() {
        *row = [src[j]; 4];
    }
}

impl Hmac4xCtx {
    fn new(key: &[u8]) -> Self {
        let mut k = [0u8; HMAC_BLOCK_SIZE];
        if key.len() > HMAC_BLOCK_SIZE {
            let mut hs = HashState::new();
            hs.write(key);
            k[..HASH_SIZE].copy_from_slice(&hs.sum());
        } else {
            k[..key.len()].copy_from_slice(key);
        }

        let mut ipad = [0u8; HMAC_BLOCK_SIZE];
        let mut opad = [0u8; HMAC_BLOCK_SIZE];
        for i in 0..HMAC_BLOCK_SIZE {
            ipad[i] = k[i] ^ 0x36;
            opad[i] = k[i] ^ 0x5C;
        }

        // inner/outer 消息 = 64 字节密钥块 + 32 字节消息 + 32 字节零，共 96 字节
        // 索引 0、长度 96 异或进 chunk IV
        let mut chunk_base = HASH_IV_CHUNK;
        chunk_base[2] ^= (2 * HMAC_BLOCK_SIZE - 32) as u32;

        // ipad/opad 两半的白化字只与密钥有关，预处理一次
        let mut ipad_key_lo = [0u32; 8];
        let mut ipad_key_hi = [0u32; 8];
        let mut opad_key_lo = [0u32; 8];
        let mut opad_key_hi = [0u32; 8];
        let mut zero_key = [0u32; 8];
        hash_key_map(&mut ipad_key_lo, &load_words(&ipad[..32]));
        hash_key_map(&mut ipad_key_hi, &load_words(&ipad[32..]));
        hash_key_map(&mut opad_key_lo, &load_words(&opad[..32]));
        hash_key_map(&mut opad_key_hi, &load_words(&opad[32..]));
        hash_key_map(&mut zero_key, &[0u32; 8]);

        // 根：chunk 总数 1、总字节数 96 异或进 root IV（与 tree_root 一致：个数进 st[0]、字节数进 st[2]）
        let mut root_base = HASH_IV_ROOT;
        root_base[0] ^= 1;
        root_base[2] ^= (2 * HMAC_BLOCK_SIZE - 32) as u32;

        secure_zero(&mut k);
        secure_zero(&mut ipad);
        secure_zero(&mut opad);
        Hmac4xCtx {
            ipad_key_lo,
            ipad_key_hi,
            opad_key_lo,
            opad_key_hi,
            zero_key,
            chunk_base,
            root_base,
        }
    }

    // 4 条链各算一个 32 字节消息的 HMAC
    fn compute(&self, msgs: &[[u8; 32]; 4]) -> [[u8; 32]; 4] {
        let mut blocks = [[0u8; 64]; 4];
        let mut w_lo = [[0u32; 4]; 8];
        let mut w_hi = [[0u32; 4]; 8];

        // inner chunk 第 1 块：整块 ipad
        broadcast4x(&mut w_lo, &self.ipad_key_lo);
        broadcast4x(&mut w_hi, &self.ipad_key_hi);
        let mut states = [self.chunk_base; 4];
        arx_compress4x_with_w(&mut states, &w_lo, &w_hi, false);

        // inner chunk 第 2 块：消息在前半块，后半块补零，末块
        for lane in 0..4 {
            blocks[lane][..32].copy_from_slice(&msgs[lane]);
        }
        hash_key_map4x(&blocks, 0, &mut w_lo);
        broadcast4x(&mut w_hi, &self.zero_key);
        arx_compress4x_with_w(&mut states, &w_lo, &w_hi, true);

        let mut inner_cv = [[0u8; 32]; 4];
        for lane in 0..4 {
            inner_cv[lane] = hash_cv_to_bytes(&states[lane]);
            blocks[lane][..32].copy_from_slice(&inner_cv[lane]);
        }

        // inner 根最终压缩：chunk 链值作前半块，后半块为零
        hash_key_map4x(&blocks, 0, &mut w_lo);
        broadcast4x(&mut w_hi, &self.zero_key);
        let mut root_states = [self.root_base; 4];
        arx_compress4x_with_w(&mut root_states, &w_lo, &w_hi, true);

        let mut inner_hash = [[0u8; 32]; 4];
        for lane in 0..4 {
            inner_hash[lane] = hash_cv_to_bytes(&root_states[lane]);
            blocks[lane][..32].copy_from_slice(&inner_hash[lane]);
        }

        // outer chunk 第 1 块：整块 opad
        broadcast4x(&mut w_lo, &self.opad_key_lo);
        broadcast4x(&mut w_hi, &self.opad_key_hi);
        let mut outer_states = [self.chunk_base; 4];
        arx_compress4x_with_w(&mut outer_states, &w_lo, &w_hi, false);

        // outer chunk 第 2 块：inner 摘要在前半块，后半块补零，末块
        hash_key_map4x(&blocks, 0, &mut w_lo);
        broadcast4x(&mut w_hi, &self.zero_key);
        arx_compress4x_with_w(&mut outer_states, &w_lo, &w_hi, true);

        let mut outer_cv = [[0u8; 32]; 4];
        for lane in 0..4 {
            outer_cv[lane] = hash_cv_to_bytes(&outer_states[lane]);
            blocks[lane][..32].copy_from_slice(&outer_cv[lane]);
        }

        // outer 根
        hash_key_map4x(&blocks, 0, &mut w_lo);
        broadcast4x(&mut w_hi, &self.zero_key);
        let mut final_states = [self.root_base; 4];
        arx_compress4x_with_w(&mut final_states, &w_lo, &w_hi, true);

        let mut out = [[0u8; 32]; 4];
        for lane in 0..4 {
            out[lane] = hash_cv_to_bytes(&final_states[lane]);
        }
        out
    }
}

// 上下文持有 HMAC 的密钥派生白化字，丢弃时走平台安全清零
impl Drop for Hmac4xCtx {
    fn drop(&mut self) {
        unsafe {
            platform_zero(
                self.ipad_key_lo.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(&self.ipad_key_lo),
            );
            platform_zero(
                self.ipad_key_hi.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(&self.ipad_key_hi),
            );
            platform_zero(
                self.opad_key_lo.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(&self.opad_key_lo),
            );
            platform_zero(
                self.opad_key_hi.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(&self.opad_key_hi),
            );
            platform_zero(
                self.zero_key.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(&self.zero_key),
            );
        }
    }
}

// pbkdf2_block 计算 PBKDF2 的第 block_idx 个输出块（各块链独立，可并行）
fn pbkdf2_block(password: &[u8], salt: &[u8], iterations: u32, block_idx: usize) -> [u8; KDF_HASH_LEN] {
    let mut h = Hmac::new(password);
    h.write(salt);
    h.write(&(block_idx as u32).to_be_bytes());
    let mut u = h.sum();
    let mut acc = u;
    for _ in 1..iterations {
        let mut h2 = Hmac::new(password);
        h2.write(&u);
        u = h2.sum();
        for k in 0..KDF_HASH_LEN {
            acc[k] ^= u[k];
        }
    }
    // 最后一轮的 u 已并入 acc，迭代链中间值用完清掉
    secure_zero(&mut u);
    acc
}

// pbkdf2_block4 一次算 4 个输出块，迭代热点走 4 链 SIMD
fn pbkdf2_block4(
    password: &[u8],
    salt: &[u8],
    iterations: u32,
    block_idx: [usize; 4],
) -> [[u8; KDF_HASH_LEN]; 4] {
    let mut acc = [[0u8; KDF_HASH_LEN]; 4];
    let mut u = [[0u8; KDF_HASH_LEN]; 4];

    // U1 = HMAC(password, salt || BE32(idx))，salt 长度不固定，走标量 HMAC
    for lane in 0..4 {
        let mut h = Hmac::new(password);
        h.write(salt);
        h.write(&(block_idx[lane] as u32).to_be_bytes());
        u[lane] = h.sum();
        acc[lane] = u[lane];
    }

    // 迭代热点：密钥不变量只算一次，U 都是 32 字节，4 条链同拍压缩
    let ctx = Hmac4xCtx::new(password);
    for _ in 1..iterations {
        u = ctx.compute(&u);
        for (acc_lane, u_lane) in acc.iter_mut().zip(u.iter()) {
            for (a, v) in acc_lane.iter_mut().zip(u_lane.iter()) {
                *a ^= v;
            }
        }
    }

    for lane in &mut u {
        secure_zero(lane);
    }
    acc
}

fn pbkdf2(password: &[u8], salt: &[u8], iterations: u32, key_len: usize) -> Vec<u8> {
    // 与 C++/Go/JS 版一致：空口令、迭代次数 0、输出长度 0 直接拒绝，避免静默按缺省值派生出弱密钥
    assert!(!password.is_empty(), "bastion PBKDF2: password must not be empty");
    assert!(iterations >= 1, "bastion PBKDF2: iterations must be >= 1");
    assert!(key_len >= 1, "bastion PBKDF2: key_len must be >= 1");
    // 输出长度上限与 C++/Go 一致（int 最大值减 31 的取整余量），保证 num_blocks * 32 不会溢出
    assert!(
        key_len <= (i32::MAX as usize) - 31,
        "bastion PBKDF2: key_len too large"
    );
    let num_blocks = key_len.div_ceil(KDF_HASH_LEN);
    let mut result = vec![0u8; num_blocks * KDF_HASH_LEN];

    // 块数不足 4 时并行只有开销没有收益，直接串行
    if num_blocks < 4 {
        for block_idx in 1..=num_blocks {
            let acc = pbkdf2_block(password, salt, iterations, block_idx);
            result[(block_idx - 1) * KDF_HASH_LEN..block_idx * KDF_HASH_LEN].copy_from_slice(&acc);
        }
        result.truncate(key_len);
        return result;
    }

    // RFC 2898 各输出块链完全独立，多核并行每个 worker 处理一段块区间
    // 每个 worker 至少 4 块，迭代热点才能走 4 链 SIMD
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min((num_blocks / 4).max(1));
    // 预计算各 worker 的块区间（起始块序号、块数），区间互不重叠
    let (chunk, rem) = (num_blocks / workers, num_blocks % workers);
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(workers);
    let mut cursor = 0usize;
    for w in 0..workers {
        let cnt = chunk + if w < rem { 1 } else { 0 };
        if cnt == 0 {
            continue;
        }
        spans.push((cursor, cnt));
        cursor += cnt;
    }
    let out = MutSlice::new(&mut result);
    parallel_for(spans.len(), &|w| {
        let (start_blk, cnt) = spans[w];
        let seg = out.slice(
            start_blk * KDF_HASH_LEN,
            (start_blk + cnt) * KDF_HASH_LEN,
        );
        // 4 个输出块一组走 4 链 SIMD，尾部不足 4 块串行
        let mut bi = 0usize;
        while bi + 4 <= cnt {
            let base = start_blk + bi + 1;
            let acc = pbkdf2_block4(password, salt, iterations, [base, base + 1, base + 2, base + 3]);
            for (i, acc_lane) in acc.iter().enumerate() {
                let off = (bi + i) * KDF_HASH_LEN;
                seg[off..off + KDF_HASH_LEN].copy_from_slice(acc_lane);
            }
            bi += 4;
        }
        while bi < cnt {
            let acc = pbkdf2_block(password, salt, iterations, start_blk + bi + 1);
            let off = bi * KDF_HASH_LEN;
            seg[off..off + KDF_HASH_LEN].copy_from_slice(&acc);
            bi += 1;
        }
    });
    result.truncate(key_len);
    result
}

// BLAKE3 风格的密钥派生，跟 C++ 版一致
// 先 hash(context || 0x00 || keyMaterial) 拿到 baseKey
// 长度 <= 32 直接截取，超过就用 baseKey 做 CTR 加密零明文扩展
fn derive_key_into(info: &[u8], key_material: &[u8], length: usize, out: &mut SinkWriter) -> bool {
    if length == 0 {
        return true;
    }
    let mut input = Vec::with_capacity(info.len() + 1 + key_material.len());
    input.extend_from_slice(info);
    input.push(0x00);
    input.extend_from_slice(key_material);

    let mut base_key = hash(&mut Cursor::new(&input)).unwrap_or_default();
    secure_zero(&mut input);

    let ok = if length <= HASH_SIZE {
        out.write(&base_key[..length])
    } else {
        let cipher = BlockCipher::new(&base_key);
        xof_generate_into_cipher(&cipher, out, 0, length as i64)
    };
    secure_zero(&mut base_key);
    ok
}

// CTR 模式

// 64KB 以上才开多核，跟 C++/Go 对齐
const CTR_PARALLEL_THRESHOLD: usize = 64 * 1024;
// 每 worker 至少 1024 块（32KB），块太少的话线程调度反而亏了
const CTR_MIN_BLOCKS_PER_WORKER: usize = 1024;
// 最多 8 个 worker，够了
const CTR_MAX_WORKERS: usize = 8;

// 根据数据量算合适的 worker 数，从 Go 版搬过来的
fn get_optimal_worker_count(data_len: usize) -> usize {
    let cpu = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if cpu <= 1 {
        return 1;
    }
    let blocks = data_len / BLOCK_SIZE;
    if blocks < cpu * CTR_MIN_BLOCKS_PER_WORKER {
        let w = blocks / CTR_MIN_BLOCKS_PER_WORKER;
        let w = if w < 1 { 1 } else { w };
        // 别超过上限，线程开太多光调度就亏了
        return w.min(CTR_MAX_WORKERS);
    }
    if cpu > CTR_MAX_WORKERS {
        return CTR_MAX_WORKERS;
    }
    cpu
}

// 常驻线程池：worker 启动后循环领任务，避免小块数据并行时反复新建 OS 线程的开销

// 区间任务闭包以裸指针跨线程传递，批次屏障保证指针只在执行期间被触碰
type RangeFn = dyn Fn(usize) + Send + Sync;

// 生命周期擦除后的任务闭包指针；有效性由提交方的批次屏障保证
#[derive(Clone, Copy)]
struct JobFn(*const RangeFn);
unsafe impl Send for JobFn {}

fn erase_fn<'a>(f: &'a (dyn Fn(usize) + Send + Sync + 'a)) -> JobFn {
    // 擦除 trait 对象生命周期便于入队存储，指向的闭包满足 Send+Sync
    JobFn(unsafe {
        mem::transmute::<*const (dyn Fn(usize) + Send + Sync + 'a), *const RangeFn>(
            f as *const (dyn Fn(usize) + Send + Sync + 'a),
        )
    })
}

// 跨 worker 共享的可变缓冲区：并行区间互不重叠，各 worker 只写自己的区间
#[derive(Clone, Copy)]
struct MutSlice {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for MutSlice {}
unsafe impl Sync for MutSlice {}

impl MutSlice {
    fn new(s: &mut [u8]) -> Self {
        MutSlice { ptr: s.as_mut_ptr(), len: s.len() }
    }
    // 调用方保证各 worker 区间互不重叠、不越界，且本批结束后才再访问；从基址直接构造子切片避免别名借用
    fn slice<'a>(self, start: usize, end: usize) -> &'a mut [u8] {
        assert!(start <= end && end <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), end - start) }
    }
}

enum Job {
    Range(u64, JobFn, usize),
}

struct PoolState {
    queue: VecDeque<Job>,
    // 各批次（batch）的未完成任务数，worker 执行完递减，归零唤醒提交方
    pending: Vec<(u64, usize)>,
    next_batch: u64,
    shutdown: bool,
}

struct Pool {
    state: Mutex<PoolState>,
    task_cv: Condvar,
    done_cv: Condvar,
    // 实际启动成功的 worker 数，建池全失败时为 0，调用方退化为单线程
    spawned: AtomicUsize,
}

static POOL: OnceLock<Arc<Pool>> = OnceLock::new();

fn pool() -> &'static Arc<Pool> {
    POOL.get_or_init(|| {
        let cpu = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let p = Arc::new(Pool {
            state: Mutex::new(PoolState {
                queue: VecDeque::new(),
                pending: Vec::new(),
                next_batch: 0,
                shutdown: false,
            }),
            task_cv: Condvar::new(),
            done_cv: Condvar::new(),
            spawned: AtomicUsize::new(0),
        });
        for _ in 0..cpu {
            let w = Arc::clone(&p);
            // 单个 worker 创建失败不影响其余 worker，全失败时 spawned 为 0
            if std::thread::Builder::new()
                .name("bastion-pool".to_string())
                .spawn(move || worker_loop(&w))
                .is_err()
            {
                break;
            }
            p.spawned.fetch_add(1, Ordering::Relaxed);
        }
        p
    })
}

fn worker_loop(p: &Pool) {
    let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        while st.queue.is_empty() && !st.shutdown {
            st = p.task_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.shutdown {
            return;
        }
        let job = st.queue.pop_front().unwrap();
        drop(st);
        let batch = match job {
            Job::Range(batch, f, idx) => {
                // 执行期间不持锁，任务内部可自行加锁或调用其他同步原语；
                // 任务 panic 时也要让批次计数继续递减，否则提交方会在 done_cv 上永久等待
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    unsafe { (&*f.0)(idx) };
                }));
                if let Err(payload) = result {
                    // 锁中毒状态下同样取回锁守卫，保证批次归零、提交方能返回
                    let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
                    // 本批闭包借用将在返回后失效，先丢弃队列里本批未执行任务，防其他 worker 解引用悬垂指针
                    let before = st.queue.len();
                    st.queue.retain(|j| match j {
                        Job::Range(b, _, _) => *b != batch,
                    });
                    // 被丢弃的任务也要计入完成数，否则提交方等不到批次归零
                    let dropped = before.saturating_sub(st.queue.len());
                    finish_batch(p, &mut st, batch, 1 + dropped);
                    std::panic::resume_unwind(payload);
                }
                batch
            }
        };
        st = p.state.lock().unwrap_or_else(|e| e.into_inner());
        finish_batch(p, &mut st, batch, 1);
    }
}

// 批次未完成数递减 done 个，归零唤醒提交方
fn finish_batch(p: &Pool, st: &mut PoolState, batch: u64, done: usize) {
    if let Some(e) = st.pending.iter_mut().find(|e| e.0 == batch) {
        e.1 = e.1.saturating_sub(done);
        if e.1 == 0 {
            p.done_cv.notify_all();
        }
    }
}

// 在常驻 worker 上以 n 路并行执行 f(0..n)，全部完成后才返回；建池失败时退回当前线程顺序执行
// f 的借用存活到本函数返回，批次屏障保证 worker 不会在返回后触碰它
fn parallel_for(n: usize, f: &(dyn Fn(usize) + Send + Sync)) {
    if n == 0 {
        return;
    }
    let p = pool();
    if p.spawned.load(Ordering::Relaxed) == 0 {
        for i in 0..n {
            f(i);
        }
        return;
    }
    if n == 1 {
        f(0);
        return;
    }
    let job = erase_fn(f);
    let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
    let batch = st.next_batch;
    st.next_batch += 1;
    st.pending.push((batch, n));
    for i in 0..n {
        st.queue.push_back(Job::Range(batch, job, i));
    }
    p.task_cv.notify_all();
    while let Some(e) = st.pending.iter().find(|e| e.0 == batch) {
        if e.1 == 0 {
            break;
        }
        st = p.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.pending.retain(|e| e.0 != batch);
}

// 单轮正向混淆，跟 BlockCipher::encrypt_block 里的轮函数一样
#[inline(always)]
fn encrypt_one_round(a: &mut [u32; 8], keys: &[u32; MAX_ROUND_KEYS * 2], ki: usize, even: bool) {
    if even {
        g_mix8(a);
    } else {
        h_mix8(a);
    }
    shift_rows(a);
    let (k0, k1) = (keys[2 * ki], keys[2 * ki + 1]);
    let (k2, k3) = (keys[2 * (ki + 1)], keys[2 * (ki + 1) + 1]);
    let (k4, k5) = (keys[2 * (ki + 2)], keys[2 * (ki + 2) + 1]);
    let (k6, k7) = (keys[2 * (ki + 3)], keys[2 * (ki + 3) + 1]);
    a[0] ^= k0;
    a[1] ^= k1;
    a[2] ^= k2;
    a[3] ^= k3;
    a[4] ^= k4;
    a[5] ^= k5;
    a[6] ^= k6;
    a[7] ^= k7;
}

// 单轮逆向混淆，跟 BlockCipher::decrypt_block 的轮函数一样
#[inline(always)]
#[allow(dead_code)]
fn decrypt_one_round(a: &mut [u32; 8], keys: &[u32; MAX_ROUND_KEYS * 2], ki: usize, even: bool) {
    let (k0, k1) = (keys[2 * ki], keys[2 * ki + 1]);
    let (k2, k3) = (keys[2 * (ki + 1)], keys[2 * (ki + 1) + 1]);
    let (k4, k5) = (keys[2 * (ki + 2)], keys[2 * (ki + 2) + 1]);
    let (k6, k7) = (keys[2 * (ki + 3)], keys[2 * (ki + 3) + 1]);
    a[0] ^= k0;
    a[1] ^= k1;
    a[2] ^= k2;
    a[3] ^= k3;
    a[4] ^= k4;
    a[5] ^= k5;
    a[6] ^= k6;
    a[7] ^= k7;
    inv_shift_rows(a);
    if even {
        g_mix8_inv(a);
    } else {
        h_mix8_inv(a);
    }
}

// 4 组状态字分别做完整解密（输入白化在外面已经做完了），对应 C++ decryptBlocksBatch4
// 4 组独立，编译器可以交错流水线
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn decrypt_states_4way(s: &mut [[u32; 8]; 4], keys: &[u32; MAX_ROUND_KEYS * 2], rounds: usize) {
    // 输出白化解除
    let ki = 4 + rounds * 4;
    for ss in s.iter_mut() {
        for j in 0..8 {
            ss[j] ^= keys[2 * ki + j];
        }
    }
    for r in (0..rounds).rev() {
        let ki = 4 + r * 4;
        let even = r % 2 == 0;
        for ss in s.iter_mut() {
            decrypt_one_round(ss, keys, ki, even);
        }
    }
    // 输入白化解除
    for ss in s.iter_mut() {
        for j in 0..8 {
            ss[j] ^= keys[j];
        }
    }
}

// 4 组状态字分别做完整加密（输入白化在外面已经做完了），对应 C++ encryptBlocksBatch4
#[inline(always)]
pub(crate) fn encrypt_states_4way(s: &mut [[u32; 8]; 4], keys: &[u32; MAX_ROUND_KEYS * 2], rounds: usize) {
    for ss in s.iter_mut() {
        for j in 0..8 {
            ss[j] ^= keys[j];
        }
    }
    let mut ki = 4usize;
    for r in 0..rounds {
        let even = r % 2 == 0;
        for ss in s.iter_mut() {
            encrypt_one_round(ss, keys, ki, even);
        }
        ki += 4;
    }
    let ki = 4 + rounds * 4;
    for ss in s.iter_mut() {
        for j in 0..8 {
            ss[j] ^= keys[2 * ki + j];
        }
    }
}

// 4 块批量加密 CTR 密钥流并 XOR 写入，软件 4 路 ILP 流水线
// counter 32 字节：前 24 字节 nonce，后 8 字节小端计数器，跟 C++/Go 布局一致
pub(crate) fn encrypt_blocks_batch4(cipher: &BlockCipher, dst: &mut [u8], src: &[u8], counter: &[u8; BLOCK_SIZE]) {
    let n = src.len() / BLOCK_SIZE;
    if n == 0 {
        return;
    }
    // nonce 前 24 字节拆成 6 个 u32，小端序
    let n0 = u32::from_le_bytes([counter[0], counter[1], counter[2], counter[3]]);
    let n1 = u32::from_le_bytes([counter[4], counter[5], counter[6], counter[7]]);
    let n2 = u32::from_le_bytes([counter[8], counter[9], counter[10], counter[11]]);
    let n3 = u32::from_le_bytes([counter[12], counter[13], counter[14], counter[15]]);
    let n4 = u32::from_le_bytes([counter[16], counter[17], counter[18], counter[19]]);
    let n5 = u32::from_le_bytes([counter[20], counter[21], counter[22], counter[23]]);
    let base_ctr = u64::from_le_bytes(counter[24..32].try_into().unwrap());
    let keys = &cipher.round_keys;
    let rounds = cipher.rounds;

    let mut i = 0usize;
    while i + 3 < n {
        // 回绕加法与 CPP/Go 无符号溢出语义一致，counter 接近 u64 上限时 debug 构建不会 panic
        let ctr_i = base_ctr.wrapping_add(i as u64);
        let c0 = ctr_i;
        let c1 = ctr_i.wrapping_add(1);
        let c2 = ctr_i.wrapping_add(2);
        let c3 = ctr_i.wrapping_add(3);
        // 4 组独立状态，展开成数组让编译器方便交错指令
        let mut s: [[u32; 8]; 4] = [
            [n0, n1, n2, n3, n4, n5, c0 as u32, (c0 >> 32) as u32],
            [n0, n1, n2, n3, n4, n5, c1 as u32, (c1 >> 32) as u32],
            [n0, n1, n2, n3, n4, n5, c2 as u32, (c2 >> 32) as u32],
            [n0, n1, n2, n3, n4, n5, c3 as u32, (c3 >> 32) as u32],
        ];

        // 4 路 ILP 完整加密
        encrypt_states_4way(&mut s, keys, rounds);

        // 写出 4 块密钥流并 XOR 到明文
        for (g, sg) in s.iter().enumerate() {
            let off = (i + g) * BLOCK_SIZE;
            let d = &mut dst[off..off + BLOCK_SIZE];
            let sblk = &src[off..off + BLOCK_SIZE];
            for j in 0..8 {
                let v =
                    u32::from_le_bytes([sblk[4 * j], sblk[4 * j + 1], sblk[4 * j + 2], sblk[4 * j + 3]])
                        ^ sg[j];
                d[4 * j..4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        i += 4;
    }

    // 尾部不足 4 块，用单块 Encrypt 兜底
    if i < n {
        let mut ctr = *counter;
        for blk in i..n {
            ctr[CTR_COUNTER_SIZE..]
                .copy_from_slice(&base_ctr.wrapping_add(blk as u64).to_le_bytes());
            let ks = cipher.encrypt_block(&ctr);
            let off = blk * BLOCK_SIZE;
            for j in 0..BLOCK_SIZE {
                dst[off + j] = src[off + j] ^ ks[j];
            }
        }
    }
}

// 多核并行 CTR 加解密：把完整块分给多个 worker，各自推进计数器
// 只处理完整块，不足一块的尾部由调用方顺序处理
fn ctr_crypt_blocks(cipher: &BlockCipher, dst: &mut [u8], src: &[u8], counter: &[u8; BLOCK_SIZE]) {
    let len = src.len();
    if len == 0 {
        return;
    }
    if len < CTR_PARALLEL_THRESHOLD {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        simd::encrypt_blocks_dispatched(cipher, dst, src, counter);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        encrypt_blocks_batch4(cipher, dst, src, counter);
        return;
    }
    let workers = get_optimal_worker_count(len);
    if workers <= 1 {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        simd::encrypt_blocks_dispatched(cipher, dst, src, counter);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        encrypt_blocks_batch4(cipher, dst, src, counter);
        return;
    }

    let base_ctr = u64::from_le_bytes(counter[24..32].try_into().unwrap());
    let blocks = len / BLOCK_SIZE;
    let blocks_per_worker = blocks.div_ceil(workers);
    // dst 按块区间分给各 worker，区间互不重叠，批次屏障保证写完才返回
    let dst_ptr = MutSlice::new(dst);
    parallel_for(workers, &|w| {
        let start_block = w * blocks_per_worker;
        if start_block >= blocks {
            return;
        }
        let end_block = (start_block + blocks_per_worker).min(blocks);
        let this_dst = dst_ptr.slice(start_block * BLOCK_SIZE, end_block * BLOCK_SIZE);
        let this_src = &src[start_block * BLOCK_SIZE..end_block * BLOCK_SIZE];
        // 每个 worker 自己拿一份计数器副本，把 nonce 和推进后的计数器填好
        let mut worker_ctr = *counter;
        worker_ctr[CTR_COUNTER_SIZE..]
            .copy_from_slice(&base_ctr.wrapping_add(start_block as u64).to_le_bytes());
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        simd::encrypt_blocks_dispatched(cipher, this_dst, this_src, &worker_ctr);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        encrypt_blocks_batch4(cipher, this_dst, this_src, &worker_ctr);
    });
}

// CTR 从任意字节偏移开始异或：counter 前 24 字节是 nonce，后 8 字节是起始计数器
fn ctr_crypt_at(
    cipher: &BlockCipher,
    base_counter: &[u8; BLOCK_SIZE],
    byte_offset: i64,
    src: &[u8],
    dst: &mut [u8],
) {
    let len = src.len();
    if len == 0 {
        return;
    }
    // 偏移落到块内时先把这一块的剩余部分消化掉，之后 counter 始终对齐到块边界
    // 偏移按无符号拆分：累计偏移相加溢出成负数时也不会得到负的块内偏移
    let off = byte_offset as u64;
    let mut base = u64::from_le_bytes(base_counter[CTR_COUNTER_SIZE..].try_into().unwrap())
        .wrapping_add(off / BLOCK_SIZE as u64);
    let skip = (off % BLOCK_SIZE as u64) as usize;
    let mut ctr = *base_counter;
    let mut pos = 0usize;

    if skip != 0 {
        ctr[CTR_COUNTER_SIZE..].copy_from_slice(&base.to_le_bytes());
        let ks = cipher.encrypt_block(&ctr);
        let n = (BLOCK_SIZE - skip).min(len);
        for i in 0..n {
            dst[i] = src[i] ^ ks[skip + i];
        }
        pos = n;
        base = base.wrapping_add(1);
    }

    let full = (len - pos) / BLOCK_SIZE * BLOCK_SIZE;
    if full > 0 {
        ctr[CTR_COUNTER_SIZE..].copy_from_slice(&base.to_le_bytes());
        ctr_crypt_blocks(cipher, &mut dst[pos..pos + full], &src[pos..pos + full], &ctr);
        base = base.wrapping_add((full / BLOCK_SIZE) as u64);
        pos += full;
    }

    // 尾部不足一块，单块密钥流异或
    if pos < len {
        ctr[CTR_COUNTER_SIZE..].copy_from_slice(&base.to_le_bytes());
        let ks = cipher.encrypt_block(&ctr);
        for i in 0..(len - pos) {
            dst[pos + i] = src[pos + i] ^ ks[i];
        }
    }
}

// CBC 模式

// CBC 加密整段内存数据，不足一块的尾巴补 PKCS#7，输出比输入多一个填充块
fn cbc_encrypt_mem(cipher: &BlockCipher, iv: &[u8; BLOCK_SIZE], src: &[u8], dst: &mut [u8]) {
    let mut prev = *iv;
    let full = src.len() / BLOCK_SIZE;
    for b in 0..full {
        let mut block = [0u8; BLOCK_SIZE];
        block.copy_from_slice(&src[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE]);
        for j in 0..BLOCK_SIZE {
            block[j] ^= prev[j];
        }
        let ct = cipher.encrypt_block(&block);
        dst[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE].copy_from_slice(&ct);
        prev = ct;
    }
    let last_len = src.len() - full * BLOCK_SIZE;
    let pad_len = BLOCK_SIZE - last_len;
    let mut block = [0u8; BLOCK_SIZE];
    block[..last_len].copy_from_slice(&src[full * BLOCK_SIZE..]);
    for item in block.iter_mut().skip(last_len) {
        *item = pad_len as u8;
    }
    for j in 0..BLOCK_SIZE {
        block[j] ^= prev[j];
    }
    let ct = cipher.encrypt_block(&block);
    dst[full * BLOCK_SIZE..(full + 1) * BLOCK_SIZE].copy_from_slice(&ct);
}

// PKCS#7 填充校验，常量时间比较，返回填充字节数（1..=32），无效返回 0
fn cbc_padding_len(plain: &[u8; BLOCK_SIZE]) -> u32 {
    let pad = plain[BLOCK_SIZE - 1] as u32;
    // bad 两路分量分别拦截 pad<1 与 pad>32
    let mut bad = ((pad.wrapping_sub(1)) >> 31 | ((BLOCK_SIZE as u32).wrapping_sub(pad)) >> 31) & 1;
    for i in 0..BLOCK_SIZE {
        let b = plain[BLOCK_SIZE - 1 - i];
        let idx_diff = (pad as i32).wrapping_sub(i as i32).wrapping_sub(1);
        let mask = 0u8.wrapping_sub((((idx_diff as u32) >> 31) ^ 1) as u8);
        bad |= ((b ^ pad as u8) & mask) as u32;
    }
    if bad != 0 { 0 } else { pad }
}


/// CBC 解密若干完整块：块数够多就多核分片，片内走 SIMD 批量解密 + 前块密文异或
fn cbc_decrypt_blocks(cipher: &BlockCipher, dst: &mut [u8], ct: &[u8], prev: &[u8; BLOCK_SIZE]) {
    let len = ct.len();
    let blocks = len / BLOCK_SIZE;
    if blocks == 0 {
        return;
    }
    let workers = if len >= CTR_PARALLEL_THRESHOLD {
        get_optimal_worker_count(len)
    } else {
        1
    };
    if workers <= 1 {
        cbc_decrypt_range(cipher, dst, ct, prev);
        return;
    }

    let per = blocks.div_ceil(workers);
    // dst 按块区间分给各 worker，区间互不重叠，批次屏障保证写完才返回
    let dst_ptr = MutSlice::new(dst);
    parallel_for(workers, &|w| {
        let sb = w * per;
        if sb >= blocks {
            return;
        }
        let eb = (sb + per).min(blocks);
        let end = eb * BLOCK_SIZE;
        let start = sb * BLOCK_SIZE;
        let this_dst = dst_ptr.slice(start, end);
        let this_ct = &ct[start..end];
        // 每段首块的前块密文直接从密文里取，段与段之间互不依赖
        let mut p = *prev;
        if sb > 0 {
            p.copy_from_slice(&ct[(sb - 1) * BLOCK_SIZE..sb * BLOCK_SIZE]);
        }
        cbc_decrypt_range(cipher, this_dst, this_ct, &p);
    });
}

// 单段：先整段批量解密（SIMD 分派），再串上"明文 = 解密块 ^ 前块密文"
fn cbc_decrypt_range(cipher: &BlockCipher, dst: &mut [u8], ct: &[u8], prev: &[u8; BLOCK_SIZE]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    simd::decrypt_blocks_dispatched(cipher, dst, ct);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        for i in (0..ct.len()).step_by(BLOCK_SIZE) {
            let dec = cipher.decrypt_block(&ct[i..i + BLOCK_SIZE]);
            dst[i..i + BLOCK_SIZE].copy_from_slice(&dec);
        }
    }
    let mut p = *prev;
    for off in (0..ct.len()).step_by(BLOCK_SIZE) {
        for j in 0..BLOCK_SIZE {
            dst[off + j] ^= p[j];
        }
        p.copy_from_slice(&ct[off..off + BLOCK_SIZE]);
    }
}

// CBC 解密整段内存数据，末尾一块校验 PKCS#7 填充；返回明文字节数，失败返回 -1
fn cbc_decrypt_mem(cipher: &BlockCipher, iv: &[u8; BLOCK_SIZE], src: &[u8], dst: &mut [u8]) -> i64 {
    // 密文必须是 32 的整数倍，空密文同样无效
    if src.is_empty() || !src.len().is_multiple_of(BLOCK_SIZE) {
        return -1;
    }
    let last_off = src.len() - BLOCK_SIZE;
    let mut prev = *iv;
    if last_off > 0 {
        // 除最后一块外都能独立批量解密
        cbc_decrypt_blocks(cipher, &mut dst[..last_off], &src[..last_off], &prev);
        prev.copy_from_slice(&src[last_off - BLOCK_SIZE..last_off]);
    }
    let dec = cipher.decrypt_block(&src[last_off..]);
    let mut plain = [0u8; BLOCK_SIZE];
    for j in 0..BLOCK_SIZE {
        plain[j] = dec[j] ^ prev[j];
    }
    let pad = cbc_padding_len(&plain);
    if pad == 0 {
        return -1;
    }
    let keep = BLOCK_SIZE - pad as usize;
    if keep > 0 {
        dst[last_off..last_off + keep].copy_from_slice(&plain[..keep]);
    }
    (last_off + keep) as i64
}

// XTS 模式

pub(crate) fn gf_mul2_256(x: &mut [u8; BLOCK_SIZE]) {
    let carry = x[0] >> 7;
    for i in 0..BLOCK_SIZE - 1 {
        x[i] = (x[i] << 1) | (x[i + 1] >> 7);
    }
    x[BLOCK_SIZE - 1] <<= 1;
    if carry != 0 {
        x[BLOCK_SIZE - 2] ^= 0x04;
        x[BLOCK_SIZE - 1] ^= 0x25;
    }
}

// 逐字节异或两个 32 字节块，XTS 的 tweak 异或用
#[allow(dead_code)]
pub(crate) fn xor_block(a: &[u8], b: &[u8; BLOCK_SIZE]) -> [u8; BLOCK_SIZE] {
    let mut out = [0u8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        out[i] = a[i] ^ b[i];
    }
    out
}

// 由基础 tweak 推出第 k 块的 tweak：tweak_k = base · α^k（GF(2²⁵⁶) 倍乘）
// XTS 每个块的 tweak 由前一区块乘 α 递推
fn xts_tweak_at(base: &[u8; BLOCK_SIZE], k: usize) -> [u8; BLOCK_SIZE] {
    let mut t = *base;
    for _ in 0..k {
        gf_mul2_256(&mut t);
    }
    t
}

// 4 路 ILP 串行处理 count 个完整块，起始 tweak 是区间首块的 tweak
// 调用方传本区间的子切片，区间之间互不依赖（tweak 由块序号独立推出），可以并行调度
fn xts_process_range(
    cipher: &BlockCipher,
    result: &mut [u8],
    count: usize,
    start_tweak: &[u8; BLOCK_SIZE],
    encrypt: bool,
) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        simd::xts_process_segment_dispatched(cipher, result, count, start_tweak, encrypt);
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let keys = &cipher.round_keys;
        let rounds = cipher.rounds;
        let mut t = *start_tweak;
        let mut b = 0usize;
        while b + 4 <= count {
            let off = b * BLOCK_SIZE;
            let t0 = t;
            let mut t1 = t;
            gf_mul2_256(&mut t1);
            let mut t2 = t1;
            gf_mul2_256(&mut t2);
            let mut t3 = t2;
            gf_mul2_256(&mut t3);
            let mut s: [[u32; 8]; 4] = [
                load_words(&xor_block(&result[off..off + BLOCK_SIZE], &t0)),
                load_words(&xor_block(&result[off + BLOCK_SIZE..off + 2 * BLOCK_SIZE], &t1)),
                load_words(&xor_block(&result[off + 2 * BLOCK_SIZE..off + 3 * BLOCK_SIZE], &t2)),
                load_words(&xor_block(&result[off + 3 * BLOCK_SIZE..off + 4 * BLOCK_SIZE], &t3)),
            ];
            if encrypt {
                encrypt_states_4way(&mut s, keys, rounds);
            } else {
                decrypt_states_4way(&mut s, keys, rounds);
            }
            let sb0 = store_words(&s[0]);
            let sb1 = store_words(&s[1]);
            let sb2 = store_words(&s[2]);
            let sb3 = store_words(&s[3]);
            for i in 0..BLOCK_SIZE {
                result[off + i] = sb0[i] ^ t0[i];
                result[off + BLOCK_SIZE + i] = sb1[i] ^ t1[i];
                result[off + 2 * BLOCK_SIZE + i] = sb2[i] ^ t2[i];
                result[off + 3 * BLOCK_SIZE + i] = sb3[i] ^ t3[i];
            }
            t = t3;
            gf_mul2_256(&mut t);
            b += 4;
        }
        while b < count {
            let off = b * BLOCK_SIZE;
            let mut block = [0u8; BLOCK_SIZE];
            for i in 0..BLOCK_SIZE {
                block[i] = result[off + i] ^ t[i];
            }
            let enc = if encrypt {
                cipher.encrypt_block(&block)
            } else {
                cipher.decrypt_block(&block)
            };
            for i in 0..BLOCK_SIZE {
                result[off + i] = enc[i] ^ t[i];
            }
            gf_mul2_256(&mut t);
            b += 1;
        }
    }
}

// XTS 核心处理：结果写入调用者提供的 dst（容量需不小于 src），复用缓冲避免每次分配输出
fn xts_process_into(key: &[u8; 64], src: &[u8], dst: &mut [u8], sector: u64, encrypt: bool) {
    let key1 = &key[..KEY_SIZE];
    let key2 = &key[KEY_SIZE..];
    let block1 = BlockCipher::new(key1);
    let block2 = BlockCipher::new(key2);
    let n = src.len();
    let buf = &mut dst[..n];
    buf.copy_from_slice(src);

    let mut base_tweak = [0u8; BLOCK_SIZE];
    base_tweak[24..32].copy_from_slice(&sector.to_le_bytes());
    base_tweak = block2.encrypt_block(&base_tweak);

    let full_blocks = n / BLOCK_SIZE;
    let partial = n % BLOCK_SIZE;
    let process_blocks = if partial > 0 {
        full_blocks.saturating_sub(1)
    } else {
        full_blocks
    };

    if process_blocks > 0 {
        let data_len = process_blocks * BLOCK_SIZE;
        if data_len >= CTR_PARALLEL_THRESHOLD && process_blocks >= 256 {
            let workers = get_optimal_worker_count(data_len);
            if workers > 1 {
                let blocks_per_worker = process_blocks.div_ceil(workers);
                // buf 按块区间分给各 worker，区间互不重叠，批次屏障保证写完才返回；
                // 闭包只借 cipher 引用，不转移所有权，后面 CTS 还要用
                let block1_ref = &block1;
                let buf_ptr = MutSlice::new(buf);
                parallel_for(workers, &|w| {
                    let start_block = w * blocks_per_worker;
                    if start_block >= process_blocks {
                        return;
                    }
                    let end_block = (start_block + blocks_per_worker).min(process_blocks);
                    let this_res =
                        buf_ptr.slice(start_block * BLOCK_SIZE, end_block * BLOCK_SIZE);
                    // 区间首块的 tweak 由基础 tweak 按块序号独立推出，不依赖前一区间
                    let start_tweak = xts_tweak_at(&base_tweak, start_block);
                    xts_process_range(
                        block1_ref,
                        this_res,
                        end_block - start_block,
                        &start_tweak,
                        encrypt,
                    );
                });
            } else {
                xts_process_range(&block1, buf, process_blocks, &base_tweak, encrypt);
            }
        } else {
            xts_process_range(&block1, buf, process_blocks, &base_tweak, encrypt);
        }
    }

    // CTS 末尾块依赖整段最后一个完整块的 tweak，并行处理完再顺序做
    if partial > 0 && full_blocks >= 1 {
        let tweak = xts_tweak_at(&base_tweak, process_blocks);
        let prev_off = (full_blocks - 1) * BLOCK_SIZE;
        let last_off = full_blocks * BLOCK_SIZE;
        if encrypt {
            xts_cts_encrypt(&block1, buf, prev_off, last_off, partial, &tweak);
        } else {
            xts_cts_decrypt(&block1, buf, prev_off, last_off, partial, &tweak);
        }
    }
}

fn xts_cts_encrypt(
    block: &BlockCipher,
    data: &mut [u8],
    prev_off: usize,
    last_off: usize,
    m: usize,
    tweak: &[u8; BLOCK_SIZE],
) {
    let mut p_partial = [0u8; BLOCK_SIZE];
    p_partial[..m].copy_from_slice(&data[last_off..last_off + m]);
    let mut p_prev = [0u8; BLOCK_SIZE];
    p_prev.copy_from_slice(&data[prev_off..prev_off + BLOCK_SIZE]);

    let mut cc = p_prev;
    for i in 0..BLOCK_SIZE {
        cc[i] ^= tweak[i];
    }
    cc = block.encrypt_block(&cc);
    for i in 0..BLOCK_SIZE {
        cc[i] ^= tweak[i];
    }
    data[last_off..last_off + m].copy_from_slice(&cc[..m]);

    let mut pp = [0u8; BLOCK_SIZE];
    pp[..BLOCK_SIZE - m].copy_from_slice(&cc[m..BLOCK_SIZE]);
    pp[BLOCK_SIZE - m..].copy_from_slice(&p_partial[..m]);

    let mut tweak_n = *tweak;
    gf_mul2_256(&mut tweak_n);
    for i in 0..BLOCK_SIZE {
        pp[i] ^= tweak_n[i];
    }
    pp = block.encrypt_block(&pp);
    for i in 0..BLOCK_SIZE {
        pp[i] ^= tweak_n[i];
    }
    data[prev_off..prev_off + BLOCK_SIZE].copy_from_slice(&pp);
}

fn xts_cts_decrypt(
    block: &BlockCipher,
    data: &mut [u8],
    prev_off: usize,
    last_off: usize,
    m: usize,
    tweak: &[u8; BLOCK_SIZE],
) {
    let mut c_partial = [0u8; BLOCK_SIZE];
    c_partial[..m].copy_from_slice(&data[last_off..last_off + m]);

    let mut tweak_n1 = *tweak;
    gf_mul2_256(&mut tweak_n1);

    let mut pp = [0u8; BLOCK_SIZE];
    pp.copy_from_slice(&data[prev_off..prev_off + BLOCK_SIZE]);
    for i in 0..BLOCK_SIZE {
        pp[i] ^= tweak_n1[i];
    }
    pp = block.decrypt_block(&pp);
    for i in 0..BLOCK_SIZE {
        pp[i] ^= tweak_n1[i];
    }
    data[last_off..last_off + m].copy_from_slice(&pp[BLOCK_SIZE - m..BLOCK_SIZE]);

    let mut cc = [0u8; BLOCK_SIZE];
    cc[..m].copy_from_slice(&c_partial[..m]);
    cc[m..].copy_from_slice(&pp[..BLOCK_SIZE - m]);
    for i in 0..BLOCK_SIZE {
        cc[i] ^= tweak[i];
    }
    cc = block.decrypt_block(&cc);
    for i in 0..BLOCK_SIZE {
        cc[i] ^= tweak[i];
    }
    data[prev_off..prev_off + BLOCK_SIZE].copy_from_slice(&cc);
}

// AEAD

fn derive_aead_keys(
    master: &[u8; KEY_SIZE],
    nonce: &[u8; NONCE_SIZE],
) -> ([u8; KEY_SIZE], [u8; KEY_SIZE]) {
    let mut prk = hkdf_extract(master, nonce);
    let mut enc = hkdf_expand(&prk, b"aead-key", KEY_SIZE);
    let mut mac = hkdf_expand(&prk, b"tag-key", KEY_SIZE);
    let mut enc_k = [0u8; KEY_SIZE];
    let mut mac_k = [0u8; KEY_SIZE];
    enc_k.copy_from_slice(&enc);
    mac_k.copy_from_slice(&mac);
    // 中间量都是密钥材料，复制完就抹掉，别留在堆上
    secure_zero(&mut prk);
    secure_zero(&mut enc);
    secure_zero(&mut mac);
    (enc_k, mac_k)
}

// ==================== 统一对外接口 ====================
// 对外只有 execute 和 begin/update/finish 这一套，参数全部放进 Request；内存直通，其余切分块处理器

pub const ALG_BLOCK: i32 = 1;
pub const ALG_CTR: i32 = 2;
pub const ALG_CBC: i32 = 3;
pub const ALG_XTS: i32 = 4;
pub const ALG_AEAD: i32 = 5;
pub const ALG_HASH: i32 = 6;
pub const ALG_XOF: i32 = 7;
pub const ALG_MAC: i32 = 8;
pub const ALG_KDF: i32 = 9;
pub const ALG_RANDOM: i32 = 10;

pub const MODE_DEFAULT: i32 = 0;
pub const MODE_ENCRYPT: i32 = 1;
pub const MODE_DECRYPT: i32 = 2;
pub const MODE_SEAL: i32 = 3;
pub const MODE_OPEN: i32 = 4;

pub const MODE_HKDF: i32 = 1;
pub const MODE_PBKDF2: i32 = 2;
pub const MODE_DERIVE: i32 = 3;

pub const MODE_RANDOM_BYTES: i32 = 1;
pub const MODE_RANDOM_NONCE: i32 = 2;
pub const MODE_RANDOM_HEALTH: i32 = 3;

pub const CODE_OK: i32 = 0;
pub const CODE_AUTH_FAIL: i32 = 1;
pub const CODE_ARG: i32 = -1;
pub const CODE_IO: i32 = -2;
pub const CODE_BUFFER: i32 = -3;
pub const CODE_RANGE: i32 = -4;
pub const CODE_STATE: i32 = -5;
pub const CODE_UNSUPPORTED: i32 = -6;
pub const CODE_DATA: i32 = -7;

// 输入来源：内存切片或实现了 Read 的读取器
pub enum Source<'a> {
    Mem(&'a [u8]),
    Reader(&'a mut dyn Read),
}

// 输出目标：内存切片或实现了 Write 的写入器
pub enum Sink<'a> {
    Mem(&'a mut [u8]),
    Writer(&'a mut dyn Write),
}

// 一次请求的全部参数
pub struct Request<'a> {
    pub alg: i32,
    pub mode: i32,
    pub key: &'a [u8],
    pub key2: &'a [u8],
    pub iv: &'a [u8],
    pub ad: &'a [u8],
    pub tag: &'a [u8],
    pub info: &'a [u8],
    pub salt: &'a [u8],
    pub iterations: i32,
    pub out_len: i64,
    pub sector: u64,
    pub sector_size: u32,
    pub offset: i64,
    pub src: Source<'a>,
    pub dst: Sink<'a>,
    pub out_tag: Option<&'a mut [u8]>,
    pub out_len_ptr: Option<&'a mut i64>,
}

// 执行结果：code 是返回码，processed 是已处理的输入字节数，written 是输出字节数
pub struct ExecResult {
    pub code: i32,
    pub processed: i64,
    pub written: i64,
}

// 处理器内部单次处理的块大小，避免一次占用过多内存
const PROC_CHUNK: usize = 1 << 20;

// 统一输出：内存目标和回调目标走同一套计数
struct SinkWriter {
    mem: *mut u8,
    cap: usize,
    writer: Option<*mut dyn Write>,
    written: i64,
    error: i32,
}

impl SinkWriter {
    // 从可变的 Sink 借用出写入口
    fn from_sink(sink: &mut Sink) -> Self {
        match sink {
            Sink::Mem(buf) => SinkWriter {
                mem: buf.as_mut_ptr(),
                cap: buf.len(),
                writer: None,
                written: 0,
                error: CODE_OK,
            },
            Sink::Writer(w) => SinkWriter {
                mem: std::ptr::null_mut(),
                cap: 0,
                // 写入器只借用到请求存活期，这里擦掉引用生命周期后按裸指针保存
                writer: Some(unsafe {
                    mem::transmute::<&mut dyn Write, &'static mut dyn Write>(&mut **w)
                }),
                written: 0,
                error: CODE_OK,
            },
        }
    }

    // 从可变的 Sink 取出裸指针，供增量上下文长期持有
    fn from_shared(sink: &mut Sink) -> Self {
        match sink {
            Sink::Mem(buf) => {
                let data: &mut [u8] = buf;
                SinkWriter {
                    mem: data.as_mut_ptr(),
                    cap: data.len(),
                    writer: None,
                    written: 0,
                    error: CODE_OK,
                }
            }
            Sink::Writer(w) => {
                let wref: &mut dyn Write = &mut **w;
                SinkWriter {
                    mem: std::ptr::null_mut(),
                    cap: 0,
                    writer: Some(unsafe {
                        mem::transmute::<&mut dyn Write, &'static mut dyn Write>(wref)
                    } as *mut dyn Write),
                    written: 0,
                    error: CODE_OK,
                }
            }
        }
    }

    fn write(&mut self, data: &[u8]) -> bool {
        if data.is_empty() {
            return true;
        }
        if !self.mem.is_null() {
            if (self.written as usize).saturating_add(data.len()) > self.cap {
                self.error = CODE_BUFFER;
                return false;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.mem.add(self.written as usize),
                    data.len(),
                );
            }
        } else if let Some(writer) = self.writer {
            let ok = unsafe { (*writer).write_all(data) };
            if ok.is_err() {
                self.error = CODE_IO;
                return false;
            }
        } else {
            self.error = CODE_ARG;
            return false;
        }
        self.written += data.len() as i64;
        true
    }
}

// 请求里单独输出的 AEAD 标签缓冲，转成裸指针供处理器长期持有
fn out_tag_ptr(tag: &mut Option<&mut [u8]>) -> Option<(*mut u8, usize)> {
    match tag {
        Some(t) => {
            let s: &mut [u8] = t;
            Some((s.as_mut_ptr(), s.len()))
        }
        None => None,
    }
}

// 增量请求里记录输出长度的位置
fn out_len_ptr_of(req: &mut Request) -> Option<*mut i64> {
    req.out_len_ptr.as_mut().map(|p| &mut **p as *mut i64)
}

// 读满整个缓冲：只有 read 返回 0 才算结束，短读继续补；
// 回调实现返回的长度超过剩余空间时按读错误处理，避免 got 超过缓冲长度后切片越界 panic
fn read_full(reader: &mut dyn Read, buf: &mut [u8]) -> Result<usize, ()> {
    let mut got = 0usize;
    while got < buf.len() {
        match reader.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => {
                if n > buf.len() - got {
                    return Err(());
                }
                got += n;
            }
            Err(_) => return Err(()),
        }
    }
    Ok(got)
}

// 分块处理器：一次性执行和增量执行共用同一套状态机
trait StreamProc {
    fn out(&self) -> &SinkWriter;
    fn update(&mut self, data: &[u8]) -> bool;
    fn finish(&mut self) -> i32;
    fn written(&self) -> i64 {
        self.out().written
    }
    fn error(&self) -> i32 {
        self.out().error
    }
}

// CTR：计数器和偏移一起推进，天然可以任意分块
struct CtrProc {
    cipher: BlockCipher,
    counter: [u8; BLOCK_SIZE],
    base_offset: i64,
    consumed: i64,
    buf: Vec<u8>,
    out: SinkWriter,
}

impl CtrProc {
    fn new(key: &[u8], iv: &[u8], offset: i64, out: SinkWriter) -> Self {
        let mut counter = [0u8; BLOCK_SIZE];
        counter[..CTR_COUNTER_SIZE].copy_from_slice(&iv[..CTR_COUNTER_SIZE]);
        CtrProc {
            cipher: BlockCipher::new(key),
            counter,
            base_offset: offset,
            consumed: 0,
            buf: vec![0u8; PROC_CHUNK],
            out,
        }
    }
}

impl StreamProc for CtrProc {
    fn out(&self) -> &SinkWriter {
        &self.out
    }

    fn update(&mut self, data: &[u8]) -> bool {
        let mut pos = 0usize;
        while pos < data.len() {
            let n = (data.len() - pos).min(PROC_CHUNK);
            ctr_crypt_at(
                &self.cipher,
                &self.counter,
                self.base_offset.wrapping_add(self.consumed),
                &data[pos..pos + n],
                &mut self.buf[..n],
            );
            if !self.out.write(&self.buf[..n]) {
                return false;
            }
            self.consumed += n as i64;
            pos += n;
        }
        true
    }

    fn finish(&mut self) -> i32 {
        CODE_OK
    }
}

// CBC 加密：不足一块的尾巴留到收尾，最后补 PKCS#7
struct CbcEncProc {
    cipher: BlockCipher,
    prev: [u8; BLOCK_SIZE],
    carry: [u8; BLOCK_SIZE],
    carry_len: usize,
    out: SinkWriter,
}

impl CbcEncProc {
    fn new(key: &[u8], iv: &[u8], out: SinkWriter) -> Self {
        let mut prev = [0u8; BLOCK_SIZE];
        prev.copy_from_slice(&iv[..BLOCK_SIZE]);
        CbcEncProc {
            cipher: BlockCipher::new(key),
            prev,
            carry: [0u8; BLOCK_SIZE],
            carry_len: 0,
            out,
        }
    }

    fn push_block(&mut self, blk: &[u8]) -> bool {
        let mut x = [0u8; BLOCK_SIZE];
        for i in 0..BLOCK_SIZE {
            x[i] = blk[i] ^ self.prev[i];
        }
        let y = self.cipher.encrypt_block(&x);
        self.prev = y;
        self.out.write(&y)
    }
}

impl StreamProc for CbcEncProc {
    fn out(&self) -> &SinkWriter {
        &self.out
    }

    fn update(&mut self, data: &[u8]) -> bool {
        let mut input = data;
        if self.carry_len > 0 {
            let take = (BLOCK_SIZE - self.carry_len).min(input.len());
            self.carry[self.carry_len..self.carry_len + take].copy_from_slice(&input[..take]);
            self.carry_len += take;
            input = &input[take..];
            if self.carry_len == BLOCK_SIZE {
                let blk = self.carry;
                if !self.push_block(&blk) {
                    return false;
                }
                self.carry_len = 0;
            }
        }
        let full = input.len() / BLOCK_SIZE * BLOCK_SIZE;
        let mut off = 0usize;
        while off < full {
            let mut blk = [0u8; BLOCK_SIZE];
            blk.copy_from_slice(&input[off..off + BLOCK_SIZE]);
            if !self.push_block(&blk) {
                return false;
            }
            off += BLOCK_SIZE;
        }
        let remain = input.len() - full;
        if remain > 0 {
            self.carry[..remain].copy_from_slice(&input[full..]);
            self.carry_len = remain;
        }
        true
    }

    fn finish(&mut self) -> i32 {
        let pad_len = BLOCK_SIZE - self.carry_len;
        for i in self.carry_len..BLOCK_SIZE {
            self.carry[i] = pad_len as u8;
        }
        let blk = self.carry;
        self.carry_len = 0;
        if !self.push_block(&blk) {
            return self.out.error;
        }
        CODE_OK
    }
}

// CBC 解密：始终扣住最后一块密文，收尾时才能校验填充
struct CbcDecProc {
    cipher: BlockCipher,
    prev: [u8; BLOCK_SIZE],
    ctbuf: Vec<u8>,
    plain: Vec<u8>,
    out: SinkWriter,
}

impl CbcDecProc {
    fn new(key: &[u8], iv: &[u8], out: SinkWriter) -> Self {
        let mut prev = [0u8; BLOCK_SIZE];
        prev.copy_from_slice(&iv[..BLOCK_SIZE]);
        CbcDecProc {
            cipher: BlockCipher::new(key),
            prev,
            ctbuf: Vec::new(),
            plain: vec![0u8; PROC_CHUNK],
            out,
        }
    }
}

impl StreamProc for CbcDecProc {
    fn out(&self) -> &SinkWriter {
        &self.out
    }

    fn update(&mut self, data: &[u8]) -> bool {
        self.ctbuf.extend_from_slice(data);
        let blocks = self.ctbuf.len() / BLOCK_SIZE;
        // 最后一块留着收尾校验填充
        if blocks <= 1 {
            return true;
        }
        let process_bytes = (blocks - 1) * BLOCK_SIZE;
        if self.plain.len() < process_bytes {
            self.plain.resize(process_bytes, 0);
        }
        cbc_decrypt_blocks(
            &self.cipher,
            &mut self.plain[..process_bytes],
            &self.ctbuf[..process_bytes],
            &self.prev,
        );
        let ps = process_bytes - BLOCK_SIZE;
        self.prev.copy_from_slice(&self.ctbuf[ps..process_bytes]);
        if !self.out.write(&self.plain[..process_bytes]) {
            return false;
        }
        self.ctbuf.drain(..process_bytes);
        true
    }

    fn finish(&mut self) -> i32 {
        // 密文必须是 32 的整数倍，尾部零头说明数据被截断
        if self.ctbuf.len() != BLOCK_SIZE {
            return CODE_DATA;
        }
        let dec = self.cipher.decrypt_block(&self.ctbuf);
        let mut plain = [0u8; BLOCK_SIZE];
        for i in 0..BLOCK_SIZE {
            plain[i] = dec[i] ^ self.prev[i];
        }
        let pad = cbc_padding_len(&plain);
        if pad == 0 {
            return CODE_DATA;
        }
        let keep = BLOCK_SIZE - pad as usize;
        if keep > 0 && !self.out.write(&plain[..keep]) {
            return self.out.error;
        }
        CODE_OK
    }
}

// XTS：始终扣住末尾 32..63 字节，收尾时再做密文窃取
struct XtsProc {
    cipher: BlockCipher,
    tweak: [u8; BLOCK_SIZE],
    pending: Vec<u8>,
    encrypt: bool,
    out: SinkWriter,
}

impl XtsProc {
    fn new(key: &[u8], key2: &[u8], sector: u64, encrypt: bool, out: SinkWriter) -> Self {
        let cipher2 = BlockCipher::new(key2);
        let mut tweak = [0u8; BLOCK_SIZE];
        tweak[24..32].copy_from_slice(&sector.to_le_bytes());
        tweak = cipher2.encrypt_block(&tweak);
        XtsProc {
            cipher: BlockCipher::new(key),
            tweak,
            pending: Vec::new(),
            encrypt,
            out,
        }
    }

    // 处理 pending 里前 blocks 个完整块，tweak 同步前进
    fn process_blocks(&mut self, blocks: usize) {
        xts_process_range(
            &self.cipher,
            &mut self.pending[..blocks * BLOCK_SIZE],
            blocks,
            &self.tweak,
            self.encrypt,
        );
        for _ in 0..blocks {
            gf_mul2_256(&mut self.tweak);
        }
    }
}

impl StreamProc for XtsProc {
    fn out(&self) -> &SinkWriter {
        &self.out
    }

    fn update(&mut self, data: &[u8]) -> bool {
        if data.is_empty() {
            return true;
        }
        self.pending.extend_from_slice(data);
        // 末尾 32..63 字节要继续扣住，可能用于密文窃取
        if self.pending.len() < 2 * BLOCK_SIZE {
            return true;
        }
        let proc_bytes = (self.pending.len() - BLOCK_SIZE) / BLOCK_SIZE * BLOCK_SIZE;
        let blocks = proc_bytes / BLOCK_SIZE;
        if blocks > 0 {
            self.process_blocks(blocks);
            if !self.out.write(&self.pending[..proc_bytes]) {
                return false;
            }
            self.pending.drain(..proc_bytes);
        }
        true
    }

    fn finish(&mut self) -> i32 {
        let len = self.pending.len();
        if len < BLOCK_SIZE {
            return CODE_DATA;
        }
        let full_blocks = len / BLOCK_SIZE;
        let partial = len % BLOCK_SIZE;
        let process_blocks = if partial > 0 {
            full_blocks - 1
        } else {
            full_blocks
        };
        if process_blocks > 0 {
            self.process_blocks(process_blocks);
        }
        if partial > 0 {
            let prev_off = (full_blocks - 1) * BLOCK_SIZE;
            let last_off = full_blocks * BLOCK_SIZE;
            if self.encrypt {
                xts_cts_encrypt(
                    &self.cipher,
                    &mut self.pending[..len],
                    prev_off,
                    last_off,
                    partial,
                    &self.tweak,
                );
            } else {
                xts_cts_decrypt(
                    &self.cipher,
                    &mut self.pending[..len],
                    prev_off,
                    last_off,
                    partial,
                    &self.tweak,
                );
            }
        }
        if !self.out.write(&self.pending[..len]) {
            return self.out.error;
        }
        CODE_OK
    }
}

// 哈希：吸收完在收尾时输出 32 字节摘要
struct HashProc {
    h: HashState,
    out: SinkWriter,
}

impl HashProc {
    fn new(out: SinkWriter) -> Self {
        HashProc {
            h: HashState::new(),
            out,
        }
    }
}

impl StreamProc for HashProc {
    fn out(&self) -> &SinkWriter {
        &self.out
    }

    fn update(&mut self, data: &[u8]) -> bool {
        self.h.write(data);
        true
    }

    fn finish(&mut self) -> i32 {
        let digest = self.h.sum();
        if self.out.write(&digest) {
            CODE_OK
        } else {
            self.out.error
        }
    }
}

// MAC：吸收完在收尾时输出 32 字节认证码
struct MacProc {
    hmac: Hmac,
    out: SinkWriter,
}

impl MacProc {
    fn new(key: &[u8], out: SinkWriter) -> Self {
        MacProc {
            hmac: Hmac::new(key),
            out,
        }
    }
}

impl StreamProc for MacProc {
    fn out(&self) -> &SinkWriter {
        &self.out
    }

    fn update(&mut self, data: &[u8]) -> bool {
        self.hmac.write(data);
        true
    }

    fn finish(&mut self) -> i32 {
        let mac = self.hmac.sum();
        if self.out.write(&mac) {
            CODE_OK
        } else {
            self.out.error
        }
    }
}

// XOF：输入边吸收，收尾时再吐指定长度的输出
struct XofProc {
    h: HashState,
    out_len: i64,
    offset: i64,
    out: SinkWriter,
}

impl XofProc {
    fn new(out_len: i64, offset: i64, out: SinkWriter) -> Self {
        XofProc {
            h: HashState::new(),
            out_len,
            offset,
            out,
        }
    }
}

impl StreamProc for XofProc {
    fn out(&self) -> &SinkWriter {
        &self.out
    }

    fn update(&mut self, data: &[u8]) -> bool {
        self.h.write(data);
        true
    }

    fn finish(&mut self) -> i32 {
        if self.out_len <= 0 {
            return CODE_OK;
        }
        let mut state = self.h.sum();
        let cipher = BlockCipher::new(&state);
        let ok = xof_generate_into_cipher(&cipher, &mut self.out, self.offset, self.out_len);
        secure_zero(&mut state);
        if ok {
            CODE_OK
        } else if self.out.error != CODE_OK {
            self.out.error
        } else {
            CODE_BUFFER
        }
    }
}

// AEAD 加密：主线程加密，后台线程并行认证密文，避免大文件多算一遍
struct AeadSealProc {
    cipher: BlockCipher,
    counter: [u8; BLOCK_SIZE],
    pos: i64,
    ad_len: i64,
    out_tag: Option<(*mut u8, usize)>,
    tx: Option<mpsc::Sender<(Vec<u8>, usize)>>,
    free_rx: mpsc::Receiver<Vec<u8>>,
    handle: Option<std::thread::JoinHandle<Hmac>>,
    free: Vec<Vec<u8>>,
    out: SinkWriter,
}

impl AeadSealProc {
    fn new(
        key: &[u8],
        iv: &[u8],
        ad: &[u8],
        offset: i64,
        out_tag: Option<(*mut u8, usize)>,
        out: SinkWriter,
    ) -> Self {
        let mut key_arr = [0u8; KEY_SIZE];
        key_arr.copy_from_slice(key);
        let mut nonce_arr = [0u8; NONCE_SIZE];
        nonce_arr.copy_from_slice(iv);
        let (enc_key, mac_key) = derive_aead_keys(&key_arr, &nonce_arr);
        let cipher = BlockCipher::new(&enc_key);
        let mut enc_key = enc_key;
        secure_zero(&mut enc_key);
        secure_zero(&mut key_arr);

        let mut counter = [0u8; BLOCK_SIZE];
        counter[..CTR_COUNTER_SIZE].copy_from_slice(&nonce_arr);

        let (tx, rx) = mpsc::channel::<(Vec<u8>, usize)>();
        let (free_tx, free_rx) = mpsc::channel::<Vec<u8>>();
        let aad = ad.to_vec();
        let handle = std::thread::spawn(move || {
            let mut mac = Hmac::new(&mac_key);
            mac.write(&aad);
            while let Ok((buf, n)) = rx.recv() {
                mac.write(&buf[..n]);
                if free_tx.send(buf).is_err() {
                    break;
                }
            }
            mac
        });

        AeadSealProc {
            cipher,
            counter,
            pos: offset,
            ad_len: ad.len() as i64,
            out_tag,
            tx: Some(tx),
            free_rx,
            handle: Some(handle),
            // 预置两块缓冲，保证首块加密时不用等认证线程回传
            free: vec![vec![0u8; PROC_CHUNK], vec![0u8; PROC_CHUNK]],
            out,
        }
    }
}

impl StreamProc for AeadSealProc {
    fn out(&self) -> &SinkWriter {
        &self.out
    }

    fn update(&mut self, data: &[u8]) -> bool {
        let mut pos = 0usize;
        while pos < data.len() {
            let n = (data.len() - pos).min(PROC_CHUNK);
            let mut buf = match self.free.pop() {
                Some(b) => b,
                None => match self.free_rx.recv() {
                    Ok(b) => b,
                    Err(_) => vec![0u8; PROC_CHUNK],
                },
            };
            if buf.len() < n {
                buf.resize(n, 0);
            }
            ctr_crypt_at(
                &self.cipher,
                &self.counter,
                self.pos,
                &data[pos..pos + n],
                &mut buf[..n],
            );
            self.pos = self.pos.wrapping_add(n as i64);
            if !self.out.write(&buf[..n]) {
                return false;
            }
            if let Some(tx) = &self.tx {
                if tx.send((buf, n)).is_err() {
                    return false;
                }
            }
            pos += n;
        }
        true
    }

    fn finish(&mut self) -> i32 {
        // 关闭发送端，等认证线程把剩余的密文吸收完
        self.tx.take();
        let mut mac = match self.handle.take() {
            Some(h) => match h.join() {
                Ok(m) => m,
                Err(_) => return CODE_IO,
            },
            None => return CODE_IO,
        };
        let mut len_buf = [0u8; 16];
        len_buf[..8].copy_from_slice(&(self.ad_len as u64).to_le_bytes());
        len_buf[8..].copy_from_slice(&(self.out.written as u64).to_le_bytes());
        mac.write(&len_buf);
        let sum = mac.sum();
        match self.out_tag {
            Some((p, cap)) => {
                if cap < GCM_TAG_SIZE {
                    return CODE_ARG;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(sum.as_ptr(), p, GCM_TAG_SIZE);
                }
                CODE_OK
            }
            None => {
                if self.out.write(&sum[..GCM_TAG_SIZE]) {
                    CODE_OK
                } else {
                    self.out.error
                }
            }
        }
    }
}

impl Drop for AeadSealProc {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// AEAD 解密：密文一边认证一边解密，收尾时比较标签
struct AeadOpenProc {
    cipher: BlockCipher,
    hmac: Hmac,
    counter: [u8; BLOCK_SIZE],
    pos: i64,
    ad_len: i64,
    expected: [u8; GCM_TAG_SIZE],
    buf: Vec<u8>,
    out: SinkWriter,
}

impl AeadOpenProc {
    fn new(
        key: &[u8],
        iv: &[u8],
        ad: &[u8],
        tag: &[u8],
        offset: i64,
        out: SinkWriter,
    ) -> Self {
        let mut key_arr = [0u8; KEY_SIZE];
        key_arr.copy_from_slice(key);
        let mut nonce_arr = [0u8; NONCE_SIZE];
        nonce_arr.copy_from_slice(iv);
        let (enc_key, mac_key) = derive_aead_keys(&key_arr, &nonce_arr);
        let cipher = BlockCipher::new(&enc_key);
        let mut enc_key = enc_key;
        secure_zero(&mut enc_key);
        secure_zero(&mut key_arr);
        let mut hmac = Hmac::new(&mac_key);
        hmac.write(ad);

        let mut counter = [0u8; BLOCK_SIZE];
        counter[..CTR_COUNTER_SIZE].copy_from_slice(&nonce_arr);
        let mut expected = [0u8; GCM_TAG_SIZE];
        expected.copy_from_slice(&tag[..GCM_TAG_SIZE]);

        AeadOpenProc {
            cipher,
            hmac,
            counter,
            pos: offset,
            ad_len: ad.len() as i64,
            expected,
            buf: vec![0u8; PROC_CHUNK],
            out,
        }
    }
}

impl StreamProc for AeadOpenProc {
    fn out(&self) -> &SinkWriter {
        &self.out
    }

    fn update(&mut self, data: &[u8]) -> bool {
        let mut pos = 0usize;
        while pos < data.len() {
            let n = (data.len() - pos).min(PROC_CHUNK);
            self.hmac.write(&data[pos..pos + n]);
            ctr_crypt_at(
                &self.cipher,
                &self.counter,
                self.pos,
                &data[pos..pos + n],
                &mut self.buf[..n],
            );
            self.pos = self.pos.wrapping_add(n as i64);
            if !self.out.write(&self.buf[..n]) {
                return false;
            }
            pos += n;
        }
        true
    }

    fn finish(&mut self) -> i32 {
        let mut len_buf = [0u8; 16];
        len_buf[..8].copy_from_slice(&(self.ad_len as u64).to_le_bytes());
        len_buf[8..].copy_from_slice(&(self.out.written as u64).to_le_bytes());
        self.hmac.write(&len_buf);
        let sum = self.hmac.sum();
        if tag_equal(&sum, &self.expected) {
            CODE_OK
        } else {
            CODE_AUTH_FAIL
        }
    }
}

// 参数检查，require_source 为 false 时只检查算法参数，供增量入口使用
fn validate_request(r: &Request, _require_source: bool) -> i32 {
    if r.alg < ALG_BLOCK || r.alg > ALG_RANDOM {
        return CODE_ARG;
    }
    if r.offset < 0 {
        return CODE_ARG;
    }
    match r.alg {
        ALG_BLOCK => {
            if r.mode != MODE_ENCRYPT && r.mode != MODE_DECRYPT {
                return CODE_ARG;
            }
            if r.key.len() != KEY_SIZE {
                return CODE_ARG;
            }
            match &r.src {
                Source::Mem(s) if s.len() == BLOCK_SIZE => {}
                _ => return CODE_ARG,
            }
            if let Sink::Mem(d) = &r.dst {
                if d.len() < BLOCK_SIZE {
                    return CODE_BUFFER;
                }
            }
        }
        ALG_CTR => {
            if r.key.len() != KEY_SIZE {
                return CODE_ARG;
            }
            if r.iv.len() != NONCE_SIZE {
                return CODE_ARG;
            }
        }
        ALG_CBC => {
            if r.mode != MODE_ENCRYPT && r.mode != MODE_DECRYPT {
                return CODE_ARG;
            }
            if r.key.len() != KEY_SIZE {
                return CODE_ARG;
            }
            if r.iv.len() != BLOCK_SIZE {
                return CODE_ARG;
            }
            if r.offset != 0 {
                return CODE_UNSUPPORTED;
            }
            if let (Source::Mem(s), MODE_DECRYPT) = (&r.src, r.mode) {
                if s.len() % BLOCK_SIZE != 0 {
                    return CODE_DATA;
                }
            }
        }
        ALG_XTS => {
            if r.mode != MODE_ENCRYPT && r.mode != MODE_DECRYPT {
                return CODE_ARG;
            }
            if r.key.len() != KEY_SIZE || r.key2.len() != KEY_SIZE {
                return CODE_ARG;
            }
            if r.offset != 0 {
                return CODE_UNSUPPORTED;
            }
        }
        ALG_AEAD => {
            if r.mode != MODE_SEAL && r.mode != MODE_OPEN {
                return CODE_ARG;
            }
            if r.key.len() != KEY_SIZE {
                return CODE_ARG;
            }
            if r.iv.len() != NONCE_SIZE {
                return CODE_ARG;
            }
            if r.mode == MODE_SEAL {
                if let Some(t) = &r.out_tag {
                    if t.len() < GCM_TAG_SIZE {
                        return CODE_ARG;
                    }
                }
            } else if !r.tag.is_empty() {
                if r.tag.len() != GCM_TAG_SIZE {
                    return CODE_ARG;
                }
            } else {
                // 标签跟在密文尾部时只有内存输入能定位
                match &r.src {
                    Source::Mem(s) if s.len() >= GCM_TAG_SIZE => {}
                    _ => return CODE_ARG,
                }
                // 分块解密路径读不到尾部标签，输出也必须落在内存里走一次性验签
                if !matches!(r.dst, Sink::Mem(_)) {
                    return CODE_ARG;
                }
            }
        }
        ALG_HASH => {}
        ALG_XOF => {
            if r.out_len <= 0 {
                return CODE_ARG;
            }
        }
        ALG_MAC => {}
        ALG_KDF => {
            if r.out_len <= 0 {
                return CODE_ARG;
            }
            match r.mode {
                MODE_HKDF => {
                    if r.out_len > 255 * KDF_HASH_LEN as i64 {
                        return CODE_ARG;
                    }
                }
                MODE_PBKDF2 => {
                    if r.key.is_empty() || r.iterations < 1 {
                        return CODE_ARG;
                    }
                    if r.out_len > i32::MAX as i64 - 31 {
                        return CODE_ARG;
                    }
                }
                MODE_DERIVE => {
                    // 32 位平台上长度转 usize 会截断，先把超出的请求挡掉
                    if r.out_len as u64 > usize::MAX as u64 {
                        return CODE_ARG;
                    }
                    match &r.src {
                        Source::Mem(s) => {
                            if (r.info.len() as i64) > i32::MAX as i64 - 1 - s.len() as i64 {
                                return CODE_ARG;
                            }
                        }
                        _ => return CODE_ARG,
                    }
                }
                _ => return CODE_ARG,
            }
        }
        ALG_RANDOM => match r.mode {
            MODE_RANDOM_BYTES => {
                if r.out_len < 0 {
                    return CODE_ARG;
                }
                // 32 位平台上长度转 usize 会截断，先把超出的请求挡掉
                if r.out_len as u64 > usize::MAX as u64 {
                    return CODE_ARG;
                }
            }
            MODE_RANDOM_NONCE => {
                if let Sink::Mem(d) = &r.dst {
                    if d.len() < NONCE_SIZE {
                        return CODE_BUFFER;
                    }
                }
            }
            MODE_RANDOM_HEALTH => match &r.dst {
                Sink::Mem(d) if !d.is_empty() => {}
                _ => return CODE_ARG,
            },
            _ => return CODE_ARG,
        },
        _ => return CODE_ARG,
    }
    CODE_OK
}

fn err_result(code: i32) -> ExecResult {
    ExecResult {
        code,
        processed: 0,
        written: 0,
    }
}

// 用分块处理器跑完整个输入
fn run_proc(proc: &mut dyn StreamProc, src: &mut Source) -> ExecResult {
    let mut res = err_result(CODE_OK);
    match src {
        Source::Mem(data) => {
            if !data.is_empty() && !proc.update(data) {
                res.code = if proc.error() != CODE_OK {
                    proc.error()
                } else {
                    CODE_IO
                };
            } else {
                res.processed = data.len() as i64;
            }
        }
        Source::Reader(reader) => {
            let mut buf = vec![0u8; PROC_CHUNK * 4];
            loop {
                match read_full(&mut **reader, &mut buf) {
                    Err(()) => {
                        res.code = CODE_IO;
                        break;
                    }
                    Ok(0) => break,
                    Ok(n) => {
                        if !proc.update(&buf[..n]) {
                            res.code = if proc.error() != CODE_OK {
                                proc.error()
                            } else {
                                CODE_IO
                            };
                            break;
                        }
                        res.processed += n as i64;
                    }
                }
            }
        }
    }
    if res.code == CODE_OK {
        res.code = proc.finish();
    }
    res.written = proc.written();
    res
}

// 一次性执行，按算法分派
fn execute_request(req: &mut Request) -> ExecResult {
    let Request {
        alg,
        mode,
        key,
        key2,
        iv,
        ad,
        tag,
        info,
        salt,
        iterations,
        out_len,
        sector,
        offset,
        src,
        dst,
        out_tag,
        ..
    } = req;
    let out_tag_raw = out_tag_ptr(out_tag);

    match *alg {
        ALG_BLOCK => {
            let cipher = BlockCipher::new(key);
            let input = match &*src {
                Source::Mem(s) => s,
                Source::Reader(_) => return err_result(CODE_ARG),
            };
            let block = if *mode == MODE_ENCRYPT {
                cipher.encrypt_block(input)
            } else {
                cipher.decrypt_block(input)
            };
            let mut w = SinkWriter::from_sink(dst);
            if !w.write(&block) {
                return ExecResult {
                    code: w.error,
                    processed: 0,
                    written: w.written,
                };
            }
            ExecResult {
                code: CODE_OK,
                processed: BLOCK_SIZE as i64,
                written: w.written,
            }
        }

        ALG_CTR => {
            let direct = match (&*src, &*dst) {
                (Source::Mem(s), Sink::Mem(_)) => s.len() <= i32::MAX as usize,
                _ => false,
            };
            if direct {
                if let (Source::Mem(input), Sink::Mem(outbuf)) = (&*src, &mut *dst) {
                    if outbuf.len() < input.len() {
                        return err_result(CODE_BUFFER);
                    }
                    let cipher = BlockCipher::new(key);
                    let mut counter = [0u8; BLOCK_SIZE];
                    counter[..CTR_COUNTER_SIZE].copy_from_slice(&iv[..CTR_COUNTER_SIZE]);
                    ctr_crypt_at(&cipher, &counter, *offset, input, outbuf);
                    return ExecResult {
                        code: CODE_OK,
                        processed: input.len() as i64,
                        written: input.len() as i64,
                    };
                }
            }
            let out = SinkWriter::from_sink(dst);
            let mut proc = CtrProc::new(key, iv, *offset, out);
            run_proc(&mut proc, src)
        }

        ALG_CBC => {
            let direct = match (&*src, &*dst) {
                (Source::Mem(s), Sink::Mem(_)) => s.len() <= i32::MAX as usize,
                _ => false,
            };
            if direct {
                if let (Source::Mem(input), Sink::Mem(outbuf)) = (&*src, &mut *dst) {
                    let input: &[u8] = input;
                    let cipher = BlockCipher::new(key);
                    let iv_slice: &[u8] = iv;
                    let iv_arr: &[u8; BLOCK_SIZE] = iv_slice.try_into().unwrap();
                    if *mode == MODE_ENCRYPT {
                        // 输出最多比输入多一个填充块
                        let need = (input.len() / BLOCK_SIZE + 1) * BLOCK_SIZE;
                        if outbuf.len() < need {
                            return err_result(CODE_BUFFER);
                        }
                        cbc_encrypt_mem(&cipher, iv_arr, input, &mut outbuf[..need]);
                        return ExecResult {
                            code: CODE_OK,
                            processed: input.len() as i64,
                            written: need as i64,
                        };
                    }
                    if outbuf.len() < input.len() {
                        return err_result(CODE_BUFFER);
                    }
                    let n = cbc_decrypt_mem(&cipher, iv_arr, input, outbuf);
                    return if n < 0 {
                        ExecResult {
                            code: CODE_DATA,
                            processed: input.len() as i64,
                            written: 0,
                        }
                    } else {
                        ExecResult {
                            code: CODE_OK,
                            processed: input.len() as i64,
                            written: n,
                        }
                    };
                }
            }
            let out = SinkWriter::from_sink(dst);
            if *mode == MODE_ENCRYPT {
                let mut proc = CbcEncProc::new(key, iv, out);
                run_proc(&mut proc, src)
            } else {
                let mut proc = CbcDecProc::new(key, iv, out);
                run_proc(&mut proc, src)
            }
        }

        ALG_XTS => {
            let direct = match (&*src, &*dst) {
                (Source::Mem(s), Sink::Mem(_)) => s.len() <= i32::MAX as usize,
                _ => false,
            };
            if direct {
                if let (Source::Mem(input), Sink::Mem(outbuf)) = (&*src, &mut *dst) {
                    if input.len() < BLOCK_SIZE {
                        return err_result(CODE_ARG);
                    }
                    if outbuf.len() < input.len() {
                        return err_result(CODE_BUFFER);
                    }
                    let mut full_key = [0u8; 2 * KEY_SIZE];
                    full_key[..KEY_SIZE].copy_from_slice(key);
                    full_key[KEY_SIZE..].copy_from_slice(key2);
                    xts_process_into(
                        &full_key,
                        input,
                        outbuf,
                        *sector,
                        *mode == MODE_ENCRYPT,
                    );
                    return ExecResult {
                        code: CODE_OK,
                        processed: input.len() as i64,
                        written: input.len() as i64,
                    };
                }
            }
            let out = SinkWriter::from_sink(dst);
            let mut proc = XtsProc::new(key, key2, *sector, *mode == MODE_ENCRYPT, out);
            run_proc(&mut proc, src)
        }

        ALG_AEAD => {
            let direct = match (&*src, &*dst) {
                (Source::Mem(s), Sink::Mem(_)) => s.len() <= i32::MAX as usize,
                _ => false,
            };
            if direct {
                if let (Source::Mem(input), Sink::Mem(outbuf)) = (&*src, &mut *dst) {
                    let input: &[u8] = input;
                    let tag_slice: &[u8] = tag;
                    let mut key_arr = [0u8; KEY_SIZE];
                    key_arr.copy_from_slice(key);
                    let mut nonce_arr = [0u8; NONCE_SIZE];
                    nonce_arr.copy_from_slice(iv);
                    let (enc_key, mac_key) = derive_aead_keys(&key_arr, &nonce_arr);
                    let cipher = BlockCipher::new(&enc_key);
                    let mut enc_key = enc_key;
                    secure_zero(&mut enc_key);
                    let mut mac_key = mac_key;
                    let mut counter = [0u8; BLOCK_SIZE];
                    counter[..CTR_COUNTER_SIZE].copy_from_slice(&nonce_arr);

                    if *mode == MODE_SEAL {
                        let need = input.len()
                            + if out_tag_raw.is_some() { 0 } else { GCM_TAG_SIZE };
                        if outbuf.len() < need {
                            return err_result(CODE_BUFFER);
                        }
                        ctr_crypt_at(&cipher, &counter, *offset, input, &mut outbuf[..input.len()]);
                        let tag = aead_tag(&mac_key, ad, &outbuf[..input.len()]);
                        secure_zero(&mut mac_key);
                        match out_tag_raw {
                            Some((p, cap)) => {
                                if cap < GCM_TAG_SIZE {
                                    return err_result(CODE_ARG);
                                }
                                unsafe {
                                    std::ptr::copy_nonoverlapping(tag.as_ptr(), p, GCM_TAG_SIZE);
                                }
                            }
                            None => {
                                outbuf[input.len()..input.len() + GCM_TAG_SIZE]
                                    .copy_from_slice(&tag);
                            }
                        }
                        return ExecResult {
                            code: CODE_OK,
                            processed: input.len() as i64,
                            written: need as i64,
                        };
                    }

                    // 标签为空表示标签跟在密文尾部
                    let (ct, tag_bytes) = if tag_slice.is_empty() {
                        let n = input.len() - GCM_TAG_SIZE;
                        (&input[..n], &input[n..])
                    } else {
                        (input, tag_slice)
                    };
                    if outbuf.len() < ct.len() {
                        return err_result(CODE_BUFFER);
                    }
                    let actual = aead_tag(&mac_key, ad, ct);
                    secure_zero(&mut mac_key);
                    if !tag_equal(&actual, tag_bytes) {
                        return ExecResult {
                            code: CODE_AUTH_FAIL,
                            processed: 0,
                            written: 0,
                        };
                    }
                    ctr_crypt_at(&cipher, &counter, *offset, ct, &mut outbuf[..ct.len()]);
                    return ExecResult {
                        code: CODE_OK,
                        processed: ct.len() as i64,
                        written: ct.len() as i64,
                    };
                }
            }
            let out = SinkWriter::from_sink(dst);
            if *mode == MODE_SEAL {
                let mut proc =
                    AeadSealProc::new(key, iv, ad, *offset, out_tag_raw, out);
                run_proc(&mut proc, src)
            } else {
                let mut proc = AeadOpenProc::new(key, iv, ad, tag, *offset, out);
                run_proc(&mut proc, src)
            }
        }

        ALG_HASH => {
            let out = SinkWriter::from_sink(dst);
            let mut proc = HashProc::new(out);
            run_proc(&mut proc, src)
        }

        ALG_XOF => {
            let out = SinkWriter::from_sink(dst);
            let mut proc = XofProc::new(*out_len, *offset, out);
            run_proc(&mut proc, src)
        }

        ALG_MAC => {
            let out = SinkWriter::from_sink(dst);
            let mut proc = MacProc::new(key, out);
            run_proc(&mut proc, src)
        }

        ALG_KDF => {
            let length = *out_len as usize;
            let mut w = SinkWriter::from_sink(dst);
            let ok = if *mode == MODE_HKDF {
                let mut prk = hkdf_extract(key, salt);
                let derived = hkdf_expand(&prk, info, length);
                secure_zero(&mut prk);
                w.write(&derived)
            } else if *mode == MODE_PBKDF2 {
                let derived = pbkdf2(key, salt, *iterations as u32, length);
                w.write(&derived)
            } else {
                match &*src {
                    Source::Mem(material) => {
                        derive_key_into(info, material, length, &mut w)
                    }
                    Source::Reader(_) => false,
                }
            };
            let processed = match &*src {
                Source::Mem(m) => m.len() as i64,
                Source::Reader(_) => 0,
            };
            if ok {
                ExecResult {
                    code: CODE_OK,
                    processed,
                    written: w.written,
                }
            } else {
                ExecResult {
                    code: if w.error != CODE_OK { w.error } else { CODE_BUFFER },
                    processed,
                    written: w.written,
                }
            }
        }

        ALG_RANDOM => {
            if *mode == MODE_RANDOM_HEALTH {
                return match &mut *dst {
                    Sink::Mem(outbuf) => {
                        let (kat, continuous, detail) = run_health_test();
                        let bytes = detail.as_bytes();
                        let n = bytes.len().min(outbuf.len());
                        outbuf[..n].copy_from_slice(&bytes[..n]);
                        if n < outbuf.len() {
                            outbuf[n] = 0;
                        }
                        // 两个检测结果打包进 processed，最低位是 KAT，次低位是连续输出检测
                        ExecResult {
                            code: CODE_OK,
                            processed: (kat as i64) | ((continuous as i64) << 1),
                            written: 0,
                        }
                    }
                    Sink::Writer(_) => err_result(CODE_ARG),
                };
            }
            let len = if *mode == MODE_RANDOM_NONCE {
                NONCE_SIZE as i64
            } else {
                *out_len
            };
            if len <= 0 {
                return err_result(CODE_OK);
            }
            let len = len as usize;
            if let Sink::Mem(outbuf) = &mut *dst {
                if outbuf.len() < len {
                    return err_result(CODE_BUFFER);
                }
                get_random(&mut outbuf[..len]);
                return ExecResult {
                    code: CODE_OK,
                    processed: len as i64,
                    written: len as i64,
                };
            }
            let mut w = SinkWriter::from_sink(dst);
            let mut buf = vec![0u8; PROC_CHUNK.min(len)];
            let mut done = 0usize;
            while done < len {
                let n = (len - done).min(buf.len());
                get_random(&mut buf[..n]);
                if !w.write(&buf[..n]) {
                    return ExecResult {
                        code: w.error,
                        processed: done as i64,
                        written: w.written,
                    };
                }
                done += n;
            }
            secure_zero(&mut buf);
            ExecResult {
                code: CODE_OK,
                processed: done as i64,
                written: w.written,
            }
        }

        _ => err_result(CODE_ARG),
    }
}

/// 执行一次完整请求
pub fn execute(req: &mut Request) -> ExecResult {
    let code = validate_request(req, true);
    if code != CODE_OK {
        return err_result(code);
    }
    let res = execute_request(req);
    if let Some(p) = out_len_ptr_of(req) {
        unsafe {
            *p = res.written;
        }
    }
    res
}

// 增量上下文，内部只持有一个分块处理器
// 生命周期参数把上下文绑在请求的借用上，输出缓冲和输出长度指针不会先于上下文失效
pub struct Ctx<'a> {
    proc: Box<dyn StreamProc>,
    processed: i64,
    out_len_ptr: Option<*mut i64>,
    finished: bool,
    failed: bool,
    _life: PhantomData<&'a mut ()>,
}

// 按算法创建分块处理器，只支持本身就能分块的算法
fn create_proc(
    req: &Request,
    out: SinkWriter,
    out_tag: Option<(*mut u8, usize)>,
) -> Option<Box<dyn StreamProc>> {
    match req.alg {
        ALG_CTR => Some(Box::new(CtrProc::new(req.key, req.iv, req.offset, out))),
        ALG_CBC => Some(if req.mode == MODE_ENCRYPT {
            Box::new(CbcEncProc::new(req.key, req.iv, out))
        } else {
            Box::new(CbcDecProc::new(req.key, req.iv, out))
        }),
        ALG_XTS => Some(Box::new(XtsProc::new(
            req.key,
            req.key2,
            req.sector,
            req.mode == MODE_ENCRYPT,
            out,
        ))),
        ALG_AEAD => Some(if req.mode == MODE_SEAL {
            Box::new(AeadSealProc::new(
                req.key,
                req.iv,
                req.ad,
                req.offset,
                out_tag,
                out,
            ))
        } else {
            Box::new(AeadOpenProc::new(
                req.key, req.iv, req.ad, req.tag, req.offset, out,
            ))
        }),
        ALG_HASH => Some(Box::new(HashProc::new(out))),
        ALG_XOF => Some(Box::new(XofProc::new(req.out_len, req.offset, out))),
        ALG_MAC => Some(Box::new(MacProc::new(req.key, out))),
        _ => None,
    }
}

/// 创建增量上下文，成功返回 0 和上下文，失败返回错误码；上下文借用整个请求防输出缓冲提前失效
pub fn begin<'a, 'b: 'a>(req: &'a mut Request<'b>) -> (i32, Option<Ctx<'a>>) {
    let code = validate_request(req, false);
    if code != CODE_OK {
        return (code, None);
    }
    // 增量模式下定位不到密文尾部的标签，必须单独传入
    if req.alg == ALG_AEAD && req.mode == MODE_OPEN && req.tag.is_empty() {
        return (CODE_ARG, None);
    }
    let out_tag = out_tag_ptr(&mut req.out_tag);
    let out_len_ptr = out_len_ptr_of(req);
    let out = SinkWriter::from_shared(&mut req.dst);
    let proc = match create_proc(req, out, out_tag) {
        Some(p) => p,
        None => return (CODE_UNSUPPORTED, None),
    };
    (
        CODE_OK,
        Some(Ctx {
            proc,
            processed: 0,
            out_len_ptr,
            finished: false,
            failed: false,
            _life: PhantomData,
        }),
    )
}

impl<'a> Ctx<'a> {
    /// 喂入一段输入
    pub fn update(&mut self, src: Source) -> ExecResult {
        let mut res = err_result(CODE_OK);
        if self.finished || self.failed {
            res.code = CODE_STATE;
            return res;
        }
        match src {
            Source::Mem(data) => {
                if !data.is_empty() && !self.proc.update(data) {
                    self.failed = true;
                    res.code = if self.proc.error() != CODE_OK {
                        self.proc.error()
                    } else {
                        CODE_IO
                    };
                    return res;
                }
                self.processed += data.len() as i64;
                res.processed = self.processed;
            }
            Source::Reader(reader) => {
                let mut buf = vec![0u8; PROC_CHUNK * 4];
                loop {
                    match read_full(&mut *reader, &mut buf) {
                        Err(()) => {
                            self.failed = true;
                            res.code = CODE_IO;
                            return res;
                        }
                        Ok(0) => break,
                        Ok(n) => {
                            if !self.proc.update(&buf[..n]) {
                                self.failed = true;
                                res.code = if self.proc.error() != CODE_OK {
                                    self.proc.error()
                                } else {
                                    CODE_IO
                                };
                                return res;
                            }
                            self.processed += n as i64;
                        }
                    }
                }
                res.processed = self.processed;
            }
        }
        res
    }

    /// 收尾并写出结果，processed 是最终输出字节数
    pub fn finish(&mut self) -> ExecResult {
        if self.finished || self.failed {
            return err_result(CODE_STATE);
        }
        let code = self.proc.finish();
        self.finished = true;
        let written = self.proc.written();
        if let Some(p) = self.out_len_ptr {
            unsafe {
                *p = written;
            }
        }
        ExecResult {
            code,
            processed: written,
            written,
        }
    }
}

// AEAD 标签：HMAC(macKey, aad || 密文 || le64(aadLen) || le64(ctLen)) 取前 16 字节
fn aead_tag(mac_key: &[u8; KEY_SIZE], ad: &[u8], ct: &[u8]) -> [u8; GCM_TAG_SIZE] {
    let mut mac = Hmac::new(mac_key);
    mac.write(ad);
    mac.write(ct);
    let mut len_buf = [0u8; 16];
    len_buf[..8].copy_from_slice(&(ad.len() as u64).to_le_bytes());
    len_buf[8..].copy_from_slice(&(ct.len() as u64).to_le_bytes());
    mac.write(&len_buf);
    let sum = mac.sum();
    let mut tag = [0u8; GCM_TAG_SIZE];
    tag.copy_from_slice(&sum[..GCM_TAG_SIZE]);
    tag
}

// 常量时间比较标签
fn tag_equal(a: &[u8], b: &[u8]) -> bool {
    // 两个切片都不足一个标签时直接判不等，避免下面按下标取到界外
    if a.len() < GCM_TAG_SIZE || b.len() < GCM_TAG_SIZE {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..GCM_TAG_SIZE {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// 用分组密码做 CTR 展开：零明文异或出密钥流，写入 sink
fn xof_generate_into_cipher(
    cipher: &BlockCipher,
    out: &mut SinkWriter,
    offset: i64,
    length: i64,
) -> bool {
    if length <= 0 {
        return true;
    }
    let zeros = vec![0u8; PROC_CHUNK];
    let mut buf = vec![0u8; PROC_CHUNK];
    let counter = [0u8; BLOCK_SIZE];
    let mut done: i64 = 0;
    while done < length {
        let n = ((length - done) as usize).min(PROC_CHUNK);
        ctr_crypt_at(cipher, &counter, offset.wrapping_add(done), &zeros[..n], &mut buf[..n]);
        if !out.write(&buf[..n]) {
            secure_zero(&mut buf);
            return false;
        }
        done += n as i64;
    }
    secure_zero(&mut buf);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbkdf2_parallel_matches_serial() {
        let password = b"parallel-pw";
        let salt = b"parallel-salt";
        let iterations = 100;

        // 8 块（num_blocks >= 4 走多线程并行路径）
        let par = pbkdf2(password, salt, iterations, 256);
        // 串行逐块计算作对照
        let mut ser = Vec::with_capacity(256);
        for i in 1..=8usize {
            let acc = pbkdf2_block(password, salt, iterations, i);
            ser.extend_from_slice(&acc);
        }
        assert_eq!(par, ser, "parallel PBKDF2 differs from serial");

        // 非 32 倍数 key_len（尾块截断）
        let par2 = pbkdf2(password, salt, iterations, 150);
        assert_eq!(par2, &ser[..150], "parallel PBKDF2 truncated result differs");
    }

    #[test]
    fn hash_parallel_matches_serial() {
        // 各种子树栈状态下，组内批量配对与逐 chunk 压栈的树形状、摘要必须一致
        for pre_chunks in 0usize..24 {
            let total = pre_chunks + HASH_GROUP_CHUNKS;
            let mut st = HashState::new();
            for i in 0..total {
                let cv = hash_chunk_cv(&[0x5Au8; HASH_CHUNK_SIZE], i as u64);
                st.push_cv(cv, i as u64);
                st.chunk_index += 1;
            }
            let ref_stack: Vec<(u64, u64)> = st.stack[..st.stack_len]
                .iter()
                .map(|n| (n.start, n.count))
                .collect();

            let mut st2 = HashState::new();
            for i in 0..pre_chunks {
                let cv = hash_chunk_cv(&[0x5Au8; HASH_CHUNK_SIZE], i as u64);
                st2.push_cv(cv, i as u64);
                st2.chunk_index += 1;
            }
            // 末尾一组 8 个 chunk 走批量路径
            let group = [0x5Au8; HASH_GROUP_SIZE];
            let cvs = hash_chunk_cv8x(&group, st2.chunk_index);
            st2.push_group_cvs(&cvs);
            st2.chunk_index += HASH_GROUP_CHUNKS as u64;

            let new_stack: Vec<(u64, u64)> = st2.stack[..st2.stack_len]
                .iter()
                .map(|n| (n.start, n.count))
                .collect();
            assert_eq!(
                ref_stack, new_stack,
                "push_group_cvs diverges from push_cv at pre_chunks {}",
                pre_chunks
            );
            // 全量对比：栈节点连同链值一起比（sum 覆盖树根折叠与根域分离）
            assert_eq!(
                st.sum(),
                st2.sum(),
                "push_group_cvs sum diverges at pre_chunks {}",
                pre_chunks
            );
        }

        // 一次 write 与多次 write（切点扫过组边界前后）结果必须一致
        let total = 40 * HASH_GROUP_SIZE + 1234;
        let data = vec![0x77u8; total];
        let one_shot = hash(&mut Cursor::new(&data)).unwrap();
        for split in [
            HASH_GROUP_SIZE,
            HASH_GROUP_SIZE + 1,
            3 * HASH_GROUP_SIZE - 1,
            4 * HASH_GROUP_SIZE,
            8 * HASH_GROUP_SIZE + 100,
            12 * HASH_GROUP_SIZE,
            16 * HASH_GROUP_SIZE,
            20 * HASH_GROUP_SIZE + 4096,
            33 * HASH_GROUP_SIZE,
        ] {
            let mut h = HashState::new();
            h.write(&data[..split]);
            h.write(&data[split..]);
            assert_eq!(
                h.sum(),
                one_shot,
                "two-write split at {} differs from one-shot",
                split
            );
        }

        // 多组数从小到大扫一遍，并行路径结果必须与逐 chunk 串行参考一致
        for groups in [1usize, 2, 15, 16, 17, 63, 64, 65, 100, 128, 200] {
            let data = vec![0xA5u8; groups * HASH_GROUP_SIZE];

            let par = hash(&mut Cursor::new(&data)).unwrap();

            let mut ref_state = HashState::new();
            let mut off = 0usize;
            while off + HASH_CHUNK_SIZE <= data.len() {
                let cv = hash_chunk_cv(&data[off..off + HASH_CHUNK_SIZE], ref_state.chunk_index);
                ref_state.push_cv(cv, ref_state.chunk_index);
                ref_state.chunk_index += 1;
                off += HASH_CHUNK_SIZE;
            }
            ref_state.buf[..data.len() - off].copy_from_slice(&data[off..]);
            ref_state.buf_len = data.len() - off;
            ref_state.total_bytes = data.len() as u64;
            assert_eq!(
                par,
                ref_state.sum(),
                "parallel hash differs from serial at {} groups",
                groups
            );
        }

        // 多次 write 切片（切点不对齐组边界）也要一致
        let mut data = vec![0u8; 300 * 1024];
        let mut seed = 0x12345678u32;
        for b in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 16) as u8;
        }
        let par = hash(&mut Cursor::new(&data)).unwrap();
        let mut h = HashState::new();
        h.write(&data[..70000]);
        h.write(&data[70000..100000]);
        h.write(&data[100000..]);
        assert_eq!(h.sum(), par, "chunked write differs");
    }

    #[test]
    fn simd_4x_matches_scalar() {
        // 4 条不同消息块，SIMD 4 链压缩结果必须与逐链标量一致
        let mut msgs = [[0u8; 64]; 4];
        for lane in 0..4 {
            for i in 0..64 {
                msgs[lane][i] = (lane * 64 + i) as u8;
            }
        }
        let mut st4 = [[0u32; 8]; 4];
        for lane in 0..4 {
            for i in 0..8 {
                st4[lane][i] = 0x01020304u32.wrapping_add(i as u32);
            }
        }
        arx_compress4x(&mut st4, &msgs, true);

        for lane in 0..4 {
            let mut st = [0u32; 8];
            for i in 0..8 {
                st[i] = 0x01020304u32.wrapping_add(i as u32);
            }
            arx_compress(&mut st, &msgs[lane], true);
            assert_eq!(st4[lane], st, "lane {} simd vs scalar mismatch", lane);
        }

        // 4 个完整 chunk 并行：hash_chunk_cv4x 与逐 chunk 标量对比
        let mut data = [0u8; HASH_GROUP_SIZE];
        for i in 0..HASH_GROUP_SIZE {
            data[i] = (i as u8).wrapping_mul(7);
        }
        // 逐块迭代找出第一个分歧块
        let mut st_sim = [[0u32; 8]; 4];
        let mut st_ref = [[0u32; 8]; 4];
        for lane in 0..4 {
            st_sim[lane] = HASH_IV_CHUNK;
            st_ref[lane] = HASH_IV_CHUNK;
            let index = 8 + lane as u64;
            st_sim[lane][0] ^= index as u32;
            st_sim[lane][1] ^= (index >> 32) as u32;
            st_sim[lane][2] ^= HASH_CHUNK_SIZE as u32;
            st_ref[lane][0] ^= index as u32;
            st_ref[lane][1] ^= (index >> 32) as u32;
            st_ref[lane][2] ^= HASH_CHUNK_SIZE as u32;
        }
        for b in 0..HASH_CHUNK_SIZE / 64 {
            let mut blocks = [[0u8; 64]; 4];
            for lane in 0..4 {
                let off = lane * HASH_CHUNK_SIZE + b * 64;
                blocks[lane].copy_from_slice(&data[off..off + 64]);
            }
            arx_compress4x(&mut st_sim, &blocks, b == HASH_CHUNK_SIZE / 64 - 1);
            for lane in 0..4 {
                arx_compress(&mut st_ref[lane], &blocks[lane], b == HASH_CHUNK_SIZE / 64 - 1);
                assert_eq!(
                    st_sim[lane], st_ref[lane],
                    "first diverging block {} lane {}",
                    b, lane
                );
            }
        }

        let cvs4 = hash_chunk_cv4x(&data, 8);
        for lane in 0..4 {
            assert_eq!(cvs4[lane], st_sim[lane], "cv4x vs manual loop lane {}", lane);
        }
        for lane in 0..4 {
            let cv = hash_chunk_cv(
                &data[lane * HASH_CHUNK_SIZE..(lane + 1) * HASH_CHUNK_SIZE],
                8 + lane as u64,
            );
            assert_eq!(cvs4[lane], cv, "chunk lane {} mismatch", lane);
        }
    }

    #[test]
    fn sbox_is_permutation() {
        let mut seen = [false; 256];
        for i in 0..256usize {
            let v = SBOX[i];
            assert!(!seen[v as usize], "S-box not a permutation at {}", i);
            seen[v as usize] = true;
        }
        // 256 个值一个不能少
        assert!(seen.iter().all(|&b| b), "S-box missing some values");
    }

    #[test]
    fn mix_inverse_property() {
        // invMix(mix(a)) 必须等于 a，Go 设计的逆运算要保证
        let mut a = [0u32; 8];
        for (i, v) in [
            0x12345678u32,
            0x9ABCDEF0,
            0x0F1E2D3C,
            0x44556677,
            0x88776655,
            0xAA_BB_CC_DD,
            0x01_02_03_04,
            0xFE_DC_BA_98,
        ]
        .iter()
        .enumerate()
        {
            a[i] = *v;
        }
        let mut g = a;
        g_mix8(&mut g);
        g_mix8_inv(&mut g);
        assert_eq!(g, a, "g_mix8_inv did not invert g_mix8");

        let mut h = a;
        h_mix8(&mut h);
        h_mix8_inv(&mut h);
        assert_eq!(h, a, "h_mix8_inv did not invert h_mix8");
    }

    #[test]
    fn round_inverse_full() {
        let key = [1u8; KEY_SIZE];
        let c = BlockCipher::new(&key);
        let block = [0xABu8; BLOCK_SIZE];
        let e = c.encrypt_block(&block);
        let d = c.decrypt_block(&e);
        assert_eq!(d, block);
    }

    // 统一接口测试用的最小请求
    fn exec(
        alg: i32,
        mode: i32,
        key: &[u8],
        key2: &[u8],
        iv: &[u8],
        offset: i64,
        src: &[u8],
        dst: &mut [u8],
    ) -> ExecResult {
        let mut req = Request {
            alg,
            mode,
            key,
            key2,
            iv,
            ad: &[],
            tag: &[],
            info: &[],
            salt: &[],
            iterations: 0,
            out_len: 0,
            sector: 0,
            sector_size: 0,
            offset,
            src: Source::Mem(src),
            dst: Sink::Mem(dst),
            out_tag: None,
            out_len_ptr: None,
        };
        execute(&mut req)
    }

    #[test]
    fn ctr_roundtrip() {
        let key = [2u8; KEY_SIZE];
        let nonce = [3u8; NONCE_SIZE];
        let pt = b"the quick brown fox jumps over the lazy dog";
        let mut ct = vec![0u8; pt.len()];
        assert_eq!(exec(ALG_CTR, MODE_DEFAULT, &key, &[], &nonce, 0, pt, &mut ct).code, CODE_OK);
        let mut dt = vec![0u8; ct.len()];
        assert_eq!(exec(ALG_CTR, MODE_DEFAULT, &key, &[], &nonce, 0, &ct, &mut dt).code, CODE_OK);
        assert_eq!(dt, pt);
    }

    #[test]
    fn ctr_offset_matches_whole() {
        // 任意字节偏移的分块结果必须和整体加密一致
        let key = [0x11u8; KEY_SIZE];
        let nonce = [0x22u8; NONCE_SIZE];
        let data: Vec<u8> = (0..300u32).map(|i| (i * 13) as u8).collect();
        let mut whole = vec![0u8; data.len()];
        exec(ALG_CTR, MODE_DEFAULT, &key, &[], &nonce, 0, &data, &mut whole);
        for offset in [1i64, 5, 31, 32, 33, 64] {
            let mut part = vec![0u8; data.len() - offset as usize];
            exec(
                ALG_CTR,
                MODE_DEFAULT,
                &key,
                &[],
                &nonce,
                offset,
                &data[offset as usize..],
                &mut part,
            );
            assert_eq!(part, &whole[offset as usize..], "offset {}", offset);
        }
    }

    #[test]
    fn cbc_roundtrip() {
        let key = [4u8; KEY_SIZE];
        let iv = [5u8; BLOCK_SIZE];
        let pt = b"hello cbc world, this is a longer test message for chaining!!!";
        let mut ct = vec![0u8; (pt.len() / BLOCK_SIZE + 1) * BLOCK_SIZE];
        let r = exec(ALG_CBC, MODE_ENCRYPT, &key, &[], &iv, 0, pt, &mut ct);
        assert_eq!(r.code, CODE_OK);
        ct.truncate(r.written as usize);
        let mut dt = vec![0u8; ct.len()];
        let r = exec(ALG_CBC, MODE_DECRYPT, &key, &[], &iv, 0, &ct, &mut dt);
        assert_eq!(r.code, CODE_OK);
        dt.truncate(r.written as usize);
        assert_eq!(dt, pt);
    }

    #[test]
    fn xts_roundtrip() {
        let key = [6u8; KEY_SIZE];
        let key2 = [9u8; KEY_SIZE];
        let pt = vec![0x99u8; BLOCK_SIZE * 3 + 5];
        let mut ct = vec![0u8; pt.len()];
        assert_eq!(exec(ALG_XTS, MODE_ENCRYPT, &key, &key2, &[], 0, &pt, &mut ct).code, CODE_OK);
        let mut dt = vec![0u8; ct.len()];
        assert_eq!(exec(ALG_XTS, MODE_DECRYPT, &key, &key2, &[], 0, &ct, &mut dt).code, CODE_OK);
        assert_eq!(dt, pt);
    }

    #[test]
    fn xts_stream_matches_oneshot() {
        // 非 32 倍长度走增量接口（1 字节 Reader），结果必须和一次性完全一致
        let key = [0x31u8; KEY_SIZE];
        let key2 = [0x41u8; KEY_SIZE];
        let pt: Vec<u8> = (0..BLOCK_SIZE * 4 + 7).map(|i| (i * 29) as u8).collect();
        let mut ct = vec![0u8; pt.len()];
        assert_eq!(exec(ALG_XTS, MODE_ENCRYPT, &key, &key2, &[], 0, &pt, &mut ct).code, CODE_OK);

        let mut out = Vec::new();
        let mut base = Request {
            alg: ALG_XTS,
            mode: MODE_ENCRYPT,
            key: &key,
            key2: &key2,
            iv: &[],
            ad: &[],
            tag: &[],
            info: &[],
            salt: &[],
            iterations: 0,
            out_len: 0,
            sector: 0,
            sector_size: 0,
            offset: 0,
            src: Source::Mem(&[]),
            dst: Sink::Writer(&mut out),
            out_tag: None,
            out_len_ptr: None,
        };
        let (code, ctx) = begin(&mut base);
        assert_eq!(code, CODE_OK);
        let mut ctx = ctx.unwrap();
        struct OneByte<'a>(&'a [u8], usize);
        impl Read for OneByte<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.1 >= self.0.len() || buf.is_empty() {
                    return Ok(0);
                }
                buf[0] = self.0[self.1];
                self.1 += 1;
                Ok(1)
            }
        }
        let mut reader = OneByte(&pt, 0);
        assert_eq!(ctx.update(Source::Reader(&mut reader)).code, CODE_OK);
        assert_eq!(ctx.finish().code, CODE_OK);
        drop(base);
        assert_eq!(out, ct);

        // 分多段喂入，覆盖 hold 补齐一块后继续处理的分支
        let mut out2 = Vec::new();
        {
            let mut base2 = Request {
                alg: ALG_XTS,
                mode: MODE_ENCRYPT,
                key: &key,
                key2: &key2,
                iv: &[],
                ad: &[],
                tag: &[],
                info: &[],
                salt: &[],
                iterations: 0,
                out_len: 0,
                sector: 0,
                sector_size: 0,
                offset: 0,
                src: Source::Mem(&[]),
                dst: Sink::Writer(&mut out2),
                out_tag: None,
                out_len_ptr: None,
            };
            let (code, ctx) = begin(&mut base2);
            assert_eq!(code, CODE_OK);
            let mut ctx = ctx.unwrap();
            assert_eq!(ctx.update(Source::Mem(&pt[..100])).code, CODE_OK);
            assert_eq!(ctx.update(Source::Mem(&pt[100..120])).code, CODE_OK);
            assert_eq!(ctx.update(Source::Mem(&pt[120..])).code, CODE_OK);
            assert_eq!(ctx.finish().code, CODE_OK);
        }
        assert_eq!(out2, ct);
    }

    #[test]
    fn aead_roundtrip() {
        let key = [7u8; KEY_SIZE];
        let nonce = [8u8; NONCE_SIZE];
        let pt = b"secret message";
        let aad = b"header";
        let mut out = vec![0u8; pt.len() + GCM_TAG_SIZE];
        let mut req = Request {
            alg: ALG_AEAD,
            mode: MODE_SEAL,
            key: &key,
            key2: &[],
            iv: &nonce,
            ad: aad,
            tag: &[],
            info: &[],
            salt: &[],
            iterations: 0,
            out_len: 0,
            sector: 0,
            sector_size: 0,
            offset: 0,
            src: Source::Mem(pt),
            dst: Sink::Mem(&mut out),
            out_tag: None,
            out_len_ptr: None,
        };
        assert_eq!(execute(&mut req).code, CODE_OK);
        drop(req);

        let mut dt = vec![0u8; pt.len()];
        let mut req = Request {
            alg: ALG_AEAD,
            mode: MODE_OPEN,
            key: &key,
            key2: &[],
            iv: &nonce,
            ad: aad,
            tag: &[],
            info: &[],
            salt: &[],
            iterations: 0,
            out_len: 0,
            sector: 0,
            sector_size: 0,
            offset: 0,
            src: Source::Mem(&out),
            dst: Sink::Mem(&mut dt),
            out_tag: None,
            out_len_ptr: None,
        };
        assert_eq!(execute(&mut req).code, CODE_OK);
        assert_eq!(dt, pt);
    }

    #[test]
    fn hash_stable() {
        let mut out1 = [0u8; 32];
        exec(ALG_HASH, MODE_DEFAULT, &[], &[], &[], 0, b"", &mut out1);
        let mut out2 = [0u8; 32];
        exec(ALG_HASH, MODE_DEFAULT, &[], &[], &[], 0, b"", &mut out2);
        assert_eq!(out1, out2);
    }
}
