// 平台化安全清零的能力探测，必须放在任何标准库头文件之前：
// macOS 先请求 C11 附录 K，<string.h> 才会暴露 memset_s
#if defined(__APPLE__) && !defined(__STDC_WANT_LIB_EXT1__)
#define __STDC_WANT_LIB_EXT1__ 1
#endif
// glibc 在 -std=c++17（__STRICT_ANSI__）下默认关掉 _DEFAULT_SOURCE，补开后才有 explicit_bzero 声明
#if defined(__linux__) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE 1
#endif
// explicit_bzero 在 glibc 2.25 起提供，BSD 系原生提供
#if (defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 25))) || \
    defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__) || defined(__DragonFly__)
#define BASTION_HAVE_EXPLICIT_BZERO 1
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>    // SecureZeroMemory
#endif

#include "Bastion.h"
#include "Bastion_internal.h"

// 8 链白化字映射的 AVX2 版本只在 x86 且开启 AVX2 编译时启用
#if defined(__AVX2__) && (defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define BASTION_HASH_AVX2 1
#else
#define BASTION_HASH_AVX2 0
#endif

#include <cstring>
#include <memory>
#include <mutex>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>
#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <new>

namespace {

// GF(2^8) 用的不可约多项式 0x12D
constexpr uint8_t GF8_POLY = 0x2D;

// 每个 S 盒异或的 delta 值，0-3 号盒各一个
const uint8_t SBOX_DELTAS[4] = {0x00, 0x5A, 0xB4, 0x2D};

// 预移位好的 S 盒表，查表直接拿结果，省得每次移位
uint32_t sbox0T0[256], sbox1T8[256], sbox2T16[256], sbox3T24[256];

// 16 轮轮常数、每轮 8 个 uint32 定义见 Bastion_internal.h（inline constexpr，供标量与 SIMD 共用）

// 统一用右旋，加密方向全用这个
inline uint32_t rotr32(uint32_t x, int r) {
    return (x >> r) | (x << (32 - r));
}

// 左旋是右旋的逆，解密时才用到
inline uint32_t rotl32(uint32_t x, int r) {
    return (x << r) | (x >> (32 - r));
}

// MurmurHash3 finalizer 改的，给常数掺非线性
inline uint32_t xmxFinalize(uint32_t x) {
    x ^= x >> 16;
    x *= 0x45d9f3b;
    x ^= x >> 16;
    x *= 0x45d9f3b;
    x ^= x >> 16;
    return x;
}

// GF(2^8) 乘法，多项式 0x12D
uint8_t gf8Mul(uint8_t a, uint8_t b) {
    uint8_t result = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) result ^= a;
        uint8_t carry = a & 0x80;
        a <<= 1;
        if (carry) a ^= GF8_POLY;
        b >>= 1;
    }
    return result;
}

// GF(2^8) 求逆，费马小定理硬算，0 的逆特殊处理
uint8_t gf8Inv(uint8_t a) {
    if (a == 0) return 0;
    uint8_t result = 1;
    uint8_t base = a;
    // a^254 = a^-1，因为 a^255 = 1
    for (int exp = 254; exp > 0; exp >>= 1) {
        if (exp & 1) result = gf8Mul(result, base);
        base = gf8Mul(base, base);
    }
    return result;
}

// Bastion 自己的仿射变换，不是 AES 那种循环矩阵
uint8_t affineBastion(uint8_t x) {
    int b0 = (x >> 0) & 1, b1 = (x >> 1) & 1, b2 = (x >> 2) & 1, b3 = (x >> 3) & 1;
    int b4 = (x >> 4) & 1, b5 = (x >> 5) & 1, b6 = (x >> 6) & 1, b7 = (x >> 7) & 1;

    int y0 = b7 ^ b5 ^ b4 ^ b3 ^ b1 ^ 1;
    int y1 = b7 ^ b6 ^ b4 ^ b3 ^ b2;
    int y2 = b6 ^ b5 ^ b3 ^ b2 ^ b1 ^ 1;
    int y3 = b5 ^ b4 ^ b2 ^ b1 ^ b0 ^ 1;
    int y4 = b7 ^ b4 ^ b3 ^ b1 ^ b0;
    int y5 = b7 ^ b6 ^ b3 ^ b2 ^ b0 ^ 1;
    int y6 = b6 ^ b5 ^ b2 ^ b1 ^ b0;
    int y7 = b7 ^ b5 ^ b4 ^ b0 ^ 1;

    return (uint8_t)((y0 & 1) | ((y1 & 1) << 1) | ((y2 & 1) << 2) | ((y3 & 1) << 3) |
                     ((y4 & 1) << 4) | ((y5 & 1) << 5) | ((y6 & 1) << 6) | ((y7 & 1) << 7));
}

// 基础 S 盒 = 仿射变换(求逆(x))
void genSbox(uint8_t out[256]) {
    for (int i = 0; i < 256; i++) {
        out[i] = affineBastion(gf8Inv((uint8_t)i));
    }
}

// 用 4 个 S 盒替换一个 uint32 的 4 个字节，密钥扩展用的
inline uint32_t sboxWordApply32(uint32_t v) {
    return sbox3T24[(uint8_t)(v >> 24)] |
           sbox2T16[(uint8_t)(v >> 16)] |
           sbox1T8[(uint8_t)(v >> 8)] |
           sbox0T0[(uint8_t)v];
}

// 库加载时跑一次，初始化 S 盒（轮常数已改为编译期固定表 kRoundConstants）
struct Initializer {
    Initializer() {
        uint8_t base[256];
        genSbox(base);

        // 4 个 S 盒分别异或不同的 delta
        uint8_t sboxes[4][256];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 256; j++) {
                sboxes[i][j] = base[j] ^ SBOX_DELTAS[i];
            }
        }

        // 预先移位，查表一步到位
        for (int i = 0; i < 256; i++) {
            sbox0T0[i]  = (uint32_t)sboxes[0][i];
            sbox1T8[i]  = (uint32_t)sboxes[1][i] << 8;
            sbox2T16[i] = (uint32_t)sboxes[2][i] << 16;
            sbox3T24[i] = (uint32_t)sboxes[3][i] << 24;
        }
    }
};
static Initializer g_init;

// 密钥扩展，从 8 个密钥字展开轮密钥，分组密码与哈希压缩共用
static void expandKeyWords(BlockCipher* c, const uint32_t m[8]) {
    // 轮数超出轮密钥容量时 totalWords 会超出 w 与 roundKeys，先把轮数夹到固定范围
    int rounds = c->rounds;
    if (rounds < 1) rounds = 1;
    if (rounds > DEFAULT_ROUNDS) rounds = DEFAULT_ROUNDS;
    c->rounds = rounds;

    int totalWords = (rounds + 2) * 8;  // 144 个 uint32
    // 先在独立的 uint32 数组里展开，再按字节拷进轮密钥
    // 轮密钥按 uint64 读取，跨类型写同一块内存容易触发严格别名问题
    uint32_t w[MAX_ROUND_KEYS * 2];

    for (int i = 0; i < 8; i++) {
        w[i] = m[i];
    }

    for (int i = 8; i < totalWords; i++) {
        uint32_t temp = w[i - 1];
        if (i % 8 == 0) {
            temp = rotl32(temp, 8);
            temp = sboxWordApply32(temp);
        } else if (i % 4 == 0) {
            temp = sboxWordApply32(temp);
            temp = rotl32(temp, 16);
            temp += rotl32(temp, 7);
        } else {
            // 每步都掺 xmx，扩散更充分
            temp = xmxFinalize(temp);
        }
        w[i] = w[i - 8] ^ temp;
    }

    // 把圆周率派生的固定轮常数预合并进轮密钥，运行时少一次异或
    for (int r = 0; r < rounds; r++) {
        int base = (r + 1) * 8;  // 跳过输入白化 w[0..7]
        for (int k = 0; k < 8; k++) {
            w[base + k] ^= kRoundConstants[r][k];
        }
    }

    // uint64 数组当 uint32 用，小端平台布局一样
    std::memcpy(c->roundKeys, w, (size_t)totalWords * sizeof(uint32_t));
}

// 密钥扩展，从 32 字节密钥装载后展开
void expandKey(BlockCipher* c, const uint8_t* key) {
    uint32_t m[8];
    for (int i = 0; i < 8; i++) {
        m[i] = readU32LE(key + i * 4);
    }
    expandKeyWords(c, m);
}

// 16 轮加密全在寄存器里跑，不用访存
BASTION_FORCE_INLINE void encryptBlockInline(uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3,
                                      uint32_t& s4, uint32_t& s5, uint32_t& s6, uint32_t& s7,
                                      int rounds, const uint64_t* keys) {
    // 输入白化
    s0 ^= (uint32_t)keys[0]; s1 ^= (uint32_t)(keys[0] >> 32);
    s2 ^= (uint32_t)keys[1]; s3 ^= (uint32_t)(keys[1] >> 32);
    s4 ^= (uint32_t)keys[2]; s5 ^= (uint32_t)(keys[2] >> 32);
    s6 ^= (uint32_t)keys[3]; s7 ^= (uint32_t)(keys[3] >> 32);

    int ki = 4;
    for (int r = 0; r < rounds; r++) {
        // 偶数轮用 G_Mix，奇数轮用 H_Mix
        if ((r & 1) == 0) {
            // G_Mix：旋转+加法绑一起，消除单轮差分权重为 0 的路径
            s0 += rotr32(s2, GM_R5); s1 += rotr32(s3, GM_R5);
            s6 ^= s0; s7 ^= s1;
            s6 = rotr32(s6, GM_R1); s7 = rotr32(s7, GM_R1);
            s4 += rotr32(s6, GM_R6); s5 += rotr32(s7, GM_R6);
            s2 ^= s4; s3 ^= s5;
            s2 = rotr32(s2, GM_R2); s3 = rotr32(s3, GM_R2);
            // 折回 XOR，s4 反馈到 s0，不让数据只往一个方向流
            s0 ^= rotr32(s4, GM_R9); s1 ^= rotr32(s5, GM_R9);
            s0 += rotr32(s2, GM_R7); s1 += rotr32(s3, GM_R7);
            s6 ^= s0; s7 ^= s1;
            s6 = rotr32(s6, GM_R3); s7 = rotr32(s7, GM_R3);
            s4 += rotr32(s6, GM_R8); s5 += rotr32(s7, GM_R8);
            s2 ^= s4; s3 ^= s5;
            s2 = rotr32(s2, GM_R4); s3 = rotr32(s3, GM_R4);
        } else {
            // H_Mix 辅助扩散，结构和 G_Mix 一样，旋转量不同
            s0 += rotr32(s2, HM_R5); s1 += rotr32(s3, HM_R5);
            s6 ^= s0; s7 ^= s1;
            s6 = rotr32(s6, HM_R1); s7 = rotr32(s7, HM_R1);
            s4 += rotr32(s6, HM_R6); s5 += rotr32(s7, HM_R6);
            s2 ^= s4; s3 ^= s5;
            s2 = rotr32(s2, HM_R2); s3 = rotr32(s3, HM_R2);
            s0 ^= rotr32(s4, HM_R9); s1 ^= rotr32(s5, HM_R9);
            s0 += rotr32(s2, HM_R7); s1 += rotr32(s3, HM_R7);
            s6 ^= s0; s7 ^= s1;
            s6 = rotr32(s6, HM_R3); s7 = rotr32(s7, HM_R3);
            s4 += rotr32(s6, HM_R8); s5 += rotr32(s7, HM_R8);
            s2 ^= s4; s3 ^= s5;
            s2 = rotr32(s2, HM_R4); s3 = rotr32(s3, HM_R4);
        }

        // ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
        { uint32_t t = s0; s0 = s2; s2 = s7; s7 = s1; s1 = s5; s5 = s4; s4 = s3; s3 = s6; s6 = t; }

        // AddRoundKey，圆周率派生的固定轮常数已在密钥扩展时预合并，不用再查表
        s0 ^= (uint32_t)keys[ki]; s1 ^= (uint32_t)(keys[ki] >> 32);
        s2 ^= (uint32_t)keys[ki + 1]; s3 ^= (uint32_t)(keys[ki + 1] >> 32);
        s4 ^= (uint32_t)keys[ki + 2]; s5 ^= (uint32_t)(keys[ki + 2] >> 32);
        s6 ^= (uint32_t)keys[ki + 3]; s7 ^= (uint32_t)(keys[ki + 3] >> 32);
        ki += 4;
    }

    // 输出白化
    s0 ^= (uint32_t)keys[ki]; s1 ^= (uint32_t)(keys[ki] >> 32);
    s2 ^= (uint32_t)keys[ki + 1]; s3 ^= (uint32_t)(keys[ki + 1] >> 32);
    s4 ^= (uint32_t)keys[ki + 2]; s5 ^= (uint32_t)(keys[ki + 2] >> 32);
    s6 ^= (uint32_t)keys[ki + 3]; s7 ^= (uint32_t)(keys[ki + 3] >> 32);
}

// 16 轮解密，加密的逆过程
BASTION_FORCE_INLINE void decryptBlockInline(uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3,
                                      uint32_t& s4, uint32_t& s5, uint32_t& s6, uint32_t& s7,
                                      int rounds, const uint64_t* keys) {
    // 先解除输出白化
    int ki = 4 + rounds * 4;
    s0 ^= (uint32_t)keys[ki]; s1 ^= (uint32_t)(keys[ki] >> 32);
    s2 ^= (uint32_t)keys[ki + 1]; s3 ^= (uint32_t)(keys[ki + 1] >> 32);
    s4 ^= (uint32_t)keys[ki + 2]; s5 ^= (uint32_t)(keys[ki + 2] >> 32);
    s6 ^= (uint32_t)keys[ki + 3]; s7 ^= (uint32_t)(keys[ki + 3] >> 32);

    for (int r = rounds - 1; r >= 0; r--) {
        ki = 4 + r * 4;
        // 逆 AddRoundKey
        s0 ^= (uint32_t)keys[ki]; s1 ^= (uint32_t)(keys[ki] >> 32);
        s2 ^= (uint32_t)keys[ki + 1]; s3 ^= (uint32_t)(keys[ki + 1] >> 32);
        s4 ^= (uint32_t)keys[ki + 2]; s5 ^= (uint32_t)(keys[ki + 2] >> 32);
        s6 ^= (uint32_t)keys[ki + 3]; s7 ^= (uint32_t)(keys[ki + 3] >> 32);

        // 逆 ShiftRows：8-循环置换的逆
        { uint32_t t = s0; s0 = s6; s6 = s3; s3 = s4; s4 = s5; s5 = s1; s1 = s7; s7 = s2; s2 = t; }

        // 逆 ColumnMix
        if ((r & 1) == 0) {
            // 逆 G_Mix，倒着把每一步还原
            s2 = rotl32(s2, GM_R4) ^ s4; s3 = rotl32(s3, GM_R4) ^ s5;
            s4 -= rotr32(s6, GM_R8); s5 -= rotr32(s7, GM_R8);
            s6 = rotl32(s6, GM_R3) ^ s0; s7 = rotl32(s7, GM_R3) ^ s1;
            s0 -= rotr32(s2, GM_R7); s1 -= rotr32(s3, GM_R7);
            // 折回 XOR 自逆，再异或一次就回去了
            s0 ^= rotr32(s4, GM_R9); s1 ^= rotr32(s5, GM_R9);
            s2 = rotl32(s2, GM_R2) ^ s4; s3 = rotl32(s3, GM_R2) ^ s5;
            s4 -= rotr32(s6, GM_R6); s5 -= rotr32(s7, GM_R6);
            s6 = rotl32(s6, GM_R1) ^ s0; s7 = rotl32(s7, GM_R1) ^ s1;
            s0 -= rotr32(s2, GM_R5); s1 -= rotr32(s3, GM_R5);
        } else {
            // 逆 H_Mix
            s2 = rotl32(s2, HM_R4) ^ s4; s3 = rotl32(s3, HM_R4) ^ s5;
            s4 -= rotr32(s6, HM_R8); s5 -= rotr32(s7, HM_R8);
            s6 = rotl32(s6, HM_R3) ^ s0; s7 = rotl32(s7, HM_R3) ^ s1;
            s0 -= rotr32(s2, HM_R7); s1 -= rotr32(s3, HM_R7);
            s0 ^= rotr32(s4, HM_R9); s1 ^= rotr32(s5, HM_R9);
            s2 = rotl32(s2, HM_R2) ^ s4; s3 = rotl32(s3, HM_R2) ^ s5;
            s4 -= rotr32(s6, HM_R6); s5 -= rotr32(s7, HM_R6);
            s6 = rotl32(s6, HM_R1) ^ s0; s7 = rotl32(s7, HM_R1) ^ s1;
            s0 -= rotr32(s2, HM_R5); s1 -= rotr32(s3, HM_R5);
        }
    }

    // 解除输入白化
    s0 ^= (uint32_t)keys[0]; s1 ^= (uint32_t)(keys[0] >> 32);
    s2 ^= (uint32_t)keys[1]; s3 ^= (uint32_t)(keys[1] >> 32);
    s4 ^= (uint32_t)keys[2]; s5 ^= (uint32_t)(keys[2] >> 32);
    s6 ^= (uint32_t)keys[3]; s7 ^= (uint32_t)(keys[3] >> 32);
}

// 哈希函数

// 树形哈希：1 KiB chunk 内部顺序压缩，chunk 间 8 链 SIMD 并行，最后二叉树合并
constexpr int HASH_GROUP_CHUNKS = 8;
constexpr int HASH_GROUP_SIZE = HASH_CHUNK_SIZE * HASH_GROUP_CHUNKS;
constexpr int HASH_TREE_MAX_DEPTH = 64;

// 三个域分离 IV：基础 IV 分别异或 chunk/parent/root 固定常数
const uint32_t HASH_IV_CHUNK[8] = {
    0xF43E9FDE, 0xC42DD290, 0xCFF23312, 0xF9A23D0E,
    0x4A8967EC, 0x579B45DD, 0x9A6813C0, 0x9952632C,
};
const uint32_t HASH_IV_PARENT[8] = {
    0x4E368CEF, 0x3EC4A656, 0x2F77795C, 0xA63F867E,
    0xF5076A5D, 0xB29A595C, 0x17AD2333, 0xB7AEA190,
};
const uint32_t HASH_IV_ROOT[8] = {
    0x2F21C781, 0x83B7BDF2, 0x823A95BD, 0x91A6F956,
    0x91A27BC8, 0x52793851, 0x20070C1E, 0xEEA7C40E,
};

struct HashNode {
    uint32_t cv[8];
    uint64_t start;
    uint64_t count;
};

struct Hash {
    uint8_t buf[HASH_GROUP_SIZE];
    int bufLen;
    uint64_t totalBytes;
    uint64_t chunkIndex;
    HashNode stack[HASH_TREE_MAX_DEPTH];
    int stackLen;
};

void hashInit(Hash* h) {
    h->bufLen = 0;
    h->totalBytes = 0;
    h->chunkIndex = 0;
    h->stackLen = 0;
}

static void hashCvToBytes(const uint32_t cv[8], uint8_t out[32], int off = 0) {
    for (int i = 0; i < 8; i++) writeU32LE(out + off + i * 4, cv[i]);
}

// 一个 chunk 的链值：chunk 索引和字节长度异或进 chunk IV，数据按 64 字节块顺序压缩
// 尾块补零
static void hashChunkCV(const uint8_t* data, int len, uint64_t index, uint32_t out[8]) {
    uint32_t st[8];
    std::memcpy(st, HASH_IV_CHUNK, sizeof(st));
    st[0] ^= (uint32_t)index;
    st[1] ^= (uint32_t)(index >> 32);
    st[2] ^= (uint32_t)len;
    st[3] ^= (uint32_t)((uint64_t)len >> 32);

    if (len == 0) {
        uint8_t zero[64] = {0};
        arxCompress(st, zero, true);
        std::memcpy(out, st, sizeof(st));
        return;
    }

    const int blocks = (len + 63) / 64;
    for (int b = 0; b < blocks; b++) {
        const int off = b * 64;
        const bool last = (b + 1 == blocks);
        if (off + 64 <= len) {
            arxCompress(st, data + off, last);
        } else {
            // 尾块不足 64 字节的部分补零，真实长度已绑进 chunk IV
            uint8_t tail[64] = {0};
            std::memcpy(tail, data + off, len - off);
            arxCompress(st, tail, last);
        }
    }
    std::memcpy(out, st, sizeof(st));
}

// 4 个完整 chunk 并行算链值：每轮 4 条链共用一套 G/H Mix，轮密钥按链各自加载
static void hashChunkCV4x(const uint8_t* data, uint64_t firstIndex, uint32_t cvs[4][8]) {
    uint32_t stT[8][4];
    for (int i = 0; i < 8; i++) {
        for (int lane = 0; lane < 4; lane++) stT[i][lane] = HASH_IV_CHUNK[i];
    }
    // chunk 索引和长度异或进各自链的 chunk IV
    for (int lane = 0; lane < 4; lane++) {
        uint64_t index = firstIndex + (uint64_t)lane;
        stT[0][lane] ^= (uint32_t)index;
        stT[1][lane] ^= (uint32_t)(index >> 32);
        stT[2][lane] ^= (uint32_t)HASH_CHUNK_SIZE;
    }

// 下一块白化字提前算，与当前块压缩错开；双缓冲用指针互换免去复制
    const uint8_t* blk[4];
    uint32_t wLoA[8][4], wHiA[8][4], wLoB[8][4], wHiB[8][4];
    uint32_t (*wLo)[4] = wLoA;
    uint32_t (*wHi)[4] = wHiA;
    uint32_t (*wNextLo)[4] = wLoB;
    uint32_t (*wNextHi)[4] = wHiB;
    for (int lane = 0; lane < 4; lane++) {
        blk[lane] = data + lane * HASH_CHUNK_SIZE;
    }
    hashKeyMap4x(blk, 0, wLo);
    hashKeyMap4x(blk, 32, wHi);

    for (int b = 0; b < HASH_CHUNK_SIZE / 64; b++) {
        const bool last = (b == HASH_CHUNK_SIZE / 64 - 1);
        if (!last) {
            for (int lane = 0; lane < 4; lane++) {
                blk[lane] = data + lane * HASH_CHUNK_SIZE + (b + 1) * 64;
            }
            hashKeyMap4x(blk, 0, wNextLo);
            hashKeyMap4x(blk, 32, wNextHi);
        }
        arxCompress4xWithW(stT, wLo, wHi, last);
        if (!last) {
            uint32_t (*tmpLo)[4] = wLo;
            uint32_t (*tmpHi)[4] = wHi;
            wLo = wNextLo; wHi = wNextHi;
            wNextLo = tmpLo; wNextHi = tmpHi;
        }
    }

    for (int lane = 0; lane < 4; lane++) {
        for (int i = 0; i < 8; i++) cvs[lane][i] = stT[i][lane];
    }
}

// hashChunkCV8x 8 个完整 chunk 并行算链值：AVX2 走 8 链压缩，其余平台按两个 4 链半区或标量
// data 覆盖连续 8 个 chunk（8 KiB）
static void hashChunkCV8x(uint32_t cvs[8][8], const uint8_t* data, uint64_t firstIndex) {
    // 状态按 [字][链] 布局，chunk 索引和长度异或进各自链的 chunk IV
    uint32_t stW[8][8];
    for (int i = 0; i < 8; i++) {
        for (int lane = 0; lane < 8; lane++) stW[i][lane] = HASH_IV_CHUNK[i];
    }
    for (int lane = 0; lane < 8; lane++) {
        uint64_t index = firstIndex + (uint64_t)lane;
        stW[0][lane] ^= (uint32_t)index;
        stW[1][lane] ^= (uint32_t)(index >> 32);
        stW[2][lane] ^= (uint32_t)HASH_CHUNK_SIZE;
    }

    if (arxCompress8xAvx2(cvs, stW, data)) return;

    // 无 AVX2：两个 4 链半区
    uint32_t half[4][8];
    hashChunkCV4x(data, firstIndex, half);
    std::memcpy(&cvs[0][0], &half[0][0], sizeof(half));
    hashChunkCV4x(data + 4 * HASH_CHUNK_SIZE, firstIndex + 4, half);
    std::memcpy(&cvs[4][0], &half[0][0], sizeof(half));
}

// 父节点：左右链值拼成 64 字节块做域分离压缩，子树起点/块数异或进 parent IV
static void hashParentCV(const uint32_t left[8], const uint32_t right[8],
                         uint64_t start, uint64_t count, uint32_t out[8]) {
    uint32_t st[8];
    std::memcpy(st, HASH_IV_PARENT, sizeof(st));
    st[0] ^= (uint32_t)start;
    st[1] ^= (uint32_t)(start >> 32);
    st[2] ^= (uint32_t)count;
    st[3] ^= (uint32_t)(count >> 32);

    uint8_t block[64];
    hashCvToBytes(left, block, 0);
    hashCvToBytes(right, block, 32);

    arxCompress(st, block, true);
    std::memcpy(out, st, sizeof(st));
}

// 4 对父节点批量合并：每对的左右链值拼成一个 64 字节块，4 条链同拍压缩
static void hashParentCV4x(uint32_t out[4][8], const uint32_t lefts[4][8], const uint32_t rights[4][8],
                           uint64_t firstStart, uint64_t count) {
    uint32_t stT[8][4];
    for (int i = 0; i < 4; i++) {
        uint64_t start = firstStart + (uint64_t)(2 * i);
        for (int j = 0; j < 8; j++) stT[j][i] = HASH_IV_PARENT[j];
        stT[0][i] ^= (uint32_t)start;
        stT[1][i] ^= (uint32_t)(start >> 32);
        stT[2][i] ^= (uint32_t)count;
        stT[3][i] ^= (uint32_t)(count >> 32);
    }

    uint8_t blocks[4][64];
    for (int i = 0; i < 4; i++) {
        hashCvToBytes(lefts[i], blocks[i], 0);
        hashCvToBytes(rights[i], blocks[i], 32);
    }

    const uint8_t* bp[4] = { blocks[0], blocks[1], blocks[2], blocks[3] };
    arxCompress4x(stT, bp, true);

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) out[i][j] = stT[j][i];
    }
}

// 压入一个 chunk 链值，凑满同高度的两棵子树就合并
static void hashPushCV(Hash* h, const uint32_t cv[8], uint64_t start) {
    HashNode node;
    std::memcpy(node.cv, cv, sizeof(node.cv));
    node.start = start;
    node.count = 1;
    h->stack[h->stackLen++] = node;

    while (h->stackLen >= 2) {
        HashNode& right = h->stack[h->stackLen - 1];
        HashNode& left = h->stack[h->stackLen - 2];
        if (left.count != right.count) break;

        uint32_t parent[8];
        hashParentCV(left.cv, right.cv, left.start, left.count + right.count, parent);
        std::memcpy(left.cv, parent, sizeof(parent));
        left.count += right.count;
        h->stackLen--;
    }
}

// 从栈顶向右折叠成根，再做根域分离（chunk 总数和总字节数异或进 root IV）
static void hashTreeRoot(Hash* h, uint8_t out[32]) {
    HashNode root = h->stack[--h->stackLen];
    while (h->stackLen > 0) {
        HashNode left = h->stack[--h->stackLen];
        uint32_t parent[8];
        hashParentCV(left.cv, root.cv, left.start, left.count + root.count, parent);
        std::memcpy(root.cv, parent, sizeof(parent));
        root.count += left.count;
        root.start = left.start;
    }

    uint32_t st[8];
    std::memcpy(st, HASH_IV_ROOT, sizeof(st));
    st[0] ^= (uint32_t)h->chunkIndex;
    st[1] ^= (uint32_t)(h->chunkIndex >> 32);
    st[2] ^= (uint32_t)h->totalBytes;
    st[3] ^= (uint32_t)(h->totalBytes >> 32);

    // 根块 = 根链值 32 字节 + 32 字节零；零半的白化字是固定常量
    uint8_t rootCv[64] = {0};
    hashCvToBytes(root.cv, rootCv, 0);
    arxCompress(st, rootCv, true);
    hashCvToBytes(st, out, 0);
}

// hashPushNode 压入一个已完成子树节点，凑满同高度的两棵子树就合并
static void hashPushNode(Hash* h, const HashNode& node) {
    h->stack[h->stackLen++] = node;

    while (h->stackLen >= 2) {
        HashNode& right = h->stack[h->stackLen - 1];
        HashNode& left = h->stack[h->stackLen - 2];
        if (left.count != right.count) break;

        uint32_t parent[8];
        hashParentCV(left.cv, right.cv, left.start, left.count + right.count, parent);
        std::memcpy(left.cv, parent, sizeof(parent));
        left.count += right.count;
        h->stackLen--;
    }
}

// hashPushGroupCVs 在下方定义，hashAbsorbSlice 先用到
static void hashPushGroupCVs(Hash* h, const uint32_t cvs[8][8]);

// hashAbsorbSlice 吸收一组 8 个完整 chunk：栈顶子树块数足够时组内批量配对合并，否则逐 chunk 压栈
static void hashAbsorbSlice(Hash* h, const uint8_t* data) {
    uint32_t cvs[8][8];
    hashChunkCV8x(cvs, data, h->chunkIndex);
    hashPushGroupCVs(h, cvs);
    h->chunkIndex += HASH_GROUP_CHUNKS;
}

// hashPushGroupCVs 压入一组链值：栈顶子树块数足够时组内批量合并成父节点，否则退回逐 chunk 压栈保持树形状一致
static void hashPushGroupCVs(Hash* h, const uint32_t cvs[8][8]) {
    uint64_t firstStart = h->chunkIndex;
    if (h->stackLen > 0 && h->stack[h->stackLen - 1].count < (uint64_t)HASH_GROUP_CHUNKS) {
        for (int lane = 0; lane < 8; lane++) {
            hashPushCV(h, cvs[lane], firstStart + (uint64_t)lane);
        }
        return;
    }

    uint32_t lefts[4][8], rights[4][8];
    for (int i = 0; i < 4; i++) {
        std::memcpy(lefts[i], cvs[2 * i], sizeof(lefts[i]));
        std::memcpy(rights[i], cvs[2 * i + 1], sizeof(rights[i]));
    }
    uint32_t parents[4][8];
    hashParentCV4x(parents, lefts, rights, firstStart, 2);
    for (int i = 0; i < 4; i++) {
        HashNode node;
        std::memcpy(node.cv, parents[i], sizeof(node.cv));
        node.start = firstStart + (uint64_t)(2 * i);
        node.count = 2;
        hashPushNode(h, node);
    }
}

// hashPushGroupCVs4 压入 4 个链值：栈顶子树块数不小于 4 时 2 对批量合并，否则逐 chunk 压栈
static void hashPushGroupCVs4(Hash* h, const uint32_t cvs[4][8]) {
    uint64_t firstStart = h->chunkIndex;
    if (h->stackLen > 0 && h->stack[h->stackLen - 1].count < 4) {
        for (int lane = 0; lane < 4; lane++) {
            hashPushCV(h, cvs[lane], firstStart + (uint64_t)lane);
        }
        return;
    }

    uint32_t lefts[4][8], rights[4][8];
    for (int i = 0; i < 4; i++) {
        std::memcpy(lefts[i], cvs[i & 1 ? 2 : 0], sizeof(lefts[i]));
        std::memcpy(rights[i], cvs[i & 1 ? 3 : 1], sizeof(rights[i]));
    }
    uint32_t parents[4][8];
    hashParentCV4x(parents, lefts, rights, firstStart, 2);
    for (int i = 0; i < 2; i++) {
        HashNode node;
        std::memcpy(node.cv, parents[i], sizeof(node.cv));
        node.start = firstStart + (uint64_t)(2 * i);
        node.count = 2;
        hashPushNode(h, node);
    }
}

// 并行批次达到这么多组（4KiB）才值得跨线程分发，小批次同步开销超过收益
constexpr int HASH_MIN_GROUPS_FOR_PARALLEL = 16;

// 并行吸收多组哈希数据，实现在 ParallelPool 之后（要用线程池）
static void hashAbsorbGroupsParallel(Hash* h, const std::vector<const uint8_t*>& groups);

void hashWrite(Hash* h, const uint8_t* data, int len) {
    // 负数长度在下面会变成负的拷贝量，memcpy 收到巨大 size_t 直接踩内存，先挡掉
    if (len <= 0) return;
    h->totalBytes += (uint64_t)len;

    // 缓冲区有残留先补成一组；拼满立即吸收，后面还要复用缓冲区装尾部零头
    if (h->bufLen > 0) {
        int space = HASH_GROUP_SIZE - h->bufLen;
        int take = len < space ? len : space;
        std::memcpy(h->buf + h->bufLen, data, take);
        h->bufLen += take;
        data += take;
        len -= take;
        if (h->bufLen == HASH_GROUP_SIZE) {
            hashAbsorbSlice(h, h->buf);
            h->bufLen = 0;
        }
    }

    // 对齐部分逐组直接引用 data 攒批，攒够并行门槛一次性跨线程分发；
    std::vector<const uint8_t*> groups;
    while (len >= HASH_GROUP_SIZE) {
        groups.push_back(data);
        data += HASH_GROUP_SIZE;
        len -= HASH_GROUP_SIZE;

        // 单次 write 攒组上限：超过就先吸收，防止大块输入时组列表无限涨
        if ((int)groups.size() >= HASH_MIN_GROUPS_FOR_PARALLEL * HASH_GROUP_CHUNKS) {
            hashAbsorbGroupsParallel(h, groups);
            groups.clear();
        }
    }

    // 尾部零头进缓冲区；输入耗尽且缓冲区有残留时保持原样不动
    if (len > 0) {
        std::memcpy(h->buf, data, len);
        h->bufLen = len;
    }

    if ((int)groups.size() >= HASH_MIN_GROUPS_FOR_PARALLEL) {
        hashAbsorbGroupsParallel(h, groups);
    } else {
        for (const uint8_t* group : groups) {
            hashAbsorbSlice(h, group);
        }
    }
}

// 算最终摘要：处理缓冲区剩余 chunk，折叠树，输出 32 字节
void hashSum(const Hash* input, uint8_t out[32]) {
    // 只复制在用的部分：整块拷贝会把 buf 尾部和 stack 空槽里没写过的字节一起读出来
    Hash h;
    h.bufLen = input->bufLen;
    h.totalBytes = input->totalBytes;
    h.chunkIndex = input->chunkIndex;
    h.stackLen = input->stackLen;
    if (h.bufLen > 0) {
        std::memcpy(h.buf, input->buf, (size_t)h.bufLen);
    }
    if (h.stackLen > 0) {
        std::memcpy(h.stack, input->stack, (size_t)h.stackLen * sizeof(HashNode));
    }

// 缓冲区里的完整 chunk 每 4 个一批并行算链值（余 1-3 个串行）
    int off = 0;
    while (h.bufLen - off >= 4 * HASH_CHUNK_SIZE) {
        uint32_t cvs[4][8];
        hashChunkCV4x(h.buf + off, h.chunkIndex, cvs);
        hashPushGroupCVs4(&h, cvs);
        h.chunkIndex += 4;
        off += 4 * HASH_CHUNK_SIZE;
    }

    while (h.bufLen - off >= HASH_CHUNK_SIZE) {
        uint32_t cv[8];
        hashChunkCV(h.buf + off, HASH_CHUNK_SIZE, h.chunkIndex, cv);
        hashPushCV(&h, cv, h.chunkIndex);
        h.chunkIndex++;
        off += HASH_CHUNK_SIZE;
    }

    if (off < h.bufLen) {
        uint32_t cv[8];
        hashChunkCV(h.buf + off, h.bufLen - off, h.chunkIndex, cv);
        hashPushCV(&h, cv, h.chunkIndex);
        h.chunkIndex++;
    } else if (h.chunkIndex == 0) {
        // 空输入也占一个长度 0 的 chunk
        uint32_t cv[8];
        hashChunkCV(nullptr, 0, 0, cv);
        hashPushCV(&h, cv, 0);
        h.chunkIndex = 1;
    }

    hashTreeRoot(&h, out);
}

// HMAC

// int64 长度分块写入，单笔数据超过 int 范围时按 1GB 分块喂给 hashWrite
void hashWrite64(Hash* h, const uint8_t* data, int64_t len) {
    while (len > 0) {
        int chunk = (len > 0x40000000) ? 0x40000000 : (int)len;
        hashWrite(h, data, chunk);
        data += chunk;
        len -= chunk;
    }
}

// HMAC 密钥规范化：超过压缩块长先哈希，再右侧补零到 64 字节
static void hmacLoadKey(const uint8_t* key, int keyLen, uint8_t k[HASH_BLOCK_SIZE]) {
    if (keyLen > HASH_BLOCK_SIZE) {
        Hash kh;
        hashInit(&kh);
        hashWrite(&kh, key, keyLen);
        hashSum(&kh, k);
    } else if (keyLen > 0) {
        std::memcpy(k, key, keyLen);
    }
}

// 标准 RFC 2104 HMAC：inner 先压 (K⊕ipad) 整块再压消息，outer 先压 (K⊕opad) 整块再压 inner 摘要
void hmacCompute(const uint8_t* key, int keyLen, const uint8_t* data, int64_t dataLen, uint8_t out[32]) {
    uint8_t k[HASH_BLOCK_SIZE] = {0};
    hmacLoadKey(key, keyLen, k);

    uint8_t ipad[HASH_BLOCK_SIZE], opad[HASH_BLOCK_SIZE];
    for (int i = 0; i < HASH_BLOCK_SIZE; i++) {
        ipad[i] = k[i] ^ 0x36;
        opad[i] = k[i] ^ 0x5C;
    }

    // inner: H((K⊕ipad) || data)，ipad 块作为第一条消息进压缩函数
    Hash innerH;
    hashInit(&innerH);
    hashWrite(&innerH, ipad, HASH_BLOCK_SIZE);
    hashWrite64(&innerH, data, dataLen);
    uint8_t innerHash[32];
    hashSum(&innerH, innerHash);

    // outer: H((K⊕opad) || innerHash)，opad 块作为第一条消息进压缩函数
    Hash outerH;
    hashInit(&outerH);
    hashWrite(&outerH, opad, HASH_BLOCK_SIZE);
    hashWrite(&outerH, innerHash, 32);
    hashSum(&outerH, out);
}


// HMAC 增量更新上下文，省得拼接大缓冲
struct HMACCtx {
    Hash inner;
    uint8_t opad[HASH_BLOCK_SIZE];
};

void hmacInit(HMACCtx* ctx, const uint8_t* key, int keyLen) {
    uint8_t k[HASH_BLOCK_SIZE] = {0};
    hmacLoadKey(key, keyLen, k);

    uint8_t ipad[HASH_BLOCK_SIZE];
    for (int i = 0; i < HASH_BLOCK_SIZE; i++) {
        ipad[i] = k[i] ^ 0x36;
        ctx->opad[i] = k[i] ^ 0x5C;
    }

    hashInit(&ctx->inner);
    hashWrite(&ctx->inner, ipad, HASH_BLOCK_SIZE);   // ipad 块作为第一条消息进压缩函数
}

inline void hmacWrite(HMACCtx* ctx, const uint8_t* data, int len) {
    hashWrite(&ctx->inner, data, len);
}

void hmacFinal(HMACCtx* ctx, uint8_t out[32]) {
    uint8_t innerHash[32];
    hashSum(&ctx->inner, innerHash);

    Hash outerH;
    hashInit(&outerH);
    hashWrite(&outerH, ctx->opad, HASH_BLOCK_SIZE);   // opad 块作为第一条消息进压缩函数
    hashWrite(&outerH, innerHash, 32);
    hashSum(&outerH, out);
}

// HKDF

// HKDF 提取: PRK = HMAC(salt, ikm)
void hkdfExtract(const uint8_t* ikm, int ikmLen, const uint8_t* salt, int saltLen, uint8_t prk[32]) {
    hmacCompute(salt, saltLen, ikm, ikmLen, prk);
}

// HKDF 扩展，输出指定长度
bool hkdfExpand(const uint8_t prk[32], const uint8_t* info, int infoLen, int length, uint8_t* out) {
    if (length <= 0 || length > 255 * 32) return false;
    // info 长度接近 int 上限时下面的 32 + infoLen + 1 会溢出成负数，提前拒绝
    if (infoLen < 0 || infoLen > (std::numeric_limits<int>::max)() - 33) return false;

    // 堆分配，避免 8KB 栈占用；按块对齐分配，最后一轮写 32 字节不会越界
    int numBlocks = (length + 31) / 32;
    std::unique_ptr<uint8_t[]> result(new uint8_t[numBlocks * 32]);
    uint8_t prev[32];
    int prevLen = 0;
    int offset = 0;
    uint8_t counter = 1;

    // innerBuf 要放 prev(32) + info + counter(1)，info 长度不定，动态分配防栈溢出
    int innerCap = 32 + infoLen + 1;
    std::unique_ptr<uint8_t[]> innerBuf(new uint8_t[innerCap]);

    while (offset < length) {
        // T(i) = HMAC(prk, T(i-1) || info || counter)，直接复用 hmacCompute
        int innerLen = 0;
        if (prevLen > 0) {
            std::memcpy(innerBuf.get(), prev, prevLen);
            innerLen = prevLen;
        }
        if (infoLen > 0) {
            std::memcpy(innerBuf.get() + innerLen, info, infoLen);
        }
        innerLen += infoLen;
        innerBuf[innerLen++] = counter;

        hmacCompute(prk, 32, innerBuf.get(), innerLen, prev);
        prevLen = 32;

        std::memcpy(result.get() + offset, prev, 32);
        offset += 32;
        counter++;
    }

    std::memcpy(out, result.get(), length);
    return true;
}

// CTR 模式

// 根据数据量算 worker 数量，从 GO bastion.go 移植
inline int getOptimalWorkerCount(int dataSize) {
    unsigned cpuCount = std::thread::hardware_concurrency();
    if (cpuCount == 0) cpuCount = 1;
    if (cpuCount <= 1) return 1;
    int blocks = dataSize / 32;
    if (blocks < (int)cpuCount * MIN_BLOCKS_PER_WORKER) {
        int w = blocks / MIN_BLOCKS_PER_WORKER;
        if (w < 1) w = 1;
        // 核心数多于上限时这里的 w 可能大于 MAX_WORKERS，夹回去，调用方按 worker 数索引固定长度数组才不会越界
        if (w > MAX_WORKERS) w = MAX_WORKERS;
        return w;
    }
    if ((int)cpuCount > MAX_WORKERS) return MAX_WORKERS;
    return (int)cpuCount;
}

// 常驻并行池：线程首次用到时创建，最多 MAX_WORKERS 个，析构时收掉全部后台线程
class ParallelPool {
public:
    // 进程内唯一实例，函数内静态对象保证只构造一次
    static ParallelPool& instance() {
        static ParallelPool pool;
        return pool;
    }

    // 把作业切成 taskCount 个任务并行跑完再返回
    // fn 会被多个线程同时调用，各任务之间不能有先后依赖
    void run(int taskCount, const std::function<void(int)>& fn) {
        if (taskCount <= 0) return;
        // 单任务，或者后台线程一个都没起来，当前线程自己跑完
        if (taskCount == 1 || !ensureWorkers()) {
            for (int i = 0; i < taskCount; i++) fn(i);
            return;
        }

        std::shared_ptr<Job> job(new Job());
        job->fn = &fn;
        job->taskCount = taskCount;

        {
            std::lock_guard<std::mutex> lk(m_mtx);
            m_jobs.push_back(job);
        }
        m_cvTask.notify_all();

        // 调用线程先抢一批干，剩下的留给后台线程
        drainRest(job.get());

        // 等后台线程把剩下的任务清空
        std::unique_lock<std::mutex> lk(m_mtx);
        m_cvDone.wait(lk, [&job] { return job->done.load(std::memory_order_acquire) >= job->taskCount; });
        // 自己的作业已经完工，从队列里摘掉，不影响后面提交的作业
        for (size_t i = 0; i < m_jobs.size(); i++) {
            if (m_jobs[i] == job) {
                m_jobs.erase(m_jobs.begin() + i);
                break;
            }
        }
    }

private:
    // 一个作业：任务下标 0 到 taskCount-1，哪个线程抢到哪个线程干
    struct Job {
        const std::function<void(int)>* fn = nullptr;
        int taskCount = 0;
        std::atomic<int> next{0};   // 下一个还没人认领的任务下标
        std::atomic<int> done{0};   // 已经干完的任务数
    };

    ParallelPool() = default;

    // 退出流程：叫醒所有后台线程让它们自己结束，再挨个 join
    ~ParallelPool() {
        {
            std::lock_guard<std::mutex> lk(m_mtx);
            m_quit = true;
        }
        m_cvTask.notify_all();
        for (auto& t : m_workers) {
            if (t.joinable()) t.join();
        }
    }

    ParallelPool(const ParallelPool&) = delete;
    ParallelPool& operator=(const ParallelPool&) = delete;

    // 第一次用的时候把后台线程拉起来；返回 false 表示一个都没起来，调用方退回单线程
    bool ensureWorkers() {
        std::lock_guard<std::mutex> lk(m_mtx);
        if (m_started) return !m_workers.empty();
        m_started = true;

        unsigned hw = std::thread::hardware_concurrency();
        if (hw < 2) hw = 2;
        // 调用线程自己也当一名执行者，所以后台线程最多 MAX_WORKERS 个
        unsigned n = hw - 1;
        if (n > (unsigned)MAX_WORKERS) n = (unsigned)MAX_WORKERS;
        try {
            for (unsigned i = 0; i < n; i++) {
                m_workers.emplace_back([this] { workerLoop(); });
            }
        } catch (...) {
            // 线程创建失败就少起几个，能起多少算多少，剩下的任务调用线程自己扛
        }
        return !m_workers.empty();
    }

    // 干一个任务并记数，最后一个干完的负责叫醒等待方
    // 唤醒必须在持锁状态下发出：等待方是先持锁查谓词再睡，锁外唤醒会有漏醒风险
    void runTask(Job* job, int idx) {
        (*job->fn)(idx);
        if (job->done.fetch_add(1, std::memory_order_acq_rel) + 1 >= job->taskCount) {
            std::lock_guard<std::mutex> lk(m_mtx);
            m_cvDone.notify_all();
        }
    }

    // 把作业里还没人认领的任务一口气抢完
    void drainRest(Job* job) {
        int idx;
        while ((idx = job->next.fetch_add(1, std::memory_order_relaxed)) < job->taskCount) {
            runTask(job, idx);
        }
    }

    // 后台线程主循环：等活、认领任务、干完接着等
    void workerLoop() {
        std::unique_lock<std::mutex> lk(m_mtx);
        while (true) {
            m_cvTask.wait(lk, [this] {
                if (m_quit) return true;
                // 队列里还有没人认领的任务才算有活
                for (const auto& j : m_jobs) {
                    if (j->next.load(std::memory_order_relaxed) < j->taskCount) return true;
                }
                return false;
            });
            if (m_quit) break;

            // 持锁认领一个任务，被叫醒的线程就一定有活干
            std::shared_ptr<Job> job;
            int idx = -1;
            for (auto& j : m_jobs) {
                int cur = j->next.fetch_add(1, std::memory_order_relaxed);
                if (cur < j->taskCount) {
                    job = j;
                    idx = cur;
                    break;
                }
            }
            lk.unlock();
            if (job) {
                runTask(job.get(), idx);
                // 顺手把这个作业里剩下的任务也抢走
                drainRest(job.get());
            }
            lk.lock();
        }
    }

    std::mutex m_mtx;
    std::condition_variable m_cvTask;   // 后台线程在这里等新活
    std::condition_variable m_cvDone;   // 调用线程在这里等作业完工
    std::vector<std::shared_ptr<Job>> m_jobs;
    std::vector<std::thread> m_workers;
    bool m_started = false;
    bool m_quit = false;
};

// 并行工具的小包装：把 taskCount 个任务分给常驻线程池和当前线程
inline void parallelFor(int taskCount, const std::function<void(int)>& fn) {
    ParallelPool::instance().run(taskCount, fn);
}

// hashAbsorbGroupsParallel 并行处理 chunkIndex 起连续组的组序列；每段必须覆盖 2 的幂个组，
// 段先在 worker 本地折叠出单根再按段顺序 push，树形状与逐 chunk 串行一致；余数组当前线程串行处理
static void hashAbsorbGroupsParallel(Hash* h, const std::vector<const uint8_t*>& groups) {
    if (groups.empty()) return;
    uint64_t baseIndex = h->chunkIndex;

// 段长（gpw × 每组 chunk 数）必须不超过栈顶子树块数，栈顶块数不足一组时整批退回串行
    uint64_t topCount = ~uint64_t(0); // 空栈视为无约束
    if (h->stackLen > 0) {
        topCount = h->stack[h->stackLen - 1].count;
    }
    uint64_t maxGpw = topCount / (uint64_t)HASH_GROUP_CHUNKS;
    if (maxGpw == 0) {
        for (const uint8_t* group : groups) {
            hashAbsorbSlice(h, group);
        }
        return;
    }

    int spawned = getOptimalWorkerCount((int)(groups.size() * HASH_GROUP_SIZE));
    size_t gpw = 1;
    while (gpw * 2 <= groups.size() && groups.size() / gpw > (size_t)spawned && gpw * 2 <= maxGpw) {
        gpw *= 2;
    }
    size_t fullGroups = groups.size() / gpw * gpw;

    if (fullGroups > 0) {
        size_t segments = fullGroups / gpw;
        std::vector<HashNode> roots(segments);
        ParallelPool::instance().run((int)segments, [&](int s) {
            size_t first = (size_t)s * gpw;
            Hash local;
            hashInit(&local);
            local.chunkIndex = baseIndex + (uint64_t)first * HASH_GROUP_CHUNKS;
            for (size_t g = first; g < first + gpw; g++) {
                uint32_t cvs[8][8];
                hashChunkCV8x(cvs, groups[g], local.chunkIndex);
                for (int lane = 0; lane < 8; lane++) {
                    hashPushCV(&local, cvs[lane], local.chunkIndex + (uint64_t)lane);
                }
                local.chunkIndex += HASH_GROUP_CHUNKS;
            }
            roots[s] = local.stack[0];
        });

        for (const HashNode& node : roots) {
            hashPushNode(h, node);
        }
        h->chunkIndex = baseIndex + (uint64_t)fullGroups * HASH_GROUP_CHUNKS;
    }

    // 余数组走原串行路径
    for (size_t g = fullGroups; g < groups.size(); g++) {
        hashAbsorbSlice(h, groups[g]);
    }
}

// 多核并行 CTR，从 GO bastion.go 移植
// 数据按块分给 worker，每个 worker 独立计数器初值，区间不重叠；BlockCipher 跨线程只读
inline void ctrCryptParallel(const BlockCipher& c, const uint8_t* counter,
                             const uint8_t* in, uint8_t* out, int len) {
    int workers = getOptimalWorkerCount(len);
    if (workers <= 1) {
        encryptBlocksDispatched(c, counter, in, out, len);
        return;
    }

    int blocks = len / 32;
    int blocksPerWorker = (blocks + workers - 1) / workers;
    uint64_t baseCtr = readU64LE(counter + 24);

    parallelFor(workers, [&](int w) {
        int startBlock = w * blocksPerWorker;
        if (startBlock >= blocks) return;
        int endBlock = startBlock + blocksPerWorker;
        if (endBlock > blocks) endBlock = blocks;

        // 每个 worker 独立 counter 副本（前 24B nonce + 推进后的计数器）
        uint8_t workerCtr[32];
        std::memcpy(workerCtr, counter, 24);
        writeU64LE(workerCtr + 24, baseCtr + (uint64_t)startBlock);

        int startOff = startBlock * 32;
        int endOff = endBlock * 32;
        // g_simdLevel 全局 const，跨线程只读，worker 内按 SIMD 级别分发
        encryptBlocksDispatched(c, workerCtr, in + startOff, out + startOff, endOff - startOff);
    });
}

// CTR 批量处理，counter 前 24 字节 nonce，后 8 字节小端计数器
// 三段调度：>=64KB 多核并行；0<整块<64KB 走 SIMD 分发；尾部不足一块单块加密
void ctrCrypt(const BlockCipher& c, const uint8_t* counter, const uint8_t* in, uint8_t* out, int len) {
    if (len <= 0) return;

    int fullBytes = (len / 32) * 32;  // 整块部分

    if (fullBytes >= PARALLEL_THRESHOLD) {
        // 大数据量多核并行，worker 内部按 SIMD 分发
        ctrCryptParallel(c, counter, in, out, fullBytes);
    } else if (fullBytes > 0) {
        // 小数据量按 SIMD 分发（AVX2/SSE2/标量）
        encryptBlocksDispatched(c, counter, in, out, fullBytes);
    }

    // 尾部不足一块，单块加密 + 逐字节异或
    if (fullBytes < len) {
        uint8_t ctrBuf[32];
        std::memcpy(ctrBuf, counter, 24);
        // 计数器推进到第 fullBytes/32 块
        uint64_t tailCtr = readU64LE(counter + 24) + (uint64_t)(fullBytes / 32);
        writeU64LE(ctrBuf + 24, tailCtr);
        uint8_t ks[32];
        blockEncrypt(ctrBuf, ks, c);
        int remain = len - fullBytes;
        for (int i = 0; i < remain; i++) out[fullBytes + i] = in[fullBytes + i] ^ ks[i];
    }
}

// CBC 模式

// CBC 加密内存版，串行依赖每块依赖前一块密文不能并行；prev 用 uint32 寄存器，直接调 encryptBlockInline
bool cbcEncryptBuffer(const BlockCipher& c, const uint8_t* iv, const uint8_t* plaintext, int plaintextLen,
                      uint8_t* out, int64_t* outLen) {
    int fullBlocks = plaintextLen / 32;
    int lastLen = plaintextLen - fullBlocks * 32;

    // prev 用 uint32 寄存器存上一块密文，省掉指针解引用
    uint32_t p0 = readU32LE(iv), p1 = readU32LE(iv + 4);
    uint32_t p2 = readU32LE(iv + 8), p3 = readU32LE(iv + 12);
    uint32_t p4 = readU32LE(iv + 16), p5 = readU32LE(iv + 20);
    uint32_t p6 = readU32LE(iv + 24), p7 = readU32LE(iv + 28);

    // 完整块：P XOR prev -> E -> out，密文直接更新 prev 寄存器
    for (int b = 0; b < fullBlocks; b++) {
        const uint8_t* pt = plaintext + b * 32;
        uint32_t s0 = readU32LE(pt)      ^ p0;
        uint32_t s1 = readU32LE(pt + 4)  ^ p1;
        uint32_t s2 = readU32LE(pt + 8)  ^ p2;
        uint32_t s3 = readU32LE(pt + 12) ^ p3;
        uint32_t s4 = readU32LE(pt + 16) ^ p4;
        uint32_t s5 = readU32LE(pt + 20) ^ p5;
        uint32_t s6 = readU32LE(pt + 24) ^ p6;
        uint32_t s7 = readU32LE(pt + 28) ^ p7;
        encryptBlockInline(s0, s1, s2, s3, s4, s5, s6, s7, c.rounds, c.roundKeys);
        uint8_t* ct = out + b * 32;
        writeU32LE(ct, s0);      p0 = s0;
        writeU32LE(ct + 4, s1);  p1 = s1;
        writeU32LE(ct + 8, s2);  p2 = s2;
        writeU32LE(ct + 12, s3); p3 = s3;
        writeU32LE(ct + 16, s4); p4 = s4;
        writeU32LE(ct + 20, s5); p5 = s5;
        writeU32LE(ct + 24, s6); p6 = s6;
        writeU32LE(ct + 28, s7); p7 = s7;
    }

    // 最后一块带 PKCS#7 填充，空数据也要补一个完整块
    int padLen = 32 - lastLen;
    uint8_t last[32];
    // 空明文允许传空指针，长度为 0 时不能对空指针做指针运算和 memcpy
    if (lastLen > 0) {
        std::memcpy(last, plaintext + fullBlocks * 32, lastLen);
    }
    for (int i = lastLen; i < 32; i++) last[i] = (uint8_t)padLen;
    uint32_t s0 = readU32LE(last)      ^ p0;
    uint32_t s1 = readU32LE(last + 4)  ^ p1;
    uint32_t s2 = readU32LE(last + 8)  ^ p2;
    uint32_t s3 = readU32LE(last + 12) ^ p3;
    uint32_t s4 = readU32LE(last + 16) ^ p4;
    uint32_t s5 = readU32LE(last + 20) ^ p5;
    uint32_t s6 = readU32LE(last + 24) ^ p6;
    uint32_t s7 = readU32LE(last + 28) ^ p7;
    encryptBlockInline(s0, s1, s2, s3, s4, s5, s6, s7, c.rounds, c.roundKeys);
    uint8_t* ct = out + fullBlocks * 32;
    writeU32LE(ct, s0);
    writeU32LE(ct + 4, s1);
    writeU32LE(ct + 8, s2);
    writeU32LE(ct + 12, s3);
    writeU32LE(ct + 16, s4);
    writeU32LE(ct + 20, s5);
    writeU32LE(ct + 24, s6);
    writeU32LE(ct + 28, s7);

    // 明文字节数接近 INT_MAX 时 (fullBlocks + 1) * 32 会溢出 int，这里用 int64 算
    *outLen = ((int64_t)fullBlocks + 1) * 32;
    return true;
}

// CBC 解密内存版，常量时间校验填充
// 解密 + XOR prev 合并到批量函数，各 worker 独立可并行
bool cbcDecryptBuffer(const BlockCipher& c, const uint8_t* iv, const uint8_t* ciphertext, int ciphertextLen,
                      uint8_t* out, int64_t* outLen) {
    if (ciphertextLen == 0 || ciphertextLen % 32 != 0) return false;
    int blocks = ciphertextLen / 32;

    if (ciphertextLen >= PARALLEL_THRESHOLD) {
        // getOptimalWorkerCount 返回值不会超过 MAX_WORKERS，无需再夹一遍
        int workers = getOptimalWorkerCount(ciphertextLen);
        if (workers > 1) {
            int blocksPerWorker = (blocks + workers - 1) / workers;
// 每段 prev 先在主线程全部快照好：in == out 时任务会就地覆盖密文
            std::array<std::array<uint8_t, 32>, MAX_WORKERS> prevSnaps;
            for (int w = 0; w < workers; w++) {
                int startBlock = w * blocksPerWorker;
                // 起点已经越过块数时该 worker 不干活，快照里的前一块密文也就不存在
                if (startBlock >= blocks) break;
                if (startBlock == 0) {
                    std::memcpy(prevSnaps[w].data(), iv, 32);
                } else {
                    std::memcpy(prevSnaps[w].data(), ciphertext + (startBlock - 1) * 32, 32);
                }
            }

            parallelFor(workers, [&](int w) {
                int startBlock = w * blocksPerWorker;
                if (startBlock >= blocks) return;
                int endBlock = startBlock + blocksPerWorker;
                if (endBlock > blocks) endBlock = blocks;
                cbcDecryptRange(c, ciphertext + startBlock * 32,
                                out + startBlock * 32, endBlock - startBlock, prevSnaps[w].data());
            });
        } else {
            cbcDecryptRange(c, ciphertext, out, blocks, iv);
        }
    } else {
        cbcDecryptRange(c, ciphertext, out, blocks, iv);
    }

    // 常量时间校验 PKCS#7 填充
    uint8_t* last = out + (blocks - 1) * 32;
    int padLen = last[31];
    uint32_t pad = (uint32_t)padLen;
    uint8_t bad = (uint8_t)((((pad - 1) >> 31) | ((32u - pad) >> 31)) & 1);
    for (int i = 0; i < 32; i++) {
        uint8_t b = last[31 - i];
        uint32_t idxDiff = (uint32_t)((int32_t)(padLen - i - 1));
        uint8_t mask = (uint8_t)0 - (uint8_t)((idxDiff >> 31) ^ 1);
        bad |= (b ^ (uint8_t)padLen) & mask;
    }
    if (bad != 0) return false;

    *outLen = ciphertextLen - padLen;
    return true;
}

// XTS 模式

// XTS 密文窃取，处理最后不完整块。tweak 是最后一个完整块的 tweak
void xtsCiphertextSteal(const BlockCipher& c1, const uint8_t* in, uint8_t* out,
                        int fullBlocks, int partial, uint8_t* tweak, bool encrypt) {
    int prevOff = (fullBlocks - 1) * 32;  // 倒数第二个完整块
    int lastOff = fullBlocks * 32;        // 最后不完整块的偏移

    uint8_t Ppartial[32] = {0}, Pprev[32], CC[32], PP[32];
    std::memcpy(Ppartial, in + lastOff, partial);
    std::memcpy(Pprev, in + prevOff, 32);

    if (encrypt) {
        // 加密倒数第二块得 CC，CC 前 m 字节当最后一块密文
        std::memcpy(CC, Pprev, 32);
        xorBlock32(CC, tweak);
        blockEncrypt(CC, CC, c1);
        xorBlock32(CC, tweak);
        std::memcpy(out + lastOff, CC, partial);
        // PP = CC 尾部 + Ppartial，用下一个 tweak 加密后写到倒数第二块
        std::memcpy(PP, CC + partial, 32 - partial);
        std::memcpy(PP + 32 - partial, Ppartial, partial);
        gfMul2_256(tweak);
        xorBlock32(PP, tweak);
        blockEncrypt(PP, PP, c1);
        xorBlock32(PP, tweak);
        std::memcpy(out + prevOff, PP, 32);
    } else {
        // 解密：先算 tweakN1（最后一块的 tweak）
        uint8_t tweakN1[32];
        std::memcpy(tweakN1, tweak, 32);
        gfMul2_256(tweakN1);

        uint8_t Cpartial[32] = {0};
        std::memcpy(Cpartial, in + lastOff, partial);

        // 解密倒数第二块（用 tweakN1），PP 尾部 m 字节是原明文尾部
        std::memcpy(PP, in + prevOff, 32);
        xorBlock32(PP, tweakN1);
        blockDecrypt(PP, PP, c1);
        xorBlock32(PP, tweakN1);
        std::memcpy(out + lastOff, PP + 32 - partial, partial);

        // CC = Cpartial + PP 前部，用 tweak 解密得倒数第二块明文
        std::memcpy(CC, Cpartial, partial);
        std::memcpy(CC + partial, PP, 32 - partial);
        xorBlock32(CC, tweak);
        blockDecrypt(CC, CC, c1);
        xorBlock32(CC, tweak);
        std::memcpy(out + prevOff, CC, 32);
    }
}

// XTS 处理，支持密文窃取和多核并行
// data 与 out 可以相同
void xtsProcess(const BlockCipher& c1, const BlockCipher& c2, const uint8_t* data, int len,
                uint64_t sector, bool encrypt, uint8_t* out) {
    // tweak = E_key2(sector 小端填充 32 字节)
    uint8_t tweak[32] = {0};
    writeU64LE(tweak + 24, sector);
    blockEncrypt(tweak, tweak, c2);

    int fullBlocks = len / 32;
    int partial = len % 32;
    int processBlocks = fullBlocks;
    if (partial > 0 && fullBlocks > 0) processBlocks = fullBlocks - 1;  // 留一块做密文窃取

    // 大数据量多核，每个 worker 处理一段连续块，独立 tweak 链
    if (processBlocks * 32 >= PARALLEL_THRESHOLD) {
        int workers = getOptimalWorkerCount(processBlocks * 32);
        if (workers > 1) {
            int blocksPerWorker = (processBlocks + workers - 1) / workers;
            // 串行预计算每个 worker 的起始 tweak
            std::vector<std::array<uint8_t, 32>> startTweaks(workers);
            std::memcpy(startTweaks[0].data(), tweak, 32);
            for (int w = 1; w < workers; w++) {
                std::memcpy(startTweaks[w].data(), startTweaks[w - 1].data(), 32);
                for (int i = 0; i < blocksPerWorker; i++) gfMul2_256(startTweaks[w].data());
            }

            // 每段把自己收尾的 tweak 写进各自槽位，密文窃取用最后一段的那个
            std::vector<std::array<uint8_t, 32>> finalTweaks(workers);

            parallelFor(workers, [&](int w) {
                int startBlock = w * blocksPerWorker;
                if (startBlock >= processBlocks) return;
                int endBlock = startBlock + blocksPerWorker;
                if (endBlock > processBlocks) endBlock = processBlocks;
                bool isLast = (endBlock == processBlocks);
                xtsProcessSegment(c1, startTweaks[w].data(), data + startBlock * 32,
                                  out + startBlock * 32, endBlock - startBlock, encrypt,
                                  isLast ? finalTweaks[w].data() : nullptr);
            });

            // 用最后一段跑完的 tweak 做密文窃取
            int lastSeg = (processBlocks - 1) / blocksPerWorker;
            std::memcpy(tweak, finalTweaks[lastSeg].data(), 32);

            if (partial > 0 && fullBlocks >= 1) {
                xtsCiphertextSteal(c1, data, out, fullBlocks, partial, tweak, encrypt);
            }
            return;
        }
    }

    // 小数据量单线程处理
    uint8_t finalTweak[32];
    xtsProcessSegment(c1, tweak, data, out, processBlocks, encrypt, finalTweak);
    std::memcpy(tweak, finalTweak, 32);

    // 密文窃取收尾
    if (partial > 0 && fullBlocks >= 1) {
        xtsCiphertextSteal(c1, data, out, fullBlocks, partial, tweak, encrypt);
    }
}

// AEAD

// 从主密钥和 nonce 派生加密密钥和认证密钥，nonce 当 HKDF 的 salt
void deriveAEADKeys(const uint8_t* master, int masterLen, const uint8_t* nonce, int nonceLen,
                    uint8_t encKey[32], uint8_t macKey[32]) {
    uint8_t prk[32];
    hkdfExtract(master, masterLen, nonce, nonceLen, prk);
    hkdfExpand(prk, (const uint8_t*)"aead-key", 8, 32, encKey);
    hkdfExpand(prk, (const uint8_t*)"tag-key", 7, 32, macKey);
}

// 算认证标签：HMAC(macKey, aad || ct || le64(aadLen) || le64(ctLen))，取前 16 字节
// 流式处理，分阶段写 HMAC，不分配大缓冲
void aeadComputeTag(const uint8_t macKey[32], const uint8_t* aad, int aadLen,
                    const uint8_t* ct, int ctLen, uint8_t tag[16]) {
    HMACCtx hmac;
    hmacInit(&hmac, macKey, 32);
    if (aadLen > 0) hmacWrite(&hmac, aad, aadLen);
    if (ctLen > 0) hmacWrite(&hmac, ct, ctLen);
    // 尾部追加长度域
    uint8_t lenBuf[16];
    writeU64LE(lenBuf, (uint64_t)aadLen);
    writeU64LE(lenBuf + 8, (uint64_t)ctLen);
    hmacWrite(&hmac, lenBuf, 16);

    uint8_t fullTag[32];
    hmacFinal(&hmac, fullTag);
    std::memcpy(tag, fullTag, 16);
}

// 常量时间比较，防时序攻击
bool constantTimeCompare(const uint8_t* a, const uint8_t* b, int len) {
    uint8_t result = 0;
    for (int i = 0; i < len; i++) result |= a[i] ^ b[i];
    return result == 0;
}

// 安全清零：优先平台保证不被优化掉的清零 API，最后回退 volatile 逐字节写
void secureZero(void* ptr, size_t len) {
#if defined(_WIN32)
    // Windows：SecureZeroMemory 由系统保证写入不会被编译器优化掉
    SecureZeroMemory(ptr, len);
#elif defined(__STDC_LIB_EXT1__) && __STDC_LIB_EXT1__ >= 201112L
    // C11 附录 K 的 memset_s，写入不会被编译器优化掉
    memset_s(ptr, len, 0, len);
#elif defined(BASTION_HAVE_EXPLICIT_BZERO)
    // glibc 2.25+ / BSD 的 explicit_bzero，写入不会被编译器优化掉
    explicit_bzero(ptr, len);
#else
    // 兜底：volatile 指针阻止编译器把死存储优化掉
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    while (len--) *p++ = 0;
#endif
}

} // namespace

// 轻量密钥映射（全局命名空间，供 Bastion_simd.cpp 的 4 链并行版逐链调用）
// 8 个消息字映射成 8 个白化字，成本远低于完整密钥扩展
void hashKeyMap(uint32_t out[8], const uint32_t m[8]) {
    uint32_t w[8];
    for (int i = 0; i < 8; i++) w[i] = m[i];

    // 4 次圆周平移，让每个消息字的影响扩散到全部 8 个白化字
    for (int k = 0; k < 4; k++) {
        uint32_t temp = w[7];
        for (int i = 7; i > 0; i--) {
            temp = w[i - 1] ^ xmxFinalize(temp);
            w[i - 1] ^= temp;
        }
        w[7] ^= xmxFinalize(temp);
        // 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
        w[3] = sboxWordApply32(w[3]);
        w[6] = sboxWordApply32(w[6]);
    }
    for (int i = 0; i < 8; i++) out[i] = w[i];
}

// 哈希压缩（全局命名空间，供 Bastion_simd.cpp 的并行版逐链调用）
// 64 字节块的前半块进前 8 轮、后半块进后 8 轮，链值（末块加封口常数）每轮吸收白化字加密后前馈
void arxCompress(uint32_t* state, const uint8_t* block, bool last) {
    uint32_t mlo[8], mhi[8];
    for (int i = 0; i < 8; i++) {
        mlo[i] = readU32LE(block + i * 4);
        mhi[i] = readU32LE(block + 32 + i * 4);
    }

    // 两半消息各自映射成 8 个白化字，分别作为前 8 轮与后 8 轮的密钥材料
    uint32_t wlo[8], whi[8];
    hashKeyMap(wlo, mlo);
    hashKeyMap(whi, mhi);
    arxCompressWithW64(state, wlo, whi, last);
}

// 两半白化字已算好时的压缩主体
// 16 轮按编译期轮号展开：前半用 (3r+j) mod 8，后半用 (5r+j) mod 8
#define BASTION_HASH_ROUND_LO(R) do { \
    if (((R) & 1) == 0) { \
        BASTION_GMIX_SCALAR(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]); \
    } else { \
        BASTION_HMIX_SCALAR(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]); \
    } \
    /* ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6) */ \
    { uint32_t tt = t[0]; t[0] = t[2]; t[2] = t[7]; t[7] = t[1]; t[1] = t[5]; t[5] = t[4]; t[4] = t[3]; t[3] = t[6]; t[6] = tt; } \
    /* 白化字注入：映射结果与固定轮常数逐轮复合，每轮的密钥材料各不相同 */ \
    t[0] += wLo[(3 * (R) + 0) & 7] ^ kRoundConstants[R][0]; t[1] += wLo[(3 * (R) + 1) & 7] ^ kRoundConstants[R][1]; \
    t[2] += wLo[(3 * (R) + 2) & 7] ^ kRoundConstants[R][2]; t[3] += wLo[(3 * (R) + 3) & 7] ^ kRoundConstants[R][3]; \
    t[4] += wLo[(3 * (R) + 4) & 7] ^ kRoundConstants[R][4]; t[5] += wLo[(3 * (R) + 5) & 7] ^ kRoundConstants[R][5]; \
    t[6] += wLo[(3 * (R) + 6) & 7] ^ kRoundConstants[R][6]; t[7] += wLo[(3 * (R) + 7) & 7] ^ kRoundConstants[R][7]; \
} while (0)

#define BASTION_HASH_ROUND_HI(R) do { \
    if (((R) & 1) == 0) { \
        BASTION_GMIX_SCALAR(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]); \
    } else { \
        BASTION_HMIX_SCALAR(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]); \
    } \
    /* ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6) */ \
    { uint32_t tt = t[0]; t[0] = t[2]; t[2] = t[7]; t[7] = t[1]; t[1] = t[5]; t[5] = t[4]; t[4] = t[3]; t[3] = t[6]; t[6] = tt; } \
    /* 后半换 wHi 与 5r 注入序号 */ \
    t[0] += wHi[(5 * ((R) - 8) + 0) & 7] ^ kRoundConstants[R][0]; t[1] += wHi[(5 * ((R) - 8) + 1) & 7] ^ kRoundConstants[R][1]; \
    t[2] += wHi[(5 * ((R) - 8) + 2) & 7] ^ kRoundConstants[R][2]; t[3] += wHi[(5 * ((R) - 8) + 3) & 7] ^ kRoundConstants[R][3]; \
    t[4] += wHi[(5 * ((R) - 8) + 4) & 7] ^ kRoundConstants[R][4]; t[5] += wHi[(5 * ((R) - 8) + 5) & 7] ^ kRoundConstants[R][5]; \
    t[6] += wHi[(5 * ((R) - 8) + 6) & 7] ^ kRoundConstants[R][6]; t[7] += wHi[(5 * ((R) - 8) + 7) & 7] ^ kRoundConstants[R][7]; \
} while (0)

void arxCompressWithW64(uint32_t* state, const uint32_t wLo[8], const uint32_t wHi[8], bool last) {
    // 保存旧状态用于前馈，末块把封口常数加进待加密的链值
    uint32_t o[8];
    uint32_t t[8];
    for (int i = 0; i < 8; i++) {
        o[i] = state[i];
        t[i] = state[i] + (last ? kFinalConst[i] : 0u);
    }

    // 输入白化：两半一起异或，后半消息差也进入第 0 轮
    t[0] ^= wLo[0] ^ wHi[0]; t[1] ^= wLo[1] ^ wHi[1]; t[2] ^= wLo[2] ^ wHi[2]; t[3] ^= wLo[3] ^ wHi[3];
    t[4] ^= wLo[4] ^ wHi[4]; t[5] ^= wLo[5] ^ wHi[5]; t[6] ^= wLo[6] ^ wHi[6]; t[7] ^= wLo[7] ^ wHi[7];

    // 16 轮 G/H Mix + ShiftRows + 每轮白化字注入，无栈上轮密钥、无密钥扩展
    BASTION_HASH_ROUND_LO(0);  BASTION_HASH_ROUND_LO(1);  BASTION_HASH_ROUND_LO(2);  BASTION_HASH_ROUND_LO(3);
    BASTION_HASH_ROUND_LO(4);  BASTION_HASH_ROUND_LO(5);  BASTION_HASH_ROUND_LO(6);  BASTION_HASH_ROUND_LO(7);
    BASTION_HASH_ROUND_HI(8);  BASTION_HASH_ROUND_HI(9);  BASTION_HASH_ROUND_HI(10); BASTION_HASH_ROUND_HI(11);
    BASTION_HASH_ROUND_HI(12); BASTION_HASH_ROUND_HI(13); BASTION_HASH_ROUND_HI(14); BASTION_HASH_ROUND_HI(15);

    // 前馈：加密结果与（旧链值 + 前馈常数）异或，置换输出为 0 不再产生不动点
    for (int i = 0; i < 8; i++) {
        state[i] = t[i] ^ (o[i] + kFeedConst[i]);
    }
}
#undef BASTION_HASH_ROUND_LO
#undef BASTION_HASH_ROUND_HI

// 4 条链的消息块各自做轻量密钥映射，转置成 [字][链] 布局供 SIMD 按字加载
// 4 条链交错执行：映射内部是串行乘法依赖链，交错后 CPU 乱序执行同时调度 4 路
void hashKeyMap4x(const uint8_t* blk[4], int off, uint32_t wT[8][4]) {
    uint32_t m0[8], m1[8], m2[8], m3[8];
    for (int i = 0; i < 8; i++) {
        m0[i] = readU32LE(blk[0] + off + i * 4);
        m1[i] = readU32LE(blk[1] + off + i * 4);
        m2[i] = readU32LE(blk[2] + off + i * 4);
        m3[i] = readU32LE(blk[3] + off + i * 4);
    }
    uint32_t w0[8], w1[8], w2[8], w3[8];
    for (int i = 0; i < 8; i++) {
        w0[i] = m0[i]; w1[i] = m1[i]; w2[i] = m2[i]; w3[i] = m3[i];
    }

    for (int k = 0; k < 4; k++) {
        uint32_t t0 = w0[7], t1 = w1[7], t2 = w2[7], t3 = w3[7];
        for (int i = 7; i > 0; i--) {
            t0 = w0[i - 1] ^ xmxFinalize(t0); w0[i - 1] ^= t0;
            t1 = w1[i - 1] ^ xmxFinalize(t1); w1[i - 1] ^= t1;
            t2 = w2[i - 1] ^ xmxFinalize(t2); w2[i - 1] ^= t2;
            t3 = w3[i - 1] ^ xmxFinalize(t3); w3[i - 1] ^= t3;
        }
        w0[7] ^= xmxFinalize(t0); w1[7] ^= xmxFinalize(t1);
        w2[7] ^= xmxFinalize(t2); w3[7] ^= xmxFinalize(t3);
        // 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
        w0[3] = sboxWordApply32(w0[3]); w0[6] = sboxWordApply32(w0[6]);
        w1[3] = sboxWordApply32(w1[3]); w1[6] = sboxWordApply32(w1[6]);
        w2[3] = sboxWordApply32(w2[3]); w2[6] = sboxWordApply32(w2[6]);
        w3[3] = sboxWordApply32(w3[3]); w3[6] = sboxWordApply32(w3[6]);
    }

    for (int j = 0; j < 8; j++) {
        wT[j][0] = w0[j]; wT[j][1] = w1[j]; wT[j][2] = w2[j]; wT[j][3] = w3[j];
    }
}

// 8 条链的消息块各自做轻量密钥映射，转置成 [字][链] 布局（AVX2 8 链压缩用）；
// data 覆盖连续 8 个 chunk，blockOff 是链内当前 32 字节块的偏移
// 映射内部是串行乘法依赖链，8 条链交错后 CPU 乱序执行同时调度 8 路
void hashKeyMap8x(const uint8_t* data, int blockOff, uint32_t wT[8][8]) {
    uint32_t w[8][8];
    for (int lane = 0; lane < 8; lane++) {
        const uint8_t* blk = data + lane * HASH_CHUNK_SIZE + blockOff;
        for (int i = 0; i < 8; i++) w[lane][i] = readU32LE(blk + i * 4);
    }

    for (int k = 0; k < 4; k++) {
        uint32_t t[8];
        for (int lane = 0; lane < 8; lane++) t[lane] = w[lane][7];
        for (int i = 7; i > 0; i--) {
            for (int lane = 0; lane < 8; lane++) {
                t[lane] = w[lane][i - 1] ^ xmxFinalize(t[lane]);
                w[lane][i - 1] ^= t[lane];
            }
        }
        for (int lane = 0; lane < 8; lane++) {
            w[lane][7] ^= xmxFinalize(t[lane]);
            // 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
            w[lane][3] = sboxWordApply32(w[lane][3]);
            w[lane][6] = sboxWordApply32(w[lane][6]);
        }
    }

    for (int j = 0; j < 8; j++) {
        for (int lane = 0; lane < 8; lane++) wT[j][lane] = w[lane][j];
    }
}

#if BASTION_HASH_AVX2
// 哈希 S 盒的 AES-NI 向量化常量
// AESENCLAST 求 AES 域（0x11B）逆与仿射，线性映射拆成高/低 4 位两张 16 字节表，两次查表异或
static const uint8_t kHashPhiLo[16] = {
    0x00, 0x01, 0x09, 0x08, 0x41, 0x40, 0x48, 0x49, 0x7F, 0x7E, 0x76, 0x77, 0x3E, 0x3F, 0x37, 0x36
};
static const uint8_t kHashPhiHi[16] = {
    0x00, 0xAA, 0x8D, 0x27, 0x89, 0x23, 0x04, 0xAE, 0xAD, 0x07, 0x20, 0x8A, 0x24, 0x8E, 0xA9, 0x03
};
static const uint8_t kHashRLo[16] = {
    0x00, 0x48, 0xC2, 0x8A, 0x23, 0x6B, 0xE1, 0xA9, 0xBF, 0xF7, 0x7D, 0x35, 0x9C, 0xD4, 0x5E, 0x16
};
static const uint8_t kHashRHi[16] = {
    0x00, 0xEE, 0xCB, 0x25, 0x12, 0xFC, 0xD9, 0x37, 0x2D, 0xC3, 0xE6, 0x08, 0x3F, 0xD1, 0xF4, 0x1A
};
// AESENCLAST 的 ShiftRows 逆置换：把 AES 状态列优先布局的移位还原成逐字节顺序
static const uint8_t kHashShiftRows[16] = {
    0x00, 0x0D, 0x0A, 0x07, 0x04, 0x01, 0x0E, 0x0B, 0x08, 0x05, 0x02, 0x0F, 0x0C, 0x09, 0x06, 0x03
};
// 基础 S 盒常数与 S0-S3 的 delta 逐字节合并成小端 32 位字常量
static const uint32_t kHashSboxConst = 0xD34AA4FE;

// 16 字节的 S 盒替换：S(x) = affine(inv_0x2D(x))
static inline __m128i hashSbox16Aes(__m128i x) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i phiLo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kHashPhiLo));
    const __m128i phiHi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kHashPhiHi));
    const __m128i rLo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kHashRLo));
    const __m128i rHi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kHashRHi));
    const __m128i shift = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kHashShiftRows));

    // 0x2D 域 -> AES 域的同构映射
    __m128i lo = _mm_shuffle_epi8(phiLo, _mm_and_si128(x, m0f));
    __m128i hi = _mm_shuffle_epi8(phiHi, _mm_and_si128(_mm_srli_epi16(x, 4), m0f));
    __m128i y = _mm_xor_si128(lo, hi);

    // AESENCLAST 做 AddRoundKey(0) + SubBytes + ShiftRows，再还原字节位置
    y = _mm_aesenclast_si128(y, _mm_setzero_si128());
    y = _mm_shuffle_epi8(y, shift);

    // 线性层换回 Bastion 仿射并叠加 S 盒常数
    lo = _mm_shuffle_epi8(rLo, _mm_and_si128(y, m0f));
    hi = _mm_shuffle_epi8(rHi, _mm_and_si128(_mm_srli_epi16(y, 4), m0f));
    y = _mm_xor_si128(lo, hi);
    return _mm_xor_si128(y, _mm_set1_epi32(static_cast<int>(kHashSboxConst)));
}

// 32 字节（8 条链）的 S 盒替换：AESENCLAST 只有 128 位，拆成两个半区处理
static inline __m256i hashSbox32Aes(__m256i x) {
    __m128i lo = hashSbox16Aes(_mm256_castsi256_si128(x));
    __m128i hi = hashSbox16Aes(_mm256_extracti128_si256(x, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// 8 条链并排的 xmxFinalize（MurmurHash3 finalizer 的向量版），一次处理 8 个消息字
static inline __m256i xmxFinalize8x(__m256i x) {
    const __m256i c = _mm256_set1_epi32(0x45d9f3b);
    x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 16));
    x = _mm256_mullo_epi32(x, c);
    x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 16));
    x = _mm256_mullo_epi32(x, c);
    x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 16));
    return x;
}

// 8x8 个 32 位字的转置：8 条链各自连续 32 字节读入，转成“同一个字、8 条链”一列
static inline void transpose8x8Dword(__m256i r[8]) {
    __m256i t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    __m256i t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    __m256i t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    __m256i t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    __m256i t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    __m256i t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    __m256i t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    __m256i t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    __m256i u3 = _mm256_unpackhi_epi64(t1, t3);
    __m256i u4 = _mm256_unpacklo_epi64(t4, t6);
    __m256i u5 = _mm256_unpackhi_epi64(t4, t6);
    __m256i u6 = _mm256_unpacklo_epi64(t5, t7);
    __m256i u7 = _mm256_unpackhi_epi64(t5, t7);

    r[0] = _mm256_permute2x128_si256(u0, u4, 0x20);
    r[1] = _mm256_permute2x128_si256(u1, u5, 0x20);
    r[2] = _mm256_permute2x128_si256(u2, u6, 0x20);
    r[3] = _mm256_permute2x128_si256(u3, u7, 0x20);
    r[4] = _mm256_permute2x128_si256(u0, u4, 0x31);
    r[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
    r[6] = _mm256_permute2x128_si256(u2, u6, 0x31);
    r[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}

// 8 链轻量密钥映射的 AVX2 版本：乘法链 8 条链一次算完，S 盒按字散开查表后写回
bool hashKeyMap8xAvx2(const uint8_t* data, int blockOff, uint32_t wT[8][8]) {
    __m256i r[8];
    for (int lane = 0; lane < 8; lane++) {
        r[lane] = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(data + lane * HASH_CHUNK_SIZE + blockOff));
    }
    transpose8x8Dword(r);

    for (int k = 0; k < 4; k++) {
        __m256i t = r[7];
        for (int i = 7; i > 0; i--) {
            t = _mm256_xor_si256(r[i - 1], xmxFinalize8x(t));
            r[i - 1] = _mm256_xor_si256(r[i - 1], t);
        }
        r[7] = _mm256_xor_si256(r[7], xmxFinalize8x(t));
        // 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
        if (g_hashAes) {
            r[3] = hashSbox32Aes(r[3]);
            r[6] = hashSbox32Aes(r[6]);
        } else {
            alignas(32) uint32_t tmp[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), r[3]);
            for (int i = 0; i < 8; i++) tmp[i] = sboxWordApply32(tmp[i]);
            r[3] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), r[6]);
            for (int i = 0; i < 8; i++) tmp[i] = sboxWordApply32(tmp[i]);
            r[6] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
        }
    }

    for (int j = 0; j < 8; j++) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(wT[j]), r[j]);
    }
    return true;
}
#else
bool hashKeyMap8xAvx2(const uint8_t* data, int blockOff, uint32_t wT[8][8]) {
    (void)data; (void)blockOff; (void)wT;
    return false;
}
#endif

// 标量加解密函数（全局命名空间，供 Bastion_simd.cpp 调用）

// 从字节加载 8 个 uint32 加密后写回
void blockEncrypt(const uint8_t* src, uint8_t* dst, const BlockCipher& c) {
    uint32_t s0 = readU32LE(src), s1 = readU32LE(src + 4);
    uint32_t s2 = readU32LE(src + 8), s3 = readU32LE(src + 12);
    uint32_t s4 = readU32LE(src + 16), s5 = readU32LE(src + 20);
    uint32_t s6 = readU32LE(src + 24), s7 = readU32LE(src + 28);
    encryptBlockInline(s0, s1, s2, s3, s4, s5, s6, s7, c.rounds, c.roundKeys);
    writeU32LE(dst, s0); writeU32LE(dst + 4, s1);
    writeU32LE(dst + 8, s2); writeU32LE(dst + 12, s3);
    writeU32LE(dst + 16, s4); writeU32LE(dst + 20, s5);
    writeU32LE(dst + 24, s6); writeU32LE(dst + 28, s7);
}

void blockDecrypt(const uint8_t* src, uint8_t* dst, const BlockCipher& c) {
    uint32_t s0 = readU32LE(src), s1 = readU32LE(src + 4);
    uint32_t s2 = readU32LE(src + 8), s3 = readU32LE(src + 12);
    uint32_t s4 = readU32LE(src + 16), s5 = readU32LE(src + 20);
    uint32_t s6 = readU32LE(src + 24), s7 = readU32LE(src + 28);
    decryptBlockInline(s0, s1, s2, s3, s4, s5, s6, s7, c.rounds, c.roundKeys);
    writeU32LE(dst, s0); writeU32LE(dst + 4, s1);
    writeU32LE(dst + 8, s2); writeU32LE(dst + 12, s3);
    writeU32LE(dst + 16, s4); writeU32LE(dst + 20, s5);
    writeU32LE(dst + 24, s6); writeU32LE(dst + 28, s7);
}

// uint64 批量异或，32 字节用 4 次 64 位操作搞定
void xorWords(const uint8_t* in, const uint8_t* key, uint8_t* out, int len) {
    int n = len & ~7;  // 8 字节对齐
    int i = 0;
    for (; i < n; i += 8) {
        writeU64LE(out + i, readU64LE(in + i) ^ readU64LE(key + i));
    }
    for (; i < len; i++) {
        out[i] = in[i] ^ key[i];
    }
}

// 4 块批量软件流水线加密，从 GO bastion.go 移植
// in/out 长度必须是 32 的整数倍
void encryptBlocksBatch4(const BlockCipher& c, const uint8_t* counter,
                         const uint8_t* in, uint8_t* out, int len) {
    int n = len / 32;  // 块数
    if (n <= 0) return;

    // 加载 nonce 前 24 字节为 6 个 uint32
    uint32_t n0 = readU32LE(counter);
    uint32_t n1 = readU32LE(counter + 4);
    uint32_t n2 = readU32LE(counter + 8);
    uint32_t n3 = readU32LE(counter + 12);
    uint32_t n4 = readU32LE(counter + 16);
    uint32_t n5 = readU32LE(counter + 20);
    uint64_t baseCtr = readU64LE(counter + 24);
    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;

    // 4 组独立状态字，组间无数据依赖，CPU 同时调度 4 路流水线
    uint32_t s0_0, s1_0, s2_0, s3_0, s4_0, s5_0, s6_0, s7_0;
    uint32_t s0_1, s1_1, s2_1, s3_1, s4_1, s5_1, s6_1, s7_1;
    uint32_t s0_2, s1_2, s2_2, s3_2, s4_2, s5_2, s6_2, s7_2;
    uint32_t s0_3, s1_3, s2_3, s3_3, s4_3, s5_3, s6_3, s7_3;

    int i = 0;
    // 4 块批量主循环
    for (; i + 3 < n; i += 4) {
        // 4 组计数器初值：baseCtr + i + 组号
        uint64_t c0 = baseCtr + (uint64_t)i;
        uint64_t c1 = baseCtr + (uint64_t)(i + 1);
        uint64_t c2 = baseCtr + (uint64_t)(i + 2);
        uint64_t c3 = baseCtr + (uint64_t)(i + 3);

        // 初始化 4 组状态字（前 6 个字是 nonce，后 2 个字是计数器）
        s0_0 = n0; s1_0 = n1; s2_0 = n2; s3_0 = n3; s4_0 = n4; s5_0 = n5; s6_0 = (uint32_t)c0; s7_0 = (uint32_t)(c0 >> 32);
        s0_1 = n0; s1_1 = n1; s2_1 = n2; s3_1 = n3; s4_1 = n4; s5_1 = n5; s6_1 = (uint32_t)c1; s7_1 = (uint32_t)(c1 >> 32);
        s0_2 = n0; s1_2 = n1; s2_2 = n2; s3_2 = n3; s4_2 = n4; s5_2 = n5; s6_2 = (uint32_t)c2; s7_2 = (uint32_t)(c2 >> 32);
        s0_3 = n0; s1_3 = n1; s2_3 = n2; s3_3 = n3; s4_3 = n4; s5_3 = n5; s6_3 = (uint32_t)c3; s7_3 = (uint32_t)(c3 >> 32);

        // 输入白化，4 组共享轮密钥，只加载一次
        uint32_t k0 = (uint32_t)keys[0], k1 = (uint32_t)(keys[0] >> 32);
        uint32_t k2 = (uint32_t)keys[1], k3 = (uint32_t)(keys[1] >> 32);
        uint32_t k4 = (uint32_t)keys[2], k5 = (uint32_t)(keys[2] >> 32);
        uint32_t k6 = (uint32_t)keys[3], k7 = (uint32_t)(keys[3] >> 32);
        s0_0 ^= k0; s1_0 ^= k1; s2_0 ^= k2; s3_0 ^= k3; s4_0 ^= k4; s5_0 ^= k5; s6_0 ^= k6; s7_0 ^= k7;
        s0_1 ^= k0; s1_1 ^= k1; s2_1 ^= k2; s3_1 ^= k3; s4_1 ^= k4; s5_1 ^= k5; s6_1 ^= k6; s7_1 ^= k7;
        s0_2 ^= k0; s1_2 ^= k1; s2_2 ^= k2; s3_2 ^= k3; s4_2 ^= k4; s5_2 ^= k5; s6_2 ^= k6; s7_2 ^= k7;
        s0_3 ^= k0; s1_3 ^= k1; s2_3 ^= k2; s3_3 ^= k3; s4_3 ^= k4; s5_3 ^= k5; s6_3 ^= k6; s7_3 ^= k7;

        int ki = 4;
        for (int r = 0; r < rounds; r++) {
            // 本轮轮密钥，4 组共享
            k0 = (uint32_t)keys[ki]; k1 = (uint32_t)(keys[ki] >> 32);
            k2 = (uint32_t)keys[ki + 1]; k3 = (uint32_t)(keys[ki + 1] >> 32);
            k4 = (uint32_t)keys[ki + 2]; k5 = (uint32_t)(keys[ki + 2] >> 32);
            k6 = (uint32_t)keys[ki + 3]; k7 = (uint32_t)(keys[ki + 3] >> 32);

            if ((r & 1) == 0) {
                // G_Mix 4 组
                s0_0 += rotr32(s2_0, GM_R5); s1_0 += rotr32(s3_0, GM_R5);
                s6_0 ^= s0_0; s7_0 ^= s1_0;
                s6_0 = rotr32(s6_0, GM_R1); s7_0 = rotr32(s7_0, GM_R1);
                s4_0 += rotr32(s6_0, GM_R6); s5_0 += rotr32(s7_0, GM_R6);
                s2_0 ^= s4_0; s3_0 ^= s5_0;
                s2_0 = rotr32(s2_0, GM_R2); s3_0 = rotr32(s3_0, GM_R2);
                s0_0 ^= rotr32(s4_0, GM_R9); s1_0 ^= rotr32(s5_0, GM_R9);
                s0_0 += rotr32(s2_0, GM_R7); s1_0 += rotr32(s3_0, GM_R7);
                s6_0 ^= s0_0; s7_0 ^= s1_0;
                s6_0 = rotr32(s6_0, GM_R3); s7_0 = rotr32(s7_0, GM_R3);
                s4_0 += rotr32(s6_0, GM_R8); s5_0 += rotr32(s7_0, GM_R8);
                s2_0 ^= s4_0; s3_0 ^= s5_0;
                s2_0 = rotr32(s2_0, GM_R4); s3_0 = rotr32(s3_0, GM_R4);
                s0_1 += rotr32(s2_1, GM_R5); s1_1 += rotr32(s3_1, GM_R5);
                s6_1 ^= s0_1; s7_1 ^= s1_1;
                s6_1 = rotr32(s6_1, GM_R1); s7_1 = rotr32(s7_1, GM_R1);
                s4_1 += rotr32(s6_1, GM_R6); s5_1 += rotr32(s7_1, GM_R6);
                s2_1 ^= s4_1; s3_1 ^= s5_1;
                s2_1 = rotr32(s2_1, GM_R2); s3_1 = rotr32(s3_1, GM_R2);
                s0_1 ^= rotr32(s4_1, GM_R9); s1_1 ^= rotr32(s5_1, GM_R9);
                s0_1 += rotr32(s2_1, GM_R7); s1_1 += rotr32(s3_1, GM_R7);
                s6_1 ^= s0_1; s7_1 ^= s1_1;
                s6_1 = rotr32(s6_1, GM_R3); s7_1 = rotr32(s7_1, GM_R3);
                s4_1 += rotr32(s6_1, GM_R8); s5_1 += rotr32(s7_1, GM_R8);
                s2_1 ^= s4_1; s3_1 ^= s5_1;
                s2_1 = rotr32(s2_1, GM_R4); s3_1 = rotr32(s3_1, GM_R4);
                s0_2 += rotr32(s2_2, GM_R5); s1_2 += rotr32(s3_2, GM_R5);
                s6_2 ^= s0_2; s7_2 ^= s1_2;
                s6_2 = rotr32(s6_2, GM_R1); s7_2 = rotr32(s7_2, GM_R1);
                s4_2 += rotr32(s6_2, GM_R6); s5_2 += rotr32(s7_2, GM_R6);
                s2_2 ^= s4_2; s3_2 ^= s5_2;
                s2_2 = rotr32(s2_2, GM_R2); s3_2 = rotr32(s3_2, GM_R2);
                s0_2 ^= rotr32(s4_2, GM_R9); s1_2 ^= rotr32(s5_2, GM_R9);
                s0_2 += rotr32(s2_2, GM_R7); s1_2 += rotr32(s3_2, GM_R7);
                s6_2 ^= s0_2; s7_2 ^= s1_2;
                s6_2 = rotr32(s6_2, GM_R3); s7_2 = rotr32(s7_2, GM_R3);
                s4_2 += rotr32(s6_2, GM_R8); s5_2 += rotr32(s7_2, GM_R8);
                s2_2 ^= s4_2; s3_2 ^= s5_2;
                s2_2 = rotr32(s2_2, GM_R4); s3_2 = rotr32(s3_2, GM_R4);
                s0_3 += rotr32(s2_3, GM_R5); s1_3 += rotr32(s3_3, GM_R5);
                s6_3 ^= s0_3; s7_3 ^= s1_3;
                s6_3 = rotr32(s6_3, GM_R1); s7_3 = rotr32(s7_3, GM_R1);
                s4_3 += rotr32(s6_3, GM_R6); s5_3 += rotr32(s7_3, GM_R6);
                s2_3 ^= s4_3; s3_3 ^= s5_3;
                s2_3 = rotr32(s2_3, GM_R2); s3_3 = rotr32(s3_3, GM_R2);
                s0_3 ^= rotr32(s4_3, GM_R9); s1_3 ^= rotr32(s5_3, GM_R9);
                s0_3 += rotr32(s2_3, GM_R7); s1_3 += rotr32(s3_3, GM_R7);
                s6_3 ^= s0_3; s7_3 ^= s1_3;
                s6_3 = rotr32(s6_3, GM_R3); s7_3 = rotr32(s7_3, GM_R3);
                s4_3 += rotr32(s6_3, GM_R8); s5_3 += rotr32(s7_3, GM_R8);
                s2_3 ^= s4_3; s3_3 ^= s5_3;
                s2_3 = rotr32(s2_3, GM_R4); s3_3 = rotr32(s3_3, GM_R4);
            } else {
                // H_Mix 4 组
                s0_0 += rotr32(s2_0, HM_R5); s1_0 += rotr32(s3_0, HM_R5);
                s6_0 ^= s0_0; s7_0 ^= s1_0;
                s6_0 = rotr32(s6_0, HM_R1); s7_0 = rotr32(s7_0, HM_R1);
                s4_0 += rotr32(s6_0, HM_R6); s5_0 += rotr32(s7_0, HM_R6);
                s2_0 ^= s4_0; s3_0 ^= s5_0;
                s2_0 = rotr32(s2_0, HM_R2); s3_0 = rotr32(s3_0, HM_R2);
                s0_0 ^= rotr32(s4_0, HM_R9); s1_0 ^= rotr32(s5_0, HM_R9);
                s0_0 += rotr32(s2_0, HM_R7); s1_0 += rotr32(s3_0, HM_R7);
                s6_0 ^= s0_0; s7_0 ^= s1_0;
                s6_0 = rotr32(s6_0, HM_R3); s7_0 = rotr32(s7_0, HM_R3);
                s4_0 += rotr32(s6_0, HM_R8); s5_0 += rotr32(s7_0, HM_R8);
                s2_0 ^= s4_0; s3_0 ^= s5_0;
                s2_0 = rotr32(s2_0, HM_R4); s3_0 = rotr32(s3_0, HM_R4);
                s0_1 += rotr32(s2_1, HM_R5); s1_1 += rotr32(s3_1, HM_R5);
                s6_1 ^= s0_1; s7_1 ^= s1_1;
                s6_1 = rotr32(s6_1, HM_R1); s7_1 = rotr32(s7_1, HM_R1);
                s4_1 += rotr32(s6_1, HM_R6); s5_1 += rotr32(s7_1, HM_R6);
                s2_1 ^= s4_1; s3_1 ^= s5_1;
                s2_1 = rotr32(s2_1, HM_R2); s3_1 = rotr32(s3_1, HM_R2);
                s0_1 ^= rotr32(s4_1, HM_R9); s1_1 ^= rotr32(s5_1, HM_R9);
                s0_1 += rotr32(s2_1, HM_R7); s1_1 += rotr32(s3_1, HM_R7);
                s6_1 ^= s0_1; s7_1 ^= s1_1;
                s6_1 = rotr32(s6_1, HM_R3); s7_1 = rotr32(s7_1, HM_R3);
                s4_1 += rotr32(s6_1, HM_R8); s5_1 += rotr32(s7_1, HM_R8);
                s2_1 ^= s4_1; s3_1 ^= s5_1;
                s2_1 = rotr32(s2_1, HM_R4); s3_1 = rotr32(s3_1, HM_R4);
                s0_2 += rotr32(s2_2, HM_R5); s1_2 += rotr32(s3_2, HM_R5);
                s6_2 ^= s0_2; s7_2 ^= s1_2;
                s6_2 = rotr32(s6_2, HM_R1); s7_2 = rotr32(s7_2, HM_R1);
                s4_2 += rotr32(s6_2, HM_R6); s5_2 += rotr32(s7_2, HM_R6);
                s2_2 ^= s4_2; s3_2 ^= s5_2;
                s2_2 = rotr32(s2_2, HM_R2); s3_2 = rotr32(s3_2, HM_R2);
                s0_2 ^= rotr32(s4_2, HM_R9); s1_2 ^= rotr32(s5_2, HM_R9);
                s0_2 += rotr32(s2_2, HM_R7); s1_2 += rotr32(s3_2, HM_R7);
                s6_2 ^= s0_2; s7_2 ^= s1_2;
                s6_2 = rotr32(s6_2, HM_R3); s7_2 = rotr32(s7_2, HM_R3);
                s4_2 += rotr32(s6_2, HM_R8); s5_2 += rotr32(s7_2, HM_R8);
                s2_2 ^= s4_2; s3_2 ^= s5_2;
                s2_2 = rotr32(s2_2, HM_R4); s3_2 = rotr32(s3_2, HM_R4);
                s0_3 += rotr32(s2_3, HM_R5); s1_3 += rotr32(s3_3, HM_R5);
                s6_3 ^= s0_3; s7_3 ^= s1_3;
                s6_3 = rotr32(s6_3, HM_R1); s7_3 = rotr32(s7_3, HM_R1);
                s4_3 += rotr32(s6_3, HM_R6); s5_3 += rotr32(s7_3, HM_R6);
                s2_3 ^= s4_3; s3_3 ^= s5_3;
                s2_3 = rotr32(s2_3, HM_R2); s3_3 = rotr32(s3_3, HM_R2);
                s0_3 ^= rotr32(s4_3, HM_R9); s1_3 ^= rotr32(s5_3, HM_R9);
                s0_3 += rotr32(s2_3, HM_R7); s1_3 += rotr32(s3_3, HM_R7);
                s6_3 ^= s0_3; s7_3 ^= s1_3;
                s6_3 = rotr32(s6_3, HM_R3); s7_3 = rotr32(s7_3, HM_R3);
                s4_3 += rotr32(s6_3, HM_R8); s5_3 += rotr32(s7_3, HM_R8);
                s2_3 ^= s4_3; s3_3 ^= s5_3;
                s2_3 = rotr32(s2_3, HM_R4); s3_3 = rotr32(s3_3, HM_R4);
            }

            // ShiftRows 4 组：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
            { uint32_t t = s0_0; s0_0 = s2_0; s2_0 = s7_0; s7_0 = s1_0; s1_0 = s5_0; s5_0 = s4_0; s4_0 = s3_0; s3_0 = s6_0; s6_0 = t; }
            { uint32_t t = s0_1; s0_1 = s2_1; s2_1 = s7_1; s7_1 = s1_1; s1_1 = s5_1; s5_1 = s4_1; s4_1 = s3_1; s3_1 = s6_1; s6_1 = t; }
            { uint32_t t = s0_2; s0_2 = s2_2; s2_2 = s7_2; s7_2 = s1_2; s1_2 = s5_2; s5_2 = s4_2; s4_2 = s3_2; s3_2 = s6_2; s6_2 = t; }
            { uint32_t t = s0_3; s0_3 = s2_3; s2_3 = s7_3; s7_3 = s1_3; s1_3 = s5_3; s5_3 = s4_3; s4_3 = s3_3; s3_3 = s6_3; s6_3 = t; }

            // AddRoundKey 4 组
            s0_0 ^= k0; s1_0 ^= k1; s2_0 ^= k2; s3_0 ^= k3; s4_0 ^= k4; s5_0 ^= k5; s6_0 ^= k6; s7_0 ^= k7;
            s0_1 ^= k0; s1_1 ^= k1; s2_1 ^= k2; s3_1 ^= k3; s4_1 ^= k4; s5_1 ^= k5; s6_1 ^= k6; s7_1 ^= k7;
            s0_2 ^= k0; s1_2 ^= k1; s2_2 ^= k2; s3_2 ^= k3; s4_2 ^= k4; s5_2 ^= k5; s6_2 ^= k6; s7_2 ^= k7;
            s0_3 ^= k0; s1_3 ^= k1; s2_3 ^= k2; s3_3 ^= k3; s4_3 ^= k4; s5_3 ^= k5; s6_3 ^= k6; s7_3 ^= k7;
            ki += 4;
        }

        // 输出白化，用输出白化密钥而非最后一轮轮密钥
        {
            int ki_out = 4 + rounds * 4;
            uint32_t ok0 = (uint32_t)keys[ki_out], ok1 = (uint32_t)(keys[ki_out] >> 32);
            uint32_t ok2 = (uint32_t)keys[ki_out + 1], ok3 = (uint32_t)(keys[ki_out + 1] >> 32);
            uint32_t ok4 = (uint32_t)keys[ki_out + 2], ok5 = (uint32_t)(keys[ki_out + 2] >> 32);
            uint32_t ok6 = (uint32_t)keys[ki_out + 3], ok7 = (uint32_t)(keys[ki_out + 3] >> 32);
            s0_0 ^= ok0; s1_0 ^= ok1; s2_0 ^= ok2; s3_0 ^= ok3; s4_0 ^= ok4; s5_0 ^= ok5; s6_0 ^= ok6; s7_0 ^= ok7;
            s0_1 ^= ok0; s1_1 ^= ok1; s2_1 ^= ok2; s3_1 ^= ok3; s4_1 ^= ok4; s5_1 ^= ok5; s6_1 ^= ok6; s7_1 ^= ok7;
            s0_2 ^= ok0; s1_2 ^= ok1; s2_2 ^= ok2; s3_2 ^= ok3; s4_2 ^= ok4; s5_2 ^= ok5; s6_2 ^= ok6; s7_2 ^= ok7;
            s0_3 ^= ok0; s1_3 ^= ok1; s2_3 ^= ok2; s3_3 ^= ok3; s4_3 ^= ok4; s5_3 ^= ok5; s6_3 ^= ok6; s7_3 ^= ok7;
        }

        // 写出 4 块密钥流并 XOR src
        int off = i * 32;
        writeU32LE(out + off, s0_0 ^ readU32LE(in + off));
        writeU32LE(out + off + 4, s1_0 ^ readU32LE(in + off + 4));
        writeU32LE(out + off + 8, s2_0 ^ readU32LE(in + off + 8));
        writeU32LE(out + off + 12, s3_0 ^ readU32LE(in + off + 12));
        writeU32LE(out + off + 16, s4_0 ^ readU32LE(in + off + 16));
        writeU32LE(out + off + 20, s5_0 ^ readU32LE(in + off + 20));
        writeU32LE(out + off + 24, s6_0 ^ readU32LE(in + off + 24));
        writeU32LE(out + off + 28, s7_0 ^ readU32LE(in + off + 28));
        off += 32;
        writeU32LE(out + off, s0_1 ^ readU32LE(in + off));
        writeU32LE(out + off + 4, s1_1 ^ readU32LE(in + off + 4));
        writeU32LE(out + off + 8, s2_1 ^ readU32LE(in + off + 8));
        writeU32LE(out + off + 12, s3_1 ^ readU32LE(in + off + 12));
        writeU32LE(out + off + 16, s4_1 ^ readU32LE(in + off + 16));
        writeU32LE(out + off + 20, s5_1 ^ readU32LE(in + off + 20));
        writeU32LE(out + off + 24, s6_1 ^ readU32LE(in + off + 24));
        writeU32LE(out + off + 28, s7_1 ^ readU32LE(in + off + 28));
        off += 32;
        writeU32LE(out + off, s0_2 ^ readU32LE(in + off));
        writeU32LE(out + off + 4, s1_2 ^ readU32LE(in + off + 4));
        writeU32LE(out + off + 8, s2_2 ^ readU32LE(in + off + 8));
        writeU32LE(out + off + 12, s3_2 ^ readU32LE(in + off + 12));
        writeU32LE(out + off + 16, s4_2 ^ readU32LE(in + off + 16));
        writeU32LE(out + off + 20, s5_2 ^ readU32LE(in + off + 20));
        writeU32LE(out + off + 24, s6_2 ^ readU32LE(in + off + 24));
        writeU32LE(out + off + 28, s7_2 ^ readU32LE(in + off + 28));
        off += 32;
        writeU32LE(out + off, s0_3 ^ readU32LE(in + off));
        writeU32LE(out + off + 4, s1_3 ^ readU32LE(in + off + 4));
        writeU32LE(out + off + 8, s2_3 ^ readU32LE(in + off + 8));
        writeU32LE(out + off + 12, s3_3 ^ readU32LE(in + off + 12));
        writeU32LE(out + off + 16, s4_3 ^ readU32LE(in + off + 16));
        writeU32LE(out + off + 20, s5_3 ^ readU32LE(in + off + 20));
        writeU32LE(out + off + 24, s6_3 ^ readU32LE(in + off + 24));
        writeU32LE(out + off + 28, s7_3 ^ readU32LE(in + off + 28));
    }

    // 尾部不足 4 块，逐块标量加密 + xorWords
    if (i < n) {
        uint8_t ctrBuf[32];
        std::memcpy(ctrBuf, counter, 24);
        for (; i < n; i++) {
            writeU64LE(ctrBuf + 24, baseCtr + (uint64_t)i);
            uint8_t ks[32];
            blockEncrypt(ctrBuf, ks, c);
            int off = i * 32;
            xorWords(in + off, ks, out + off, 32);
        }
    }
}
// ==================== 统一对外接口 ====================
// 对外只有一个 Bastion_Execute 入口和一组增量调用，参数全部放进 BastionRequest

namespace {

// 回调读取的单块大小
constexpr int64_t kStreamChunk = 4 * 1024 * 1024;
// 处理器内部单次处理的大小，避免一次占用过多内存
constexpr int64_t kProcChunk = 1024 * 1024;

// 统一输出，内存和回调两种目标走同一套计数
struct SinkWriter {
    BastionSink sink;
    int64_t written = 0;
    int32_t error = BASTION_OK;

    bool write(const uint8_t* p, int64_t n) {
        if (n <= 0) return true;
        if (sink.mem != nullptr) {
            if (n > sink.memCap - written) {
                error = BASTION_E_BUFFER;
                return false;
            }
            std::memcpy(sink.mem + written, p, (size_t)n);
        } else if (sink.write != nullptr) {
            if (sink.write(sink.writeCtx, p, n) != n) {
                error = BASTION_E_IO;
                return false;
            }
        } else {
            error = BASTION_E_ARG;
            return false;
        }
        written += n;
        return true;
    }
};

// 统一输入，内存模式直接拷贝，回调模式负责把缓冲读满
struct SourceReader {
    BastionSource src;
    int64_t pos = 0;
    bool memMode = false;

    void init(const BastionSource& s) {
        src = s;
        memMode = (s.mem != nullptr);
    }

    // 返回实际读到的字节数，-1 表示出错；eof 表示数据已经读完
    int64_t read(uint8_t* buf, int64_t len, bool& eof) {
        eof = false;
        if (len <= 0) {
            eof = true;
            return 0;
        }
        if (memMode) {
            int64_t remain = src.memLen - pos;
            int64_t n = remain < len ? remain : len;
            if (n > 0) std::memcpy(buf, src.mem + pos, (size_t)n);
            pos += n;
            eof = (pos >= src.memLen);
            return n;
        }
        if (src.read == nullptr) return -1;
        int64_t got = 0;
        while (got < len) {
            int64_t n = src.read(src.readCtx, buf + got, len - got);
            if (n < 0) return -1;
            if (n == 0) {
                eof = true;
                break;
            }
            // 回调报的长度超过请求长度时会写越界，按错误处理
            if (n > len - got) return -1;
            got += n;
        }
        return got;
    }
};

// CTR 从任意字节偏移开始异或，counter 前 24 字节是 nonce，后 8 字节是起始计数器
// 偏移按无符号处理：调用方传进来的累计偏移即使相加溢出也不会出现负的块内偏移
void ctrCryptAt(const BlockCipher& c, const uint8_t* baseCounter, uint64_t byteOffset,
                const uint8_t* in, uint8_t* out, int64_t len) {
    if (len <= 0) return;

    uint64_t base = readU64LE(baseCounter + 24) + byteOffset / 32;
    int skip = (int)(byteOffset % 32);
    int64_t pos = 0;
    uint8_t ctr[32];

    // 起始位置不在块边界，先取一个密钥流块把块内剩余部分消化掉
    if (skip != 0) {
        std::memcpy(ctr, baseCounter, 24);
        writeU64LE(ctr + 24, base);
        uint8_t ks[32];
        blockEncrypt(ctr, ks, c);
        int n = 32 - skip;
        if ((int64_t)n > len) n = (int)len;
        for (int i = 0; i < n; i++) out[i] = in[i] ^ ks[skip + i];
        pos = n;
        base++;
    }

    // 剩余部分按 64MB 一段交给批量 CTR，内部自己再按 SIMD 和多核分发
    while (pos < len) {
        int64_t remain = len - pos;
        int chunk = remain > (int64_t)64 * 1024 * 1024 ? 64 * 1024 * 1024 : (int)remain;
        std::memcpy(ctr, baseCounter, 24);
        writeU64LE(ctr + 24, base);
        ctrCrypt(c, ctr, in + pos, out + pos, chunk);
        base += (uint64_t)((chunk + 31) / 32);
        pos += chunk;
    }
}

// 分块处理器基类，一次性执行和增量执行共用同一套状态机
struct StreamProc {
    SinkWriter out;
    explicit StreamProc(const BastionSink& sink) { out.sink = sink; }
    virtual ~StreamProc() {}
    virtual bool update(const uint8_t* in, int64_t len) = 0;
    // 返回 0 成功，负数是错误码，1 是 AEAD 认证失败
    virtual int32_t finish() = 0;
};

// CTR：计数器和偏移一起推进，天然可以任意分块
class CtrProc : public StreamProc {
public:
    BlockCipher cipher;
    uint8_t counter[32] = {0};
    int64_t baseOffset;
    int64_t consumed = 0;
    std::vector<uint8_t> buf;

    CtrProc(const BastionRequest& req) : StreamProc(req.dst), baseOffset(req.offset) {
        cipher.rounds = DEFAULT_ROUNDS;
        expandKey(&cipher, req.key);
        std::memcpy(counter, req.iv, 24);
        buf.resize((size_t)kProcChunk);
    }

    ~CtrProc() override { secureZero(&cipher, sizeof(cipher)); }

    bool update(const uint8_t* in, int64_t len) override {
        while (len > 0) {
            int64_t n = len < kProcChunk ? len : kProcChunk;
            ctrCryptAt(cipher, counter, (uint64_t)baseOffset + (uint64_t)consumed, in, buf.data(), n);
            if (!out.write(buf.data(), n)) return false;
            consumed += n;
            in += n;
            len -= n;
        }
        return true;
    }

    int32_t finish() override { return 0; }
};

// CBC 加密：不足一块的尾巴留到 finish，最后补 PKCS#7
class CbcEncProc : public StreamProc {
public:
    BlockCipher cipher;
    uint8_t prev[32];
    uint8_t carry[32] = {0};
    int carryLen = 0;

    CbcEncProc(const BastionRequest& req) : StreamProc(req.dst) {
        cipher.rounds = DEFAULT_ROUNDS;
        expandKey(&cipher, req.key);
        std::memcpy(prev, req.iv, 32);
    }

    ~CbcEncProc() override { secureZero(&cipher, sizeof(cipher)); }

    bool pushBlock(const uint8_t* blk) {
        uint8_t x[32], y[32];
        for (int i = 0; i < 32; i++) x[i] = blk[i] ^ prev[i];
        blockEncrypt(x, y, cipher);
        std::memcpy(prev, y, 32);
        return out.write(y, 32);
    }

    bool update(const uint8_t* in, int64_t len) override {
        // 先补齐上次剩下的不足一块
        if (carryLen > 0) {
            int64_t take = 32 - carryLen;
            if (take > len) take = len;
            std::memcpy(carry + carryLen, in, (size_t)take);
            carryLen += (int)take;
            in += take;
            len -= take;
            if (carryLen == 32) {
                if (!pushBlock(carry)) return false;
                carryLen = 0;
            }
        }
        int64_t fullBytes = (len / 32) * 32;
        for (int64_t off = 0; off < fullBytes; off += 32) {
            if (!pushBlock(in + off)) return false;
        }
        int64_t remain = len - fullBytes;
        if (remain > 0) {
            std::memcpy(carry, in + fullBytes, (size_t)remain);
            carryLen = (int)remain;
        }
        return true;
    }

    int32_t finish() override {
        int padLen = 32 - carryLen;
        for (int i = carryLen; i < 32; i++) carry[i] = (uint8_t)padLen;
        if (!pushBlock(carry)) return out.error;
        carryLen = 0;
        return 0;
    }
};

// CBC 解密：最后一块先扣住，收尾时才能校验填充
class CbcDecProc : public StreamProc {
public:
    BlockCipher cipher;
    uint8_t prev[32];
    uint8_t pending[32];
    uint8_t carry[32] = {0};
    int carryLen = 0;
    bool hasPending = false;

    CbcDecProc(const BastionRequest& req) : StreamProc(req.dst) {
        cipher.rounds = DEFAULT_ROUNDS;
        expandKey(&cipher, req.key);
        std::memcpy(prev, req.iv, 32);
    }

    ~CbcDecProc() override { secureZero(&cipher, sizeof(cipher)); }

    // 解密一个完整密文块并写出明文，prev 更新成当前密文块
    bool emit(const uint8_t* blk) {
        uint8_t dec[32], plain[32];
        blockDecrypt(blk, dec, cipher);
        for (int i = 0; i < 32; i++) plain[i] = dec[i] ^ prev[i];
        std::memcpy(prev, blk, 32);
        return out.write(plain, 32);
    }

    bool feedBlock(const uint8_t* blk) {
        if (hasPending) {
            if (!emit(pending)) return false;
        }
        std::memcpy(pending, blk, 32);
        hasPending = true;
        return true;
    }

    bool update(const uint8_t* in, int64_t len) override {
        if (carryLen > 0) {
            int64_t take = 32 - carryLen;
            if (take > len) take = len;
            std::memcpy(carry + carryLen, in, (size_t)take);
            carryLen += (int)take;
            in += take;
            len -= take;
            if (carryLen == 32) {
                if (!feedBlock(carry)) return false;
                carryLen = 0;
            }
        }
        int64_t fullBytes = (len / 32) * 32;
        for (int64_t off = 0; off < fullBytes; off += 32) {
            if (!feedBlock(in + off)) return false;
        }
        int64_t remain = len - fullBytes;
        if (remain > 0) {
            std::memcpy(carry, in + fullBytes, (size_t)remain);
            carryLen = (int)remain;
        }
        return true;
    }

    int32_t finish() override {
        // 密文必须是 32 的整数倍，尾部零头说明数据被截断
        if (carryLen != 0 || !hasPending) return BASTION_E_DATA;

        uint8_t dec[32], plain[32];
        blockDecrypt(pending, dec, cipher);
        for (int i = 0; i < 32; i++) plain[i] = dec[i] ^ prev[i];

        // 常量时间校验 PKCS#7 填充
        int padLen = plain[31];
        uint32_t pad = (uint32_t)padLen;
        uint8_t bad = (uint8_t)((((pad - 1) >> 31) | ((32u - pad) >> 31)) & 1);
        for (int i = 0; i < 32; i++) {
            uint8_t b = plain[31 - i];
            uint32_t idxDiff = (uint32_t)((int32_t)(padLen - i - 1));
            uint8_t mask = (uint8_t)0 - (uint8_t)((idxDiff >> 31) ^ 1);
            bad |= (b ^ (uint8_t)padLen) & mask;
        }
        if (bad != 0) return BASTION_E_DATA;

        int writeLen = 32 - padLen;
        if (writeLen > 0 && !out.write(plain, writeLen)) return out.error;
        return 0;
    }
};

// XTS：始终扣住最后 32 字节，收尾时再做密文窃取
class XtsProc : public StreamProc {
public:
    BlockCipher c1, c2;
    uint8_t tweak[32] = {0};
    uint8_t hold[64] = {0};
    int holdLen = 0;
    bool encrypt;
    std::vector<uint8_t> buf;

    XtsProc(const BastionRequest& req) : StreamProc(req.dst), encrypt(req.mode == BASTION_MODE_ENCRYPT) {
        c1.rounds = DEFAULT_ROUNDS;
        c2.rounds = DEFAULT_ROUNDS;
        expandKey(&c1, req.key);
        expandKey(&c2, req.key2);
        writeU64LE(tweak + 24, req.sector);
        blockEncrypt(tweak, tweak, c2);
        buf.resize((size_t)kProcChunk);
    }

    ~XtsProc() override {
        secureZero(&c1, sizeof(c1));
        secureZero(&c2, sizeof(c2));
    }

    // 处理一个完整块，tweak 往前走一格
    bool pushBlock(const uint8_t* blk) {
        uint8_t t[32], y[32];
        std::memcpy(t, tweak, 32);
        xtsProcessSegment(c1, t, blk, y, 1, encrypt, t);
        std::memcpy(tweak, t, 32);
        return out.write(y, 32);
    }

    bool update(const uint8_t* in, int64_t len) override {
        const uint8_t* p = in;
        int64_t n = len;

// 先把 hold 补满 64 字节再输出，只保留后 32 字节继续扣住，不足一块时等着不能丢尾部数据
        if (n > 0 && holdLen < 64) {
            int64_t take = 64 - holdLen;
            if (take > n) take = n;
            std::memcpy(hold + holdLen, p, (size_t)take);
            holdLen += (int)take;
            p += take;
            n -= take;
        }
        if (holdLen == 64 && n > 0) {
            if (!pushBlock(hold)) return false;
            std::memcpy(hold, hold + 32, 32);
            holdLen = 32;
        }
        // hold 里第二块后面至少还有 32 字节时才能处理它，保证收尾仍够一块做窃取
        if (holdLen == 32 && n >= 32) {
            if (!pushBlock(hold)) return false;
            holdLen = 0;
        }

        // 中间大段数据整块处理，末尾始终留 32..63 字节给密文窃取
        if (holdLen == 0) {
            while (n > 32) {
                int64_t procBytes = ((n - 32) / 32) * 32;
                if (procBytes == 0) break;
                if (procBytes > kProcChunk) procBytes = (kProcChunk / 32) * 32;
                uint8_t t[32];
                std::memcpy(t, tweak, 32);
                xtsProcessSegment(c1, t, p, buf.data(), (int)(procBytes / 32), encrypt, t);
                std::memcpy(tweak, t, 32);
                if (!out.write(buf.data(), procBytes)) return false;
                p += procBytes;
                n -= procBytes;
            }
        }
        if (n > 0) {
            std::memcpy(hold + holdLen, p, (size_t)n);
            holdLen += (int)n;
        }
        return true;
    }

    int32_t finish() override {
        if (holdLen < 32) return BASTION_E_DATA;

        uint8_t tmp[64];
        int fullBlocks = holdLen / 32;
        int partial = holdLen % 32;
        int processBlocks = fullBlocks;
        uint8_t t[32];
        std::memcpy(t, tweak, 32);
        if (partial > 0) processBlocks = fullBlocks - 1;
        if (processBlocks > 0) {
            xtsProcessSegment(c1, t, hold, tmp, processBlocks, encrypt, t);
        }
        if (partial > 0) {
            xtsCiphertextSteal(c1, hold, tmp, fullBlocks, partial, t, encrypt);
        }
        std::memcpy(tweak, t, 32);
        return out.write(tmp, holdLen) ? 0 : out.error;
    }
};

// 哈希：吸收完在收尾时输出 32 字节摘要
class HashProc : public StreamProc {
public:
    Hash h;

    explicit HashProc(const BastionRequest& req) : StreamProc(req.dst) { hashInit(&h); }
    ~HashProc() override { secureZero(&h, sizeof(h)); }

    bool update(const uint8_t* in, int64_t len) override {
        hashWrite64(&h, in, len);
        return true;
    }

    int32_t finish() override {
        uint8_t digest[32];
        hashSum(&h, digest);
        return out.write(digest, 32) ? 0 : out.error;
    }
};

// MAC：吸收完在收尾时输出 32 字节认证码
class MacProc : public StreamProc {
public:
    HMACCtx hmac;

    explicit MacProc(const BastionRequest& req) : StreamProc(req.dst) {
        hmacInit(&hmac, req.key, req.keyLen);
    }
    ~MacProc() override { secureZero(&hmac, sizeof(hmac)); }

    bool update(const uint8_t* in, int64_t len) override {
        int64_t pos = 0;
        while (pos < len) {
            int n = (len - pos) > 0x7FFFFFFF ? 0x7FFFFFFF : (int)(len - pos);
            hmacWrite(&hmac, in + pos, n);
            pos += n;
        }
        return true;
    }

    int32_t finish() override {
        uint8_t mac[32];
        hmacFinal(&hmac, mac);
        return out.write(mac, 32) ? 0 : out.error;
    }
};

// XOF 输出：把状态当密钥，零块做 CTR 展开，支持从任意输出偏移续取
bool xofGenerateInto(const uint8_t state[32], const BastionSink& sink, int64_t offset, int64_t length) {
    BlockCipher c;
    c.rounds = DEFAULT_ROUNDS;
    expandKey(&c, state);

    uint8_t counter[32] = {0};
    SinkWriter out;
    out.sink = sink;

    std::vector<uint8_t> zeros((size_t)kProcChunk, 0);
    std::vector<uint8_t> buf((size_t)kProcChunk);

    int64_t done = 0;
    bool ok = true;
    while (done < length) {
        int64_t n = (length - done) < kProcChunk ? (length - done) : kProcChunk;
        ctrCryptAt(c, counter, (uint64_t)offset + (uint64_t)done, zeros.data(), buf.data(), n);
        if (!out.write(buf.data(), n)) {
            ok = false;
            break;
        }
        done += n;
    }
    secureZero(&c, sizeof(c));
    secureZero(zeros.data(), zeros.size());
    secureZero(buf.data(), buf.size());
    return ok;
}

// XOF 分块处理器：输入边吸收，收尾时再吐指定长度的输出
class XofProc : public StreamProc {
public:
    Hash h;
    int64_t outLen;
    int64_t offset;

    explicit XofProc(const BastionRequest& req)
        : StreamProc(req.dst), outLen(req.outLen), offset(req.offset) {
        hashInit(&h);
    }
    ~XofProc() override { secureZero(&h, sizeof(h)); }

    bool update(const uint8_t* in, int64_t len) override {
        hashWrite64(&h, in, len);
        return true;
    }

    int32_t finish() override {
        if (outLen <= 0) return 0;
        uint8_t state[32];
        hashSum(&h, state);
        bool ok = xofGenerateInto(state, out.sink, offset, outLen);
        secureZero(state, 32);
        if (!ok) return out.error != BASTION_OK ? out.error : BASTION_E_BUFFER;
        out.written = outLen;
        return 0;
    }
};

// AEAD 加密：加密和算标签放在两个线程里流水，避免大文件多算一遍时间
class AeadSealProc : public StreamProc {
public:
    BlockCipher cipher;
    HMACCtx hmac;
    uint8_t counter[32] = {0};
    int64_t baseOffset;
    int64_t consumed = 0;
    int64_t adLen;
    uint8_t* outTag;
    int32_t outTagLen;

    std::unique_ptr<uint8_t[]> slot[2];
    int slotState[2] = {0, 0};
    int slotLen[2] = {0, 0};
    std::mutex mtx;
    std::condition_variable cvProduce;
    std::condition_variable cvConsume;
    std::thread worker;
    bool stopping = false;
    bool failed = false;
    int cur = 0;

    AeadSealProc(const BastionRequest& req) : StreamProc(req.dst), baseOffset(req.offset) {
        adLen = req.adLen;
        outTag = req.outTag;
        outTagLen = req.outTagLen;

        uint8_t encKey[32], macKey[32];
        deriveAEADKeys(req.key, req.keyLen, req.iv, req.ivLen, encKey, macKey);
        cipher.rounds = DEFAULT_ROUNDS;
        expandKey(&cipher, encKey);
        hmacInit(&hmac, macKey, 32);
        if (req.adLen > 0) hmacWrite(&hmac, req.ad, req.adLen);
        secureZero(encKey, 32);
        secureZero(macKey, 32);

        std::memcpy(counter, req.iv, 24);
        slot[0].reset(new uint8_t[(size_t)kProcChunk]);
        slot[1].reset(new uint8_t[(size_t)kProcChunk]);
        worker = std::thread([this] { workerLoop(); });
    }

    ~AeadSealProc() override {
        stopWorker();
        secureZero(&cipher, sizeof(cipher));
        secureZero(&hmac, sizeof(hmac));
    }

    void workerLoop() {
        int s = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mtx);
            cvConsume.wait(lk, [&] { return slotState[s] == 1 || stopping; });
            if (slotState[s] == 1) {
                hmacWrite(&hmac, slot[s].get(), slotLen[s]);
                slotState[s] = 0;
                lk.unlock();
                cvProduce.notify_one();
                s ^= 1;
            } else {
                // 收尾时把还没消费的槽位处理掉
                for (int k = 0; k < 2; k++) {
                    if (slotState[k] == 1) {
                        hmacWrite(&hmac, slot[k].get(), slotLen[k]);
                        slotState[k] = 0;
                    }
                }
                break;
            }
        }
    }

    void stopWorker() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stopping = true;
        }
        cvConsume.notify_all();
        if (worker.joinable()) worker.join();
    }

    bool update(const uint8_t* in, int64_t len) override {
        while (len > 0) {
            int64_t n = len < kProcChunk ? len : kProcChunk;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cvProduce.wait(lk, [&] { return slotState[cur] == 0 || failed; });
                if (failed) return false;
            }
            // 用累计字节偏移定位密钥流，分块大小不是 32 的整数倍时也能接着上一块继续
            ctrCryptAt(cipher, counter, (uint64_t)baseOffset + (uint64_t)consumed, in, slot[cur].get(), n);
            if (!out.write(slot[cur].get(), n)) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    failed = true;
                }
                cvProduce.notify_all();
                return false;
            }
            consumed += n;
            {
                std::lock_guard<std::mutex> lk(mtx);
                slotLen[cur] = (int)n;
                slotState[cur] = 1;
            }
            cvConsume.notify_one();
            cur ^= 1;
            in += n;
            len -= n;
        }
        return true;
    }

    int32_t finish() override {
        stopWorker();
        if (failed) return out.error != BASTION_OK ? out.error : BASTION_E_IO;

        int64_t ctLen = out.written;
        uint8_t lenBuf[16];
        writeU64LE(lenBuf, (uint64_t)adLen);
        writeU64LE(lenBuf + 8, (uint64_t)ctLen);
        hmacWrite(&hmac, lenBuf, 16);

        uint8_t fullTag[32];
        hmacFinal(&hmac, fullTag);
        int32_t code = 0;
        if (outTag != nullptr) {
            if (outTagLen < (int32_t)Bastion::TAG_SIZE) {
                code = BASTION_E_ARG;
            } else {
                std::memcpy(outTag, fullTag, Bastion::TAG_SIZE);
            }
        } else if (!out.write(fullTag, Bastion::TAG_SIZE)) {
            code = out.error;
        }
        secureZero(fullTag, 32);
        return code;
    }
};

// AEAD 解密：密文一边算标签一边解密，收尾时比较标签
class AeadOpenProc : public StreamProc {
public:
    BlockCipher cipher;
    HMACCtx hmac;
    uint8_t counter[32] = {0};
    int64_t baseOffset;
    int64_t consumed = 0;
    int64_t adLen;
    uint8_t expected[Bastion::TAG_SIZE];

    std::unique_ptr<uint8_t[]> slot[2];
    std::unique_ptr<uint8_t[]> plainBuf;
    int slotState[2] = {0, 0};
    int slotLen[2] = {0, 0};
    std::mutex mtx;
    std::condition_variable cvProduce;
    std::condition_variable cvConsume;
    std::thread worker;
    bool stopping = false;
    bool failed = false;
    int cur = 0;

    AeadOpenProc(const BastionRequest& req) : StreamProc(req.dst), baseOffset(req.offset) {
        adLen = req.adLen;

        uint8_t encKey[32], macKey[32];
        deriveAEADKeys(req.key, req.keyLen, req.iv, req.ivLen, encKey, macKey);
        cipher.rounds = DEFAULT_ROUNDS;
        expandKey(&cipher, encKey);
        hmacInit(&hmac, macKey, 32);
        if (req.adLen > 0) hmacWrite(&hmac, req.ad, req.adLen);
        secureZero(encKey, 32);
        secureZero(macKey, 32);

        std::memcpy(expected, req.tag, Bastion::TAG_SIZE);
        std::memcpy(counter, req.iv, 24);
        slot[0].reset(new uint8_t[(size_t)kProcChunk]);
        slot[1].reset(new uint8_t[(size_t)kProcChunk]);
        plainBuf.reset(new uint8_t[(size_t)kProcChunk]);
        worker = std::thread([this] { workerLoop(); });
    }

    ~AeadOpenProc() override {
        stopWorker();
        secureZero(&cipher, sizeof(cipher));
        secureZero(&hmac, sizeof(hmac));
    }

    void workerLoop() {
        int s = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mtx);
            cvConsume.wait(lk, [&] { return slotState[s] == 1 || stopping; });
            if (slotState[s] == 1) {
                hmacWrite(&hmac, slot[s].get(), slotLen[s]);
                slotState[s] = 0;
                lk.unlock();
                cvProduce.notify_one();
                s ^= 1;
            } else {
                for (int k = 0; k < 2; k++) {
                    if (slotState[k] == 1) {
                        hmacWrite(&hmac, slot[k].get(), slotLen[k]);
                        slotState[k] = 0;
                    }
                }
                break;
            }
        }
    }

    void stopWorker() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stopping = true;
        }
        cvConsume.notify_all();
        if (worker.joinable()) worker.join();
    }

    bool update(const uint8_t* in, int64_t len) override {
        while (len > 0) {
            int64_t n = len < kProcChunk ? len : kProcChunk;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cvProduce.wait(lk, [&] { return slotState[cur] == 0 || failed; });
                if (failed) return false;
            }
            std::memcpy(slot[cur].get(), in, (size_t)n);
            {
                std::lock_guard<std::mutex> lk(mtx);
                slotLen[cur] = (int)n;
                slotState[cur] = 1;
            }
            cvConsume.notify_one();

            // 同加密侧：按累计字节偏移续接密钥流，分块不必按 32 字节对齐
            ctrCryptAt(cipher, counter, (uint64_t)baseOffset + (uint64_t)consumed, slot[cur].get(), plainBuf.get(), n);
            if (!out.write(plainBuf.get(), n)) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    failed = true;
                }
                cvProduce.notify_all();
                return false;
            }
            consumed += n;
            cur ^= 1;
            in += n;
            len -= n;
        }
        return true;
    }

    int32_t finish() override {
        stopWorker();
        if (failed) return out.error != BASTION_OK ? out.error : BASTION_E_IO;

        uint8_t lenBuf[16];
        writeU64LE(lenBuf, (uint64_t)adLen);
        writeU64LE(lenBuf + 8, (uint64_t)out.written);
        hmacWrite(&hmac, lenBuf, 16);

        uint8_t fullTag[32];
        hmacFinal(&hmac, fullTag);
        bool ok = constantTimeCompare(fullTag, expected, Bastion::TAG_SIZE);
        secureZero(fullTag, 32);
        return ok ? 0 : BASTION_AUTH_FAIL;
    }
};

// HKDF：输出长度受 255 个哈希块限制
bool hkdfDerive(const BastionRequest& req, SinkWriter& out) {
    uint8_t prk[32];
    hkdfExtract(req.key, req.keyLen, req.salt, req.saltLen, prk);
    std::vector<uint8_t> buf((size_t)req.outLen);
    bool ok = hkdfExpand(prk, req.info, req.infoLen, (int)req.outLen, buf.data());
    secureZero(prk, 32);
    if (!ok) {
        secureZero(buf.data(), buf.size());
        return false;
    }
    bool written = out.write(buf.data(), req.outLen);
    secureZero(buf.data(), buf.size());
    return written;
}

// PBKDF2：按输出块逐个算，块之间互相独立
bool pbkdf2Derive(const BastionRequest& req, SinkWriter& out) {
    // 负数长度会把下面的缓冲大小算错，入口已经拦过一次，这里再守一道
    if (req.saltLen < 0 || req.keyLen < 0) return false;
    int64_t keyLength = req.outLen;
    int numBlocks = (int)((keyLength + 31) / 32);
    std::vector<uint8_t> input((size_t)req.saltLen + 4);
    int64_t offset = 0;

    for (int blockIdx = 1; blockIdx <= numBlocks; blockIdx++) {
        int inputLen = 0;
        if (req.saltLen > 0) {
            std::memcpy(input.data(), req.salt, (size_t)req.saltLen);
            inputLen = req.saltLen;
        }
        // 块索引按大端写入，RFC 2898 规定
        input[inputLen] = (uint8_t)(blockIdx >> 24);
        input[inputLen + 1] = (uint8_t)(blockIdx >> 16);
        input[inputLen + 2] = (uint8_t)(blockIdx >> 8);
        input[inputLen + 3] = (uint8_t)blockIdx;
        inputLen += 4;

        uint8_t uPrev[32];
        hmacCompute(req.key, req.keyLen, input.data(), inputLen, uPrev);
        uint8_t accumulator[32];
        std::memcpy(accumulator, uPrev, 32);

        // 用 int64 计数：iterations 取到 INT_MAX 时 int 自增会溢出成负数
        for (int64_t j = 1; j < (int64_t)req.iterations; j++) {
            uint8_t uCurr[32];
            hmacCompute(req.key, req.keyLen, uPrev, 32, uCurr);
            for (int k = 0; k < 32; k++) accumulator[k] ^= uCurr[k];
            std::memcpy(uPrev, uCurr, 32);
        }

        int64_t remain = keyLength - offset;
        int copyLen = remain > 32 ? 32 : (int)remain;
        bool ok = out.write(accumulator, copyLen);
        offset += copyLen;

        secureZero(uPrev, 32);
        secureZero(accumulator, 32);
        if (!ok) return false;
    }
    return true;
}

// DeriveKey：context + 0x00 + 密钥材料做哈希，超过 32 字节用 CTR 扩展
bool deriveKeyMaterial(const BastionRequest& req, SinkWriter& out) {
    std::vector<uint8_t> input((size_t)req.infoLen + 1 + (size_t)req.src.memLen);
    if (req.infoLen > 0) std::memcpy(input.data(), req.info, (size_t)req.infoLen);
    input[req.infoLen] = 0x00;
    if (req.src.memLen > 0) {
        std::memcpy(input.data() + req.infoLen + 1, req.src.mem, (size_t)req.src.memLen);
    }

    uint8_t baseKey[32];
    Hash h;
    hashInit(&h);
    hashWrite(&h, input.data(), (int)input.size());
    hashSum(&h, baseKey);
    secureZero(input.data(), input.size());

    bool ok = true;
    if (req.outLen <= 32) {
        ok = out.write(baseKey, req.outLen);
    } else {
        BlockCipher c;
        c.rounds = DEFAULT_ROUNDS;
        expandKey(&c, baseKey);
        uint8_t counter[32] = {0};
        std::vector<uint8_t> zeros((size_t)kProcChunk, 0);
        std::vector<uint8_t> buf((size_t)kProcChunk);
        int64_t done = 0;
        uint64_t baseCtr = 0;
        while (done < req.outLen) {
            int64_t n = (req.outLen - done) < kProcChunk ? (req.outLen - done) : kProcChunk;
            writeU64LE(counter + 24, baseCtr);
            ctrCrypt(c, counter, zeros.data(), buf.data(), (int)n);
            if (!out.write(buf.data(), n)) {
                ok = false;
                break;
            }
            baseCtr += (uint64_t)((n + 31) / 32);
            done += n;
        }
        secureZero(&c, sizeof(c));
        secureZero(buf.data(), buf.size());
    }
    secureZero(baseKey, 32);
    return ok;
}

// 一次执行的内部结果，processed 是输入字节数，written 是输出字节数
struct ExecResult {
    int32_t code = BASTION_OK;
    int64_t processed = 0;
    int64_t written = 0;
};

bool hasSource(const BastionRequest& r) {
    return r.src.mem != nullptr || r.src.read != nullptr;
}

bool hasSink(const BastionRequest& r) {
    return r.dst.mem != nullptr || r.dst.write != nullptr;
}

// 参数检查，requireSource 为 false 时只检查算法参数，供增量入口使用
int32_t validateRequest(const BastionRequest& r, bool requireSource) {
    if (r.structSize != sizeof(BastionRequest)) return BASTION_E_ARG;
    if (r.alg < BASTION_ALG_BLOCK || r.alg > BASTION_ALG_RANDOM) return BASTION_E_ARG;
    if (!hasSink(r)) return BASTION_E_ARG;
    if (r.src.mem != nullptr && r.src.memLen < 0) return BASTION_E_ARG;
    if (r.dst.mem != nullptr && r.dst.memCap < 0) return BASTION_E_ARG;
    if (requireSource && r.alg != BASTION_ALG_RANDOM && r.alg != BASTION_ALG_KDF && !hasSource(r)) {
        return BASTION_E_ARG;
    }
    if (r.offset < 0) return BASTION_E_ARG;

    // 输出与输入重叠的规则：只有分组、CTR、XTS 和 CBC 加密允许原地处理
    if (r.src.mem != nullptr && r.dst.mem != nullptr && r.src.mem == r.dst.mem) {
        if (r.alg == BASTION_ALG_AEAD || r.alg == BASTION_ALG_HASH ||
            r.alg == BASTION_ALG_MAC || r.alg == BASTION_ALG_XOF ||
            r.alg == BASTION_ALG_KDF) {
            return BASTION_E_ARG;
        }
        if (r.alg == BASTION_ALG_CBC && r.mode == BASTION_MODE_DECRYPT) {
            return BASTION_E_ARG;
        }
    }

    switch (r.alg) {
    case BASTION_ALG_BLOCK:
        if (r.mode != BASTION_MODE_ENCRYPT && r.mode != BASTION_MODE_DECRYPT) return BASTION_E_ARG;
        if (r.key == nullptr || r.keyLen != Bastion::KEY_SIZE) return BASTION_E_ARG;
        if (r.src.mem == nullptr || r.src.memLen != (int64_t)Bastion::BLOCK_SIZE) return BASTION_E_ARG;
        if (r.dst.mem && r.dst.memCap < (int64_t)Bastion::BLOCK_SIZE) return BASTION_E_BUFFER;
        break;

    case BASTION_ALG_CTR:
        if (r.key == nullptr || r.keyLen != Bastion::KEY_SIZE) return BASTION_E_ARG;
        if (r.iv == nullptr || r.ivLen != Bastion::NONCE_SIZE) return BASTION_E_ARG;
        break;

    case BASTION_ALG_CBC:
        if (r.mode != BASTION_MODE_ENCRYPT && r.mode != BASTION_MODE_DECRYPT) return BASTION_E_ARG;
        if (r.key == nullptr || r.keyLen != Bastion::KEY_SIZE) return BASTION_E_ARG;
        if (r.iv == nullptr || r.ivLen != Bastion::BLOCK_SIZE) return BASTION_E_ARG;
        if (r.offset != 0) return BASTION_E_UNSUPPORTED;
        if (r.src.mem && r.mode == BASTION_MODE_DECRYPT &&
            r.src.memLen % (int64_t)Bastion::BLOCK_SIZE != 0) return BASTION_E_DATA;
        break;

    case BASTION_ALG_XTS:
        if (r.mode != BASTION_MODE_ENCRYPT && r.mode != BASTION_MODE_DECRYPT) return BASTION_E_ARG;
        if (r.key == nullptr || r.keyLen != Bastion::KEY_SIZE) return BASTION_E_ARG;
        if (r.key2 == nullptr || r.key2Len != Bastion::KEY_SIZE) return BASTION_E_ARG;
        if (r.offset != 0) return BASTION_E_UNSUPPORTED;
        break;

    case BASTION_ALG_AEAD:
        if (r.mode != BASTION_MODE_SEAL && r.mode != BASTION_MODE_OPEN) return BASTION_E_ARG;
        if (r.key == nullptr || r.keyLen != Bastion::KEY_SIZE) return BASTION_E_ARG;
        if (r.iv == nullptr || r.ivLen != Bastion::NONCE_SIZE) return BASTION_E_ARG;
        if (r.ad == nullptr && r.adLen > 0) return BASTION_E_ARG;
        if (r.adLen < 0) return BASTION_E_ARG;
        if (r.mode == BASTION_MODE_SEAL) {
            if (r.outTag != nullptr && r.outTagLen < (int32_t)Bastion::TAG_SIZE) return BASTION_E_ARG;
        } else {
            if (r.tag != nullptr && r.tagLen != (int32_t)Bastion::TAG_SIZE) return BASTION_E_ARG;
            if (r.tag == nullptr) {
                // 标签跟在密文尾部时只有内存输入能定位
                if (r.src.mem == nullptr || r.src.memLen < (int64_t)Bastion::TAG_SIZE) {
                    return BASTION_E_ARG;
                }
                // 分块解密路径读不到尾部标签，输出也必须落在内存里走一次性验签
                if (r.dst.mem == nullptr) return BASTION_E_ARG;
            }
        }
        break;

    case BASTION_ALG_HASH:
        break;

    case BASTION_ALG_XOF:
        if (r.outLen <= 0) return BASTION_E_ARG;
        break;

    case BASTION_ALG_MAC:
        // HMAC 密钥长度不固定，超过 32 字节时内部先做一次哈希
        if (r.keyLen < 0) return BASTION_E_ARG;
        if (r.key == nullptr && r.keyLen > 0) return BASTION_E_ARG;
        break;

    case BASTION_ALG_KDF:
        if (r.outLen <= 0) return BASTION_E_ARG;
        if (r.mode == BASTION_MODE_HKDF) {
            if (r.keyLen < 0 || (r.key == nullptr && r.keyLen > 0)) return BASTION_E_ARG;
            // 负长度不能进内部分配与拼接，saltLen 为负会让 PBKDF2 的输入缓冲计算出错
            if (r.saltLen < 0 || (r.salt == nullptr && r.saltLen > 0)) return BASTION_E_ARG;
            if (r.infoLen < 0 || (r.info == nullptr && r.infoLen > 0)) return BASTION_E_ARG;
            if (r.outLen > 255 * 32) return BASTION_E_ARG;
        } else if (r.mode == BASTION_MODE_PBKDF2) {
            if (r.key == nullptr || r.keyLen <= 0) return BASTION_E_ARG;
            if (r.saltLen < 0 || (r.salt == nullptr && r.saltLen > 0)) return BASTION_E_ARG;
            // 内部按 saltLen+4 拼 salt||BE32(块号)，saltLen 接近 INT_MAX 时 int 加法会溢出
            if (r.saltLen > (std::numeric_limits<int>::max)() - 4) return BASTION_E_ARG;
            if (r.iterations < 1) return BASTION_E_ARG;
            if (r.outLen > (int64_t)0x7FFFFFFF - 31) return BASTION_E_ARG;
        } else if (r.mode == BASTION_MODE_DERIVE) {
            if (r.info == nullptr || r.infoLen < 0) return BASTION_E_ARG;
            if (r.src.mem == nullptr || r.src.memLen < 0) return BASTION_E_ARG;
            if ((int64_t)r.infoLen > (int64_t)0x7FFFFFFF - 1 - r.src.memLen) return BASTION_E_ARG;
        } else {
            return BASTION_E_ARG;
        }
        break;

    case BASTION_ALG_RANDOM:
        if (r.mode == BASTION_MODE_RANDOM_BYTES) {
            if (r.outLen < 0) return BASTION_E_ARG;
        } else if (r.mode == BASTION_MODE_RANDOM_NONCE) {
            if (r.dst.mem && r.dst.memCap < (int64_t)Bastion::NONCE_SIZE) return BASTION_E_BUFFER;
        } else if (r.mode == BASTION_MODE_RANDOM_HEALTH) {
            if (r.dst.mem == nullptr || r.dst.memCap < 1) return BASTION_E_ARG;
        } else {
            return BASTION_E_ARG;
        }
        break;

    default:
        return BASTION_E_ARG;
    }
    return BASTION_OK;
}

// 用分块处理器跑完整个输入
ExecResult runProc(StreamProc* proc, const BastionRequest& r) {
    ExecResult res;
    if (proc == nullptr) {
        res.code = BASTION_E_UNSUPPORTED;
        return res;
    }

    // 内存输入不用再开 4MB 中转缓冲，直接把整块交给处理器
    if (r.src.mem != nullptr) {
        if (r.src.memLen > 0 && !proc->update(r.src.mem, r.src.memLen)) {
            res.code = proc->out.error != BASTION_OK ? proc->out.error : BASTION_E_IO;
        } else {
            res.processed = r.src.memLen;
        }
        if (res.code == BASTION_OK) res.code = proc->finish();
        res.written = proc->out.written;
        return res;
    }

    SourceReader reader;
    reader.init(r.src);
    std::vector<uint8_t> buf((size_t)kStreamChunk);
    while (true) {
        bool eof = false;
        int64_t n = reader.read(buf.data(), kStreamChunk, eof);
        if (n < 0) {
            res.code = BASTION_E_IO;
            break;
        }
        if (n > 0) {
            if (!proc->update(buf.data(), n)) {
                res.code = proc->out.error != BASTION_OK ? proc->out.error : BASTION_E_IO;
                break;
            }
            res.processed += n;
        }
        if (eof) break;
    }
    if (res.code == BASTION_OK) res.code = proc->finish();
    res.written = proc->out.written;
    return res;
}

ExecResult executeRequest(const BastionRequest& r) {
    ExecResult res;

    switch (r.alg) {
    case BASTION_ALG_BLOCK: {
        BlockCipher c;
        c.rounds = DEFAULT_ROUNDS;
        expandKey(&c, r.key);
        uint8_t out[Bastion::BLOCK_SIZE];
        if (r.mode == BASTION_MODE_ENCRYPT) {
            blockEncrypt(r.src.mem, out, c);
        } else {
            blockDecrypt(r.src.mem, out, c);
        }
        secureZero(&c, sizeof(c));
        SinkWriter w;
        w.sink = r.dst;
        if (!w.write(out, Bastion::BLOCK_SIZE)) res.code = w.error;
        res.processed = Bastion::BLOCK_SIZE;
        res.written = w.written;
        return res;
    }

    case BASTION_ALG_CTR: {
        BlockCipher c;
        c.rounds = DEFAULT_ROUNDS;
        expandKey(&c, r.key);
        uint8_t counter[32] = {0};
        std::memcpy(counter, r.iv, 24);

        if (r.src.mem != nullptr && r.dst.mem != nullptr) {
            // 两头都在内存里就直接原地异或，省掉一次拷贝
            if (r.dst.memCap < r.src.memLen) {
                secureZero(&c, sizeof(c));
                res.code = BASTION_E_BUFFER;
                return res;
            }
            ctrCryptAt(c, counter, (uint64_t)r.offset, r.src.mem, r.dst.mem, r.src.memLen);
            res.processed = r.src.memLen;
            res.written = r.src.memLen;
        } else {
            CtrProc proc(r);
            res = runProc(&proc, r);
        }
        secureZero(&c, sizeof(c));
        return res;
    }

    case BASTION_ALG_CBC: {
        // 超过 int 能表示的长度就交给分块处理器，避免长度截断
        if (r.src.mem != nullptr && r.dst.mem != nullptr && r.src.memLen <= 0x7FFFFFFF) {
            BlockCipher c;
            c.rounds = DEFAULT_ROUNDS;
            expandKey(&c, r.key);
            int64_t outLen = 0;
            bool ok;
            if (r.mode == BASTION_MODE_ENCRYPT) {
                // 输出最多比输入多一个填充块
                if (r.dst.memCap < ((r.src.memLen / 32) + 1) * 32) {
                    secureZero(&c, sizeof(c));
                    res.code = BASTION_E_BUFFER;
                    return res;
                }
                ok = cbcEncryptBuffer(c, r.iv, r.src.mem, (int)r.src.memLen, r.dst.mem, &outLen);
            } else {
                if (r.dst.memCap < r.src.memLen) {
                    secureZero(&c, sizeof(c));
                    res.code = BASTION_E_BUFFER;
                    return res;
                }
                ok = cbcDecryptBuffer(c, r.iv, r.src.mem, (int)r.src.memLen, r.dst.mem, &outLen);
            }
            secureZero(&c, sizeof(c));
            res.processed = r.src.memLen;
            res.written = ok ? outLen : 0;
            if (!ok) res.code = BASTION_E_DATA;
            return res;
        }
        StreamProc* proc = (r.mode == BASTION_MODE_ENCRYPT)
                               ? static_cast<StreamProc*>(new CbcEncProc(r))
                               : static_cast<StreamProc*>(new CbcDecProc(r));
        res = runProc(proc, r);
        delete proc;
        return res;
    }

    case BASTION_ALG_XTS: {
        if (r.src.mem != nullptr && r.dst.mem != nullptr && r.src.memLen <= 0x7FFFFFFF) {
            if (r.src.memLen < (int64_t)Bastion::BLOCK_SIZE) {
                res.code = BASTION_E_ARG;
                return res;
            }
            if (r.dst.memCap < r.src.memLen) {
                res.code = BASTION_E_BUFFER;
                return res;
            }
            BlockCipher c1, c2;
            c1.rounds = DEFAULT_ROUNDS;
            c2.rounds = DEFAULT_ROUNDS;
            expandKey(&c1, r.key);
            expandKey(&c2, r.key2);
            xtsProcess(c1, c2, r.src.mem, (int)r.src.memLen, r.sector,
                       r.mode == BASTION_MODE_ENCRYPT, r.dst.mem);
            secureZero(&c1, sizeof(c1));
            secureZero(&c2, sizeof(c2));
            res.processed = r.src.memLen;
            res.written = r.src.memLen;
            return res;
        }
        XtsProc proc(r);
        return runProc(&proc, r);
    }

    case BASTION_ALG_AEAD: {
        if (r.mode == BASTION_MODE_SEAL) {
            if (r.src.mem != nullptr && r.dst.mem != nullptr && r.src.memLen <= 0x7FFFFFFF) {
                int64_t need = r.src.memLen + (r.outTag ? 0 : (int64_t)Bastion::TAG_SIZE);
                if (r.dst.memCap < need) {
                    res.code = BASTION_E_BUFFER;
                    return res;
                }
                uint8_t encKey[32], macKey[32];
                deriveAEADKeys(r.key, r.keyLen, r.iv, r.ivLen, encKey, macKey);
                BlockCipher c;
                c.rounds = DEFAULT_ROUNDS;
                expandKey(&c, encKey);
                uint8_t counter[32] = {0};
                std::memcpy(counter, r.iv, 24);
                ctrCryptAt(c, counter, (uint64_t)r.offset, r.src.mem, r.dst.mem, r.src.memLen);
                secureZero(&c, sizeof(c));

                uint8_t tag[Bastion::TAG_SIZE];
                aeadComputeTag(macKey, r.ad, r.adLen, r.dst.mem, (int)r.src.memLen, tag);
                if (r.outTag != nullptr) {
                    std::memcpy(r.outTag, tag, Bastion::TAG_SIZE);
                } else {
                    std::memcpy(r.dst.mem + r.src.memLen, tag, Bastion::TAG_SIZE);
                }
                secureZero(encKey, 32);
                secureZero(macKey, 32);
                secureZero(tag, sizeof(tag));
                res.processed = r.src.memLen;
                res.written = need;
                return res;
            }
            AeadSealProc proc(r);
            return runProc(&proc, r);
        }

        // AEAD 解密：内存里先验标签再解密，回调输入边解边验
        if (r.src.mem != nullptr && r.dst.mem != nullptr && r.src.memLen <= 0x7FFFFFFF) {
            const uint8_t* tagPtr = r.tag;
            int64_t ctLen = r.src.memLen;
            if (tagPtr == nullptr) {
                ctLen -= (int64_t)Bastion::TAG_SIZE;
                tagPtr = r.src.mem + ctLen;
            }
            if (r.dst.memCap < ctLen) {
                res.code = BASTION_E_BUFFER;
                return res;
            }

            uint8_t encKey[32], macKey[32];
            deriveAEADKeys(r.key, r.keyLen, r.iv, r.ivLen, encKey, macKey);
            uint8_t actualTag[Bastion::TAG_SIZE];
            aeadComputeTag(macKey, r.ad, r.adLen, r.src.mem, (int)ctLen, actualTag);
            if (!constantTimeCompare(actualTag, tagPtr, Bastion::TAG_SIZE)) {
                secureZero(encKey, 32);
                secureZero(macKey, 32);
                res.code = BASTION_AUTH_FAIL;
                return res;
            }

            BlockCipher c;
            c.rounds = DEFAULT_ROUNDS;
            expandKey(&c, encKey);
            uint8_t counter[32] = {0};
            std::memcpy(counter, r.iv, 24);
            ctrCryptAt(c, counter, (uint64_t)r.offset, r.src.mem, r.dst.mem, ctLen);
            secureZero(&c, sizeof(c));
            secureZero(encKey, 32);
            secureZero(macKey, 32);
            res.processed = ctLen;
            res.written = ctLen;
            return res;
        }
        AeadOpenProc proc(r);
        return runProc(&proc, r);
    }

    case BASTION_ALG_HASH: {
        if (r.src.mem != nullptr) {
            uint8_t digest[32];
            Hash h;
            hashInit(&h);
            hashWrite64(&h, r.src.mem, r.src.memLen);
            hashSum(&h, digest);
            SinkWriter w;
            w.sink = r.dst;
            if (!w.write(digest, 32)) res.code = w.error;
            res.processed = r.src.memLen;
            res.written = w.written;
            return res;
        }
        HashProc proc(r);
        return runProc(&proc, r);
    }

    case BASTION_ALG_XOF: {
        XofProc proc(r);
        if (r.src.mem != nullptr) {
            if (r.src.memLen > 0 && !proc.update(r.src.mem, r.src.memLen)) {
                res.code = BASTION_E_IO;
                return res;
            }
            res.processed = r.src.memLen;
            res.code = proc.finish();
            res.written = proc.out.written;
            return res;
        }
        return runProc(&proc, r);
    }

    case BASTION_ALG_MAC: {
        if (r.src.mem != nullptr) {
            uint8_t mac[32];
            hmacCompute(r.key, r.keyLen, r.src.mem, r.src.memLen, mac);
            SinkWriter w;
            w.sink = r.dst;
            if (!w.write(mac, 32)) res.code = w.error;
            res.processed = r.src.memLen;
            res.written = w.written;
            return res;
        }
        MacProc proc(r);
        return runProc(&proc, r);
    }

    case BASTION_ALG_KDF: {
        SinkWriter w;
        w.sink = r.dst;
        bool ok = false;
        if (r.mode == BASTION_MODE_HKDF) {
            ok = hkdfDerive(r, w);
        } else if (r.mode == BASTION_MODE_PBKDF2) {
            ok = pbkdf2Derive(r, w);
        } else {
            ok = deriveKeyMaterial(r, w);
        }
        res.processed = r.src.memLen;
        res.written = w.written;
        if (!ok) res.code = w.error != BASTION_OK ? w.error : BASTION_E_BUFFER;
        return res;
    }

    case BASTION_ALG_RANDOM: {
        if (r.mode == BASTION_MODE_RANDOM_HEALTH) {
            int kat = 0, continuous = 0;
            // memCap 超过 int 上限时先夹住，避免截断成负数
            int detailCap = r.dst.memCap > 0x7FFFFFFF ? 0x7FFFFFFF : (int)r.dst.memCap;
            runHealthTestInternal(&kat, &continuous, reinterpret_cast<char*>(r.dst.mem), detailCap);
            // 两个检测结果打包进 processed，最低位是 KAT，次低位是连续输出检测
            res.processed = (kat != 0 ? 1 : 0) | (continuous != 0 ? 2 : 0);
            res.written = 0;
            return res;
        }

        int64_t len = (r.mode == BASTION_MODE_RANDOM_NONCE) ? (int64_t)Bastion::NONCE_SIZE : r.outLen;
        if (len <= 0) {
            res.written = 0;
            return res;
        }
        if (r.dst.mem != nullptr) {
            if (r.dst.memCap < len) {
                res.code = BASTION_E_BUFFER;
                return res;
            }
            int64_t done = 0;
            while (done < len) {
                int n = (len - done) > kProcChunk ? (int)kProcChunk : (int)(len - done);
                randomBytesInternal(r.dst.mem + done, n);
                done += n;
            }
            res.processed = len;
            res.written = len;
            return res;
        }
        std::vector<uint8_t> buf((size_t)kProcChunk);
        SinkWriter w;
        w.sink = r.dst;
        int64_t done = 0;
        while (done < len) {
            int n = (len - done) > kProcChunk ? (int)kProcChunk : (int)(len - done);
            randomBytesInternal(buf.data(), n);
            if (!w.write(buf.data(), n)) {
                res.code = w.error;
                break;
            }
            done += n;
        }
        secureZero(buf.data(), buf.size());
        res.processed = done;
        res.written = w.written;
        return res;
    }

    default:
        res.code = BASTION_E_ARG;
        return res;
    }
}

// 增量入口只支持本身就能分块的算法
StreamProc* createProc(const BastionRequest& r) {
    switch (r.alg) {
    case BASTION_ALG_CTR:  return new CtrProc(r);
    case BASTION_ALG_CBC:
        return (r.mode == BASTION_MODE_ENCRYPT)
                   ? static_cast<StreamProc*>(new CbcEncProc(r))
                   : static_cast<StreamProc*>(new CbcDecProc(r));
    case BASTION_ALG_XTS:  return new XtsProc(r);
    case BASTION_ALG_AEAD:
        return (r.mode == BASTION_MODE_SEAL)
                   ? static_cast<StreamProc*>(new AeadSealProc(r))
                   : static_cast<StreamProc*>(new AeadOpenProc(r));
    case BASTION_ALG_HASH: return new HashProc(r);
    case BASTION_ALG_XOF:  return new XofProc(r);
    case BASTION_ALG_MAC:  return new MacProc(r);
    default:               return nullptr;
    }
}

} // namespace

// 增量上下文，内部只持有一个分块处理器
struct BastionCtx {
    StreamProc* proc;
    int32_t alg;
    int64_t processed;
    int64_t* outLen;
    bool finished;
    bool failed;
};

extern "C" {

BASTION_API BastionResult Bastion_Execute(const BastionRequest* req) {
    BastionResult res;
    res.code = BASTION_OK;
    res.reserved = 0;
    res.processed = 0;

    if (req == nullptr) {
        res.code = BASTION_E_ARG;
        return res;
    }
    int32_t v = validateRequest(*req, true);
    if (v != BASTION_OK) {
        res.code = v;
        return res;
    }

    ExecResult er = executeRequest(*req);
    res.code = er.code;
    res.processed = er.processed;
    if (req->dst.outLen != nullptr) *req->dst.outLen = er.written;
    return res;
}

BASTION_API int32_t Bastion_Begin(const BastionRequest* req, BastionCtx** ctx) {
    if (ctx == nullptr) return BASTION_E_ARG;
    *ctx = nullptr;
    if (req == nullptr) return BASTION_E_ARG;
    int32_t v = validateRequest(*req, false);
    if (v != BASTION_OK) return v;

    // 回调模式下标签必须单独给，密文尾部定位不了
    if (req->alg == BASTION_ALG_AEAD && req->mode == BASTION_MODE_OPEN && req->tag == nullptr) {
        return BASTION_E_ARG;
    }

    StreamProc* proc = createProc(*req);
    if (proc == nullptr) return BASTION_E_UNSUPPORTED;

    BastionCtx* c = new (std::nothrow) BastionCtx;
    if (c == nullptr) {
        delete proc;
        return BASTION_E_ARG;
    }
    c->proc = proc;
    c->alg = req->alg;
    c->processed = 0;
    c->outLen = req->dst.outLen;
    c->finished = false;
    c->failed = false;
    *ctx = c;
    return BASTION_OK;
}

BASTION_API BastionResult Bastion_Update(BastionCtx* ctx, const BastionSource* src) {
    BastionResult res;
    res.code = BASTION_OK;
    res.reserved = 0;
    res.processed = 0;

    if (ctx == nullptr || src == nullptr) {
        res.code = BASTION_E_ARG;
        return res;
    }
    if (ctx->finished || ctx->failed) {
        res.code = BASTION_E_STATE;
        return res;
    }
    if (src->mem == nullptr && src->read == nullptr) {
        res.code = BASTION_E_ARG;
        return res;
    }

    // 内存输入直接交给处理器，不再经过中间缓冲
    if (src->mem != nullptr) {
        if (src->memLen < 0) {
            res.code = BASTION_E_ARG;
            return res;
        }
        if (src->memLen > 0 && !ctx->proc->update(src->mem, src->memLen)) {
            ctx->failed = true;
            res.code = ctx->proc->out.error != BASTION_OK ? ctx->proc->out.error : BASTION_E_IO;
            return res;
        }
        ctx->processed += src->memLen;
        res.processed = ctx->processed;
        return res;
    }

    SourceReader reader;
    reader.init(*src);
    std::vector<uint8_t> buf((size_t)kStreamChunk);
    while (true) {
        bool eof = false;
        int64_t n = reader.read(buf.data(), kStreamChunk, eof);
        if (n < 0) {
            ctx->failed = true;
            res.code = BASTION_E_IO;
            return res;
        }
        if (n > 0) {
            if (!ctx->proc->update(buf.data(), n)) {
                ctx->failed = true;
                res.code = ctx->proc->out.error != BASTION_OK ? ctx->proc->out.error : BASTION_E_IO;
                return res;
            }
            ctx->processed += n;
        }
        if (eof) break;
    }
    res.processed = ctx->processed;
    return res;
}

BASTION_API BastionResult Bastion_Finish(BastionCtx* ctx) {
    BastionResult res;
    res.code = BASTION_OK;
    res.reserved = 0;
    res.processed = 0;

    if (ctx == nullptr) {
        res.code = BASTION_E_ARG;
        return res;
    }
    if (ctx->finished || ctx->failed) {
        res.code = BASTION_E_STATE;
        return res;
    }

    res.code = ctx->proc->finish();
    ctx->finished = true;
    int64_t written = ctx->proc->out.written;
    if (ctx->outLen != nullptr) *ctx->outLen = written;
    // 增量收尾的 processed 表示最终输出字节数
    res.processed = written;
    return res;
}

BASTION_API void Bastion_Free(BastionCtx* ctx) {
    if (ctx == nullptr) return;
    delete ctx->proc;
    delete ctx;
}

} // extern "C"
