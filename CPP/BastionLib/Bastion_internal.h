#pragma once

// Bastion 内部头文件，Bastion.cpp、Bastion_simd.cpp、BastionRandom.cpp 共享
// 不对外导出，外部用户只看 Bastion.h

#include <cstdint>
#include <cstddef>
#include <cstring>

// 强制内联：MSVC 用 __forceinline，GCC/Clang 映射 always_inline
#if defined(_MSC_VER)
#define BASTION_FORCE_INLINE __forceinline
#else
#define BASTION_FORCE_INLINE inline __attribute__((always_inline))
#endif

// G_Mix 轮（标量），旋转+加法绑一起，消除单轮差分权重为 0 的路径
#define BASTION_GMIX_SCALAR(s0,s1,s2,s3,s4,s5,s6,s7) do { \
    s0 += rotr32(s2, GM_R5); s1 += rotr32(s3, GM_R5); \
    s6 ^= s0; s7 ^= s1; \
    s6 = rotr32(s6, GM_R1); s7 = rotr32(s7, GM_R1); \
    s4 += rotr32(s6, GM_R6); s5 += rotr32(s7, GM_R6); \
    s2 ^= s4; s3 ^= s5; \
    s2 = rotr32(s2, GM_R2); s3 = rotr32(s3, GM_R2); \
    s0 ^= rotr32(s4, GM_R9); s1 ^= rotr32(s5, GM_R9); \
    s0 += rotr32(s2, GM_R7); s1 += rotr32(s3, GM_R7); \
    s6 ^= s0; s7 ^= s1; \
    s6 = rotr32(s6, GM_R3); s7 = rotr32(s7, GM_R3); \
    s4 += rotr32(s6, GM_R8); s5 += rotr32(s7, GM_R8); \
    s2 ^= s4; s3 ^= s5; \
    s2 = rotr32(s2, GM_R4); s3 = rotr32(s3, GM_R4); \
} while(0)

// H_Mix 轮（标量），结构与 G_Mix 相同，旋转量不同
#define BASTION_HMIX_SCALAR(s0,s1,s2,s3,s4,s5,s6,s7) do { \
    s0 += rotr32(s2, HM_R5); s1 += rotr32(s3, HM_R5); \
    s6 ^= s0; s7 ^= s1; \
    s6 = rotr32(s6, HM_R1); s7 = rotr32(s7, HM_R1); \
    s4 += rotr32(s6, HM_R6); s5 += rotr32(s7, HM_R6); \
    s2 ^= s4; s3 ^= s5; \
    s2 = rotr32(s2, HM_R2); s3 = rotr32(s3, HM_R2); \
    s0 ^= rotr32(s4, HM_R9); s1 ^= rotr32(s5, HM_R9); \
    s0 += rotr32(s2, HM_R7); s1 += rotr32(s3, HM_R7); \
    s6 ^= s0; s7 ^= s1; \
    s6 = rotr32(s6, HM_R3); s7 = rotr32(s7, HM_R3); \
    s4 += rotr32(s6, HM_R8); s5 += rotr32(s7, HM_R8); \
    s2 ^= s4; s3 ^= s5; \
    s2 = rotr32(s2, HM_R4); s3 = rotr32(s3, HM_R4); \
} while(0)

// 算法常数

// 旋转常数是算法定死的，改了安全性就没保证了
constexpr int GM_R1 = 13, GM_R2 = 19, GM_R3 = 23, GM_R4 = 29;
constexpr int GM_R5 = 7,  GM_R6 = 11, GM_R7 = 5,  GM_R8 = 15;
constexpr int GM_R9 = 17;  // 折回 XOR 用的旋转量
constexpr int HM_R1 = 9,  HM_R2 = 17, HM_R3 = 21, HM_R4 = 27;
constexpr int HM_R5 = 3,  HM_R6 = 11, HM_R7 = 7,  HM_R8 = 13;
constexpr int HM_R9 = 25;

constexpr int DEFAULT_ROUNDS = 16;       // 默认轮数
constexpr int ARX_ROUNDS = DEFAULT_ROUNDS;  // 压缩函数使用的分组密码轮数
constexpr int MAX_ROUND_KEYS = (DEFAULT_ROUNDS + 2) * 4;  // 72 个 uint64

// CTR 多核并行阈值，参考 Go 实现
constexpr int PARALLEL_THRESHOLD = 64 * 1024;  // 64KB 以上启用多核并行
constexpr int MIN_BLOCKS_PER_WORKER = 1024;    // 每 worker 至少 1024 块（32KB）
constexpr int MAX_WORKERS = 8;                 // 最多 8 个 worker

// 分组密码上下文

// 密钥扩展后的轮密钥，72 个 uint64，跟 Go 内存布局一致
struct BlockCipher {
    int rounds;
    uint64_t roundKeys[MAX_ROUND_KEYS];
};

// 小端读写辅助
// 用 memcpy 避免对齐未定义行为

inline uint32_t readU32LE(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline void writeU32LE(uint8_t* p, uint32_t v) {
    std::memcpy(p, &v, 4);
}

inline uint64_t readU64LE(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline void writeU64LE(uint8_t* p, uint64_t v) {
    std::memcpy(p, &v, 8);
}

// Bastion.cpp 中定义的函数

// 单块加解密（标量实现）
void blockEncrypt(const uint8_t* src, uint8_t* dst, const BlockCipher& c);
void blockDecrypt(const uint8_t* src, uint8_t* dst, const BlockCipher& c);

// 轻量密钥映射：8 个消息字映射成 8 个白化字，供哈希压缩用
void hashKeyMap(uint32_t out[8], const uint32_t m[8]);

// 哈希压缩（标量实现，4 链并行版逐链调用它）
void arxCompress(uint32_t* state, const uint8_t* block, bool last);

// 用预先算好的两半白化字压缩一次：前半块进前 8 轮、后半块进后 8 轮
void arxCompressWithW64(uint32_t* state, const uint32_t wLo[8], const uint32_t wHi[8], bool last);

// 哈希 chunk 尺寸（1 KiB），标量与 SIMD 实现共用
inline constexpr int HASH_CHUNK_SIZE = 1024;

// 哈希压缩块尺寸（64 字节），HMAC 的密钥块按这个长度补零
inline constexpr int HASH_BLOCK_SIZE = 64;

// 分组密码轮常数（π 派生的固定常数），密钥扩展时预合并进轮密钥
inline constexpr uint32_t kRoundConstants[DEFAULT_ROUNDS][8] = {
    { 0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344, 0xA4093822, 0x299F31D0, 0x082EFA98, 0xEC4E6C89 },
    { 0x452821E6, 0x38D01377, 0xBE5466CF, 0x34E90C6C, 0xC0AC29B7, 0xC97C50DD, 0x3F84D5B5, 0xB5470917 },
    { 0x9216D5D9, 0x8979FB1B, 0xD1310BA6, 0x98DFB5AC, 0x2FFD72DB, 0xD01ADFB7, 0xB8E1AFED, 0x6A267E96 },
    { 0xBA7C9045, 0xF12C7F99, 0x24A19947, 0xB3916CF7, 0x0801F2E2, 0x858EFC16, 0x636920D8, 0x71574E69 },
    { 0xA458FEA3, 0xF4933D7E, 0x0D95748F, 0x728EB658, 0x718BCD58, 0x82154AEE, 0x7B54A41D, 0xC25A59B5 },
    { 0x9C30D539, 0x2AF26013, 0xC5D1B023, 0x286085F0, 0xCA417918, 0xB8DB38EF, 0x8E79DCB0, 0x603A180E },
    { 0x6C9E0E8B, 0xB01E8A3E, 0xD71577C1, 0xBD314B27, 0x78AF2FDA, 0x55605C60, 0xE65525F3, 0xAA55AB94 },
    { 0x57489862, 0x63E81440, 0x55CA396A, 0x2AAB10B6, 0xB4CC5C34, 0x1141E8CE, 0xA15486AF, 0x7C72E993 },
    { 0xB3EE1411, 0x636FBC2A, 0x2BA9C55D, 0x741831F6, 0xCE5C3E16, 0x9B87931E, 0xAFD6BA33, 0x6C24CF5C },
    { 0x7A325381, 0x28958677, 0x3B8F4898, 0x6B4BB9AF, 0xC4BFE81B, 0x66282193, 0x61D809CC, 0xFB21A991 },
    { 0x487CAC60, 0x5DEC8032, 0xEF845D5D, 0xE98575B1, 0xDC262302, 0xEB651B88, 0x23893E81, 0xD396ACC5 },
    { 0x0F6D6FF3, 0x83F44239, 0x2E0B4482, 0xA4842004, 0x69C8F04A, 0x9E1F9B5E, 0x21C66842, 0xF6E96C9A },
    { 0x670C9C61, 0xABD388F0, 0x6A51A0D2, 0xD8542F68, 0x960FA728, 0xAB5133A3, 0x6EEF0B6C, 0x137A3BE4 },
    { 0xBA3BF050, 0x7EFB2A98, 0xA1F1651D, 0x39AF0176, 0x66CA593E, 0x82430E88, 0x8CEE8619, 0x456F9FB4 },
    { 0x7D84A5C3, 0x3B8B5EBE, 0xE06F75D8, 0x85C12073, 0x401A449F, 0x56C16AA6, 0x4ED3AA62, 0x363F7706 },
    { 0x1BFEDF72, 0x429B023D, 0x37D0D724, 0xD00A1248, 0xDB0FEAD3, 0x49F1C09B, 0x075372C9, 0x80991B7B },
};

// 末块封口常数（固定常数）
// 末块压缩时加进待加密的链值，标记这是最后一块，阻断长度扩展
inline constexpr uint32_t kFinalConst[8] = {
    0x8F02C1BA, 0xB7ED2F35, 0x61711891, 0xDE7A9041, 0x758EDD75, 0x47708A47, 0x07B0E7A5, 0x4B91FB25,
};

// 前馈常数：π 十六进制小数第 129–136 个字（紧接 128 个轮常数之后）
// 前馈改为异或 (旧链值 + 常数)，使置换输出为 0 时不再直接得到不动点
inline constexpr uint32_t kFeedConst[8] = {
    0x25D479D8, 0xF6E8DEF7, 0xE3FE501A, 0xB6794C3B,
    0x976CE0BD, 0x04C006BA, 0xC1A94FB6, 0x409F60C4,
};

// 4 块批量软件流水线加密（标量实现，SIMD 回退用）
// counter：32 字节计数器块（前 24B nonce + 后 8B 小端计数器）
void encryptBlocksBatch4(const BlockCipher& c, const uint8_t* counter,
                         const uint8_t* in, uint8_t* out, int len);

// uint64 批量异或：out = in ^ key，len 是字节数
void xorWords(const uint8_t* in, const uint8_t* key, uint8_t* out, int len);

// Bastion_simd.cpp 中定义的函数

// SIMD 级别（0=不支持，1=SSE2，2=AVX2），进程启动时检测一次
extern const int g_simdLevel;

// 哈希 S 盒的 AES-NI 支持，进程启动时检测一次；无 AES-NI 时 S 盒走查表实现
extern const bool g_hashAes;

// 按 SIMD 级别分发整块加密（len 必须是 32 的整数倍）
// 调度策略：AVX2 一次 8 块，SSE2 一次 4 块，标量一次 4 块（回退）
void encryptBlocksDispatched(const BlockCipher& c, const uint8_t* counter,
                             const uint8_t* in, uint8_t* out, int len);

// 4 条链的消息块各自做轻量密钥映射，输出 [字][链] 布局，供 SIMD 按字加载
void hashKeyMap4x(const uint8_t* blk[4], int off, uint32_t wT[8][4]);

// 8 条链的消息块各自做轻量密钥映射，输出 [字][链] 布局（AVX2 8 链压缩用）
// data 覆盖连续 8 个 chunk，blockOff 是各链内当前 32 字节块的块内偏移
void hashKeyMap8x(const uint8_t* data, int blockOff, uint32_t wT[8][8]);

// 8 链轻量密钥映射的 AVX2 版本：返回 false 表示当前编译目标不支持，调用方回退标量版
bool hashKeyMap8xAvx2(const uint8_t* data, int blockOff, uint32_t wT[8][8]);

// 4 条独立链哈希压缩：消息块各作分组密码密钥，加密轮 4 条链并行
// stT 是状态字序（stT[k][i] = 第 i 条链的 s_k），压缩后仍状态字序
// blk[i] 是第 i 条链的 32 字节消息块；last=true 时把封口常数加进待加密的链值
void arxCompress4x(uint32_t stT[8][4], const uint8_t* blk[4], bool last);

// 用预先算好的两半 4 链白化字做一次 4 链压缩，供哈希块流水线复用
void arxCompress4xWithW(uint32_t stT[8][4], const uint32_t wLo[8][4], const uint32_t wHi[8][4], bool last);

// AVX2 8 条独立链哈希压缩一个完整组（8 个 chunk）：stW 是 [字][链] 布局的
// 初始状态（chunk IV 已按链异或好），结果写 cvs[lane][word]
// 返回 true 表示已按 8 链处理；平台无 AVX2 或运行时不支持时返回 false，
// 由调用方回退两个 4 链半区；data 覆盖连续 8 个 chunk
bool arxCompress8xAvx2(uint32_t cvs[8][8], uint32_t stW[8][8], const uint8_t* data);

// CBC 解密一段连续块：解密 + XOR prev 合并，无 decBuf 中间缓冲
// in: ciphertext，out: plaintext，blocks: 块数，firstPrev: block[0] 的 prev
void cbcDecryptRange(const BlockCipher& c,
                     const uint8_t* in, uint8_t* out, int blocks,
                     const uint8_t* firstPrev);

// BastionRandom.cpp 中定义的随机数实现，只供库内部调用
// 生成 len 字节密码学安全随机数，len <= 0 时直接返回 0
int randomBytesInternal(uint8_t* out, int len);
// NIST SP 800-90A 健康检测，detailBuf 输出文字结果
void runHealthTestInternal(int* katPassed, int* continuousPassed,
                           char* detailBuf, int detailBufSize);

// XTS 辅助函数
// 原地 XOR 一个 32 字节块
void xorBlock32(uint8_t* blk, const uint8_t* tweak);
// GF(2^256) 乘 2，多项式 0x0425，进位时异或到 x[30] 和 x[31]
void gfMul2_256(uint8_t x[32]);
// 处理一段连续完整块，从 startTweak 开始，从 in 读、写到 out（in 与 out 可相同），
// 处理完后把推进后的 tweak 写到 outTweak
void xtsProcessSegment(const BlockCipher& c1, const uint8_t* startTweak,
                       const uint8_t* in, uint8_t* out, int blocks, bool encrypt, uint8_t* outTweak);