// Bastion SIMD 硬件加速实现：x86/x64 SSE2 一次 4 块、AVX2 一次 8 块；aarch64 NEON 一次 4 块（架构必选，无需检测），其余架构 g_simdLevel=0 全走标量
// 思路：把 N 块的状态字打包到同一向量寄存器里一次处理 N 块，G_Mix/H_Mix 每条标量指令对应换成向量指令
// Bastion 的列混合用右旋（rotr32），旋转工具按右旋来写

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define BASTION_SIMD_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#define BASTION_SIMD_ARM 1
#endif

#include "Bastion_internal.h"

#include <cstring>

#if BASTION_SIMD_X86
// intrinsics：immintrin.h 含 SSE2/AVX2；MSVC 内建在 intrin.h，GCC/Clang CPUID 封装在 cpuid.h
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>
#elif BASTION_SIMD_ARM
#include <arm_neon.h>
#endif

// AVX2 路径是编译期开关：MSVC 的 /arch:AVX2、GCC/Clang 的 -mavx2 定义 __AVX2__ 后才编译 AVX2 代码
// 未开启时 AVX2 批量函数不参与编译，运行时最高 SSE2，默认编译不产生 VEX 指令
#if defined(__AVX2__)
#define BASTION_SIMD_AVX2 1
#endif

namespace {

// 读取 XCR0 寄存器（必须在 OSXSAVE 检查通过后调用）
// MSVC 用 _xgetbv，GCC/Clang 直接内联汇编，避免依赖 -mxsave 编译选项
#if defined(_MSC_VER)
inline unsigned long long readXCR0() {
    return _xgetbv(0);
}
#else
inline unsigned long long readXCR0() {
    unsigned int eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((unsigned long long)edx << 32) | eax;
}
#endif

// SIMD 能力检测
// 返回 0=不支持，1=SSE2/NEON，2=AVX2
// x64 下 SSE2 必然可用，AVX2 需要 cpuid 第 7 叶子 + OSXSAVE + XCR0.AVX/MASK
inline int detectSIMDLevel() {
#if BASTION_SIMD_X86
    int level = 0;

#if defined(_M_X64) || defined(__x86_64__)
    // x64 默认就有 SSE2
    level = 1;
#else
    // x86 通过 cpuid 第 1 叶子 EDX bit 26 检测 SSE2
    int cpuInfo[4];
#if defined(_MSC_VER)
    __cpuid(cpuInfo, 1);
#else
    unsigned int regs[4];
    __get_cpuid(1, &regs[0], &regs[1], &regs[2], &regs[3]);
    cpuInfo[0] = (int)regs[0]; cpuInfo[1] = (int)regs[1];
    cpuInfo[2] = (int)regs[2]; cpuInfo[3] = (int)regs[3];
#endif
    if (cpuInfo[3] & (1 << 26)) {
        level = 1;
    }
#endif

#if BASTION_SIMD_AVX2
    if (level >= 1) {
        // AVX2 检测：cpuid(1).ECX bit 27 (OSXSAVE) + XCR0 bit 1/2 (SSE/AVX state)
        // 再 cpuid(7,0).EBX bit 5 (AVX2)
        int cpuInfo[4];
#if defined(_MSC_VER)
        __cpuid(cpuInfo, 1);
#else
        unsigned int regs[4];
        __get_cpuid(1, &regs[0], &regs[1], &regs[2], &regs[3]);
        cpuInfo[0] = (int)regs[0]; cpuInfo[1] = (int)regs[1];
        cpuInfo[2] = (int)regs[2]; cpuInfo[3] = (int)regs[3];
#endif
        if ((cpuInfo[2] & (1 << 27)) != 0) {
            unsigned long long xcr0 = readXCR0();
            if ((xcr0 & 0x6) == 0x6) {
#if defined(_MSC_VER)
                __cpuid(cpuInfo, 0);
#else
                unsigned int regs[4];
                __get_cpuid(0, &regs[0], &regs[1], &regs[2], &regs[3]);
                cpuInfo[0] = (int)regs[0]; cpuInfo[1] = (int)regs[1];
                cpuInfo[2] = (int)regs[2]; cpuInfo[3] = (int)regs[3];
#endif
                if (cpuInfo[0] >= 7) {
#if defined(_MSC_VER)
                    __cpuidex(cpuInfo, 7, 0);
#else
                    unsigned int regs[4];
                    __get_cpuid_count(7, 0, &regs[0], &regs[1], &regs[2], &regs[3]);
                    cpuInfo[0] = (int)regs[0]; cpuInfo[1] = (int)regs[1];
                    cpuInfo[2] = (int)regs[2]; cpuInfo[3] = (int)regs[3];
#endif
                    if (cpuInfo[1] & (1 << 5)) {
                        level = 2;
                    }
                }
            }
        }
    }
#endif // BASTION_SIMD_AVX2
    return level;
#elif BASTION_SIMD_ARM
    // aarch64 的 NEON 是架构必选特性，无需运行时检测，等价 SSE2 级别
    return 1;
#else
    return 0;
#endif
}

// 哈希 S 盒的 AES-NI 检测：CPUID(1).ECX bit 25
// AES-NI 只用于哈希密钥映射里的 S 盒替换，不影响加密路径
bool detectHashAes() {
#if BASTION_SIMD_X86
    int cpuInfo[4];
#if defined(_MSC_VER)
    __cpuid(cpuInfo, 1);
#else
    unsigned int regs[4];
    __get_cpuid(1, &regs[0], &regs[1], &regs[2], &regs[3]);
    cpuInfo[0] = (int)regs[0]; cpuInfo[1] = (int)regs[1];
    cpuInfo[2] = (int)regs[2]; cpuInfo[3] = (int)regs[3];
#endif
    return (cpuInfo[2] & (1 << 25)) != 0;
#else
    return false;
#endif
}

} // namespace

// 进程启动时检测一次，之后只读
const int g_simdLevel = detectSIMDLevel();
const bool g_hashAes = detectHashAes();

#if BASTION_SIMD_X86
namespace {

// SIMD 旋转工具

// SSE2 右旋模板：rotr32(x, R) = srli(x,R) | slli(x, 32-R)
template <unsigned int R>
inline __m128i rotr32_sse2(__m128i x) {
    return _mm_or_si128(_mm_srli_epi32(x, R), _mm_slli_epi32(x, 32 - R));
}

#if BASTION_SIMD_AVX2
// AVX2 右旋模板，逻辑与 SSE2 相同，宽度 128→256
template <unsigned int R>
inline __m256i rotr32_avx2(__m256i x) {
    return _mm256_or_si256(_mm256_srli_epi32(x, R), _mm256_slli_epi32(x, 32 - R));
}
#endif

// SSE2 左旋模板：rotl32(x, R) = slli(x,R) | srli(x, 32-R)，解密逆 ColumnMix 用
template <unsigned int R>
inline __m128i rotl32_sse2(__m128i x) {
    return _mm_or_si128(_mm_slli_epi32(x, R), _mm_srli_epi32(x, 32 - R));
}

#if BASTION_SIMD_AVX2
// AVX2 左旋模板，宽度 128→256
template <unsigned int R>
inline __m256i rotl32_avx2(__m256i x) {
    return _mm256_or_si256(_mm256_slli_epi32(x, R), _mm256_srli_epi32(x, 32 - R));
}
#endif

// 4x4 转置：把 [r0,r1,r2,r3]（4 块的 s0,s1,s2,s3）转成 [o0,o1,o2,o3]（块0..3 的 s0..s3）
inline void transpose4x4_sse2(__m128i r0, __m128i r1, __m128i r2, __m128i r3,
                              __m128i& o0, __m128i& o1, __m128i& o2, __m128i& o3) {
    __m128i t0 = _mm_unpacklo_epi32(r0, r1);
    __m128i t1 = _mm_unpackhi_epi32(r0, r1);
    __m128i t2 = _mm_unpacklo_epi32(r2, r3);
    __m128i t3 = _mm_unpackhi_epi32(r2, r3);
    o0 = _mm_unpacklo_epi64(t0, t2);
    o1 = _mm_unpackhi_epi64(t0, t2);
    o2 = _mm_unpacklo_epi64(t1, t3);
    o3 = _mm_unpackhi_epi64(t1, t3);
}

// 白化字复合注入的预计算表：9 组（输入白化 1 组 + 8 轮各 1 组），每组 8 字 × 4 链并排
// stride/roundBase 让前半用 (3r+j)、后半用 (5r+j)
inline void hashInjPrecompute(uint32_t inj[9][8][4], const uint32_t wT[8][4], int stride, int roundBase) {
    for (int j = 0; j < 8; j++) {
        for (int i = 0; i < 4; i++) inj[0][j][i] = wT[j][i];
    }
    for (int r = 0; r < 8; r++) {
        for (int j = 0; j < 8; j++) {
            for (int i = 0; i < 4; i++) {
                inj[r + 1][j][i] = wT[(stride * r + j) & 7][i] ^ kRoundConstants[roundBase + r][j];
            }
        }
    }
}

// G_Mix/H_Mix 宏
// 语句与 encryptBlockInline 逐行对应，仅变量名 s→r

// G_Mix 宏（SSE2）
#define BASTION_GMIX_SSE2(r0,r1,r2,r3,r4,r5,r6,r7) do { \
    r0 = _mm_add_epi32(r0, rotr32_sse2<GM_R5>(r2)); \
    r1 = _mm_add_epi32(r1, rotr32_sse2<GM_R5>(r3)); \
    r6 = _mm_xor_si128(r6, r0); \
    r7 = _mm_xor_si128(r7, r1); \
    r6 = rotr32_sse2<GM_R1>(r6); \
    r7 = rotr32_sse2<GM_R1>(r7); \
    r4 = _mm_add_epi32(r4, rotr32_sse2<GM_R6>(r6)); \
    r5 = _mm_add_epi32(r5, rotr32_sse2<GM_R6>(r7)); \
    r2 = _mm_xor_si128(r2, r4); \
    r3 = _mm_xor_si128(r3, r5); \
    r2 = rotr32_sse2<GM_R2>(r2); \
    r3 = rotr32_sse2<GM_R2>(r3); \
    r0 = _mm_xor_si128(r0, rotr32_sse2<GM_R9>(r4)); \
    r1 = _mm_xor_si128(r1, rotr32_sse2<GM_R9>(r5)); \
    r0 = _mm_add_epi32(r0, rotr32_sse2<GM_R7>(r2)); \
    r1 = _mm_add_epi32(r1, rotr32_sse2<GM_R7>(r3)); \
    r6 = _mm_xor_si128(r6, r0); \
    r7 = _mm_xor_si128(r7, r1); \
    r6 = rotr32_sse2<GM_R3>(r6); \
    r7 = rotr32_sse2<GM_R3>(r7); \
    r4 = _mm_add_epi32(r4, rotr32_sse2<GM_R8>(r6)); \
    r5 = _mm_add_epi32(r5, rotr32_sse2<GM_R8>(r7)); \
    r2 = _mm_xor_si128(r2, r4); \
    r3 = _mm_xor_si128(r3, r5); \
    r2 = rotr32_sse2<GM_R4>(r2); \
    r3 = rotr32_sse2<GM_R4>(r3); \
} while(0)

// H_Mix 宏（SSE2），旋转常数换 HM_R1..R9
#define BASTION_HMIX_SSE2(r0,r1,r2,r3,r4,r5,r6,r7) do { \
    r0 = _mm_add_epi32(r0, rotr32_sse2<HM_R5>(r2)); \
    r1 = _mm_add_epi32(r1, rotr32_sse2<HM_R5>(r3)); \
    r6 = _mm_xor_si128(r6, r0); \
    r7 = _mm_xor_si128(r7, r1); \
    r6 = rotr32_sse2<HM_R1>(r6); \
    r7 = rotr32_sse2<HM_R1>(r7); \
    r4 = _mm_add_epi32(r4, rotr32_sse2<HM_R6>(r6)); \
    r5 = _mm_add_epi32(r5, rotr32_sse2<HM_R6>(r7)); \
    r2 = _mm_xor_si128(r2, r4); \
    r3 = _mm_xor_si128(r3, r5); \
    r2 = rotr32_sse2<HM_R2>(r2); \
    r3 = rotr32_sse2<HM_R2>(r3); \
    r0 = _mm_xor_si128(r0, rotr32_sse2<HM_R9>(r4)); \
    r1 = _mm_xor_si128(r1, rotr32_sse2<HM_R9>(r5)); \
    r0 = _mm_add_epi32(r0, rotr32_sse2<HM_R7>(r2)); \
    r1 = _mm_add_epi32(r1, rotr32_sse2<HM_R7>(r3)); \
    r6 = _mm_xor_si128(r6, r0); \
    r7 = _mm_xor_si128(r7, r1); \
    r6 = rotr32_sse2<HM_R3>(r6); \
    r7 = rotr32_sse2<HM_R3>(r7); \
    r4 = _mm_add_epi32(r4, rotr32_sse2<HM_R8>(r6)); \
    r5 = _mm_add_epi32(r5, rotr32_sse2<HM_R8>(r7)); \
    r2 = _mm_xor_si128(r2, r4); \
    r3 = _mm_xor_si128(r3, r5); \
    r2 = rotr32_sse2<HM_R4>(r2); \
    r3 = rotr32_sse2<HM_R4>(r3); \
} while(0)

// G_Mix/H_Mix 宏（AVX2），宽度 128→256
#define BASTION_GMIX_AVX2(r0,r1,r2,r3,r4,r5,r6,r7) do { \
    r0 = _mm256_add_epi32(r0, rotr32_avx2<GM_R5>(r2)); \
    r1 = _mm256_add_epi32(r1, rotr32_avx2<GM_R5>(r3)); \
    r6 = _mm256_xor_si256(r6, r0); \
    r7 = _mm256_xor_si256(r7, r1); \
    r6 = rotr32_avx2<GM_R1>(r6); \
    r7 = rotr32_avx2<GM_R1>(r7); \
    r4 = _mm256_add_epi32(r4, rotr32_avx2<GM_R6>(r6)); \
    r5 = _mm256_add_epi32(r5, rotr32_avx2<GM_R6>(r7)); \
    r2 = _mm256_xor_si256(r2, r4); \
    r3 = _mm256_xor_si256(r3, r5); \
    r2 = rotr32_avx2<GM_R2>(r2); \
    r3 = rotr32_avx2<GM_R2>(r3); \
    r0 = _mm256_xor_si256(r0, rotr32_avx2<GM_R9>(r4)); \
    r1 = _mm256_xor_si256(r1, rotr32_avx2<GM_R9>(r5)); \
    r0 = _mm256_add_epi32(r0, rotr32_avx2<GM_R7>(r2)); \
    r1 = _mm256_add_epi32(r1, rotr32_avx2<GM_R7>(r3)); \
    r6 = _mm256_xor_si256(r6, r0); \
    r7 = _mm256_xor_si256(r7, r1); \
    r6 = rotr32_avx2<GM_R3>(r6); \
    r7 = rotr32_avx2<GM_R3>(r7); \
    r4 = _mm256_add_epi32(r4, rotr32_avx2<GM_R8>(r6)); \
    r5 = _mm256_add_epi32(r5, rotr32_avx2<GM_R8>(r7)); \
    r2 = _mm256_xor_si256(r2, r4); \
    r3 = _mm256_xor_si256(r3, r5); \
    r2 = rotr32_avx2<GM_R4>(r2); \
    r3 = rotr32_avx2<GM_R4>(r3); \
} while(0)

#define BASTION_HMIX_AVX2(r0,r1,r2,r3,r4,r5,r6,r7) do { \
    r0 = _mm256_add_epi32(r0, rotr32_avx2<HM_R5>(r2)); \
    r1 = _mm256_add_epi32(r1, rotr32_avx2<HM_R5>(r3)); \
    r6 = _mm256_xor_si256(r6, r0); \
    r7 = _mm256_xor_si256(r7, r1); \
    r6 = rotr32_avx2<HM_R1>(r6); \
    r7 = rotr32_avx2<HM_R1>(r7); \
    r4 = _mm256_add_epi32(r4, rotr32_avx2<HM_R6>(r6)); \
    r5 = _mm256_add_epi32(r5, rotr32_avx2<HM_R6>(r7)); \
    r2 = _mm256_xor_si256(r2, r4); \
    r3 = _mm256_xor_si256(r3, r5); \
    r2 = rotr32_avx2<HM_R2>(r2); \
    r3 = rotr32_avx2<HM_R2>(r3); \
    r0 = _mm256_xor_si256(r0, rotr32_avx2<HM_R9>(r4)); \
    r1 = _mm256_xor_si256(r1, rotr32_avx2<HM_R9>(r5)); \
    r0 = _mm256_add_epi32(r0, rotr32_avx2<HM_R7>(r2)); \
    r1 = _mm256_add_epi32(r1, rotr32_avx2<HM_R7>(r3)); \
    r6 = _mm256_xor_si256(r6, r0); \
    r7 = _mm256_xor_si256(r7, r1); \
    r6 = rotr32_avx2<HM_R3>(r6); \
    r7 = rotr32_avx2<HM_R3>(r7); \
    r4 = _mm256_add_epi32(r4, rotr32_avx2<HM_R8>(r6)); \
    r5 = _mm256_add_epi32(r5, rotr32_avx2<HM_R8>(r7)); \
    r2 = _mm256_xor_si256(r2, r4); \
    r3 = _mm256_xor_si256(r3, r5); \
    r2 = rotr32_avx2<HM_R4>(r2); \
    r3 = rotr32_avx2<HM_R4>(r3); \
} while(0)

// 逆 G_Mix/H_Mix 宏：解密用左旋 rotl32 + 减法，顺序严格按标量逆运算（每步用前一步新值）

// 逆 G_Mix 宏（SSE2）
#define BASTION_INV_GMIX_SSE2(r0,r1,r2,r3,r4,r5,r6,r7) do { \
    r2 = _mm_xor_si128(rotl32_sse2<GM_R4>(r2), r4); \
    r3 = _mm_xor_si128(rotl32_sse2<GM_R4>(r3), r5); \
    r4 = _mm_sub_epi32(r4, rotr32_sse2<GM_R8>(r6)); \
    r5 = _mm_sub_epi32(r5, rotr32_sse2<GM_R8>(r7)); \
    r6 = _mm_xor_si128(rotl32_sse2<GM_R3>(r6), r0); \
    r7 = _mm_xor_si128(rotl32_sse2<GM_R3>(r7), r1); \
    r0 = _mm_sub_epi32(r0, rotr32_sse2<GM_R7>(r2)); \
    r1 = _mm_sub_epi32(r1, rotr32_sse2<GM_R7>(r3)); \
    r0 = _mm_xor_si128(r0, rotr32_sse2<GM_R9>(r4)); \
    r1 = _mm_xor_si128(r1, rotr32_sse2<GM_R9>(r5)); \
    r2 = _mm_xor_si128(rotl32_sse2<GM_R2>(r2), r4); \
    r3 = _mm_xor_si128(rotl32_sse2<GM_R2>(r3), r5); \
    r4 = _mm_sub_epi32(r4, rotr32_sse2<GM_R6>(r6)); \
    r5 = _mm_sub_epi32(r5, rotr32_sse2<GM_R6>(r7)); \
    r6 = _mm_xor_si128(rotl32_sse2<GM_R1>(r6), r0); \
    r7 = _mm_xor_si128(rotl32_sse2<GM_R1>(r7), r1); \
    r0 = _mm_sub_epi32(r0, rotr32_sse2<GM_R5>(r2)); \
    r1 = _mm_sub_epi32(r1, rotr32_sse2<GM_R5>(r3)); \
} while(0)

// 逆 H_Mix 宏（SSE2），旋转常数换 HM_R1..R9
#define BASTION_INV_HMIX_SSE2(r0,r1,r2,r3,r4,r5,r6,r7) do { \
    r2 = _mm_xor_si128(rotl32_sse2<HM_R4>(r2), r4); \
    r3 = _mm_xor_si128(rotl32_sse2<HM_R4>(r3), r5); \
    r4 = _mm_sub_epi32(r4, rotr32_sse2<HM_R8>(r6)); \
    r5 = _mm_sub_epi32(r5, rotr32_sse2<HM_R8>(r7)); \
    r6 = _mm_xor_si128(rotl32_sse2<HM_R3>(r6), r0); \
    r7 = _mm_xor_si128(rotl32_sse2<HM_R3>(r7), r1); \
    r0 = _mm_sub_epi32(r0, rotr32_sse2<HM_R7>(r2)); \
    r1 = _mm_sub_epi32(r1, rotr32_sse2<HM_R7>(r3)); \
    r0 = _mm_xor_si128(r0, rotr32_sse2<HM_R9>(r4)); \
    r1 = _mm_xor_si128(r1, rotr32_sse2<HM_R9>(r5)); \
    r2 = _mm_xor_si128(rotl32_sse2<HM_R2>(r2), r4); \
    r3 = _mm_xor_si128(rotl32_sse2<HM_R2>(r3), r5); \
    r4 = _mm_sub_epi32(r4, rotr32_sse2<HM_R6>(r6)); \
    r5 = _mm_sub_epi32(r5, rotr32_sse2<HM_R6>(r7)); \
    r6 = _mm_xor_si128(rotl32_sse2<HM_R1>(r6), r0); \
    r7 = _mm_xor_si128(rotl32_sse2<HM_R1>(r7), r1); \
    r0 = _mm_sub_epi32(r0, rotr32_sse2<HM_R5>(r2)); \
    r1 = _mm_sub_epi32(r1, rotr32_sse2<HM_R5>(r3)); \
} while(0)

// 逆 G_Mix 宏（AVX2），宽度 128→256
#define BASTION_INV_GMIX_AVX2(r0,r1,r2,r3,r4,r5,r6,r7) do { \
    r2 = _mm256_xor_si256(rotl32_avx2<GM_R4>(r2), r4); \
    r3 = _mm256_xor_si256(rotl32_avx2<GM_R4>(r3), r5); \
    r4 = _mm256_sub_epi32(r4, rotr32_avx2<GM_R8>(r6)); \
    r5 = _mm256_sub_epi32(r5, rotr32_avx2<GM_R8>(r7)); \
    r6 = _mm256_xor_si256(rotl32_avx2<GM_R3>(r6), r0); \
    r7 = _mm256_xor_si256(rotl32_avx2<GM_R3>(r7), r1); \
    r0 = _mm256_sub_epi32(r0, rotr32_avx2<GM_R7>(r2)); \
    r1 = _mm256_sub_epi32(r1, rotr32_avx2<GM_R7>(r3)); \
    r0 = _mm256_xor_si256(r0, rotr32_avx2<GM_R9>(r4)); \
    r1 = _mm256_xor_si256(r1, rotr32_avx2<GM_R9>(r5)); \
    r2 = _mm256_xor_si256(rotl32_avx2<GM_R2>(r2), r4); \
    r3 = _mm256_xor_si256(rotl32_avx2<GM_R2>(r3), r5); \
    r4 = _mm256_sub_epi32(r4, rotr32_avx2<GM_R6>(r6)); \
    r5 = _mm256_sub_epi32(r5, rotr32_avx2<GM_R6>(r7)); \
    r6 = _mm256_xor_si256(rotl32_avx2<GM_R1>(r6), r0); \
    r7 = _mm256_xor_si256(rotl32_avx2<GM_R1>(r7), r1); \
    r0 = _mm256_sub_epi32(r0, rotr32_avx2<GM_R5>(r2)); \
    r1 = _mm256_sub_epi32(r1, rotr32_avx2<GM_R5>(r3)); \
} while(0)

// 逆 H_Mix 宏（AVX2），旋转常数换 HM_R1..R9
#define BASTION_INV_HMIX_AVX2(r0,r1,r2,r3,r4,r5,r6,r7) do { \
    r2 = _mm256_xor_si256(rotl32_avx2<HM_R4>(r2), r4); \
    r3 = _mm256_xor_si256(rotl32_avx2<HM_R4>(r3), r5); \
    r4 = _mm256_sub_epi32(r4, rotr32_avx2<HM_R8>(r6)); \
    r5 = _mm256_sub_epi32(r5, rotr32_avx2<HM_R8>(r7)); \
    r6 = _mm256_xor_si256(rotl32_avx2<HM_R3>(r6), r0); \
    r7 = _mm256_xor_si256(rotl32_avx2<HM_R3>(r7), r1); \
    r0 = _mm256_sub_epi32(r0, rotr32_avx2<HM_R7>(r2)); \
    r1 = _mm256_sub_epi32(r1, rotr32_avx2<HM_R7>(r3)); \
    r0 = _mm256_xor_si256(r0, rotr32_avx2<HM_R9>(r4)); \
    r1 = _mm256_xor_si256(r1, rotr32_avx2<HM_R9>(r5)); \
    r2 = _mm256_xor_si256(rotl32_avx2<HM_R2>(r2), r4); \
    r3 = _mm256_xor_si256(rotl32_avx2<HM_R2>(r3), r5); \
    r4 = _mm256_sub_epi32(r4, rotr32_avx2<HM_R6>(r6)); \
    r5 = _mm256_sub_epi32(r5, rotr32_avx2<HM_R6>(r7)); \
    r6 = _mm256_xor_si256(rotl32_avx2<HM_R1>(r6), r0); \
    r7 = _mm256_xor_si256(rotl32_avx2<HM_R1>(r7), r1); \
    r0 = _mm256_sub_epi32(r0, rotr32_avx2<HM_R5>(r2)); \
    r1 = _mm256_sub_epi32(r1, rotr32_avx2<HM_R5>(r3)); \
} while(0)

// CTR 批量加密，从 counter 加载初始状态

// SSE2 4块批量加密，向量化版 encryptBlocksBatch4；in/out 长度 len 必须是 32 的整数倍
inline void encryptBlocksBatch4_SSE2(const BlockCipher& c, const uint8_t* counter,
                                     const uint8_t* in, uint8_t* out, int len) {
    int n = len / 32;
    if (n < 4) {
        // 不足 4 块直接走标量
        encryptBlocksBatch4(c, counter, in, out, len);
        return;
    }

    uint32_t n0 = readU32LE(counter);
    uint32_t n1 = readU32LE(counter + 4);
    uint32_t n2 = readU32LE(counter + 8);
    uint32_t n3 = readU32LE(counter + 12);
    uint32_t n4 = readU32LE(counter + 16);
    uint32_t n5 = readU32LE(counter + 20);
    uint64_t baseCtr = readU64LE(counter + 24);
    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;

    int i = 0;
    // 4 块批量主循环
    for (; i + 3 < n; i += 4) {
        uint64_t c0 = baseCtr + (uint64_t)i;
        uint64_t c1 = baseCtr + (uint64_t)(i + 1);
        uint64_t c2 = baseCtr + (uint64_t)(i + 2);
        uint64_t c3 = baseCtr + (uint64_t)(i + 3);

        // 8 个 __m128i 状态字：r_k = [块0.s_k, 块1.s_k, 块2.s_k, 块3.s_k]
        __m128i r0 = _mm_set1_epi32(n0);
        __m128i r1 = _mm_set1_epi32(n1);
        __m128i r2 = _mm_set1_epi32(n2);
        __m128i r3 = _mm_set1_epi32(n3);
        __m128i r4 = _mm_set1_epi32(n4);
        __m128i r5 = _mm_set1_epi32(n5);
        // s6 = 计数器低 32 位，s7 = 计数器高 32 位
        // _mm_set_epi32 参数顺序 lane3..lane0，lane0 对应块0
        __m128i r6 = _mm_set_epi32((uint32_t)c3, (uint32_t)c2, (uint32_t)c1, (uint32_t)c0);
        __m128i r7 = _mm_set_epi32((uint32_t)(c3 >> 32), (uint32_t)(c2 >> 32),
                                    (uint32_t)(c1 >> 32), (uint32_t)(c0 >> 32));

        // 输入白化（4 块共享轮密钥，广播到所有 lane）
        r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[0]));
        r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[0] >> 32)));
        r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[1]));
        r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[1] >> 32)));
        r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[2]));
        r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[2] >> 32)));
        r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[3]));
        r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[3] >> 32)));

        int ki = 4;
        for (int r = 0; r < rounds; r++) {
            if ((r & 1) == 0) {
                BASTION_GMIX_SSE2(r0, r1, r2, r3, r4, r5, r6, r7);
            } else {
                BASTION_HMIX_SSE2(r0, r1, r2, r3, r4, r5, r6, r7);
            }

            // ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)（__m128i 整体重排）
            { __m128i t = r0; r0 = r2; r2 = r7; r7 = r1; r1 = r5; r5 = r4; r4 = r3; r3 = r6; r6 = t; }

            // AddRoundKey（SubConstants 已预合并进轮密钥）
            r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[ki]));
            r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[ki] >> 32)));
            r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[ki + 1]));
            r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
            r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[ki + 2]));
            r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
            r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[ki + 3]));
            r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));
            ki += 4;
        }

        // 输出白化
        r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[ki]));
        r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[ki] >> 32)));
        r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[ki + 1]));
        r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
        r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[ki + 2]));
        r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
        r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[ki + 3]));
        r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

        // 4x4 转置：r0..r3 → 块0..3 的 s0..s3（前 16 字节）
        __m128i out0_lo, out1_lo, out2_lo, out3_lo;
        transpose4x4_sse2(r0, r1, r2, r3, out0_lo, out1_lo, out2_lo, out3_lo);
        // r4..r7 → 块0..3 的 s4..s7（后 16 字节）
        __m128i out0_hi, out1_hi, out2_hi, out3_hi;
        transpose4x4_sse2(r4, r5, r6, r7, out0_hi, out1_hi, out2_hi, out3_hi);

        // 写出 4 块，每块 2 个 __m128i（前 16B + 后 16B），与 src 异或后写入 dst
        const __m128i* s = reinterpret_cast<const __m128i*>(in + i * 32);
        __m128i* o = reinterpret_cast<__m128i*>(out + i * 32);
        __m128i d;

        d = _mm_loadu_si128(s + 0);
        _mm_storeu_si128(o + 0, _mm_xor_si128(d, out0_lo));
        d = _mm_loadu_si128(s + 1);
        _mm_storeu_si128(o + 1, _mm_xor_si128(d, out0_hi));

        d = _mm_loadu_si128(s + 2);
        _mm_storeu_si128(o + 2, _mm_xor_si128(d, out1_lo));
        d = _mm_loadu_si128(s + 3);
        _mm_storeu_si128(o + 3, _mm_xor_si128(d, out1_hi));

        d = _mm_loadu_si128(s + 4);
        _mm_storeu_si128(o + 4, _mm_xor_si128(d, out2_lo));
        d = _mm_loadu_si128(s + 5);
        _mm_storeu_si128(o + 5, _mm_xor_si128(d, out2_hi));

        d = _mm_loadu_si128(s + 6);
        _mm_storeu_si128(o + 6, _mm_xor_si128(d, out3_lo));
        d = _mm_loadu_si128(s + 7);
        _mm_storeu_si128(o + 7, _mm_xor_si128(d, out3_hi));
    }

    // 尾部不足 4 块：逐块标量加密 + xorWords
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

#if BASTION_SIMD_AVX2
// AVX2 8块批量加密，向量化版 encryptBlocksBatch4；in/out 长度 len 必须是 32 的整数倍
inline void encryptBlocksBatch8_AVX2(const BlockCipher& c, const uint8_t* counter,
                                     const uint8_t* in, uint8_t* out, int len) {
    int n = len / 32;
    if (n < 8) {
        // 不足 8 块，回退 SSE2（内部会判断 <4 块再回退标量）
        encryptBlocksBatch4_SSE2(c, counter, in, out, len);
        return;
    }

    uint32_t n0 = readU32LE(counter);
    uint32_t n1 = readU32LE(counter + 4);
    uint32_t n2 = readU32LE(counter + 8);
    uint32_t n3 = readU32LE(counter + 12);
    uint32_t n4 = readU32LE(counter + 16);
    uint32_t n5 = readU32LE(counter + 20);
    uint64_t baseCtr = readU64LE(counter + 24);
    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;

    int i = 0;
    // 8 块批量主循环
    for (; i + 7 < n; i += 8) {
        uint64_t c0 = baseCtr + (uint64_t)i;
        uint64_t c1 = baseCtr + (uint64_t)(i + 1);
        uint64_t c2 = baseCtr + (uint64_t)(i + 2);
        uint64_t c3 = baseCtr + (uint64_t)(i + 3);
        uint64_t c4 = baseCtr + (uint64_t)(i + 4);
        uint64_t c5 = baseCtr + (uint64_t)(i + 5);
        uint64_t c6 = baseCtr + (uint64_t)(i + 6);
        uint64_t c7 = baseCtr + (uint64_t)(i + 7);

        // 8 个 __m256i 状态字：r_k = [块0..7 的 s_k]
        __m256i r0 = _mm256_set1_epi32(n0);
        __m256i r1 = _mm256_set1_epi32(n1);
        __m256i r2 = _mm256_set1_epi32(n2);
        __m256i r3 = _mm256_set1_epi32(n3);
        __m256i r4 = _mm256_set1_epi32(n4);
        __m256i r5 = _mm256_set1_epi32(n5);
        // s6 = 计数器低 32 位，s7 = 计数器高 32 位
        // _mm256_set_epi32 参数顺序 lane7..lane0，lane0 对应块0
        __m256i r6 = _mm256_set_epi32(
            (uint32_t)c7, (uint32_t)c6, (uint32_t)c5, (uint32_t)c4,
            (uint32_t)c3, (uint32_t)c2, (uint32_t)c1, (uint32_t)c0);
        __m256i r7 = _mm256_set_epi32(
            (uint32_t)(c7 >> 32), (uint32_t)(c6 >> 32),
            (uint32_t)(c5 >> 32), (uint32_t)(c4 >> 32),
            (uint32_t)(c3 >> 32), (uint32_t)(c2 >> 32),
            (uint32_t)(c1 >> 32), (uint32_t)(c0 >> 32));

        // 输入白化（8 块共享轮密钥，广播到所有 lane）
        r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[0]));
        r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[0] >> 32)));
        r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[1]));
        r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[1] >> 32)));
        r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[2]));
        r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[2] >> 32)));
        r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[3]));
        r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[3] >> 32)));

        int ki = 4;
        for (int r = 0; r < rounds; r++) {
            if ((r & 1) == 0) {
                BASTION_GMIX_AVX2(r0, r1, r2, r3, r4, r5, r6, r7);
            } else {
                BASTION_HMIX_AVX2(r0, r1, r2, r3, r4, r5, r6, r7);
            }

            // ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
            { __m256i t = r0; r0 = r2; r2 = r7; r7 = r1; r1 = r5; r5 = r4; r4 = r3; r3 = r6; r6 = t; }

            // AddRoundKey
            r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[ki]));
            r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[ki] >> 32)));
            r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[ki + 1]));
            r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
            r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[ki + 2]));
            r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
            r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[ki + 3]));
            r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));
            ki += 4;
        }

        // 输出白化
        r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[ki]));
        r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[ki] >> 32)));
        r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[ki + 1]));
        r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
        r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[ki + 2]));
        r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
        r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[ki + 3]));
        r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

        // 8x8 转置：AVX2 的 unpack 在每个 128 位通道内独立执行，需 permute2x128 跨通道重组
        __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
        __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
        __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
        __m256i t3 = _mm256_unpackhi_epi32(r2, r3);

        __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
        __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
        __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
        __m256i u3 = _mm256_unpackhi_epi64(t1, t3);

        t0 = _mm256_unpacklo_epi32(r4, r5);
        t1 = _mm256_unpackhi_epi32(r4, r5);
        t2 = _mm256_unpacklo_epi32(r6, r7);
        t3 = _mm256_unpackhi_epi32(r6, r7);

        __m256i v0 = _mm256_unpacklo_epi64(t0, t2);
        __m256i v1 = _mm256_unpackhi_epi64(t0, t2);
        __m256i v2 = _mm256_unpacklo_epi64(t1, t3);
        __m256i v3 = _mm256_unpackhi_epi64(t1, t3);

        // permute2x128 跨 128 位通道：u.low+v.low → 块i 的前 16B，u.high+v.high → 块i+4 的前 16B
        // ks_k 是块 k 的完整 32 字节密钥流（前 16B = s0..s3，后 16B = s4..s7）
        __m256i ks0 = _mm256_permute2x128_si256(u0, v0, 0x20);
        __m256i ks4 = _mm256_permute2x128_si256(u0, v0, 0x31);
        __m256i ks1 = _mm256_permute2x128_si256(u1, v1, 0x20);
        __m256i ks5 = _mm256_permute2x128_si256(u1, v1, 0x31);
        __m256i ks2 = _mm256_permute2x128_si256(u2, v2, 0x20);
        __m256i ks6 = _mm256_permute2x128_si256(u2, v2, 0x31);
        __m256i ks3 = _mm256_permute2x128_si256(u3, v3, 0x20);
        __m256i ks7 = _mm256_permute2x128_si256(u3, v3, 0x31);

        // 写出 8 块，每块 1 个 __m256i（32 字节），与 src 异或后写入 dst
        const __m256i* s = reinterpret_cast<const __m256i*>(in + i * 32);
        __m256i* o = reinterpret_cast<__m256i*>(out + i * 32);
        __m256i d;

        d = _mm256_loadu_si256(s + 0);
        _mm256_storeu_si256(o + 0, _mm256_xor_si256(d, ks0));
        d = _mm256_loadu_si256(s + 1);
        _mm256_storeu_si256(o + 1, _mm256_xor_si256(d, ks1));
        d = _mm256_loadu_si256(s + 2);
        _mm256_storeu_si256(o + 2, _mm256_xor_si256(d, ks2));
        d = _mm256_loadu_si256(s + 3);
        _mm256_storeu_si256(o + 3, _mm256_xor_si256(d, ks3));
        d = _mm256_loadu_si256(s + 4);
        _mm256_storeu_si256(o + 4, _mm256_xor_si256(d, ks4));
        d = _mm256_loadu_si256(s + 5);
        _mm256_storeu_si256(o + 5, _mm256_xor_si256(d, ks5));
        d = _mm256_loadu_si256(s + 6);
        _mm256_storeu_si256(o + 6, _mm256_xor_si256(d, ks6));
        d = _mm256_loadu_si256(s + 7);
        _mm256_storeu_si256(o + 7, _mm256_xor_si256(d, ks7));
    }

    // 清理 AVX 状态，避免 AVX→SSE 转换惩罚
    _mm256_zeroupper();

    // 尾部不足 8 块：构造推进后的 counter，回退 SSE2（内部继续判断 <4 块再回退标量）
    if (i < n) {
        uint8_t ctrBuf[32];
        std::memcpy(ctrBuf, counter, 24);
        writeU64LE(ctrBuf + 24, baseCtr + (uint64_t)i);
        int remain = (n - i) * 32;
        encryptBlocksBatch4_SSE2(c, ctrBuf, in + i * 32, out + i * 32, remain);
    }
}
#endif // BASTION_SIMD_AVX2

// 从输入加载初始状态的批量加解密
// CTR 的初始状态是 nonce+counter（只需 set1 广播 nonce + set_epi32 打包 counter）
// CBC 解密 / XTS 加解密的初始状态是 4/8 块各不相同的输入数据，需要加载 + 转置
// 加解密核心（16 轮 Mix + ShiftRows + AddRoundKey + 白化）与 CTR 版完全相同

// 带 tweak 的单块加解密：加密 C = E(P^T)^T，解密 P = D(C^T)^T
// XTS 的尾巴块和不足一批的零头用它
inline void xtsBlockCrypt(const BlockCipher& c, const uint8_t* in, uint8_t* out,
                          const uint8_t* tweak, bool encrypt) {
    uint8_t blk[32];
    xorWords(in, tweak, blk, 32);
    if (encrypt) blockEncrypt(blk, blk, c);
    else blockDecrypt(blk, blk, c);
    xorWords(blk, tweak, out, 32);
}

// SSE2 4块批量加密，从输入数据加载初始状态（XTS 加密用）
// in/out 长度 len 必须是 32 的整数倍，in 可等于 out（原地）
// tweaks 非空时按块做 XTS 的两次 tweak 异或（C = E(P^T)^T），省掉外面两遍全缓冲读写
inline void encryptBlocksFromInputBatch4_SSE2(const BlockCipher& c,
                                              const uint8_t* in, uint8_t* out, int len,
                                              const uint8_t* tweaks = nullptr) {
    int n = len / 32;
    if (n < 4) {
        // 不足 4 块走标量，带 tweak 时把 tweak 揉进加解密
        for (int i = 0; i < n; i++) {
            if (tweaks == nullptr) blockEncrypt(in + i * 32, out + i * 32, c);
            else xtsBlockCrypt(c, in + i * 32, out + i * 32, tweaks + i * 32, true);
        }
        return;
    }

    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;
    const __m128i* in128 = reinterpret_cast<const __m128i*>(in);
    __m128i* out128 = reinterpret_cast<__m128i*>(out);

    int i = 0;
    for (; i + 3 < n; i += 4) {
        // 加载 4 块的前 16 字节（s0..s3），转置成 r0..r3
        __m128i a0 = _mm_loadu_si128(in128 + (i + 0) * 2);
        __m128i a1 = _mm_loadu_si128(in128 + (i + 1) * 2);
        __m128i a2 = _mm_loadu_si128(in128 + (i + 2) * 2);
        __m128i a3 = _mm_loadu_si128(in128 + (i + 3) * 2);
        // 带 tweak 时先把 tweak 揉进明文，这是 C = E(P^T)^T 的前半步
        if (tweaks != nullptr) {
            const __m128i* tw = reinterpret_cast<const __m128i*>(tweaks + i * 32);
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(tw + 0));
            a1 = _mm_xor_si128(a1, _mm_loadu_si128(tw + 2));
            a2 = _mm_xor_si128(a2, _mm_loadu_si128(tw + 4));
            a3 = _mm_xor_si128(a3, _mm_loadu_si128(tw + 6));
        }
        __m128i r0, r1, r2, r3;
        transpose4x4_sse2(a0, a1, a2, a3, r0, r1, r2, r3);

        // 加载 4 块的后 16 字节（s4..s7），转置成 r4..r7
        __m128i b0 = _mm_loadu_si128(in128 + (i + 0) * 2 + 1);
        __m128i b1 = _mm_loadu_si128(in128 + (i + 1) * 2 + 1);
        __m128i b2 = _mm_loadu_si128(in128 + (i + 2) * 2 + 1);
        __m128i b3 = _mm_loadu_si128(in128 + (i + 3) * 2 + 1);
        if (tweaks != nullptr) {
            const __m128i* tw = reinterpret_cast<const __m128i*>(tweaks + i * 32);
            b0 = _mm_xor_si128(b0, _mm_loadu_si128(tw + 1));
            b1 = _mm_xor_si128(b1, _mm_loadu_si128(tw + 3));
            b2 = _mm_xor_si128(b2, _mm_loadu_si128(tw + 5));
            b3 = _mm_xor_si128(b3, _mm_loadu_si128(tw + 7));
        }
        __m128i r4, r5, r6, r7;
        transpose4x4_sse2(b0, b1, b2, b3, r4, r5, r6, r7);

        // 输入白化
        r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[0]));
        r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[0] >> 32)));
        r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[1]));
        r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[1] >> 32)));
        r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[2]));
        r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[2] >> 32)));
        r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[3]));
        r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[3] >> 32)));

        int ki = 4;
        for (int r = 0; r < rounds; r++) {
            if ((r & 1) == 0) BASTION_GMIX_SSE2(r0, r1, r2, r3, r4, r5, r6, r7);
            else BASTION_HMIX_SSE2(r0, r1, r2, r3, r4, r5, r6, r7);
            // ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
            { __m128i t = r0; r0 = r2; r2 = r7; r7 = r1; r1 = r5; r5 = r4; r4 = r3; r3 = r6; r6 = t; }
            r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[ki]));
            r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[ki] >> 32)));
            r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[ki + 1]));
            r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
            r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[ki + 2]));
            r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
            r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[ki + 3]));
            r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));
            ki += 4;
        }

        // 输出白化
        r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[ki]));
        r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[ki] >> 32)));
        r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[ki + 1]));
        r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
        r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[ki + 2]));
        r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
        r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[ki + 3]));
        r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

        // 转置写出
        __m128i o0_lo, o1_lo, o2_lo, o3_lo;
        transpose4x4_sse2(r0, r1, r2, r3, o0_lo, o1_lo, o2_lo, o3_lo);
        __m128i o0_hi, o1_hi, o2_hi, o3_hi;
        transpose4x4_sse2(r4, r5, r6, r7, o0_hi, o1_hi, o2_hi, o3_hi);

        // 带 tweak 时输出前再异或一次，凑齐 C = E(P^T)^T
        if (tweaks != nullptr) {
            const __m128i* tw = reinterpret_cast<const __m128i*>(tweaks + i * 32);
            o0_lo = _mm_xor_si128(o0_lo, _mm_loadu_si128(tw + 0));
            o0_hi = _mm_xor_si128(o0_hi, _mm_loadu_si128(tw + 1));
            o1_lo = _mm_xor_si128(o1_lo, _mm_loadu_si128(tw + 2));
            o1_hi = _mm_xor_si128(o1_hi, _mm_loadu_si128(tw + 3));
            o2_lo = _mm_xor_si128(o2_lo, _mm_loadu_si128(tw + 4));
            o2_hi = _mm_xor_si128(o2_hi, _mm_loadu_si128(tw + 5));
            o3_lo = _mm_xor_si128(o3_lo, _mm_loadu_si128(tw + 6));
            o3_hi = _mm_xor_si128(o3_hi, _mm_loadu_si128(tw + 7));
        }

        __m128i* o = out128 + i * 2;
        _mm_storeu_si128(o + 0, o0_lo);
        _mm_storeu_si128(o + 1, o0_hi);
        _mm_storeu_si128(o + 2, o1_lo);
        _mm_storeu_si128(o + 3, o1_hi);
        _mm_storeu_si128(o + 4, o2_lo);
        _mm_storeu_si128(o + 5, o2_hi);
        _mm_storeu_si128(o + 6, o3_lo);
        _mm_storeu_si128(o + 7, o3_hi);
    }

    // 尾部不足 4 块，带 tweak 时把 tweak 揉进加解密
    for (; i < n; i++) {
        if (tweaks == nullptr) blockEncrypt(in + i * 32, out + i * 32, c);
        else xtsBlockCrypt(c, in + i * 32, out + i * 32, tweaks + i * 32, true);
    }
}

#if BASTION_SIMD_AVX2
// AVX2 8块批量加密，从输入数据加载初始状态（XTS 加密用）
// tweaks 非空时按块做 XTS 的两次 tweak 异或（C = E(P^T)^T），省掉外面两遍全缓冲读写
inline void encryptBlocksFromInputBatch8_AVX2(const BlockCipher& c,
                                              const uint8_t* in, uint8_t* out, int len,
                                              const uint8_t* tweaks = nullptr) {
    int n = len / 32;
    if (n < 8) {
        encryptBlocksFromInputBatch4_SSE2(c, in, out, len, tweaks);
        return;
    }

    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;
    const __m256i* in256 = reinterpret_cast<const __m256i*>(in);
    __m256i* out256 = reinterpret_cast<__m256i*>(out);

    int i = 0;
    for (; i + 7 < n; i += 8) {
        // 加载 8 块（每块 32 字节 = 1 个 __m256i），转置成 8 个 __m256i 状态字
        // 8x8 转置：先按 4+4 分两组加载，unpack + permute
        __m256i v0 = _mm256_loadu_si256(in256 + i + 0);  // 块0: s0..s7
        __m256i v1 = _mm256_loadu_si256(in256 + i + 1);  // 块1
        __m256i v2 = _mm256_loadu_si256(in256 + i + 2);  // 块2
        __m256i v3 = _mm256_loadu_si256(in256 + i + 3);  // 块3
        __m256i v4 = _mm256_loadu_si256(in256 + i + 4);  // 块4
        __m256i v5 = _mm256_loadu_si256(in256 + i + 5);  // 块5
        __m256i v6 = _mm256_loadu_si256(in256 + i + 6);  // 块6
        __m256i v7 = _mm256_loadu_si256(in256 + i + 7);  // 块7

        // 带 tweak 时先把 tweak 揉进明文，这是 C = E(P^T)^T 的前半步
        if (tweaks != nullptr) {
            const __m256i* tw = reinterpret_cast<const __m256i*>(tweaks + i * 32);
            v0 = _mm256_xor_si256(v0, _mm256_loadu_si256(tw + 0));
            v1 = _mm256_xor_si256(v1, _mm256_loadu_si256(tw + 1));
            v2 = _mm256_xor_si256(v2, _mm256_loadu_si256(tw + 2));
            v3 = _mm256_xor_si256(v3, _mm256_loadu_si256(tw + 3));
            v4 = _mm256_xor_si256(v4, _mm256_loadu_si256(tw + 4));
            v5 = _mm256_xor_si256(v5, _mm256_loadu_si256(tw + 5));
            v6 = _mm256_xor_si256(v6, _mm256_loadu_si256(tw + 6));
            v7 = _mm256_xor_si256(v7, _mm256_loadu_si256(tw + 7));
        }

        // 8x8 转置（每块 8 个 uint32，8 块 → 8 个 __m256i 各含 8 块的同一状态字）
        __m256i t0 = _mm256_unpacklo_epi32(v0, v1);
        __m256i t1 = _mm256_unpackhi_epi32(v0, v1);
        __m256i t2 = _mm256_unpacklo_epi32(v2, v3);
        __m256i t3 = _mm256_unpackhi_epi32(v2, v3);
        __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
        __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
        __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
        __m256i u3 = _mm256_unpackhi_epi64(t1, t3);

        t0 = _mm256_unpacklo_epi32(v4, v5);
        t1 = _mm256_unpackhi_epi32(v4, v5);
        t2 = _mm256_unpacklo_epi32(v6, v7);
        t3 = _mm256_unpackhi_epi32(v6, v7);
        __m256i v0_ = _mm256_unpacklo_epi64(t0, t2);
        __m256i v1_ = _mm256_unpackhi_epi64(t0, t2);
        __m256i v2_ = _mm256_unpacklo_epi64(t1, t3);
        __m256i v3_ = _mm256_unpackhi_epi64(t1, t3);

        // 跨 128 位通道重组：permute2x128 把 u/v 的低/高 128 组合成 8 块的状态字
        // r_k 的 low 128 = 块0..3 的 s_k，high 128 = 块4..7 的 s_k
        __m256i r0 = _mm256_permute2x128_si256(u0, v0_, 0x20);
        __m256i r1 = _mm256_permute2x128_si256(u1, v1_, 0x20);
        __m256i r2 = _mm256_permute2x128_si256(u2, v2_, 0x20);
        __m256i r3 = _mm256_permute2x128_si256(u3, v3_, 0x20);
        __m256i r4 = _mm256_permute2x128_si256(u0, v0_, 0x31);
        __m256i r5 = _mm256_permute2x128_si256(u1, v1_, 0x31);
        __m256i r6 = _mm256_permute2x128_si256(u2, v2_, 0x31);
        __m256i r7 = _mm256_permute2x128_si256(u3, v3_, 0x31);

        // 输入白化
        r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[0]));
        r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[0] >> 32)));
        r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[1]));
        r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[1] >> 32)));
        r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[2]));
        r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[2] >> 32)));
        r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[3]));
        r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[3] >> 32)));

        int ki = 4;
        for (int r = 0; r < rounds; r++) {
            if ((r & 1) == 0) BASTION_GMIX_AVX2(r0, r1, r2, r3, r4, r5, r6, r7);
            else BASTION_HMIX_AVX2(r0, r1, r2, r3, r4, r5, r6, r7);
            // ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
            { __m256i t = r0; r0 = r2; r2 = r7; r7 = r1; r1 = r5; r5 = r4; r4 = r3; r3 = r6; r6 = t; }
            r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[ki]));
            r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[ki] >> 32)));
            r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[ki + 1]));
            r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
            r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[ki + 2]));
            r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
            r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[ki + 3]));
            r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));
            ki += 4;
        }

        // 输出白化
        r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[ki]));
        r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[ki] >> 32)));
        r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[ki + 1]));
        r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
        r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[ki + 2]));
        r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
        r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[ki + 3]));
        r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

        // 8x8 逆转置：8 个 __m256i 状态字 → 8 块的 32 字节输出
        // 与加密批量函数的写出转置逻辑相同
        t0 = _mm256_unpacklo_epi32(r0, r1);
        t1 = _mm256_unpackhi_epi32(r0, r1);
        t2 = _mm256_unpacklo_epi32(r2, r3);
        t3 = _mm256_unpackhi_epi32(r2, r3);
        u0 = _mm256_unpacklo_epi64(t0, t2);
        u1 = _mm256_unpackhi_epi64(t0, t2);
        u2 = _mm256_unpacklo_epi64(t1, t3);
        u3 = _mm256_unpackhi_epi64(t1, t3);

        t0 = _mm256_unpacklo_epi32(r4, r5);
        t1 = _mm256_unpackhi_epi32(r4, r5);
        t2 = _mm256_unpacklo_epi32(r6, r7);
        t3 = _mm256_unpackhi_epi32(r6, r7);
        v0_ = _mm256_unpacklo_epi64(t0, t2);
        v1_ = _mm256_unpackhi_epi64(t0, t2);
        v2_ = _mm256_unpacklo_epi64(t1, t3);
        v3_ = _mm256_unpackhi_epi64(t1, t3);

        __m256i ks0 = _mm256_permute2x128_si256(u0, v0_, 0x20);
        __m256i ks1 = _mm256_permute2x128_si256(u1, v1_, 0x20);
        __m256i ks2 = _mm256_permute2x128_si256(u2, v2_, 0x20);
        __m256i ks3 = _mm256_permute2x128_si256(u3, v3_, 0x20);
        __m256i ks4 = _mm256_permute2x128_si256(u0, v0_, 0x31);
        __m256i ks5 = _mm256_permute2x128_si256(u1, v1_, 0x31);
        __m256i ks6 = _mm256_permute2x128_si256(u2, v2_, 0x31);
        __m256i ks7 = _mm256_permute2x128_si256(u3, v3_, 0x31);

        // 带 tweak 时输出前再异或一次，凑齐 C = E(P^T)^T
        if (tweaks != nullptr) {
            const __m256i* tw = reinterpret_cast<const __m256i*>(tweaks + i * 32);
            ks0 = _mm256_xor_si256(ks0, _mm256_loadu_si256(tw + 0));
            ks1 = _mm256_xor_si256(ks1, _mm256_loadu_si256(tw + 1));
            ks2 = _mm256_xor_si256(ks2, _mm256_loadu_si256(tw + 2));
            ks3 = _mm256_xor_si256(ks3, _mm256_loadu_si256(tw + 3));
            ks4 = _mm256_xor_si256(ks4, _mm256_loadu_si256(tw + 4));
            ks5 = _mm256_xor_si256(ks5, _mm256_loadu_si256(tw + 5));
            ks6 = _mm256_xor_si256(ks6, _mm256_loadu_si256(tw + 6));
            ks7 = _mm256_xor_si256(ks7, _mm256_loadu_si256(tw + 7));
        }

        __m256i* o = out256 + i;
        _mm256_storeu_si256(o + 0, ks0);
        _mm256_storeu_si256(o + 1, ks1);
        _mm256_storeu_si256(o + 2, ks2);
        _mm256_storeu_si256(o + 3, ks3);
        _mm256_storeu_si256(o + 4, ks4);
        _mm256_storeu_si256(o + 5, ks5);
        _mm256_storeu_si256(o + 6, ks6);
        _mm256_storeu_si256(o + 7, ks7);
    }

    _mm256_zeroupper();

    // 尾部不足 8 块，回退 SSE2，tweak 指针跟着往后挪
    if (i < n) {
        encryptBlocksFromInputBatch4_SSE2(c, in + i * 32, out + i * 32, (n - i) * 32,
                                          tweaks ? tweaks + i * 32 : nullptr);
    }
}
#endif // BASTION_SIMD_AVX2

// SSE2 4块批量解密，从输入数据加载初始状态（CBC/XTS 解密用）
// 解密是加密的逆：先解除输出白化，倒序轮（解除 AddRoundKey → 逆 ShiftRows → 逆 ColumnMix），解除输入白化
inline void decryptBlocksBatch4_SSE2(const BlockCipher& c,
                                     const uint8_t* in, uint8_t* out, int len,
                                     const uint8_t* tweaks = nullptr) {
    int n = len / 32;
    if (n < 4) {
        // 不足 4 块走标量，带 tweak 时把 tweak 揉进加解密
        for (int i = 0; i < n; i++) {
            if (tweaks == nullptr) blockDecrypt(in + i * 32, out + i * 32, c);
            else xtsBlockCrypt(c, in + i * 32, out + i * 32, tweaks + i * 32, false);
        }
        return;
    }

    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;
    const __m128i* in128 = reinterpret_cast<const __m128i*>(in);
    __m128i* out128 = reinterpret_cast<__m128i*>(out);

    int i = 0;
    for (; i + 3 < n; i += 4) {
        // 加载 + 转置（同 encryptBlocksFromInputBatch4_SSE2）
        __m128i a0 = _mm_loadu_si128(in128 + (i + 0) * 2);
        __m128i a1 = _mm_loadu_si128(in128 + (i + 1) * 2);
        __m128i a2 = _mm_loadu_si128(in128 + (i + 2) * 2);
        __m128i a3 = _mm_loadu_si128(in128 + (i + 3) * 2);
        // 带 tweak 时先把 tweak 揉进密文，这是 P = D(C^T)^T 的前半步
        if (tweaks != nullptr) {
            const __m128i* tw = reinterpret_cast<const __m128i*>(tweaks + i * 32);
            a0 = _mm_xor_si128(a0, _mm_loadu_si128(tw + 0));
            a1 = _mm_xor_si128(a1, _mm_loadu_si128(tw + 2));
            a2 = _mm_xor_si128(a2, _mm_loadu_si128(tw + 4));
            a3 = _mm_xor_si128(a3, _mm_loadu_si128(tw + 6));
        }
        __m128i r0, r1, r2, r3;
        transpose4x4_sse2(a0, a1, a2, a3, r0, r1, r2, r3);

        __m128i b0 = _mm_loadu_si128(in128 + (i + 0) * 2 + 1);
        __m128i b1 = _mm_loadu_si128(in128 + (i + 1) * 2 + 1);
        __m128i b2 = _mm_loadu_si128(in128 + (i + 2) * 2 + 1);
        __m128i b3 = _mm_loadu_si128(in128 + (i + 3) * 2 + 1);
        if (tweaks != nullptr) {
            const __m128i* tw = reinterpret_cast<const __m128i*>(tweaks + i * 32);
            b0 = _mm_xor_si128(b0, _mm_loadu_si128(tw + 1));
            b1 = _mm_xor_si128(b1, _mm_loadu_si128(tw + 3));
            b2 = _mm_xor_si128(b2, _mm_loadu_si128(tw + 5));
            b3 = _mm_xor_si128(b3, _mm_loadu_si128(tw + 7));
        }
        __m128i r4, r5, r6, r7;
        transpose4x4_sse2(b0, b1, b2, b3, r4, r5, r6, r7);

        // 解除输出白化（最后一组轮密钥）
        int ki = 4 + rounds * 4;
        r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[ki]));
        r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[ki] >> 32)));
        r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[ki + 1]));
        r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
        r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[ki + 2]));
        r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
        r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[ki + 3]));
        r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

        // 倒序轮
        for (int r = rounds - 1; r >= 0; r--) {
            ki = 4 + r * 4;
            // 解除 AddRoundKey
            r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[ki]));
            r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[ki] >> 32)));
            r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[ki + 1]));
            r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
            r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[ki + 2]));
            r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
            r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[ki + 3]));
            r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

            // 逆 ShiftRows：8-循环置换的逆
            { __m128i t = r0; r0 = r6; r6 = r3; r3 = r4; r4 = r5; r5 = r1; r1 = r7; r7 = r2; r2 = t; }

            // 逆 ColumnMix
            if ((r & 1) == 0) BASTION_INV_GMIX_SSE2(r0, r1, r2, r3, r4, r5, r6, r7);
            else BASTION_INV_HMIX_SSE2(r0, r1, r2, r3, r4, r5, r6, r7);
        }

        // 解除输入白化
        r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[0]));
        r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[0] >> 32)));
        r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[1]));
        r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[1] >> 32)));
        r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[2]));
        r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[2] >> 32)));
        r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[3]));
        r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[3] >> 32)));

        // 转置写出
        __m128i o0_lo, o1_lo, o2_lo, o3_lo;
        transpose4x4_sse2(r0, r1, r2, r3, o0_lo, o1_lo, o2_lo, o3_lo);
        __m128i o0_hi, o1_hi, o2_hi, o3_hi;
        transpose4x4_sse2(r4, r5, r6, r7, o0_hi, o1_hi, o2_hi, o3_hi);

        // 带 tweak 时输出前再异或一次，凑齐 P = D(C^T)^T
        if (tweaks != nullptr) {
            const __m128i* tw = reinterpret_cast<const __m128i*>(tweaks + i * 32);
            o0_lo = _mm_xor_si128(o0_lo, _mm_loadu_si128(tw + 0));
            o0_hi = _mm_xor_si128(o0_hi, _mm_loadu_si128(tw + 1));
            o1_lo = _mm_xor_si128(o1_lo, _mm_loadu_si128(tw + 2));
            o1_hi = _mm_xor_si128(o1_hi, _mm_loadu_si128(tw + 3));
            o2_lo = _mm_xor_si128(o2_lo, _mm_loadu_si128(tw + 4));
            o2_hi = _mm_xor_si128(o2_hi, _mm_loadu_si128(tw + 5));
            o3_lo = _mm_xor_si128(o3_lo, _mm_loadu_si128(tw + 6));
            o3_hi = _mm_xor_si128(o3_hi, _mm_loadu_si128(tw + 7));
        }

        __m128i* o = out128 + i * 2;
        _mm_storeu_si128(o + 0, o0_lo);
        _mm_storeu_si128(o + 1, o0_hi);
        _mm_storeu_si128(o + 2, o1_lo);
        _mm_storeu_si128(o + 3, o1_hi);
        _mm_storeu_si128(o + 4, o2_lo);
        _mm_storeu_si128(o + 5, o2_hi);
        _mm_storeu_si128(o + 6, o3_lo);
        _mm_storeu_si128(o + 7, o3_hi);
    }

    // 尾部不足 4 块，带 tweak 时把 tweak 揉进加解密
    for (; i < n; i++) {
        if (tweaks == nullptr) blockDecrypt(in + i * 32, out + i * 32, c);
        else xtsBlockCrypt(c, in + i * 32, out + i * 32, tweaks + i * 32, false);
    }
}

#if BASTION_SIMD_AVX2
// AVX2 8块批量解密，从输入数据加载初始状态（CBC/XTS 解密用）
// tweaks 非空时按块做 XTS 的两次 tweak 异或（P = D(C^T)^T），省掉外面两遍全缓冲读写
inline void decryptBlocksBatch8_AVX2(const BlockCipher& c,
                                     const uint8_t* in, uint8_t* out, int len,
                                     const uint8_t* tweaks = nullptr) {
    int n = len / 32;
    if (n < 8) {
        decryptBlocksBatch4_SSE2(c, in, out, len, tweaks);
        return;
    }

    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;
    const __m256i* in256 = reinterpret_cast<const __m256i*>(in);
    __m256i* out256 = reinterpret_cast<__m256i*>(out);

    int i = 0;
    for (; i + 7 < n; i += 8) {
        // 加载 + 8x8 转置（同 encryptBlocksFromInputBatch8_AVX2）
        __m256i v0 = _mm256_loadu_si256(in256 + i + 0);
        __m256i v1 = _mm256_loadu_si256(in256 + i + 1);
        __m256i v2 = _mm256_loadu_si256(in256 + i + 2);
        __m256i v3 = _mm256_loadu_si256(in256 + i + 3);
        __m256i v4 = _mm256_loadu_si256(in256 + i + 4);
        __m256i v5 = _mm256_loadu_si256(in256 + i + 5);
        __m256i v6 = _mm256_loadu_si256(in256 + i + 6);
        __m256i v7 = _mm256_loadu_si256(in256 + i + 7);

        // 带 tweak 时先把 tweak 揉进密文，这是 P = D(C^T)^T 的前半步
        if (tweaks != nullptr) {
            const __m256i* tw = reinterpret_cast<const __m256i*>(tweaks + i * 32);
            v0 = _mm256_xor_si256(v0, _mm256_loadu_si256(tw + 0));
            v1 = _mm256_xor_si256(v1, _mm256_loadu_si256(tw + 1));
            v2 = _mm256_xor_si256(v2, _mm256_loadu_si256(tw + 2));
            v3 = _mm256_xor_si256(v3, _mm256_loadu_si256(tw + 3));
            v4 = _mm256_xor_si256(v4, _mm256_loadu_si256(tw + 4));
            v5 = _mm256_xor_si256(v5, _mm256_loadu_si256(tw + 5));
            v6 = _mm256_xor_si256(v6, _mm256_loadu_si256(tw + 6));
            v7 = _mm256_xor_si256(v7, _mm256_loadu_si256(tw + 7));
        }

        __m256i t0 = _mm256_unpacklo_epi32(v0, v1);
        __m256i t1 = _mm256_unpackhi_epi32(v0, v1);
        __m256i t2 = _mm256_unpacklo_epi32(v2, v3);
        __m256i t3 = _mm256_unpackhi_epi32(v2, v3);
        __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
        __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
        __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
        __m256i u3 = _mm256_unpackhi_epi64(t1, t3);

        t0 = _mm256_unpacklo_epi32(v4, v5);
        t1 = _mm256_unpackhi_epi32(v4, v5);
        t2 = _mm256_unpacklo_epi32(v6, v7);
        t3 = _mm256_unpackhi_epi32(v6, v7);
        __m256i v0_ = _mm256_unpacklo_epi64(t0, t2);
        __m256i v1_ = _mm256_unpackhi_epi64(t0, t2);
        __m256i v2_ = _mm256_unpacklo_epi64(t1, t3);
        __m256i v3_ = _mm256_unpackhi_epi64(t1, t3);

        __m256i r0 = _mm256_permute2x128_si256(u0, v0_, 0x20);
        __m256i r1 = _mm256_permute2x128_si256(u1, v1_, 0x20);
        __m256i r2 = _mm256_permute2x128_si256(u2, v2_, 0x20);
        __m256i r3 = _mm256_permute2x128_si256(u3, v3_, 0x20);
        __m256i r4 = _mm256_permute2x128_si256(u0, v0_, 0x31);
        __m256i r5 = _mm256_permute2x128_si256(u1, v1_, 0x31);
        __m256i r6 = _mm256_permute2x128_si256(u2, v2_, 0x31);
        __m256i r7 = _mm256_permute2x128_si256(u3, v3_, 0x31);

        // 解除输出白化
        int ki = 4 + rounds * 4;
        r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[ki]));
        r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[ki] >> 32)));
        r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[ki + 1]));
        r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
        r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[ki + 2]));
        r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
        r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[ki + 3]));
        r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

        // 倒序轮
        for (int r = rounds - 1; r >= 0; r--) {
            ki = 4 + r * 4;
            r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[ki]));
            r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[ki] >> 32)));
            r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[ki + 1]));
            r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
            r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[ki + 2]));
            r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
            r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[ki + 3]));
            r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

            // 逆 ShiftRows：8-循环置换的逆
            { __m256i t = r0; r0 = r6; r6 = r3; r3 = r4; r4 = r5; r5 = r1; r1 = r7; r7 = r2; r2 = t; }

            if ((r & 1) == 0) BASTION_INV_GMIX_AVX2(r0, r1, r2, r3, r4, r5, r6, r7);
            else BASTION_INV_HMIX_AVX2(r0, r1, r2, r3, r4, r5, r6, r7);
        }

        // 解除输入白化
        r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[0]));
        r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[0] >> 32)));
        r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[1]));
        r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[1] >> 32)));
        r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[2]));
        r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[2] >> 32)));
        r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[3]));
        r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[3] >> 32)));

        // 8x8 逆转置写出
        t0 = _mm256_unpacklo_epi32(r0, r1);
        t1 = _mm256_unpackhi_epi32(r0, r1);
        t2 = _mm256_unpacklo_epi32(r2, r3);
        t3 = _mm256_unpackhi_epi32(r2, r3);
        u0 = _mm256_unpacklo_epi64(t0, t2);
        u1 = _mm256_unpackhi_epi64(t0, t2);
        u2 = _mm256_unpacklo_epi64(t1, t3);
        u3 = _mm256_unpackhi_epi64(t1, t3);

        t0 = _mm256_unpacklo_epi32(r4, r5);
        t1 = _mm256_unpackhi_epi32(r4, r5);
        t2 = _mm256_unpacklo_epi32(r6, r7);
        t3 = _mm256_unpackhi_epi32(r6, r7);
        v0_ = _mm256_unpacklo_epi64(t0, t2);
        v1_ = _mm256_unpackhi_epi64(t0, t2);
        v2_ = _mm256_unpacklo_epi64(t1, t3);
        v3_ = _mm256_unpackhi_epi64(t1, t3);

        __m256i ks0 = _mm256_permute2x128_si256(u0, v0_, 0x20);
        __m256i ks1 = _mm256_permute2x128_si256(u1, v1_, 0x20);
        __m256i ks2 = _mm256_permute2x128_si256(u2, v2_, 0x20);
        __m256i ks3 = _mm256_permute2x128_si256(u3, v3_, 0x20);
        __m256i ks4 = _mm256_permute2x128_si256(u0, v0_, 0x31);
        __m256i ks5 = _mm256_permute2x128_si256(u1, v1_, 0x31);
        __m256i ks6 = _mm256_permute2x128_si256(u2, v2_, 0x31);
        __m256i ks7 = _mm256_permute2x128_si256(u3, v3_, 0x31);

        // 带 tweak 时输出前再异或一次，凑齐 P = D(C^T)^T
        if (tweaks != nullptr) {
            const __m256i* tw = reinterpret_cast<const __m256i*>(tweaks + i * 32);
            ks0 = _mm256_xor_si256(ks0, _mm256_loadu_si256(tw + 0));
            ks1 = _mm256_xor_si256(ks1, _mm256_loadu_si256(tw + 1));
            ks2 = _mm256_xor_si256(ks2, _mm256_loadu_si256(tw + 2));
            ks3 = _mm256_xor_si256(ks3, _mm256_loadu_si256(tw + 3));
            ks4 = _mm256_xor_si256(ks4, _mm256_loadu_si256(tw + 4));
            ks5 = _mm256_xor_si256(ks5, _mm256_loadu_si256(tw + 5));
            ks6 = _mm256_xor_si256(ks6, _mm256_loadu_si256(tw + 6));
            ks7 = _mm256_xor_si256(ks7, _mm256_loadu_si256(tw + 7));
        }

        __m256i* o = out256 + i;
        _mm256_storeu_si256(o + 0, ks0);
        _mm256_storeu_si256(o + 1, ks1);
        _mm256_storeu_si256(o + 2, ks2);
        _mm256_storeu_si256(o + 3, ks3);
        _mm256_storeu_si256(o + 4, ks4);
        _mm256_storeu_si256(o + 5, ks5);
        _mm256_storeu_si256(o + 6, ks6);
        _mm256_storeu_si256(o + 7, ks7);
    }

    _mm256_zeroupper();

    // 尾部不足 8 块，回退 SSE2，tweak 指针跟着往后挪
    if (i < n) {
        decryptBlocksBatch4_SSE2(c, in + i * 32, out + i * 32, (n - i) * 32,
                                 tweaks ? tweaks + i * 32 : nullptr);
    }
}
#endif // BASTION_SIMD_AVX2

#if BASTION_SIMD_AVX2
// CBC 解密专用：8 块 AVX2 批量解密 + XOR prev 合并写出
// 解密结果 D(C) 直接 XOR prev 写到 out，省去 decBuf 中间缓冲的 100MB 写 + 100MB 读
// in: ciphertext（原始密文，本函数不修改），out: plaintext
// firstPrev: block[0] 的 prev（IV 或前一段最后一块密文）
// 倒序存储保证 in-place（out == in）安全：写出 out[j] 前先读 in[j-1] 作为 p[j]
inline void cbcDecryptBatch8_AVX2_XorPrev(const BlockCipher& c,
                                          const uint8_t* in, uint8_t* out,
                                          const uint8_t* firstPrev) {
    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;
    const __m256i* in256 = reinterpret_cast<const __m256i*>(in);
    __m256i* out256 = reinterpret_cast<__m256i*>(out);

    // 加载 8 块 + 8x8 转置（同 decryptBlocksBatch8_AVX2）
    __m256i v0 = _mm256_loadu_si256(in256 + 0);
    __m256i v1 = _mm256_loadu_si256(in256 + 1);
    __m256i v2 = _mm256_loadu_si256(in256 + 2);
    __m256i v3 = _mm256_loadu_si256(in256 + 3);
    __m256i v4 = _mm256_loadu_si256(in256 + 4);
    __m256i v5 = _mm256_loadu_si256(in256 + 5);
    __m256i v6 = _mm256_loadu_si256(in256 + 6);
    __m256i v7 = _mm256_loadu_si256(in256 + 7);

    __m256i t0 = _mm256_unpacklo_epi32(v0, v1);
    __m256i t1 = _mm256_unpackhi_epi32(v0, v1);
    __m256i t2 = _mm256_unpacklo_epi32(v2, v3);
    __m256i t3 = _mm256_unpackhi_epi32(v2, v3);
    __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    __m256i u3 = _mm256_unpackhi_epi64(t1, t3);

    t0 = _mm256_unpacklo_epi32(v4, v5);
    t1 = _mm256_unpackhi_epi32(v4, v5);
    t2 = _mm256_unpacklo_epi32(v6, v7);
    t3 = _mm256_unpackhi_epi32(v6, v7);
    __m256i v0_ = _mm256_unpacklo_epi64(t0, t2);
    __m256i v1_ = _mm256_unpackhi_epi64(t0, t2);
    __m256i v2_ = _mm256_unpacklo_epi64(t1, t3);
    __m256i v3_ = _mm256_unpackhi_epi64(t1, t3);

    __m256i r0 = _mm256_permute2x128_si256(u0, v0_, 0x20);
    __m256i r1 = _mm256_permute2x128_si256(u1, v1_, 0x20);
    __m256i r2 = _mm256_permute2x128_si256(u2, v2_, 0x20);
    __m256i r3 = _mm256_permute2x128_si256(u3, v3_, 0x20);
    __m256i r4 = _mm256_permute2x128_si256(u0, v0_, 0x31);
    __m256i r5 = _mm256_permute2x128_si256(u1, v1_, 0x31);
    __m256i r6 = _mm256_permute2x128_si256(u2, v2_, 0x31);
    __m256i r7 = _mm256_permute2x128_si256(u3, v3_, 0x31);

    // 解除输出白化
    int ki = 4 + rounds * 4;
    r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[ki]));
    r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[ki] >> 32)));
    r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[ki + 1]));
    r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
    r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[ki + 2]));
    r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
    r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[ki + 3]));
    r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

    // 倒序轮
    for (int r = rounds - 1; r >= 0; r--) {
        ki = 4 + r * 4;
        r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[ki]));
        r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[ki] >> 32)));
        r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[ki + 1]));
        r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
        r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[ki + 2]));
        r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
        r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[ki + 3]));
        r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

        // 逆 ShiftRows：8-循环置换的逆
        { __m256i t = r0; r0 = r6; r6 = r3; r3 = r4; r4 = r5; r5 = r1; r1 = r7; r7 = r2; r2 = t; }

        if ((r & 1) == 0) BASTION_INV_GMIX_AVX2(r0, r1, r2, r3, r4, r5, r6, r7);
        else BASTION_INV_HMIX_AVX2(r0, r1, r2, r3, r4, r5, r6, r7);
    }

    // 解除输入白化
    r0 = _mm256_xor_si256(r0, _mm256_set1_epi32((uint32_t)keys[0]));
    r1 = _mm256_xor_si256(r1, _mm256_set1_epi32((uint32_t)(keys[0] >> 32)));
    r2 = _mm256_xor_si256(r2, _mm256_set1_epi32((uint32_t)keys[1]));
    r3 = _mm256_xor_si256(r3, _mm256_set1_epi32((uint32_t)(keys[1] >> 32)));
    r4 = _mm256_xor_si256(r4, _mm256_set1_epi32((uint32_t)keys[2]));
    r5 = _mm256_xor_si256(r5, _mm256_set1_epi32((uint32_t)(keys[2] >> 32)));
    r6 = _mm256_xor_si256(r6, _mm256_set1_epi32((uint32_t)keys[3]));
    r7 = _mm256_xor_si256(r7, _mm256_set1_epi32((uint32_t)(keys[3] >> 32)));

    // 8x8 逆转置得到 ks0..ks7（解密结果 D(C)）
    t0 = _mm256_unpacklo_epi32(r0, r1);
    t1 = _mm256_unpackhi_epi32(r0, r1);
    t2 = _mm256_unpacklo_epi32(r2, r3);
    t3 = _mm256_unpackhi_epi32(r2, r3);
    u0 = _mm256_unpacklo_epi64(t0, t2);
    u1 = _mm256_unpackhi_epi64(t0, t2);
    u2 = _mm256_unpacklo_epi64(t1, t3);
    u3 = _mm256_unpackhi_epi64(t1, t3);

    t0 = _mm256_unpacklo_epi32(r4, r5);
    t1 = _mm256_unpackhi_epi32(r4, r5);
    t2 = _mm256_unpacklo_epi32(r6, r7);
    t3 = _mm256_unpackhi_epi32(r6, r7);
    v0_ = _mm256_unpacklo_epi64(t0, t2);
    v1_ = _mm256_unpackhi_epi64(t0, t2);
    v2_ = _mm256_unpacklo_epi64(t1, t3);
    v3_ = _mm256_unpackhi_epi64(t1, t3);

    __m256i ks0 = _mm256_permute2x128_si256(u0, v0_, 0x20);
    __m256i ks1 = _mm256_permute2x128_si256(u1, v1_, 0x20);
    __m256i ks2 = _mm256_permute2x128_si256(u2, v2_, 0x20);
    __m256i ks3 = _mm256_permute2x128_si256(u3, v3_, 0x20);
    __m256i ks4 = _mm256_permute2x128_si256(u0, v0_, 0x31);
    __m256i ks5 = _mm256_permute2x128_si256(u1, v1_, 0x31);
    __m256i ks6 = _mm256_permute2x128_si256(u2, v2_, 0x31);
    __m256i ks7 = _mm256_permute2x128_si256(u3, v3_, 0x31);

    // 倒序存储 + XOR prev：p[0]=firstPrev，p[j]=in[j-1] for j=1..7
    // 先写 out[7]（读 in[6]），再 out[6]（读 in[5]）... 最后 out[0]（读 firstPrev）
    // 这样 in-place 时写出不会覆盖待读的 prev
    __m256i p7 = _mm256_loadu_si256(in256 + 6);
    _mm256_storeu_si256(out256 + 7, _mm256_xor_si256(ks7, p7));
    __m256i p6 = _mm256_loadu_si256(in256 + 5);
    _mm256_storeu_si256(out256 + 6, _mm256_xor_si256(ks6, p6));
    __m256i p5 = _mm256_loadu_si256(in256 + 4);
    _mm256_storeu_si256(out256 + 5, _mm256_xor_si256(ks5, p5));
    __m256i p4 = _mm256_loadu_si256(in256 + 3);
    _mm256_storeu_si256(out256 + 4, _mm256_xor_si256(ks4, p4));
    __m256i p3 = _mm256_loadu_si256(in256 + 2);
    _mm256_storeu_si256(out256 + 3, _mm256_xor_si256(ks3, p3));
    __m256i p2 = _mm256_loadu_si256(in256 + 1);
    _mm256_storeu_si256(out256 + 2, _mm256_xor_si256(ks2, p2));
    __m256i p1 = _mm256_loadu_si256(in256 + 0);
    _mm256_storeu_si256(out256 + 1, _mm256_xor_si256(ks1, p1));
    __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(firstPrev));
    _mm256_storeu_si256(out256 + 0, _mm256_xor_si256(ks0, p0));

    _mm256_zeroupper();
}
#endif // BASTION_SIMD_AVX2

// CBC 解密专用：4 块 SSE2 批量解密 + XOR prev 合并写出（无 decBuf）
// 倒序存储保证 in-place 安全
inline void cbcDecryptBatch4_SSE2_XorPrev(const BlockCipher& c,
                                          const uint8_t* in, uint8_t* out,
                                          const uint8_t* firstPrev) {
    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;
    const __m128i* in128 = reinterpret_cast<const __m128i*>(in);
    __m128i* out128 = reinterpret_cast<__m128i*>(out);

    // 加载 + 转置（同 decryptBlocksBatch4_SSE2）
    __m128i a0 = _mm_loadu_si128(in128 + 0);
    __m128i a1 = _mm_loadu_si128(in128 + 2);
    __m128i a2 = _mm_loadu_si128(in128 + 4);
    __m128i a3 = _mm_loadu_si128(in128 + 6);
    __m128i r0, r1, r2, r3;
    transpose4x4_sse2(a0, a1, a2, a3, r0, r1, r2, r3);

    __m128i b0 = _mm_loadu_si128(in128 + 1);
    __m128i b1 = _mm_loadu_si128(in128 + 3);
    __m128i b2 = _mm_loadu_si128(in128 + 5);
    __m128i b3 = _mm_loadu_si128(in128 + 7);
    __m128i r4, r5, r6, r7;
    transpose4x4_sse2(b0, b1, b2, b3, r4, r5, r6, r7);

    // 解除输出白化
    int ki = 4 + rounds * 4;
    r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[ki]));
    r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[ki] >> 32)));
    r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[ki + 1]));
    r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
    r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[ki + 2]));
    r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
    r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[ki + 3]));
    r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

    // 倒序轮
    for (int r = rounds - 1; r >= 0; r--) {
        ki = 4 + r * 4;
        r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[ki]));
        r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[ki] >> 32)));
        r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[ki + 1]));
        r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[ki + 1] >> 32)));
        r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[ki + 2]));
        r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[ki + 2] >> 32)));
        r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[ki + 3]));
        r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[ki + 3] >> 32)));

        // 逆 ShiftRows：8-循环置换的逆
        { __m128i t = r0; r0 = r6; r6 = r3; r3 = r4; r4 = r5; r5 = r1; r1 = r7; r7 = r2; r2 = t; }

        if ((r & 1) == 0) BASTION_INV_GMIX_SSE2(r0, r1, r2, r3, r4, r5, r6, r7);
        else BASTION_INV_HMIX_SSE2(r0, r1, r2, r3, r4, r5, r6, r7);
    }

    // 解除输入白化
    r0 = _mm_xor_si128(r0, _mm_set1_epi32((uint32_t)keys[0]));
    r1 = _mm_xor_si128(r1, _mm_set1_epi32((uint32_t)(keys[0] >> 32)));
    r2 = _mm_xor_si128(r2, _mm_set1_epi32((uint32_t)keys[1]));
    r3 = _mm_xor_si128(r3, _mm_set1_epi32((uint32_t)(keys[1] >> 32)));
    r4 = _mm_xor_si128(r4, _mm_set1_epi32((uint32_t)keys[2]));
    r5 = _mm_xor_si128(r5, _mm_set1_epi32((uint32_t)(keys[2] >> 32)));
    r6 = _mm_xor_si128(r6, _mm_set1_epi32((uint32_t)keys[3]));
    r7 = _mm_xor_si128(r7, _mm_set1_epi32((uint32_t)(keys[3] >> 32)));

    // 转置得到 4 块的 D(C)
    __m128i o0_lo, o1_lo, o2_lo, o3_lo;
    transpose4x4_sse2(r0, r1, r2, r3, o0_lo, o1_lo, o2_lo, o3_lo);
    __m128i o0_hi, o1_hi, o2_hi, o3_hi;
    transpose4x4_sse2(r4, r5, r6, r7, o0_hi, o1_hi, o2_hi, o3_hi);

    // 倒序存储 + XOR prev：p[0]=firstPrev，p[j]=in[j-1] for j=1..3
    // block j 占 in128 + j*2（low）和 in128 + j*2 + 1（high）
    __m128i p3_lo = _mm_loadu_si128(in128 + 4);  // in[2]
    __m128i p3_hi = _mm_loadu_si128(in128 + 5);
    _mm_storeu_si128(out128 + 6, _mm_xor_si128(o3_lo, p3_lo));
    _mm_storeu_si128(out128 + 7, _mm_xor_si128(o3_hi, p3_hi));

    __m128i p2_lo = _mm_loadu_si128(in128 + 2);  // in[1]
    __m128i p2_hi = _mm_loadu_si128(in128 + 3);
    _mm_storeu_si128(out128 + 4, _mm_xor_si128(o2_lo, p2_lo));
    _mm_storeu_si128(out128 + 5, _mm_xor_si128(o2_hi, p2_hi));

    __m128i p1_lo = _mm_loadu_si128(in128 + 0);  // in[0]
    __m128i p1_hi = _mm_loadu_si128(in128 + 1);
    _mm_storeu_si128(out128 + 2, _mm_xor_si128(o1_lo, p1_lo));
    _mm_storeu_si128(out128 + 3, _mm_xor_si128(o1_hi, p1_hi));

    __m128i p0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(firstPrev));
    __m128i p0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(firstPrev + 16));
    _mm_storeu_si128(out128 + 0, _mm_xor_si128(o0_lo, p0_lo));
    _mm_storeu_si128(out128 + 1, _mm_xor_si128(o0_hi, p0_hi));
}

// XTS GF(2^256) 乘 2

// GF(2^256) 乘 2 寄存器版：tweak 保持在 lo/hi 寄存器中，预计算 tweak 链时省掉每次 load
// 逻辑跟 gfMul2_256 一致，只是输入输出在寄存器而不是内存
inline void gfMul2_reg(__m128i& lo, __m128i& hi) {
    static const __m128i maskFE = _mm_set1_epi16((short)(unsigned short)0xFEFE);
    static const __m128i mask01 = _mm_set1_epi16((short)(unsigned short)0x0101);
    static const __m128i polyMask = _mm_set_epi8(0x25, 0x04, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    static const __m128i crossMask = _mm_set_epi8(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

    // 无分支：carry/cross 位扩展成全 1 掩码，用 AND 控制是否注入
    // 进位位是随机的，分支预测器会误预测，掩码方式免去分支惩罚
    int carry = _mm_movemask_epi8(lo) & 1;
    int cross = _mm_movemask_epi8(hi) & 1;

    __m128i shiftsLo = _mm_and_si128(_mm_slli_epi16(lo, 1), maskFE);
    __m128i shiftsHi = _mm_and_si128(_mm_slli_epi16(hi, 1), maskFE);
    __m128i carriesLo = _mm_and_si128(_mm_srli_epi16(lo, 7), mask01);
    __m128i carriesHi = _mm_and_si128(_mm_srli_epi16(hi, 7), mask01);
    __m128i carriesLoShifted = _mm_srli_si128(carriesLo, 1);
    __m128i carriesHiShifted = _mm_srli_si128(carriesHi, 1);

    // cross=1 时注入 crossMask（x[16] 高位进位到 x[15] 的 bit0），否则不注入
    __m128i crossSel = _mm_set1_epi8((char)(-cross));
    lo = _mm_or_si128(shiftsLo, _mm_or_si128(carriesLoShifted, _mm_and_si128(crossSel, crossMask)));
    hi = _mm_or_si128(shiftsHi, carriesHiShifted);
    // carry=1 时异或多项式（x[0] 高位进位到 x[30]/x[31]），否则不变
    __m128i carrySel = _mm_set1_epi8((char)(-carry));
    hi = _mm_xor_si128(hi, _mm_and_si128(carrySel, polyMask));
}

} // namespace

// 对外暴露的 SIMD 函数

// 按 SIMD 级别分发整块加密（len 必须是 32 的整数倍且 > 0）
// 调度策略：AVX2 一次 8 块，SSE2 一次 4 块，标量一次 4 块（回退）
// 各批量函数内部会处理尾部不足批次的情况，调用方无需关心
void encryptBlocksDispatched(const BlockCipher& c, const uint8_t* counter,
                             const uint8_t* in, uint8_t* out, int len) {
#if BASTION_SIMD_AVX2
    if (g_simdLevel >= 2 && len >= 8 * 32) {
        encryptBlocksBatch8_AVX2(c, counter, in, out, len);
    } else
#endif
    if (g_simdLevel >= 1 && len >= 4 * 32) {
        encryptBlocksBatch4_SSE2(c, counter, in, out, len);
    } else {
        encryptBlocksBatch4(c, counter, in, out, len);
    }
}

// CBC 解密一段连续块：解密 + XOR prev 合并，无 decBuf 中间缓冲
// 8/4 块走 AVX2/SSE2 批量合并函数，尾部走单块标量
void cbcDecryptRange(const BlockCipher& c,
                     const uint8_t* in, uint8_t* out, int blocks,
                     const uint8_t* firstPrev) {
    uint8_t savedPrev[32];  // 保存下一批的 firstPrev（in-place 时避免覆盖）
    uint8_t curPrev[32];    // 当前批的 prev 副本，与 savedPrev 分开存放，避免提前复制时互相覆盖
    std::memcpy(curPrev, firstPrev, 32);
    int i = 0;

    // savedPrev 必须在批量写出之前复制：in == out 时批量会覆盖本批最后一块密文
#if BASTION_SIMD_AVX2
    while (g_simdLevel >= 2 && i + 8 <= blocks) {
        std::memcpy(savedPrev, in + (i + 7) * 32, 32);
        cbcDecryptBatch8_AVX2_XorPrev(c, in + i * 32, out + i * 32, curPrev);
        std::memcpy(curPrev, savedPrev, 32);
        i += 8;
    }
#endif
    while (g_simdLevel >= 1 && i + 4 <= blocks) {
        std::memcpy(savedPrev, in + (i + 3) * 32, 32);
        cbcDecryptBatch4_SSE2_XorPrev(c, in + i * 32, out + i * 32, curPrev);
        std::memcpy(curPrev, savedPrev, 32);
        i += 4;
    }
    while (i < blocks) {
        uint8_t decBlock[32];
        blockDecrypt(in + i * 32, decBlock, c);
        // 先复制本块原始密文再做 XOR 写出，in == out 时写出会覆盖待读的密文
        std::memcpy(savedPrev, in + i * 32, 32);
        // 标量 XOR prev：结果与 SIMD 版本一致，且不依赖 SSE2（g_simdLevel==0 时也能跑）
        xorWords(decBlock, curPrev, out + i * 32, 32);
        std::memcpy(curPrev, savedPrev, 32);
        i++;
    }
}

// XTS 辅助函数

// 原地 XOR 一个 32 字节块，用两条 128 位 XOR 替代 xorWords 的 4 次 uint64 操作
void xorBlock32(uint8_t* blk, const uint8_t* tweak) {
    __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
    __m128i t0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tweak));
    __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16));
    __m128i t1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tweak + 16));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(blk), _mm_xor_si128(v0, t0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(blk + 16), _mm_xor_si128(v1, t1));
}

// GF(2^256) 乘 2，多项式 0x0425，进位时异或到 x[30] 和 x[31]
// tweak 是大端字节序，乘 2 = 整体左移 1 位
// MSVC 不支持字节级移位，用 16 位移位 + mask 模拟：_mm_slli_epi16 & 0xFEFE 左移，_mm_srli_epi16 & 0x0101 取进位
void gfMul2_256(uint8_t x[32]) {
    static const __m128i maskFE = _mm_set1_epi16((short)(unsigned short)0xFEFE);  // 字节左移后清跨字节进位
    static const __m128i mask01 = _mm_set1_epi16((short)(unsigned short)0x0101);  // 字节右移后只保留 bit0
    // 多项式掩码：x[30] ^= 0x04, x[31] ^= 0x25（hi 的 byte14/byte15）
    static const __m128i polyMask = _mm_set_epi8(0x25, 0x04, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    // 跨边界进位掩码：x[16] 的高位放到 lo 的 byte15
    static const __m128i crossMask = _mm_set_epi8(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

    __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
    __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 16));

    // movemask 返回 16 位，bit0 = byte0 最高位
    int carry = _mm_movemask_epi8(lo) & 1;   // x[0] >> 7
    int cross = _mm_movemask_epi8(hi) & 1;   // x[16] >> 7

    // 每字节左移 1 位：16 位左移后 mask 掉跨字节进位
    __m128i shiftsLo = _mm_and_si128(_mm_slli_epi16(lo, 1), maskFE);
    __m128i shiftsHi = _mm_and_si128(_mm_slli_epi16(hi, 1), maskFE);

    // 每字节高位（进位源：x[i] >> 7）：16 位右移后只保留每字节 bit0
    __m128i carriesLo = _mm_and_si128(_mm_srli_epi16(lo, 7), mask01);
    __m128i carriesHi = _mm_and_si128(_mm_srli_epi16(hi, 7), mask01);

    // 进位向低地址移 1 字节：byte i = 旧 byte i+1，byte15 = 0
    __m128i carriesLoShifted = _mm_srli_si128(carriesLo, 1);
    __m128i carriesHiShifted = _mm_srli_si128(carriesHi, 1);

    // 跨 128 位边界：新 x[15] 低位 = x[16] 高位
    if (cross) carriesLoShifted = _mm_or_si128(carriesLoShifted, crossMask);

    __m128i newLo = _mm_or_si128(shiftsLo, carriesLoShifted);
    __m128i newHi = _mm_or_si128(shiftsHi, carriesHiShifted);

    // 最高位进位异或多项式
    if (carry) newHi = _mm_xor_si128(newHi, polyMask);

    _mm_storeu_si128(reinterpret_cast<__m128i*>(x), newLo);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(x + 16), newHi);
}

// XTS 处理一段连续完整块，从 startTweak 开始，处理完后把推进后的 tweak 写到 outTweak
// tweak 异或已经融合进批量加解密（加密 C = E(P^T)^T，解密 P = D(C^T)^T），
// tweak 链在寄存器里按批推进，省掉先整段预计算 tweak 再整段 XOR 两遍的访存
void xtsProcessSegment(const BlockCipher& c1, const uint8_t* startTweak,
                       const uint8_t* in, uint8_t* out, int blocks, bool encrypt, uint8_t* outTweak) {
    __m128i tLo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(startTweak));
    __m128i tHi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(startTweak + 16));

    int b = 0;

#if BASTION_SIMD_AVX2
    // AVX2 一批 64 块（8 个 8 块批次），tweak 落进小数组交给批量函数一起异或
    if (g_simdLevel >= 2) {
        alignas(16) uint8_t tweaks[64][32];
        while (blocks - b >= 64) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[0]), tLo);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[0] + 16), tHi);
            for (int j = 1; j < 64; j++) {
                gfMul2_reg(tLo, tHi);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[j]), tLo);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[j] + 16), tHi);
            }
            // 推进到下一批的起始 tweak（本批最后一个的下一个）
            gfMul2_reg(tLo, tHi);

            if (encrypt) {
                encryptBlocksFromInputBatch8_AVX2(c1, in + b * 32, out + b * 32, 64 * 32, &tweaks[0][0]);
            } else {
                decryptBlocksBatch8_AVX2(c1, in + b * 32, out + b * 32, 64 * 32, &tweaks[0][0]);
            }
            b += 64;
        }
    }
#endif

    // SSE2 一批 32 块
    if (g_simdLevel >= 1) {
        alignas(16) uint8_t tweaks[32][32];
        while (blocks - b >= 32) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[0]), tLo);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[0] + 16), tHi);
            for (int j = 1; j < 32; j++) {
                gfMul2_reg(tLo, tHi);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[j]), tLo);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[j] + 16), tHi);
            }
            gfMul2_reg(tLo, tHi);

            if (encrypt) {
                encryptBlocksFromInputBatch4_SSE2(c1, in + b * 32, out + b * 32, 32 * 32, &tweaks[0][0]);
            } else {
                decryptBlocksBatch4_SSE2(c1, in + b * 32, out + b * 32, 32 * 32, &tweaks[0][0]);
            }
            b += 32;
        }
    }

    // 尾巴不足一批：按最多 8 块一组交给批量函数，内部还会再退到 4 块 / 单块
    while (b < blocks) {
        int cnt = blocks - b;
        if (cnt > 8) cnt = 8;

        alignas(16) uint8_t tweaks[8][32];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[0]), tLo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[0] + 16), tHi);
        for (int j = 1; j < cnt; j++) {
            gfMul2_reg(tLo, tHi);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[j]), tLo);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tweaks[j] + 16), tHi);
        }
        // 推进到下一组的起始 tweak
        gfMul2_reg(tLo, tHi);

#if BASTION_SIMD_AVX2
        if (g_simdLevel >= 2) {
            if (encrypt) {
                encryptBlocksFromInputBatch8_AVX2(c1, in + b * 32, out + b * 32, cnt * 32, &tweaks[0][0]);
            } else {
                decryptBlocksBatch8_AVX2(c1, in + b * 32, out + b * 32, cnt * 32, &tweaks[0][0]);
            }
        } else
#endif
        if (g_simdLevel >= 1) {
            if (encrypt) {
                encryptBlocksFromInputBatch4_SSE2(c1, in + b * 32, out + b * 32, cnt * 32, &tweaks[0][0]);
            } else {
                decryptBlocksBatch4_SSE2(c1, in + b * 32, out + b * 32, cnt * 32, &tweaks[0][0]);
            }
        } else {
            for (int j = 0; j < cnt; j++) {
                xtsBlockCrypt(c1, in + (b + j) * 32, out + (b + j) * 32, tweaks[j], encrypt);
            }
        }
        b += cnt;
    }

    // 把最终 tweak 写回内存
    if (outTweak) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(outTweak), tLo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(outTweak + 16), tHi);
    }
}

// 4 条独立链哈希压缩：每条链一个 64 字节块，前后两半各自映射成密钥
void arxCompress4x(uint32_t stT[8][4], const uint8_t* blk[4], bool last) {
    uint32_t wLo[8][4], wHi[8][4];
    hashKeyMap4x(blk, 0, wLo);
    hashKeyMap4x(blk, 32, wHi);
    arxCompress4xWithW(stT, wLo, wHi, last);
}

// 两半白化字已算好时的 4 链压缩
void arxCompress4xWithW(uint32_t stT[8][4], const uint32_t wLo[8][4], const uint32_t wHi[8][4], bool last) {
    uint32_t injLo[9][8][4], injHi[9][8][4];
    hashInjPrecompute(injLo, wLo, 3, 0);
    hashInjPrecompute(injHi, wHi, 5, 8);
    // 输入白化用 wLo ^ wHi
    for (int j = 0; j < 8; j++) {
        for (int i = 0; i < 4; i++) injLo[0][j][i] ^= wHi[j][i];
    }

    // 旧状态，前馈用
    __m128i O0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(stT[0]));
    __m128i O1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(stT[1]));
    __m128i O2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(stT[2]));
    __m128i O3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(stT[3]));
    __m128i O4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(stT[4]));
    __m128i O5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(stT[5]));
    __m128i O6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(stT[6]));
    __m128i O7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(stT[7]));

    __m128i S0 = O0, S1 = O1, S2 = O2, S3 = O3;
    __m128i S4 = O4, S5 = O5, S6 = O6, S7 = O7;

    // 末块封口常数加进待加密的链值
    if (last) {
        S0 = _mm_add_epi32(S0, _mm_set1_epi32(static_cast<int>(kFinalConst[0])));
        S1 = _mm_add_epi32(S1, _mm_set1_epi32(static_cast<int>(kFinalConst[1])));
        S2 = _mm_add_epi32(S2, _mm_set1_epi32(static_cast<int>(kFinalConst[2])));
        S3 = _mm_add_epi32(S3, _mm_set1_epi32(static_cast<int>(kFinalConst[3])));
        S4 = _mm_add_epi32(S4, _mm_set1_epi32(static_cast<int>(kFinalConst[4])));
        S5 = _mm_add_epi32(S5, _mm_set1_epi32(static_cast<int>(kFinalConst[5])));
        S6 = _mm_add_epi32(S6, _mm_set1_epi32(static_cast<int>(kFinalConst[6])));
        S7 = _mm_add_epi32(S7, _mm_set1_epi32(static_cast<int>(kFinalConst[7])));
    }

    // 输入白化（注入材料第 0 组，已混入两半）
    S0 = _mm_xor_si128(S0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(injLo[0][0])));
    S1 = _mm_xor_si128(S1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(injLo[0][1])));
    S2 = _mm_xor_si128(S2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(injLo[0][2])));
    S3 = _mm_xor_si128(S3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(injLo[0][3])));
    S4 = _mm_xor_si128(S4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(injLo[0][4])));
    S5 = _mm_xor_si128(S5, _mm_loadu_si128(reinterpret_cast<const __m128i*>(injLo[0][5])));
    S6 = _mm_xor_si128(S6, _mm_loadu_si128(reinterpret_cast<const __m128i*>(injLo[0][6])));
    S7 = _mm_xor_si128(S7, _mm_loadu_si128(reinterpret_cast<const __m128i*>(injLo[0][7])));

    // 16 轮 G/H Mix + ShiftRows + 白化字注入，4 条链同拍；后 8 轮换后半注入表
    for (int r = 0; r < ARX_ROUNDS; r++) {
        if ((r & 1) == 0) {
            BASTION_GMIX_SSE2(S0, S1, S2, S3, S4, S5, S6, S7);
        } else {
            BASTION_HMIX_SSE2(S0, S1, S2, S3, S4, S5, S6, S7);
        }
        // ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
        { __m128i t = S0; S0 = S2; S2 = S7; S7 = S1; S1 = S5; S5 = S4; S4 = S3; S3 = S6; S6 = t; }
        // 白化字与轮常数复合注入（第 r+1 组，模加，与标量/Go/Rust 实现一致）
        const uint32_t* grp = (r < 8 ? injLo[r + 1][0] : injHi[r - 7][0]);
        S0 = _mm_add_epi32(S0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp)));
        S1 = _mm_add_epi32(S1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp + 4)));
        S2 = _mm_add_epi32(S2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp + 8)));
        S3 = _mm_add_epi32(S3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp + 12)));
        S4 = _mm_add_epi32(S4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp + 16)));
        S5 = _mm_add_epi32(S5, _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp + 20)));
        S6 = _mm_add_epi32(S6, _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp + 24)));
        S7 = _mm_add_epi32(S7, _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp + 28)));
    }

    // 前馈：加密结果与（旧链值 + 前馈常数）异或
    S0 = _mm_xor_si128(S0, _mm_add_epi32(O0, _mm_set1_epi32(static_cast<int>(kFeedConst[0]))));
    S1 = _mm_xor_si128(S1, _mm_add_epi32(O1, _mm_set1_epi32(static_cast<int>(kFeedConst[1]))));
    S2 = _mm_xor_si128(S2, _mm_add_epi32(O2, _mm_set1_epi32(static_cast<int>(kFeedConst[2]))));
    S3 = _mm_xor_si128(S3, _mm_add_epi32(O3, _mm_set1_epi32(static_cast<int>(kFeedConst[3]))));
    S4 = _mm_xor_si128(S4, _mm_add_epi32(O4, _mm_set1_epi32(static_cast<int>(kFeedConst[4]))));
    S5 = _mm_xor_si128(S5, _mm_add_epi32(O5, _mm_set1_epi32(static_cast<int>(kFeedConst[5]))));
    S6 = _mm_xor_si128(S6, _mm_add_epi32(O6, _mm_set1_epi32(static_cast<int>(kFeedConst[6]))));
    S7 = _mm_xor_si128(S7, _mm_add_epi32(O7, _mm_set1_epi32(static_cast<int>(kFeedConst[7]))));

    _mm_storeu_si128(reinterpret_cast<__m128i*>(stT[0]), S0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(stT[1]), S1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(stT[2]), S2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(stT[3]), S3);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(stT[4]), S4);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(stT[5]), S5);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(stT[6]), S6);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(stT[7]), S7);
}

// AVX2 8 条独立链哈希压缩一个完整组：状态/白化字按 [字][8 链] 布局，一个 __m256i 装 8 条链的同名字
// 注入材料不预生成整表，轮内直接加载白化字行、广播轮常数
bool arxCompress8xAvx2(uint32_t cvs[8][8], uint32_t stW[8][8], const uint8_t* data) {
#if BASTION_SIMD_AVX2
    if (g_simdLevel < 2) return false;

// 下一块白化字提前算与当前块压缩错开，双缓冲用指针互换免去复制
    uint32_t wLoA[8][8], wHiA[8][8], wLoB[8][8], wHiB[8][8];
    uint32_t (*wLo)[8] = wLoA;
    uint32_t (*wHi)[8] = wHiA;
    uint32_t (*wNextLo)[8] = wLoB;
    uint32_t (*wNextHi)[8] = wHiB;
    if (!hashKeyMap8xAvx2(data, 0, wLo)) {
        hashKeyMap8x(data, 0, wLo);
    }
    if (!hashKeyMap8xAvx2(data, 32, wHi)) {
        hashKeyMap8x(data, 32, wHi);
    }
    for (int b = 0; b < HASH_CHUNK_SIZE / 64; b++) {
        const bool last = (b == HASH_CHUNK_SIZE / 64 - 1);
        if (!last) {
            if (!hashKeyMap8xAvx2(data, (b + 1) * 64, wNextLo)) {
                hashKeyMap8x(data, (b + 1) * 64, wNextLo);
            }
            if (!hashKeyMap8xAvx2(data, (b + 1) * 64 + 32, wNextHi)) {
                hashKeyMap8x(data, (b + 1) * 64 + 32, wNextHi);
            }
        }
        __m256i S0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[0]));
        __m256i S1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[1]));
        __m256i S2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[2]));
        __m256i S3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[3]));
        __m256i S4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[4]));
        __m256i S5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[5]));
        __m256i S6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[6]));
        __m256i S7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[7]));

        // 末块封口常数加进待加密的链值
        if (last) {
            S0 = _mm256_add_epi32(S0, _mm256_set1_epi32(static_cast<int>(kFinalConst[0])));
            S1 = _mm256_add_epi32(S1, _mm256_set1_epi32(static_cast<int>(kFinalConst[1])));
            S2 = _mm256_add_epi32(S2, _mm256_set1_epi32(static_cast<int>(kFinalConst[2])));
            S3 = _mm256_add_epi32(S3, _mm256_set1_epi32(static_cast<int>(kFinalConst[3])));
            S4 = _mm256_add_epi32(S4, _mm256_set1_epi32(static_cast<int>(kFinalConst[4])));
            S5 = _mm256_add_epi32(S5, _mm256_set1_epi32(static_cast<int>(kFinalConst[5])));
            S6 = _mm256_add_epi32(S6, _mm256_set1_epi32(static_cast<int>(kFinalConst[6])));
            S7 = _mm256_add_epi32(S7, _mm256_set1_epi32(static_cast<int>(kFinalConst[7])));
        }

        // 输入白化：两半白化字行直接异或，不落中间表
        S0 = _mm256_xor_si256(S0, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wLo[0])), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wHi[0]))));
        S1 = _mm256_xor_si256(S1, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wLo[1])), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wHi[1]))));
        S2 = _mm256_xor_si256(S2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wLo[2])), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wHi[2]))));
        S3 = _mm256_xor_si256(S3, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wLo[3])), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wHi[3]))));
        S4 = _mm256_xor_si256(S4, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wLo[4])), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wHi[4]))));
        S5 = _mm256_xor_si256(S5, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wLo[5])), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wHi[5]))));
        S6 = _mm256_xor_si256(S6, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wLo[6])), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wHi[6]))));
        S7 = _mm256_xor_si256(S7, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wLo[7])), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wHi[7]))));

        // 16 轮 G/H Mix + ShiftRows + 白化字注入，8 条链同拍
        for (int r = 0; r < ARX_ROUNDS; r++) {
            if ((r & 1) == 0) {
                BASTION_GMIX_AVX2(S0, S1, S2, S3, S4, S5, S6, S7);
            } else {
                BASTION_HMIX_AVX2(S0, S1, S2, S3, S4, S5, S6, S7);
            }
            // ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
            { __m256i t = S0; S0 = S2; S2 = S7; S7 = S1; S1 = S5; S5 = S4; S4 = S3; S3 = S6; S6 = t; }

            // 白化字行加载 + 轮常数广播，寄存器内复合注入；后半换 wHi 与 5r 序号
            const uint32_t (*key)[8] = (r < 8) ? wLo : wHi;
            const int kr = (r < 8) ? 3 * r : 5 * (r - 8);
            S0 = _mm256_add_epi32(S0, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(key[(kr) & 7])), _mm256_set1_epi32(static_cast<int>(kRoundConstants[r][0]))));
            S1 = _mm256_add_epi32(S1, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(key[(kr + 1) & 7])), _mm256_set1_epi32(static_cast<int>(kRoundConstants[r][1]))));
            S2 = _mm256_add_epi32(S2, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(key[(kr + 2) & 7])), _mm256_set1_epi32(static_cast<int>(kRoundConstants[r][2]))));
            S3 = _mm256_add_epi32(S3, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(key[(kr + 3) & 7])), _mm256_set1_epi32(static_cast<int>(kRoundConstants[r][3]))));
            S4 = _mm256_add_epi32(S4, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(key[(kr + 4) & 7])), _mm256_set1_epi32(static_cast<int>(kRoundConstants[r][4]))));
            S5 = _mm256_add_epi32(S5, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(key[(kr + 5) & 7])), _mm256_set1_epi32(static_cast<int>(kRoundConstants[r][5]))));
            S6 = _mm256_add_epi32(S6, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(key[(kr + 6) & 7])), _mm256_set1_epi32(static_cast<int>(kRoundConstants[r][6]))));
            S7 = _mm256_add_epi32(S7, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(key[(kr + 7) & 7])), _mm256_set1_epi32(static_cast<int>(kRoundConstants[r][7]))));
        }

        // 前馈：加密结果与（旧链值 + 前馈常数）异或（旧链值还在 stW 内存里）
        S0 = _mm256_xor_si256(S0, _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[0])), _mm256_set1_epi32(static_cast<int>(kFeedConst[0]))));
        S1 = _mm256_xor_si256(S1, _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[1])), _mm256_set1_epi32(static_cast<int>(kFeedConst[1]))));
        S2 = _mm256_xor_si256(S2, _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[2])), _mm256_set1_epi32(static_cast<int>(kFeedConst[2]))));
        S3 = _mm256_xor_si256(S3, _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[3])), _mm256_set1_epi32(static_cast<int>(kFeedConst[3]))));
        S4 = _mm256_xor_si256(S4, _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[4])), _mm256_set1_epi32(static_cast<int>(kFeedConst[4]))));
        S5 = _mm256_xor_si256(S5, _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[5])), _mm256_set1_epi32(static_cast<int>(kFeedConst[5]))));
        S6 = _mm256_xor_si256(S6, _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[6])), _mm256_set1_epi32(static_cast<int>(kFeedConst[6]))));
        S7 = _mm256_xor_si256(S7, _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stW[7])), _mm256_set1_epi32(static_cast<int>(kFeedConst[7]))));

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stW[0]), S0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stW[1]), S1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stW[2]), S2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stW[3]), S3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stW[4]), S4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stW[5]), S5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stW[6]), S6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(stW[7]), S7);

        if (!last) {
            uint32_t (*tmpLo)[8] = wLo;
            uint32_t (*tmpHi)[8] = wHi;
            wLo = wNextLo; wHi = wNextHi;
            wNextLo = tmpLo; wNextHi = tmpHi;
        }
    }

    // 转置输出 cvs[lane][word]
    for (int lane = 0; lane < 8; lane++) {
        for (int i = 0; i < 8; i++) cvs[lane][i] = stW[i][lane];
    }
    return true;
#else
    (void)cvs; (void)stW; (void)data;
    return false;
#endif
}

#elif BASTION_SIMD_ARM

namespace {

// ===== NEON 旋转工具 =====

// NEON 右旋模板：rotr32(x, R) = shr(x,R) | shl(x, 32-R)
template <unsigned int R>
inline uint32x4_t rotr32_neon(uint32x4_t x) {
    return vorrq_u32(vshrq_n_u32(x, R), vshlq_n_u32(x, 32 - R));
}

// NEON 左旋模板：rotl32(x, R) = shl(x,R) | shr(x, 32-R)，解密逆 ColumnMix 用
template <unsigned int R>
inline uint32x4_t rotl32_neon(uint32x4_t x) {
    return vorrq_u32(vshlq_n_u32(x, R), vshrq_n_u32(x, 32 - R));
}

// G_Mix（NEON），语句与 SSE2 宏逐行对应，旋转常数换 GM_R1..R9
inline void gMixNEON(uint32x4_t& r0, uint32x4_t& r1, uint32x4_t& r2, uint32x4_t& r3,
                     uint32x4_t& r4, uint32x4_t& r5, uint32x4_t& r6, uint32x4_t& r7) {
    r0 = vaddq_u32(r0, rotr32_neon<GM_R5>(r2));
    r1 = vaddq_u32(r1, rotr32_neon<GM_R5>(r3));
    r6 = veorq_u32(r6, r0);
    r7 = veorq_u32(r7, r1);
    r6 = rotr32_neon<GM_R1>(r6); r7 = rotr32_neon<GM_R1>(r7);
    r4 = vaddq_u32(r4, rotr32_neon<GM_R6>(r6));
    r5 = vaddq_u32(r5, rotr32_neon<GM_R6>(r7));
    r2 = veorq_u32(r2, r4); r3 = veorq_u32(r3, r5);
    r2 = rotr32_neon<GM_R2>(r2); r3 = rotr32_neon<GM_R2>(r3);
    r0 = veorq_u32(r0, rotr32_neon<GM_R9>(r4));
    r1 = veorq_u32(r1, rotr32_neon<GM_R9>(r5));
    r0 = vaddq_u32(r0, rotr32_neon<GM_R7>(r2));
    r1 = vaddq_u32(r1, rotr32_neon<GM_R7>(r3));
    r6 = veorq_u32(r6, r0); r7 = veorq_u32(r7, r1);
    r6 = rotr32_neon<GM_R3>(r6); r7 = rotr32_neon<GM_R3>(r7);
    r4 = vaddq_u32(r4, rotr32_neon<GM_R8>(r6));
    r5 = vaddq_u32(r5, rotr32_neon<GM_R8>(r7));
    r2 = veorq_u32(r2, r4); r3 = veorq_u32(r3, r5);
    r2 = rotr32_neon<GM_R4>(r2); r3 = rotr32_neon<GM_R4>(r3);
}

// H_Mix（NEON），旋转常数换 HM_R1..R9
inline void hMixNEON(uint32x4_t& r0, uint32x4_t& r1, uint32x4_t& r2, uint32x4_t& r3,
                     uint32x4_t& r4, uint32x4_t& r5, uint32x4_t& r6, uint32x4_t& r7) {
    r0 = vaddq_u32(r0, rotr32_neon<HM_R5>(r2));
    r1 = vaddq_u32(r1, rotr32_neon<HM_R5>(r3));
    r6 = veorq_u32(r6, r0); r7 = veorq_u32(r7, r1);
    r6 = rotr32_neon<HM_R1>(r6); r7 = rotr32_neon<HM_R1>(r7);
    r4 = vaddq_u32(r4, rotr32_neon<HM_R6>(r6));
    r5 = vaddq_u32(r5, rotr32_neon<HM_R6>(r7));
    r2 = veorq_u32(r2, r4); r3 = veorq_u32(r3, r5);
    r2 = rotr32_neon<HM_R2>(r2); r3 = rotr32_neon<HM_R2>(r3);
    r0 = veorq_u32(r0, rotr32_neon<HM_R9>(r4));
    r1 = veorq_u32(r1, rotr32_neon<HM_R9>(r5));
    r0 = vaddq_u32(r0, rotr32_neon<HM_R7>(r2));
    r1 = vaddq_u32(r1, rotr32_neon<HM_R7>(r3));
    r6 = veorq_u32(r6, r0); r7 = veorq_u32(r7, r1);
    r6 = rotr32_neon<HM_R3>(r6); r7 = rotr32_neon<HM_R3>(r7);
    r4 = vaddq_u32(r4, rotr32_neon<HM_R8>(r6));
    r5 = vaddq_u32(r5, rotr32_neon<HM_R8>(r7));
    r2 = veorq_u32(r2, r4); r3 = veorq_u32(r3, r5);
    r2 = rotr32_neon<HM_R4>(r2); r3 = rotr32_neon<HM_R4>(r3);
}

// 逆 G_Mix（NEON）：解密逆 ColumnMix，左旋 + 减法，顺序严格按标量逆运算（每步用前一步新值）
inline void invGMixNEON(uint32x4_t& r0, uint32x4_t& r1, uint32x4_t& r2, uint32x4_t& r3,
                        uint32x4_t& r4, uint32x4_t& r5, uint32x4_t& r6, uint32x4_t& r7) {
    r2 = veorq_u32(rotl32_neon<GM_R4>(r2), r4);
    r3 = veorq_u32(rotl32_neon<GM_R4>(r3), r5);
    r4 = vsubq_u32(r4, rotr32_neon<GM_R8>(r6));
    r5 = vsubq_u32(r5, rotr32_neon<GM_R8>(r7));
    r6 = veorq_u32(rotl32_neon<GM_R3>(r6), r0);
    r7 = veorq_u32(rotl32_neon<GM_R3>(r7), r1);
    r0 = vsubq_u32(r0, rotr32_neon<GM_R7>(r2));
    r1 = vsubq_u32(r1, rotr32_neon<GM_R7>(r3));
    r0 = veorq_u32(r0, rotr32_neon<GM_R9>(r4));
    r1 = veorq_u32(r1, rotr32_neon<GM_R9>(r5));
    r2 = veorq_u32(rotl32_neon<GM_R2>(r2), r4);
    r3 = veorq_u32(rotl32_neon<GM_R2>(r3), r5);
    r4 = vsubq_u32(r4, rotr32_neon<GM_R6>(r6));
    r5 = vsubq_u32(r5, rotr32_neon<GM_R6>(r7));
    r6 = veorq_u32(rotl32_neon<GM_R1>(r6), r0);
    r7 = veorq_u32(rotl32_neon<GM_R1>(r7), r1);
    r0 = vsubq_u32(r0, rotr32_neon<GM_R5>(r2));
    r1 = vsubq_u32(r1, rotr32_neon<GM_R5>(r3));
}

// 逆 H_Mix（NEON），旋转常数换 HM_R1..R9
inline void invHMixNEON(uint32x4_t& r0, uint32x4_t& r1, uint32x4_t& r2, uint32x4_t& r3,
                        uint32x4_t& r4, uint32x4_t& r5, uint32x4_t& r6, uint32x4_t& r7) {
    r2 = veorq_u32(rotl32_neon<HM_R4>(r2), r4);
    r3 = veorq_u32(rotl32_neon<HM_R4>(r3), r5);
    r4 = vsubq_u32(r4, rotr32_neon<HM_R8>(r6));
    r5 = vsubq_u32(r5, rotr32_neon<HM_R8>(r7));
    r6 = veorq_u32(rotl32_neon<HM_R3>(r6), r0);
    r7 = veorq_u32(rotl32_neon<HM_R3>(r7), r1);
    r0 = vsubq_u32(r0, rotr32_neon<HM_R7>(r2));
    r1 = vsubq_u32(r1, rotr32_neon<HM_R7>(r3));
    r0 = veorq_u32(r0, rotr32_neon<HM_R9>(r4));
    r1 = veorq_u32(r1, rotr32_neon<HM_R9>(r5));
    r2 = veorq_u32(rotl32_neon<HM_R2>(r2), r4);
    r3 = veorq_u32(rotl32_neon<HM_R2>(r3), r5);
    r4 = vsubq_u32(r4, rotr32_neon<HM_R6>(r6));
    r5 = vsubq_u32(r5, rotr32_neon<HM_R6>(r7));
    r6 = veorq_u32(rotl32_neon<HM_R1>(r6), r0);
    r7 = veorq_u32(rotl32_neon<HM_R1>(r7), r1);
    r0 = vsubq_u32(r0, rotr32_neon<HM_R5>(r2));
    r1 = vsubq_u32(r1, rotr32_neon<HM_R5>(r3));
}

// 4x4 转置：把 [r0,r1,r2,r3]（4 块的 s0,s1,s2,s3）转成 [o0,o1,o2,o3]（块0..3 的 s0..s3）
// zip 按 32 位元素两两交错 + 64 位组合，与 SSE2 unpack 等价
inline void transpose4x4_neon(uint32x4_t r0, uint32x4_t r1, uint32x4_t r2, uint32x4_t r3,
                              uint32x4_t& o0, uint32x4_t& o1, uint32x4_t& o2, uint32x4_t& o3) {
    uint32x4_t t0 = vzip1q_u32(r0, r1);
    uint32x4_t t1 = vzip2q_u32(r0, r1);
    uint32x4_t t2 = vzip1q_u32(r2, r3);
    uint32x4_t t3 = vzip2q_u32(r2, r3);
    o0 = vcombine_u32(vget_low_u32(t0), vget_low_u32(t2));
    o1 = vcombine_u32(vget_high_u32(t0), vget_high_u32(t2));
    o2 = vcombine_u32(vget_low_u32(t1), vget_low_u32(t3));
    o3 = vcombine_u32(vget_high_u32(t1), vget_high_u32(t3));
}

// 白化/AddRoundKey：keys[ki] 低 32 位进 s0/s2/s4/s6 对应位，按状态字逐个广播 XOR
inline void addKeyNEON(uint32x4_t& r0, uint32x4_t& r1, uint32x4_t& r2, uint32x4_t& r3,
                       uint32x4_t& r4, uint32x4_t& r5, uint32x4_t& r6, uint32x4_t& r7,
                       const uint64_t* keys, int ki) {
    r0 = veorq_u32(r0, vdupq_n_u32((uint32_t)keys[ki]));
    r1 = veorq_u32(r1, vdupq_n_u32((uint32_t)(keys[ki] >> 32)));
    r2 = veorq_u32(r2, vdupq_n_u32((uint32_t)keys[ki + 1]));
    r3 = veorq_u32(r3, vdupq_n_u32((uint32_t)(keys[ki + 1] >> 32)));
    r4 = veorq_u32(r4, vdupq_n_u32((uint32_t)keys[ki + 2]));
    r5 = veorq_u32(r5, vdupq_n_u32((uint32_t)(keys[ki + 2] >> 32)));
    r6 = veorq_u32(r6, vdupq_n_u32((uint32_t)keys[ki + 3]));
    r7 = veorq_u32(r7, vdupq_n_u32((uint32_t)(keys[ki + 3] >> 32)));
}

// 带 tweak 的单块加解密：加密 C = E(P^T)^T，解密 P = D(C^T)^T
// XTS 的尾巴块和不足一批的零头用它
inline void xtsBlockCrypt(const BlockCipher& c, const uint8_t* in, uint8_t* out,
                          const uint8_t* tweak, bool encrypt) {
    uint8_t blk[32];
    xorWords(in, tweak, blk, 32);
    if (encrypt) blockEncrypt(blk, blk, c);
    else blockDecrypt(blk, blk, c);
    xorWords(blk, tweak, out, 32);
}

// NEON 4块批量加密，向量化版 encryptBlocksBatch4
// counter：32 字节计数器块（前 24B nonce + 后 8B 小端计数器）
// in/out 长度 len 必须是 32 的整数倍，允许 in == out
inline void encryptBlocksBatch4_NEON(const BlockCipher& c, const uint8_t* counter,
                                     const uint8_t* in, uint8_t* out, int len) {
    int n = len / 32;
    if (n < 4) {
        // 不足 4 块直接走标量
        encryptBlocksBatch4(c, counter, in, out, len);
        return;
    }

    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;
    uint32_t n0 = readU32LE(counter);
    uint32_t n1 = readU32LE(counter + 4);
    uint32_t n2 = readU32LE(counter + 8);
    uint32_t n3 = readU32LE(counter + 12);
    uint32_t n4 = readU32LE(counter + 16);
    uint32_t n5 = readU32LE(counter + 20);
    uint64_t baseCtr = readU64LE(counter + 24);

    uint32x4_t v_n0 = vdupq_n_u32(n0);
    uint32x4_t v_n1 = vdupq_n_u32(n1);
    uint32x4_t v_n2 = vdupq_n_u32(n2);
    uint32x4_t v_n3 = vdupq_n_u32(n3);
    uint32x4_t v_n4 = vdupq_n_u32(n4);
    uint32x4_t v_n5 = vdupq_n_u32(n5);

    int i = 0;
    for (; i + 3 < n; i += 4) {
        uint64_t c0 = baseCtr + (uint64_t)i;
        uint64_t c1 = baseCtr + (uint64_t)(i + 1);
        uint64_t c2 = baseCtr + (uint64_t)(i + 2);
        uint64_t c3 = baseCtr + (uint64_t)(i + 3);

        // 8 个状态字：r_k = [块0.s_k, 块1.s_k, 块2.s_k, 块3.s_k]
        uint32x4_t r0 = v_n0, r1 = v_n1, r2 = v_n2, r3 = v_n3, r4 = v_n4, r5 = v_n5;
        // s6 = 计数器低 32 位，s7 = 计数器高 32 位（lane0 对应块0）
        uint32_t ctrLo[4] = { (uint32_t)c0, (uint32_t)c1, (uint32_t)c2, (uint32_t)c3 };
        uint32_t ctrHi[4] = { (uint32_t)(c0 >> 32), (uint32_t)(c1 >> 32),
                              (uint32_t)(c2 >> 32), (uint32_t)(c3 >> 32) };
        uint32x4_t r6 = vld1q_u32(ctrLo);
        uint32x4_t r7 = vld1q_u32(ctrHi);

        // 输入白化（4 块共享轮密钥，广播到所有 lane）
        addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, 0);

        // 16 轮：偶轮 G_Mix，奇轮 H_Mix，每轮 ShiftRows + AddRoundKey
        int ki = 4;
        for (int r = 0; r < rounds; r++) {
            if ((r & 1) == 0) gMixNEON(r0, r1, r2, r3, r4, r5, r6, r7);
            else hMixNEON(r0, r1, r2, r3, r4, r5, r6, r7);
            // ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)（寄存器重命名）
            { uint32x4_t t = r0; r0 = r2; r2 = r7; r7 = r1; r1 = r5; r5 = r4; r4 = r3; r3 = r6; r6 = t; }
            addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, ki);
            ki += 4;
        }

        // 输出白化（ki 已到 ki_end）
        addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, ki);

        // 4x4 转置：r0..r3 → 块0..3 的 s0..s3（前 16 字节），r4..r7 → 后 16 字节
        uint32x4_t out0_lo, out1_lo, out2_lo, out3_lo;
        transpose4x4_neon(r0, r1, r2, r3, out0_lo, out1_lo, out2_lo, out3_lo);
        uint32x4_t out0_hi, out1_hi, out2_hi, out3_hi;
        transpose4x4_neon(r4, r5, r6, r7, out0_hi, out1_hi, out2_hi, out3_hi);

        // 与输入异或写出 4 块，每块 2 个 16 字节
        const uint32_t* s = reinterpret_cast<const uint32_t*>(in + i * 32);
        uint32_t* o = reinterpret_cast<uint32_t*>(out + i * 32);
        vst1q_u32(o,      veorq_u32(vld1q_u32(s),      out0_lo));
        vst1q_u32(o + 4,  veorq_u32(vld1q_u32(s + 4),  out0_hi));
        vst1q_u32(o + 8,  veorq_u32(vld1q_u32(s + 8),  out1_lo));
        vst1q_u32(o + 12, veorq_u32(vld1q_u32(s + 12), out1_hi));
        vst1q_u32(o + 16, veorq_u32(vld1q_u32(s + 16), out2_lo));
        vst1q_u32(o + 20, veorq_u32(vld1q_u32(s + 20), out2_hi));
        vst1q_u32(o + 24, veorq_u32(vld1q_u32(s + 24), out3_lo));
        vst1q_u32(o + 28, veorq_u32(vld1q_u32(s + 28), out3_hi));
    }

    // 尾部不足 4 块：逐块标量加密 + xorWords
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

// NEON 4块批量加密，从输入数据加载初始状态（XTS 加密用）
// in/out 长度 len 必须是 32 的整数倍，in 可等于 out（原地）
// tweaks 非空时按块做 XTS 的两次 tweak 异或（C = E(P^T)^T），省掉外面两遍全缓冲读写
inline void writeFromInput4_NEON(uint8_t* out, int i,
                                 uint32x4_t r0, uint32x4_t r1, uint32x4_t r2, uint32x4_t r3,
                                 uint32x4_t r4, uint32x4_t r5, uint32x4_t r6, uint32x4_t r7,
                                 const uint8_t* tweaks);
inline void encryptBlocksFromInputBatch4_NEON(const BlockCipher& c,
                                              const uint8_t* in, uint8_t* out, int len,
                                              const uint8_t* tweaks = nullptr) {
    int n = len / 32;
    if (n < 4) {
        // 不足 4 块走标量，带 tweak 时把 tweak 揉进加解密
        for (int i = 0; i < n; i++) {
            if (tweaks == nullptr) blockEncrypt(in + i * 32, out + i * 32, c);
            else xtsBlockCrypt(c, in + i * 32, out + i * 32, tweaks + i * 32, true);
        }
        return;
    }

    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;

    int i = 0;
    for (; i + 3 < n; i += 4) {
        // 加载 4 块的前 16 字节（s0..s3），转置成 r0..r3
        const uint32_t* in32 = reinterpret_cast<const uint32_t*>(in);
        uint32x4_t a0 = vld1q_u32(in32 + (i + 0) * 8);
        uint32x4_t a1 = vld1q_u32(in32 + (i + 1) * 8);
        uint32x4_t a2 = vld1q_u32(in32 + (i + 2) * 8);
        uint32x4_t a3 = vld1q_u32(in32 + (i + 3) * 8);
        // 带 tweak 时先把 tweak 揉进明文，这是 C = E(P^T)^T 的前半步
        if (tweaks != nullptr) {
            const uint8_t* tw = tweaks + i * 32;
            a0 = veorq_u32(a0, vld1q_u32(reinterpret_cast<const uint32_t*>(tw)));
            a1 = veorq_u32(a1, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 32)));
            a2 = veorq_u32(a2, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 64)));
            a3 = veorq_u32(a3, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 96)));
        }
        uint32x4_t r0, r1, r2, r3;
        transpose4x4_neon(a0, a1, a2, a3, r0, r1, r2, r3);

        // 加载 4 块的后 16 字节（s4..s7），转置成 r4..r7
        uint32x4_t b0 = vld1q_u32(in32 + (i + 0) * 8 + 4);
        uint32x4_t b1 = vld1q_u32(in32 + (i + 1) * 8 + 4);
        uint32x4_t b2 = vld1q_u32(in32 + (i + 2) * 8 + 4);
        uint32x4_t b3 = vld1q_u32(in32 + (i + 3) * 8 + 4);
        if (tweaks != nullptr) {
            const uint8_t* tw = tweaks + i * 32;
            b0 = veorq_u32(b0, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 16)));
            b1 = veorq_u32(b1, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 48)));
            b2 = veorq_u32(b2, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 80)));
            b3 = veorq_u32(b3, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 112)));
        }
        uint32x4_t r4, r5, r6, r7;
        transpose4x4_neon(b0, b1, b2, b3, r4, r5, r6, r7);

        // 输入白化
        addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, 0);

        // 16 轮正向
        int ki = 4;
        for (int r = 0; r < rounds; r++) {
            if ((r & 1) == 0) gMixNEON(r0, r1, r2, r3, r4, r5, r6, r7);
            else hMixNEON(r0, r1, r2, r3, r4, r5, r6, r7);
            // ShiftRows
            { uint32x4_t t = r0; r0 = r2; r2 = r7; r7 = r1; r1 = r5; r5 = r4; r4 = r3; r3 = r6; r6 = t; }
            addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, ki);
            ki += 4;
        }

        // 输出白化（ki 已到 ki_end）
        addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, ki);

        // 转置写出
        writeFromInput4_NEON(out, i, r0, r1, r2, r3, r4, r5, r6, r7, tweaks);
    }

    // 尾部不足 4 块，带 tweak 时把 tweak 揉进加解密
    for (; i < n; i++) {
        if (tweaks == nullptr) blockEncrypt(in + i * 32, out + i * 32, c);
        else xtsBlockCrypt(c, in + i * 32, out + i * 32, tweaks + i * 32, true);
    }
}

// NEON 4块批量解密，从输入数据加载初始状态（CBC/XTS 解密用）
// 解密是加密的逆：先解除输出白化，倒序轮（解除 AddRoundKey → 逆 ShiftRows → 逆 ColumnMix），解除输入白化
inline void decryptBlocksBatch4_NEON(const BlockCipher& c,
                                     const uint8_t* in, uint8_t* out, int len,
                                     const uint8_t* tweaks = nullptr) {
    int n = len / 32;
    if (n < 4) {
        // 不足 4 块走标量，带 tweak 时把 tweak 揉进加解密
        for (int i = 0; i < n; i++) {
            if (tweaks == nullptr) blockDecrypt(in + i * 32, out + i * 32, c);
            else xtsBlockCrypt(c, in + i * 32, out + i * 32, tweaks + i * 32, false);
        }
        return;
    }

    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;

    int i = 0;
    for (; i + 3 < n; i += 4) {
        // 加载 + 转置（同 encryptBlocksFromInputBatch4_NEON）
        const uint32_t* in32 = reinterpret_cast<const uint32_t*>(in);
        uint32x4_t a0 = vld1q_u32(in32 + (i + 0) * 8);
        uint32x4_t a1 = vld1q_u32(in32 + (i + 1) * 8);
        uint32x4_t a2 = vld1q_u32(in32 + (i + 2) * 8);
        uint32x4_t a3 = vld1q_u32(in32 + (i + 3) * 8);
        // 带 tweak 时先把 tweak 揉进密文，这是 P = D(C^T)^T 的前半步
        if (tweaks != nullptr) {
            const uint8_t* tw = tweaks + i * 32;
            a0 = veorq_u32(a0, vld1q_u32(reinterpret_cast<const uint32_t*>(tw)));
            a1 = veorq_u32(a1, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 32)));
            a2 = veorq_u32(a2, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 64)));
            a3 = veorq_u32(a3, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 96)));
        }
        uint32x4_t r0, r1, r2, r3;
        transpose4x4_neon(a0, a1, a2, a3, r0, r1, r2, r3);

        uint32x4_t b0 = vld1q_u32(in32 + (i + 0) * 8 + 4);
        uint32x4_t b1 = vld1q_u32(in32 + (i + 1) * 8 + 4);
        uint32x4_t b2 = vld1q_u32(in32 + (i + 2) * 8 + 4);
        uint32x4_t b3 = vld1q_u32(in32 + (i + 3) * 8 + 4);
        if (tweaks != nullptr) {
            const uint8_t* tw = tweaks + i * 32;
            b0 = veorq_u32(b0, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 16)));
            b1 = veorq_u32(b1, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 48)));
            b2 = veorq_u32(b2, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 80)));
            b3 = veorq_u32(b3, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 112)));
        }
        uint32x4_t r4, r5, r6, r7;
        transpose4x4_neon(b0, b1, b2, b3, r4, r5, r6, r7);

        // 解除输出白化（最后一组轮密钥）
        addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, 4 + rounds * 4);

        // 倒序轮
        for (int r = rounds - 1; r >= 0; r--) {
            int ki = 4 + r * 4;
            // 解除 AddRoundKey
            addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, ki);

            // 逆 ShiftRows：8-循环置换的逆
            { uint32x4_t t = r0; r0 = r6; r6 = r3; r3 = r4; r4 = r5; r5 = r1; r1 = r7; r7 = r2; r2 = t; }

            // 逆 ColumnMix
            if ((r & 1) == 0) invGMixNEON(r0, r1, r2, r3, r4, r5, r6, r7);
            else invHMixNEON(r0, r1, r2, r3, r4, r5, r6, r7);
        }

        // 解除输入白化
        addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, 0);

        // 转置写出（带 tweak 时输出前再异或一次，凑齐 P = D(C^T)^T）
        writeFromInput4_NEON(out, i, r0, r1, r2, r3, r4, r5, r6, r7, tweaks);
    }

    // 尾部不足 4 块，带 tweak 时把 tweak 揉进加解密
    for (; i < n; i++) {
        if (tweaks == nullptr) blockDecrypt(in + i * 32, out + i * 32, c);
        else xtsBlockCrypt(c, in + i * 32, out + i * 32, tweaks + i * 32, false);
    }
}

// 状态字序转回块序写出 4 块；tweaks 非空时输出前再异或一次（XTS 第二次 tweak 异或）
inline void writeFromInput4_NEON(uint8_t* out, int i,
                                 uint32x4_t r0, uint32x4_t r1, uint32x4_t r2, uint32x4_t r3,
                                 uint32x4_t r4, uint32x4_t r5, uint32x4_t r6, uint32x4_t r7,
                                 const uint8_t* tweaks) {
    uint32x4_t o0_lo, o1_lo, o2_lo, o3_lo;
    transpose4x4_neon(r0, r1, r2, r3, o0_lo, o1_lo, o2_lo, o3_lo);
    uint32x4_t o0_hi, o1_hi, o2_hi, o3_hi;
    transpose4x4_neon(r4, r5, r6, r7, o0_hi, o1_hi, o2_hi, o3_hi);

    if (tweaks != nullptr) {
        const uint8_t* tw = tweaks + i * 32;
        o0_lo = veorq_u32(o0_lo, vld1q_u32(reinterpret_cast<const uint32_t*>(tw)));
        o0_hi = veorq_u32(o0_hi, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 16)));
        o1_lo = veorq_u32(o1_lo, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 32)));
        o1_hi = veorq_u32(o1_hi, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 48)));
        o2_lo = veorq_u32(o2_lo, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 64)));
        o2_hi = veorq_u32(o2_hi, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 80)));
        o3_lo = veorq_u32(o3_lo, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 96)));
        o3_hi = veorq_u32(o3_hi, vld1q_u32(reinterpret_cast<const uint32_t*>(tw + 112)));
    }

    uint32_t* o = reinterpret_cast<uint32_t*>(out + i * 32);
    vst1q_u32(o, o0_lo);
    vst1q_u32(o + 4, o0_hi);
    vst1q_u32(o + 8, o1_lo);
    vst1q_u32(o + 12, o1_hi);
    vst1q_u32(o + 16, o2_lo);
    vst1q_u32(o + 20, o2_hi);
    vst1q_u32(o + 24, o3_lo);
    vst1q_u32(o + 28, o3_hi);
}

// NEON 4块批量解密 + XOR prev 合并（CBC 解密链），先解密 4 块再按 p[j]=in[j-1] 异或写出
inline void cbcDecryptBatch4_NEON_XorPrev(const BlockCipher& c,
                                          const uint8_t* in, uint8_t* out,
                                          const uint8_t* firstPrev) {
    const uint64_t* keys = c.roundKeys;
    int rounds = c.rounds;

    // 加载 + 转置（同 decryptBlocksBatch4_NEON）
    const uint32_t* in32 = reinterpret_cast<const uint32_t*>(in);
    uint32x4_t a0 = vld1q_u32(in32);
    uint32x4_t a1 = vld1q_u32(in32 + 8);
    uint32x4_t a2 = vld1q_u32(in32 + 16);
    uint32x4_t a3 = vld1q_u32(in32 + 24);
    uint32x4_t r0, r1, r2, r3;
    transpose4x4_neon(a0, a1, a2, a3, r0, r1, r2, r3);

    uint32x4_t b0 = vld1q_u32(in32 + 4);
    uint32x4_t b1 = vld1q_u32(in32 + 12);
    uint32x4_t b2 = vld1q_u32(in32 + 20);
    uint32x4_t b3 = vld1q_u32(in32 + 28);
    uint32x4_t r4, r5, r6, r7;
    transpose4x4_neon(b0, b1, b2, b3, r4, r5, r6, r7);

    // 解除输出白化
    addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, 4 + rounds * 4);

    // 倒序轮
    for (int r = rounds - 1; r >= 0; r--) {
        int ki = 4 + r * 4;
        addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, ki);

        // 逆 ShiftRows：8-循环置换的逆
        { uint32x4_t t = r0; r0 = r6; r6 = r3; r3 = r4; r4 = r5; r5 = r1; r1 = r7; r7 = r2; r2 = t; }

        if ((r & 1) == 0) invGMixNEON(r0, r1, r2, r3, r4, r5, r6, r7);
        else invHMixNEON(r0, r1, r2, r3, r4, r5, r6, r7);
    }

    // 解除输入白化
    addKeyNEON(r0, r1, r2, r3, r4, r5, r6, r7, keys, 0);

    // 转置得到 4 块的 D(C)
    uint32x4_t o0_lo, o1_lo, o2_lo, o3_lo;
    transpose4x4_neon(r0, r1, r2, r3, o0_lo, o1_lo, o2_lo, o3_lo);
    uint32x4_t o0_hi, o1_hi, o2_hi, o3_hi;
    transpose4x4_neon(r4, r5, r6, r7, o0_hi, o1_hi, o2_hi, o3_hi);

    // 倒序存储 + XOR prev：p[0]=firstPrev，p[j]=in[j-1] for j=1..3
    // block j 占 in32 + j*8（low）和 in32 + j*8 + 4（high）
    uint32x4_t p3_lo = vld1q_u32(in32 + 16);
    uint32x4_t p3_hi = vld1q_u32(in32 + 20);
    vst1q_u32(reinterpret_cast<uint32_t*>(out) + 24, veorq_u32(o3_lo, p3_lo));
    vst1q_u32(reinterpret_cast<uint32_t*>(out) + 28, veorq_u32(o3_hi, p3_hi));

    uint32x4_t p2_lo = vld1q_u32(in32 + 8);
    uint32x4_t p2_hi = vld1q_u32(in32 + 12);
    vst1q_u32(reinterpret_cast<uint32_t*>(out) + 16, veorq_u32(o2_lo, p2_lo));
    vst1q_u32(reinterpret_cast<uint32_t*>(out) + 20, veorq_u32(o2_hi, p2_hi));

    uint32x4_t p1_lo = vld1q_u32(in32);
    uint32x4_t p1_hi = vld1q_u32(in32 + 4);
    vst1q_u32(reinterpret_cast<uint32_t*>(out) + 8, veorq_u32(o1_lo, p1_lo));
    vst1q_u32(reinterpret_cast<uint32_t*>(out) + 12, veorq_u32(o1_hi, p1_hi));

    uint32x4_t p0_lo = vld1q_u32(reinterpret_cast<const uint32_t*>(firstPrev));
    uint32x4_t p0_hi = vld1q_u32(reinterpret_cast<const uint32_t*>(firstPrev + 16));
    vst1q_u32(reinterpret_cast<uint32_t*>(out), veorq_u32(o0_lo, p0_lo));
    vst1q_u32(reinterpret_cast<uint32_t*>(out) + 4, veorq_u32(o0_hi, p0_hi));
}

// GF(2^256) 乘 2 寄存器版：tweak 保持在 lo/hi 寄存器中，预计算 tweak 链时省掉每次 load
// 逻辑跟 gfMul2_256 一致：字节左移 + 掩码取进位，进位用无分支方式异或多项式
inline void gfMul2_reg(uint8x16_t& lo, uint8x16_t& hi) {
    const uint8x16_t maskFE = vdupq_n_u8(0xFE);
    const uint8x16_t mask01 = vdupq_n_u8(0x01);
    // 多项式掩码：x[30] ^= 0x04, x[31] ^= 0x25（hi 的 byte14/byte15）
    const uint8_t hiBytes[8] = { 0, 0, 0, 0, 0, 0, 0x04, 0x25 };
    const uint8x16_t polyMask = vcombine_u8(vdup_n_u8(0), vld1_u8(hiBytes));
    // 跨边界进位掩码：x[16] 的高位放到 lo 的 byte15（x[15]）
    const uint8_t loBytes[8] = { 0, 0, 0, 0, 0, 0, 0, 1 };
    const uint8x16_t crossMask = vcombine_u8(vdup_n_u8(0), vld1_u8(loBytes));

    // byte0 的最高位（vshrq_n_u8 后每字节为 0/1）
    int carry = vgetq_lane_u8(vshrq_n_u8(lo, 7), 0);   // x[0] >> 7
    int cross = vgetq_lane_u8(vshrq_n_u8(hi, 7), 0);   // x[16] >> 7

    // 每字节左移 1 位后清跨字节进位
    uint8x16_t shiftsLo = vandq_u8(vshlq_n_u8(lo, 1), maskFE);
    uint8x16_t shiftsHi = vandq_u8(vshlq_n_u8(hi, 1), maskFE);

    // 每字节高位（进位源：x[i] >> 7），只保留 bit0
    uint8x16_t carriesLo = vandq_u8(vshrq_n_u8(lo, 7), mask01);
    uint8x16_t carriesHi = vandq_u8(vshrq_n_u8(hi, 7), mask01);

    // 进位向低地址移 1 字节：byte i = 旧 byte i+1，byte15 = 0
    uint8x16_t zeros = vdupq_n_u8(0);
    uint8x16_t carriesLoShifted = vextq_u8(carriesLo, zeros, 1);
    uint8x16_t carriesHiShifted = vextq_u8(carriesHi, zeros, 1);

    // 跨 128 位边界：新 x[15] 低位 = x[16] 高位
    if (cross) carriesLoShifted = vorrq_u8(carriesLoShifted, crossMask);

    uint8x16_t newLo = vorrq_u8(shiftsLo, carriesLoShifted);
    uint8x16_t newHi = vorrq_u8(shiftsHi, carriesHiShifted);

    // 最高位进位异或多项式
    if (carry) newHi = veorq_u8(newHi, polyMask);

    lo = newLo;
    hi = newHi;
}

} // namespace
// ===== 对外暴露的 SIMD 函数（NEON） =====

// 按 SIMD 级别分发整块加密（len 必须是 32 的整数倍且 > 0）
// 调度策略：NEON 一次 4 块，标量一次 4 块（回退）
// 各批量函数内部会处理尾部不足批次的情况，调用方无需关心
void encryptBlocksDispatched(const BlockCipher& c, const uint8_t* counter,
                             const uint8_t* in, uint8_t* out, int len) {
    if (g_simdLevel >= 1 && len >= 4 * 32) {
        encryptBlocksBatch4_NEON(c, counter, in, out, len);
    } else {
        encryptBlocksBatch4(c, counter, in, out, len);
    }
}

// CBC 解密一段连续块：解密 + XOR prev 合并，无 decBuf 中间缓冲
// 4 块走 NEON 批量合并函数，尾部走单块标量
void cbcDecryptRange(const BlockCipher& c,
                     const uint8_t* in, uint8_t* out, int blocks,
                     const uint8_t* firstPrev) {
    uint8_t savedPrev[32];  // 保存下一批的 firstPrev（in-place 时避免覆盖）
    uint8_t curPrev[32];    // 当前批的 prev 副本，与 savedPrev 分开存放，避免提前复制时互相覆盖
    std::memcpy(curPrev, firstPrev, 32);
    int i = 0;

    // savedPrev 必须在批量写出之前复制：in == out 时批量会覆盖本批最后一块密文
    while (g_simdLevel >= 1 && i + 4 <= blocks) {
        std::memcpy(savedPrev, in + (i + 3) * 32, 32);
        cbcDecryptBatch4_NEON_XorPrev(c, in + i * 32, out + i * 32, curPrev);
        std::memcpy(curPrev, savedPrev, 32);
        i += 4;
    }
    while (i < blocks) {
        uint8_t decBlock[32];
        blockDecrypt(in + i * 32, decBlock, c);
        // 先复制本块原始密文再做 XOR 写出，in == out 时写出会覆盖待读的密文
        std::memcpy(savedPrev, in + i * 32, 32);
        // 标量 XOR prev：结果与 NEON 版本一致，且不依赖 NEON（g_simdLevel==0 时也能跑）
        xorWords(decBlock, curPrev, out + i * 32, 32);
        std::memcpy(curPrev, savedPrev, 32);
        i++;
    }
}

// XTS 辅助函数

// 原地 XOR 一个 32 字节块，用两条 128 位 XOR 替代 xorWords 的 4 次 uint64 操作
void xorBlock32(uint8_t* blk, const uint8_t* tweak) {
    uint8x16_t v0 = vld1q_u8(blk);
    uint8x16_t t0 = vld1q_u8(tweak);
    uint8x16_t v1 = vld1q_u8(blk + 16);
    uint8x16_t t1 = vld1q_u8(tweak + 16);
    vst1q_u8(blk, veorq_u8(v0, t0));
    vst1q_u8(blk + 16, veorq_u8(v1, t1));
}

// GF(2^256) 乘 2，多项式 0x0425，进位时异或到 x[30] 和 x[31]
// tweak 是大端字节序，乘 2 = 整体左移 1 位
void gfMul2_256(uint8_t x[32]) {
    uint8x16_t lo = vld1q_u8(x);
    uint8x16_t hi = vld1q_u8(x + 16);
    gfMul2_reg(lo, hi);
    vst1q_u8(x, lo);
    vst1q_u8(x + 16, hi);
}

// XTS 处理一段连续完整块，从 startTweak 开始，处理完后把推进后的 tweak 写到 outTweak
// tweak 异或已经融合进批量加解密（加密 C = E(P^T)^T，解密 P = D(C^T)^T），
// tweak 链在寄存器里按批推进，省掉先整段预计算 tweak 再整段 XOR 两遍的访存
void xtsProcessSegment(const BlockCipher& c1, const uint8_t* startTweak,
                       const uint8_t* in, uint8_t* out, int blocks, bool encrypt, uint8_t* outTweak) {
    uint8x16_t tLo = vld1q_u8(startTweak);
    uint8x16_t tHi = vld1q_u8(startTweak + 16);

    int b = 0;

    // NEON 一批 32 块（8 个 4 块批次），tweak 落进小数组交给批量函数一起异或
    if (g_simdLevel >= 1) {
        alignas(16) uint8_t tweaks[32][32];
        while (blocks - b >= 32) {
            vst1q_u8(tweaks[0], tLo);
            vst1q_u8(tweaks[0] + 16, tHi);
            for (int j = 1; j < 32; j++) {
                gfMul2_reg(tLo, tHi);
                vst1q_u8(tweaks[j], tLo);
                vst1q_u8(tweaks[j] + 16, tHi);
            }
            // 推进到下一批的起始 tweak（本批最后一个的下一个）
            gfMul2_reg(tLo, tHi);

            if (encrypt) {
                encryptBlocksFromInputBatch4_NEON(c1, in + b * 32, out + b * 32, 32 * 32, &tweaks[0][0]);
            } else {
                decryptBlocksBatch4_NEON(c1, in + b * 32, out + b * 32, 32 * 32, &tweaks[0][0]);
            }
            b += 32;
        }
    }

    // 尾巴不足一批：按最多 8 块一组交给批量函数，内部还会再退到 4 块 / 单块
    while (b < blocks) {
        int cnt = blocks - b;
        if (cnt > 8) cnt = 8;

        alignas(16) uint8_t tweaks[8][32];
        vst1q_u8(tweaks[0], tLo);
        vst1q_u8(tweaks[0] + 16, tHi);
        for (int j = 1; j < cnt; j++) {
            gfMul2_reg(tLo, tHi);
            vst1q_u8(tweaks[j], tLo);
            vst1q_u8(tweaks[j] + 16, tHi);
        }
        // 推进到下一组的起始 tweak
        gfMul2_reg(tLo, tHi);

        if (g_simdLevel >= 1) {
            if (encrypt) {
                encryptBlocksFromInputBatch4_NEON(c1, in + b * 32, out + b * 32, cnt * 32, &tweaks[0][0]);
            } else {
                decryptBlocksBatch4_NEON(c1, in + b * 32, out + b * 32, cnt * 32, &tweaks[0][0]);
            }
        } else {
            for (int j = 0; j < cnt; j++) {
                xtsBlockCrypt(c1, in + (b + j) * 32, out + (b + j) * 32, tweaks[j], encrypt);
            }
        }
        b += cnt;
    }

    // 把最终 tweak 写回内存
    if (outTweak) {
        vst1q_u8(outTweak, tLo);
        vst1q_u8(outTweak + 16, tHi);
    }
}

// 4 条独立链哈希压缩：逐链调用标量压缩，保证与其它平台结果一致
void arxCompress4x(uint32_t stT[8][4], const uint8_t* blk[4], bool last) {
    uint32_t st[8];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) st[j] = stT[j][i];
        arxCompress(st, blk[i], last);
        for (int j = 0; j < 8; j++) stT[j][i] = st[j];
    }
}

// 两半白化字已算好时的 4 链压缩，逐链调用标量主体
void arxCompress4xWithW(uint32_t stT[8][4], const uint32_t wLo[8][4], const uint32_t wHi[8][4], bool last) {
    uint32_t st[8];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) st[j] = stT[j][i];
        uint32_t wl[8], wh[8];
        for (int j = 0; j < 8; j++) {
            wl[j] = wLo[j][i];
            wh[j] = wHi[j][i];
        }
        arxCompressWithW64(st, wl, wh, last);
        for (int j = 0; j < 8; j++) stT[j][i] = st[j];
    }
}

// aarch64 没有 AVX2，8 链哈希压缩由调用方回退两个 NEON 4 链半区
bool arxCompress8xAvx2(uint32_t cvs[8][8], uint32_t stW[8][8], const uint8_t* data) {
    (void)cvs; (void)stW; (void)data;
    return false;
}

#else

// ===== 无 SIMD 平台：对外函数全部走标量 =====

void encryptBlocksDispatched(const BlockCipher& c, const uint8_t* counter,
                             const uint8_t* in, uint8_t* out, int len) {
    encryptBlocksBatch4(c, counter, in, out, len);
}

// CBC 解密一段连续块：单块标量解密 + XOR prev 合并
void cbcDecryptRange(const BlockCipher& c,
                     const uint8_t* in, uint8_t* out, int blocks,
                     const uint8_t* firstPrev) {
    uint8_t savedPrev[32];
    uint8_t curPrev[32];
    std::memcpy(curPrev, firstPrev, 32);
    for (int i = 0; i < blocks; i++) {
        uint8_t decBlock[32];
        blockDecrypt(in + i * 32, decBlock, c);
        // 先复制本块原始密文再做 XOR 写出，in == out 时写出会覆盖待读的密文
        std::memcpy(savedPrev, in + i * 32, 32);
        xorWords(decBlock, curPrev, out + i * 32, 32);
        std::memcpy(curPrev, savedPrev, 32);
    }
}

// 原地 XOR 一个 32 字节块
void xorBlock32(uint8_t* blk, const uint8_t* tweak) {
    xorWords(blk, tweak, blk, 32);
}

// GF(2^256) 乘 2，多项式 0x0425，进位时异或到 x[30] 和 x[31]
// tweak 是大端字节序，乘 2 = 整体左移 1 位
void gfMul2_256(uint8_t x[32]) {
    uint8_t carry = x[0] >> 7;
    for (int i = 0; i < 31; i++) {
        x[i] = (uint8_t)((x[i] << 1) | (x[i + 1] >> 7));
    }
    x[31] = (uint8_t)(x[31] << 1);
    if (carry) {
        x[30] ^= 0x04;
        x[31] ^= 0x25;
    }
}

// 带 tweak 的单块加解密：加密 C = E(P^T)^T，解密 P = D(C^T)^T
inline void xtsBlockCrypt(const BlockCipher& c, const uint8_t* in, uint8_t* out,
                          const uint8_t* tweak, bool encrypt) {
    uint8_t blk[32];
    xorWords(in, tweak, blk, 32);
    if (encrypt) blockEncrypt(blk, blk, c);
    else blockDecrypt(blk, blk, c);
    xorWords(blk, tweak, out, 32);
}

// XTS 处理一段连续完整块：逐块 xtsBlockCrypt + GF 乘 2 推进 tweak
void xtsProcessSegment(const BlockCipher& c1, const uint8_t* startTweak,
                       const uint8_t* in, uint8_t* out, int blocks, bool encrypt, uint8_t* outTweak) {
    uint8_t t[32];
    std::memcpy(t, startTweak, 32);
    for (int b = 0; b < blocks; b++) {
        xtsBlockCrypt(c1, in + b * 32, out + b * 32, t, encrypt);
        gfMul2_256(t);
    }
    if (outTweak) {
        std::memcpy(outTweak, t, 32);
    }
}

// 无 SIMD 平台：逐链调用标量压缩，状态在状态字序与链序间转换
void arxCompress4x(uint32_t stT[8][4], const uint8_t* blk[4], bool last) {
    uint32_t st[8];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) st[j] = stT[j][i];
        arxCompress(st, blk[i], last);
        for (int j = 0; j < 8; j++) stT[j][i] = st[j];
    }
}

// 白化字已算好时的 4 链压缩（无 SIMD 平台逐链调用标量主体）
void arxCompress4xWithW(uint32_t stT[8][4], const uint32_t wLo[8][4], const uint32_t wHi[8][4], bool last) {
    uint32_t st[8];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) st[j] = stT[j][i];
        uint32_t wl[8], wh[8];
        for (int j = 0; j < 8; j++) {
            wl[j] = wLo[j][i];
            wh[j] = wHi[j][i];
        }
        arxCompressWithW64(st, wl, wh, last);
        for (int j = 0; j < 8; j++) stT[j][i] = st[j];
    }
}

// 无 SIMD 平台没有 AVX2，8 链哈希压缩由调用方回退逐链标量
bool arxCompress8xAvx2(uint32_t cvs[8][8], uint32_t stW[8][8], const uint8_t* data) {
    (void)cvs; (void)stW; (void)data;
    return false;
}

#endif
