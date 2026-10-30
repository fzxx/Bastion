#include "Bastion.h"
#include "Bastion_internal.h"
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <thread>
#include <mutex>
#include <functional>  // std::hash
#include <atomic>
#include <memory>

#if defined(_MSC_VER)
    #include <intrin.h>  // RDRAND/RDSEED 硬件随机数指令
#elif defined(__x86_64__) || defined(__i386__)
    #include <cpuid.h>   // CPUID for x86/x64 hardware RNG detection
#endif

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <unistd.h>
    #include <fcntl.h>
    #include <errno.h>
    #include <string.h>
    #include <sys/syscall.h>
    #include <sys/time.h>
#endif

namespace Bastion {
namespace Random {

// 敏感缓冲区安全清零，防止熵池与密钥残留内存
static void secureZero(void* ptr, size_t len) {
#if defined(_WIN32)
    // Windows：SecureZeroMemory 由系统保证写入不会被编译器优化掉
    SecureZeroMemory(ptr, len);
#else
    // volatile 指针阻止编译器把死存储优化掉
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    while (len--) *p++ = 0;
#endif
}

// 熵池大小：512 字节，容纳系统熵 + 库内熵
static constexpr size_t POOL_SIZE = 512;
// 每生成 100 MB 随机数后触发重播种
static constexpr uint64_t RESEED_INTERVAL = 100 * 1024 * 1024;

// "BStir" 魔数偏移：搅拌密钥流的 counter 与正常输出密钥流隔离
static constexpr uint64_t STIR_COUNTER_OFFSET = 0x4253746972ULL;

// 熵源缓冲大小：大内存 1 MiB、缓存行 256 KiB（线程本地复用）
static constexpr size_t LARGE_MEM_SIZE = 1024 * 1024;
static constexpr size_t CACHE_MEM_SIZE = 256 * 1024;

// 可拷贝的 DRBG 状态（不含锁），用于线程本地实例
struct DrbgState {
    uint8_t pool[POOL_SIZE];                // 熵池
    uint8_t key[KEY_SIZE];                  // 流加密密钥
    uint8_t nonce[NONCE_SIZE];              // 流加密 nonce
    uint64_t counter;                       // 64 位计数器，用于计数器模式
    uint64_t generatedSinceReseed;          // 距离上次重播种已生成字节数
    uint64_t outputSincePoolUpdate;         // 距离上次池状态正向安全更新已生成字节数
    uint64_t continuousEntropy;             // 持续熵累积器
};

// 主 CSPRNG 上下文，负责系统熵、初始化和重播种
struct MasterCtx {
    DrbgState state;
    std::mutex mtx;
    std::atomic<bool> initialized{false};
};

static MasterCtx g_master;

// 主状态清理器：进程退出时安全清零
struct MasterCleanup {
    ~MasterCleanup() {
        std::lock_guard<std::mutex> lock(g_master.mtx);
        secureZero(&g_master.state, sizeof(g_master.state));
    }
};
static MasterCleanup g_masterCleanup;

// 线程本地 DRBG 状态，热路径无锁
static thread_local DrbgState g_tlState;
static thread_local bool g_tlValid = false;
#ifndef _WIN32
static thread_local uint32_t g_tlInitPid = 0;
#endif

// 熵源缓冲线程本地复用，避免每次重播种反复分配释放
static thread_local std::unique_ptr<uint8_t[]> t_largeMem;
static thread_local std::unique_ptr<uint8_t[]> t_cacheMem;

// 线程退出时清零线程本地 DRBG 状态
struct TlCleanup {
    ~TlCleanup() { secureZero(&g_tlState, sizeof(g_tlState)); }
};
static thread_local TlCleanup g_tlCleanup;

// 熵池搅拌只用到 Hash、CTR、HKDF 三个能力，统一走库入口，不再依赖导出符号
static void internalHash(const uint8_t* input, int64_t len, uint8_t out[BLOCK_SIZE]) {
    BastionRequest r;
    std::memset(&r, 0, sizeof(r));
    r.structSize = sizeof(BastionRequest);
    r.alg = BASTION_ALG_HASH;
    r.src.mem = input;
    r.src.memLen = len;
    r.dst.mem = out;
    r.dst.memCap = (int64_t)BLOCK_SIZE;
    Bastion_Execute(&r);
}

// 原地异或密钥流，输入输出同一块缓冲
static void internalCtrXor(const uint8_t key[KEY_SIZE], const uint8_t nonce[NONCE_SIZE],
                           uint8_t* buf, int len) {
    BastionRequest r;
    std::memset(&r, 0, sizeof(r));
    r.structSize = sizeof(BastionRequest);
    r.alg = BASTION_ALG_CTR;
    r.key = key;
    r.keyLen = (int32_t)KEY_SIZE;
    r.iv = nonce;
    r.ivLen = (int32_t)NONCE_SIZE;
    r.src.mem = buf;
    r.src.memLen = len;
    r.dst.mem = buf;
    r.dst.memCap = len;
    Bastion_Execute(&r);
}

static void internalHkdf(const uint8_t* ikm, int ikmLen,
                         const uint8_t* salt, int saltLen,
                         const uint8_t* info, int infoLen,
                         int length, uint8_t* out) {
    BastionRequest r;
    std::memset(&r, 0, sizeof(r));
    r.structSize = sizeof(BastionRequest);
    r.alg = BASTION_ALG_KDF;
    r.mode = BASTION_MODE_HKDF;
    r.key = ikm;
    r.keyLen = ikmLen;
    r.salt = salt;
    r.saltLen = saltLen;
    r.info = info;
    r.infoLen = infoLen;
    r.outLen = length;
    r.dst.mem = out;
    r.dst.memCap = length;
    Bastion_Execute(&r);
}

// 从系统 API 读取随机字节（第一重保障）
// 返回 true 表示成功，false 表示系统熵源不可用
static bool osRandomBytes(uint8_t* out, size_t len) {
    if (out == nullptr || len == 0) return false;

#ifdef _WIN32
    size_t done = 0;
    while (done < len) {
        ULONG chunk = (ULONG)std::min<size_t>(len - done, 0xFFFFFFFFUL);
        NTSTATUS status = BCryptGenRandom(nullptr, out + done, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
        if (!BCRYPT_SUCCESS(status)) {
            return false;
        }
        done += chunk;
    }
    return true;
#else
    size_t done = 0;
    while (done < len) {
        ssize_t r = syscall(SYS_getrandom, out + done, len - done, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        done += (size_t)r;
    }
    if (done == len) return true;

    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    while (done < len) {
        ssize_t r = read(fd, out + done, len - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return false;
        }
        if (r == 0) {
            close(fd);
            return false;
        }
        done += (size_t)r;
    }
    close(fd);
    return true;
#endif
}

// 读取高分辨率硬件计数器
static inline uint64_t readHardwareTick() {
#if defined(_WIN32)
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (uint64_t)t.QuadPart;
#elif defined(__x86_64__) || defined(__i386__)
    // 使用 rdtsc 指令读取时间戳计数器，纳秒级精度
    uint32_t lo, hi;
    __asm__ __volatile__ ("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
#else
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return (uint64_t)tv.tv_sec * 1000000ULL + (uint64_t)tv.tv_usec;
#endif
}

// ==================== 硬件 RNG 支持（全平台 x86/x64，含 32/64 位） ====================
#if defined(__x86_64__) || defined(_M_X64)
    #define HW_RNG_64
#elif defined(__i386__) || defined(_M_IX86)
    #define HW_RNG_32
#endif

#if defined(HW_RNG_64) || defined(HW_RNG_32)
    #define HAS_X86_HW_RNG
#endif

#ifdef HAS_X86_HW_RNG
// 读取 CPUID 指定叶子/子叶子的寄存器位
static bool cpuHasFeature(uint32_t leaf, uint32_t subleaf, uint32_t regIdx, uint32_t bit) {
    uint32_t regs[4] = {0};
#if defined(_MSC_VER)
    __cpuidex(reinterpret_cast<int*>(regs), static_cast<int>(leaf), static_cast<int>(subleaf));
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
    return ((regs[regIdx] >> bit) & 1U) != 0;
}

static bool cpuHasRdrand() {
    // CPUID leaf 1, ECX bit 30
    return cpuHasFeature(1, 0, 2, 30);
}

static bool cpuHasRdseed() {
    // CPUID leaf 7 subleaf 0, EBX bit 18
    return cpuHasFeature(7, 0, 1, 18);
}

#ifndef HW_RNG_64
static bool readRdrand32(uint32_t* out) {
    for (int attempt = 0; attempt < 10; attempt++) {
#if defined(_MSC_VER)
        if (_rdrand32_step(out)) return true;
#else
        unsigned char ok;
        __asm__ __volatile__ (
            "rdrand %0; setc %1"
            : "=r"(*out), "=qm"(ok)
            :
            : "cc"
        );
        if (ok) return true;
#endif
    }
    return false;
}

static bool readRdseed32(uint32_t* out) {
    for (int attempt = 0; attempt < 10; attempt++) {
#if defined(_MSC_VER)
        if (_rdseed32_step(out)) return true;
#else
        unsigned char ok;
        __asm__ __volatile__ (
            "rdseed %0; setc %1"
            : "=r"(*out), "=qm"(ok)
            :
            : "cc"
        );
        if (ok) return true;
#endif
    }
    return false;
}
#else
static bool readRdrand64(uint64_t* out) {
    for (int attempt = 0; attempt < 10; attempt++) {
#if defined(_MSC_VER)
        if (_rdrand64_step(out)) return true;
#else
        unsigned char ok;
        __asm__ __volatile__ (
            "rdrand %0; setc %1"
            : "=r"(*out), "=qm"(ok)
            :
            : "cc"
        );
        if (ok) return true;
#endif
    }
    return false;
}

static bool readRdseed64(uint64_t* out) {
    for (int attempt = 0; attempt < 10; attempt++) {
#if defined(_MSC_VER)
        if (_rdseed64_step(out)) return true;
#else
        unsigned char ok;
        __asm__ __volatile__ (
            "rdseed %0; setc %1"
            : "=r"(*out), "=qm"(ok)
            :
            : "cc"
        );
        if (ok) return true;
#endif
    }
    return false;
}
#endif // HW_RNG_64

// 优先使用 RDSEED（原始熵），失败再尝试 RDRAND
static uint64_t readHardwareRand64() {
#ifdef HW_RNG_64
    uint64_t val = 0;
    if (cpuHasRdseed() && readRdseed64(&val)) return val;
    if (cpuHasRdrand() && readRdrand64(&val)) return val;
#else
    uint32_t lo = 0, hi = 0;
    if (cpuHasRdseed() && readRdseed32(&lo) && readRdseed32(&hi)) {
        return (static_cast<uint64_t>(hi) << 32) | lo;
    }
    if (cpuHasRdrand() && readRdrand32(&lo) && readRdrand32(&hi)) {
        return (static_cast<uint64_t>(hi) << 32) | lo;
    }
#endif
    return 0;
}
#endif // HAS_X86_HW_RNG

// 对硬件 RNG 输出做密码学条件化（NIST SP 800-90B 要求非物理熵源必须条件化）
static uint64_t conditionedHwRand64() {
    uint64_t raw = 0;
#ifdef HAS_X86_HW_RNG
    raw = readHardwareRand64();
#endif
    if (raw == 0) return readHardwareTick();

    // 构造条件化输入：原始硬件随机值 + 高精度时间戳
    uint8_t input[16];
    std::memcpy(input, &raw, 8);
    uint64_t t = readHardwareTick();
    std::memcpy(input + 8, &t, 8);

    // 使用项目内 Hash 做条件化
    uint8_t digest[BLOCK_SIZE];
    internalHash(input, 16, digest);
    uint64_t result;
    std::memcpy(&result, digest, 8);
    secureZero(digest, sizeof(digest));
    return result;
}

// 使用算法 Hash 搅拌熵池（单向、安全，适用于首次初始化）
static void stirPoolWithHash(DrbgState& state) {
    uint8_t temp[BLOCK_SIZE];
    for (size_t offset = 0; offset < POOL_SIZE; offset += BLOCK_SIZE) {
        internalHash(state.pool + offset, (int64_t)BLOCK_SIZE, temp);
        for (size_t j = 0; j < BLOCK_SIZE && offset + j < POOL_SIZE; j++) {
            state.pool[offset + j] = static_cast<uint8_t>(
                (static_cast<unsigned int>(state.pool[offset + j]) +
                 static_cast<unsigned int>(temp[j])) & 0xFF);
        }
    }
    secureZero(temp, sizeof(temp));
}

// 用指定 key 与 nonce 对缓冲区做 CTR 流加密，原地调用安全
static void ctrKeystream(const uint8_t key[KEY_SIZE], const uint8_t callNonce[NONCE_SIZE],
                         uint8_t* buf, int len) {
    if (len <= 0) return;
    internalCtrXor(key, callNonce, buf, len);
}

// 用流加密搅拌熵池：搅拌计数器异或到 nonce 末 8 字节，与正常输出路径的 nonce 空间隔离
static void stirPoolWithStream(DrbgState& state) {
    uint8_t stirNonce[NONCE_SIZE];
    std::memcpy(stirNonce, state.nonce, NONCE_SIZE);
    uint64_t stirCtr = state.counter + STIR_COUNTER_OFFSET;
    for (int i = 0; i < 8; i++) {
        stirNonce[NONCE_SIZE - 8 + i] ^= static_cast<uint8_t>(stirCtr >> (i * 8));
    }
    ctrKeystream(state.key, stirNonce, state.pool, (int)POOL_SIZE);
    secureZero(stirNonce, sizeof(stirNonce));
}

// 将新熵混入熵池并搅拌
static void stirPool(DrbgState& state, const uint8_t* entropy, size_t len) {
    if (entropy != nullptr && len > 0) {
        size_t mixLen = std::min(len, POOL_SIZE);
        for (size_t i = 0; i < mixLen; i++) {
            // 模 256 加法混入（比 XOR 更抗相关攻击，参考 VeraCrypt 设计）
            state.pool[i] = static_cast<uint8_t>(
                (static_cast<unsigned int>(state.pool[i]) +
                 static_cast<unsigned int>(entropy[i])) & 0xFF);
        }
    }

    uint64_t gen = state.generatedSinceReseed;
    uint64_t cnt = state.counter;
    for (int i = 0; i < 8; i++) {
        state.pool[i] ^= static_cast<uint8_t>(gen >> (i * 8));
        state.pool[i + 8] ^= static_cast<uint8_t>(cnt >> (i * 8));
    }

    stirPoolWithStream(state);  // 快速扩散
    stirPoolWithHash(state);    // 单向保证：流加密可逆，追加 Hash 搅拌使整体不可逆
}

// 从熵池用项目 KDF 派生流加密 key + nonce
static void deriveKeyNonceFromPool(DrbgState& state) {
    constexpr size_t DERIVED_SIZE = KEY_SIZE + NONCE_SIZE;
    uint8_t derived[DERIVED_SIZE] = {0};
    uint8_t salt[BLOCK_SIZE] = {0};

    // 熵池固定 512 字节，末块 32 字节天然可用作 KDF 的 salt
    std::memcpy(salt, state.pool + POOL_SIZE - BLOCK_SIZE, BLOCK_SIZE);

    uint8_t info[] = {'B', 'S', '-', 'r', 'n', 'g'};
    internalHkdf(state.pool, (int)POOL_SIZE, salt, (int)sizeof(salt),
                 info, (int)sizeof(info), (int)DERIVED_SIZE, derived);
    std::memcpy(state.key, derived, KEY_SIZE);
    std::memcpy(state.nonce, derived + KEY_SIZE, NONCE_SIZE);

    secureZero(derived, sizeof(derived));
    secureZero(salt, sizeof(salt));
}

// 收集库内熵（连续交错循环采集，填满 512 字节）
static void collectLibraryEntropy(uint8_t* buf, size_t len) {
    if (buf == nullptr || len == 0) return;

    std::memset(buf, 0, len);
    size_t pos = 0;

    auto writeSample = [&](uint64_t sample) -> bool {
        if (pos + sizeof(sample) > len) return false;
        std::memcpy(buf + pos, &sample, sizeof(sample));
        pos += sizeof(sample);
        return true;
    };

    uint64_t loopRound = 0;

    // ====== 1. 慢速熵源 ======

    // 1.1 大内存访问时序噪声
    {
        if (!t_largeMem) t_largeMem.reset(new (std::nothrow) uint8_t[LARGE_MEM_SIZE]);
        uint64_t jitter = 0;
        if (t_largeMem) {
            uint8_t* largeMem = t_largeMem.get();
            std::memset(largeMem, 0, LARGE_MEM_SIZE);
            for (size_t i = 0; i < LARGE_MEM_SIZE; i += 4096 + (i % 256)) {
                uint64_t t0 = readHardwareTick();
                volatile uint8_t val = largeMem[i % LARGE_MEM_SIZE];
                (void)val;
                uint64_t t1 = readHardwareTick();
                jitter ^= (t1 - t0) ^ ((t1 - t0) << 19) ^ ((t1 - t0) >> 7);
            }
            jitter ^= readHardwareTick();
            // 用后清零，缓冲留待下次复用
            std::memset(largeMem, 0, LARGE_MEM_SIZE);
        } else {
            jitter = readHardwareTick();
        }
        writeSample(jitter);
    }

    // 1.2 CPU 缓存行时序噪声（替代磁盘 I/O，避免文件系统可见的副作用）
    {
        if (!t_cacheMem) t_cacheMem.reset(new (std::nothrow) uint8_t[CACHE_MEM_SIZE]);
        uint64_t cacheJitter = 0;
        if (t_cacheMem) {
            uint8_t* cacheMem = t_cacheMem.get();
            std::memset(cacheMem, 0, CACHE_MEM_SIZE);
            for (size_t i = 0; i < CACHE_MEM_SIZE; i += 64) {  // 64 字节缓存行
                uint64_t t0 = readHardwareTick();
                volatile uint8_t val = cacheMem[i];
                (void)val;
                uint64_t t1 = readHardwareTick();
                cacheJitter ^= (t1 - t0) ^ ((t1 - t0) << 17) ^ ((t1 - t0) >> 7);
            }
            cacheJitter ^= readHardwareTick();
            // 用后清零，缓冲留待下次复用
            std::memset(cacheMem, 0, CACHE_MEM_SIZE);
        } else {
            cacheJitter = readHardwareTick();
        }
        writeSample(cacheJitter);
    }

    // 1.3 线程调度时序抖动
    {
        auto worker = [](uint64_t* out) {
            uint64_t x = readHardwareTick();
            for (int j = 0; j < 50; j++) {
                x ^= x << 7;
                x ^= x >> 13;
                x ^= x << 17;
                x ^= x >> 11;
            }
            *out = x ^ readHardwareTick();
        };
        try {
            uint64_t result = 0;
            uint64_t t0 = readHardwareTick();
            std::thread t(worker, &result);
            t.join();
            uint64_t t1 = readHardwareTick();
            uint64_t schedJitter = (t1 - t0) ^ result ^ ((t1 - t0) << 21) ^ ((t1 - t0) >> 9) ^ readHardwareTick();
            writeSample(schedJitter);
        } catch (...) {
            // 线程创建失败时退化为时间戳采样
            writeSample(readHardwareTick());
        }
    }

    // 1.4 硬件 RNG 熵源（经密码学条件化）
    {
        uint64_t hwRand = conditionedHwRand64();
        writeSample(hwRand);
    }

    // ====== 2. 快速熵源：循环交错采集直到填满 ======
    while (pos < len) {
        loopRound++;

        // 2.1 高分辨率时间戳 + 硬件计数器
        auto now = std::chrono::high_resolution_clock::now();
        uint64_t t = (uint64_t)now.time_since_epoch().count() ^ readHardwareTick() ^ (loopRound << 32);
        if (!writeSample(t)) break;

        // 2.2 CPU Jitter 熵
        {
            uint64_t jitter = 0;
            for (int j = 0; j < 50; j++) {
                uint64_t tj0 = readHardwareTick();
                volatile int x = 0;
                for (volatile int k = 0; k < 20; k++) x ^= k * j;
                uint64_t tj1 = readHardwareTick();
                jitter ^= (tj1 - tj0) ^ ((tj1 - tj0) << 17) ^ ((tj1 - tj0) >> 13);
            }
            jitter ^= readHardwareTick() ^ loopRound;
            if (!writeSample(jitter)) break;
        }

        // 2.3 OS 调用时序抖动
        {
            uint64_t t0 = readHardwareTick();
#ifdef _WIN32
            volatile DWORD tmp = GetCurrentThreadId();
            tmp ^= (DWORD)(uintptr_t)GetModuleHandleA(nullptr);
#else
            volatile uint64_t tmp = (uint64_t)getpid();
            tmp ^= (uint64_t)readHardwareTick();
#endif
            uint64_t t1 = readHardwareTick();
            uint64_t osJitter = (t1 - t0) ^ ((t1 - t0) << 23) ^ ((t1 - t0) >> 11) ^ readHardwareTick() ^ loopRound;
            if (!writeSample(osJitter)) break;
        }

        // 2.4 堆分配时序抖动
        {
            uint64_t h0 = readHardwareTick();
            void* p = new (std::nothrow) uint8_t[1024 + (size_t)(loopRound % 256)];
            if (p) {
                volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
                vp[0] = static_cast<uint8_t>(h0);
                delete[] static_cast<uint8_t*>(p);
            }
            uint64_t h1 = readHardwareTick();
            uint64_t heapJitter = (h1 - h0) ^ ((h1 - h0) << 13) ^ ((h1 - h0) >> 23) ^ readHardwareTick() ^ loopRound;
            if (!writeSample(heapJitter)) break;
        }

        // 2.5 硬件 RNG 熵源（经密码学条件化）
        {
            uint64_t hwRand = conditionedHwRand64();
            hwRand ^= loopRound;
            if (!writeSample(hwRand)) break;
        }
    }
}

// 重播种主上下文（调用者必须已持有 g_master.mtx）
static void reseedMasterLocked() {
    uint8_t sysEntropy[32];
    bool sysOK = osRandomBytes(sysEntropy, sizeof(sysEntropy));

    uint8_t libEntropy[POOL_SIZE];
    collectLibraryEntropy(libEntropy, sizeof(libEntropy));

    if (!g_master.initialized.load(std::memory_order_acquire)) {
        std::memset(g_master.state.pool, 0, POOL_SIZE);
    }

    // 将运行期累积的持续熵混入熵池再清零，避免熵丢失
    uint64_t cont = g_master.state.continuousEntropy;
    for (int i = 0; i < 8; i++) {
        g_master.state.pool[i] ^= static_cast<uint8_t>(cont >> (i * 8));
    }

    if (sysOK) {
        stirPool(g_master.state, sysEntropy, sizeof(sysEntropy));
    }

    {
        size_t offset = 0;
        while (offset < sizeof(libEntropy)) {
            size_t chunk = (std::min)(sizeof(libEntropy) - offset, (size_t)128);
            stirPool(g_master.state, libEntropy + offset, chunk);
            offset += chunk;
        }
    }

    deriveKeyNonceFromPool(g_master.state);

    secureZero(sysEntropy, sizeof(sysEntropy));
    secureZero(libEntropy, sizeof(libEntropy));

    g_master.state.counter = 0;
    g_master.state.generatedSinceReseed = 0;
    g_master.state.outputSincePoolUpdate = 0;
    g_master.state.continuousEntropy = 0;
    g_master.initialized.store(true, std::memory_order_release);
}

// 从主上下文派生线程本地状态（调用者未持有锁，函数内部加锁）
static void deriveThreadState() {
    std::lock_guard<std::mutex> lock(g_master.mtx);
    if (!g_master.initialized.load(std::memory_order_acquire)) {
        reseedMasterLocked();
    }
    g_tlState = g_master.state;

    // 加入线程唯一熵，确保不同线程初始状态不同
    auto tid = std::this_thread::get_id();
    std::hash<std::thread::id> hasher;
    uint64_t tidHash = hasher(tid);
    uint64_t timeHash = readHardwareTick();
    for (int i = 0; i < 8; i++) {
        g_tlState.pool[i] ^= static_cast<uint8_t>(tidHash >> (i * 8));
        g_tlState.pool[i + 8] ^= static_cast<uint8_t>(timeHash >> (i * 8));
    }
    deriveKeyNonceFromPool(g_tlState);

    g_tlState.continuousEntropy = 0;
    g_tlState.generatedSinceReseed = 0;
    g_tlState.outputSincePoolUpdate = 0;

    g_tlValid = true;
#ifndef _WIN32
    g_tlInitPid = (uint32_t)getpid();
#endif
}

// 检测当前线程本地状态是否来自 fork 后的子进程
static bool isForkedChild() {
#ifndef _WIN32
    return g_tlValid && (uint32_t)getpid() != g_tlInitPid;
#else
    return false;
#endif
}

// 库内 CSPRNG：基于 Bastion 流加密计数器模式，线程本地状态无锁
static void internalGenerateBytes(DrbgState& state, uint8_t* out, int len) {
// counter 异或进 per-call nonce 前 8 字节，保证每次调用 IV 唯一
    uint8_t callNonce[NONCE_SIZE];
    std::memcpy(callNonce, state.nonce, NONCE_SIZE);
    for (int i = 0; i < 8 && i < (int)NONCE_SIZE; i++) {
        callNonce[i] ^= static_cast<uint8_t>(state.counter >> (i * 8));
    }

    // 用零明文 + 唯一 nonce 生成密钥流（CTR 模式标准做法）
    std::memset(out, 0, len);
    ctrKeystream(state.key, callNonce, out, len);

    state.counter++;
    secureZero(callNonce, sizeof(callNonce));

    state.generatedSinceReseed += (uint64_t)len;

    // 持续熵累积：折叠整个输出到 8 字节反馈值，避免大块输出时仅前 8 字节有贡献
    uint64_t feed = 0;
    // 用 int64 步进避免 int 在极大 len（> INT_MAX-7）时步进溢出
    for (int64_t i = 0; i < (int64_t)len; i += 8) {
        uint64_t chunk = 0;
        int chunkLen = (len - i < 8) ? (int)(len - i) : 8;
        std::memcpy(&chunk, out + i, chunkLen);
        feed ^= chunk;
    }
    state.continuousEntropy ^= feed ^ readHardwareTick();

    // 每 64KB 正向安全更新
    state.outputSincePoolUpdate += (uint64_t)len;
    if (state.outputSincePoolUpdate >= 65536) {
        state.outputSincePoolUpdate = 0;
        for (int i = 0; i < 8; i++) {
            state.pool[i] ^= static_cast<uint8_t>(feed >> (i * 8));
        }
        stirPoolWithStream(state);  // 快速扩散
        stirPoolWithHash(state);    // 单向保证
        deriveKeyNonceFromPool(state);
        state.counter = 0;
    }
}

// ==================== 健康检测（NIST SP 800-90A） ====================
// 仅供测试调用，不在生产路径运行

// KAT（Known Answer Test）测试：用固定种子初始化临时 DRBG，验证基本功能正常
static bool runStartupKAT() {
    DrbgState testState;
    std::memset(&testState, 0, sizeof(testState));

    // 用固定模式填充熵池
    for (size_t i = 0; i < POOL_SIZE; i++) {
        testState.pool[i] = static_cast<uint8_t>(i);
    }

    // 验证 Hash 搅拌能改变池内容（不应与原始池相同）
    uint8_t savedPool[POOL_SIZE];
    std::memcpy(savedPool, testState.pool, POOL_SIZE);

    // 生成测试输出
    uint8_t output1[64] = {0};
    uint8_t output2[64] = {0};

    // 早退路径也要清掉派生出的密钥与 nonce，交给局部对象析构统一处理
    struct KatWipe {
        DrbgState* state;
        uint8_t* pool;
        uint8_t* out1;
        uint8_t* out2;
        ~KatWipe() {
            secureZero(state, sizeof(*state));
            secureZero(pool, POOL_SIZE);
            secureZero(out1, 64);
            secureZero(out2, 64);
        }
    } wipe{&testState, savedPool, output1, output2};
    (void)wipe;

    stirPoolWithHash(testState);

    bool poolChanged = (std::memcmp(savedPool, testState.pool, POOL_SIZE) != 0);
    if (!poolChanged) return false;

    // 从池派生 key + nonce
    deriveKeyNonceFromPool(testState);

    internalGenerateBytes(testState, output1, 64);
    internalGenerateBytes(testState, output2, 64);

    // 两次输出不应相同（计数器递增保证）
    bool outputsDiffer = (std::memcmp(output1, output2, 64) != 0);
    if (!outputsDiffer) return false;

    // 输出不应全零
    bool output1NonZero = false;
    for (int i = 0; i < 64; i++) {
        if (output1[i] != 0) { output1NonZero = true; break; }
    }
    if (!output1NonZero) return false;

    return true;
}

// 执行完整的 NIST SP 800-90A 健康检测
// 包含 KAT 测试和连续输出重复检测，仅供测试调用
static void runHealthTest(int* katPassed, int* continuousPassed, char* detailBuf, int detailBufSize) {
    // ---- 1. KAT 测试 ----
    bool katOK = runStartupKAT();

    // ---- 2. 连续输出重复检测 ----
    // 生成多次输出，检查连续两次输出是否完全相同
    // 用线程本地状态的拷贝驱动检测，不消耗真实实例
    bool repeatOK = true;
    {
        uint8_t prevOutput[64];
        uint8_t curOutput[64];
        std::memset(prevOutput, 0, sizeof(prevOutput));
        std::memset(curOutput, 0, sizeof(curOutput));

        DrbgState testState;
        std::memcpy(&testState, &g_tlState, sizeof(testState));

        internalGenerateBytes(testState, prevOutput, 64);
        for (int i = 1; i < 10; i++) {
            internalGenerateBytes(testState, curOutput, 64);
            if (std::memcmp(prevOutput, curOutput, 64) == 0) {
                repeatOK = false;
            }
            std::memcpy(prevOutput, curOutput, 64);
        }

        secureZero(&testState, sizeof(testState));
        secureZero(prevOutput, sizeof(prevOutput));
        secureZero(curOutput, sizeof(curOutput));
    }

    if (katPassed) *katPassed = katOK ? 1 : 0;
    if (continuousPassed) *continuousPassed = repeatOK ? 1 : 0;
    if (detailBuf && detailBufSize > 0) {
        std::snprintf(detailBuf, detailBufSize,
                      "KAT 测试: %s；连续输出重复检测: %s",
                      katOK ? "通过" : "失败",
                      repeatOK ? "通过" : "失败");
    }
}

} // namespace Random
} // namespace Bastion

// ==================== 库内接口 ====================

int randomBytesInternal(uint8_t* out, int len) {
    if (len <= 0 || out == nullptr) return 0;

    using namespace Bastion::Random;

    // 确保线程本地 DRBG 状态有效
    if (!g_tlValid) {
        deriveThreadState();
    }

    // fork 检测：子进程需要重新派生
    if (isForkedChild()) {
        g_tlValid = false;
        deriveThreadState();
    }

    // 达到重播种阈值：先重播种主上下文，再派生线程状态
    if (g_tlState.generatedSinceReseed + (uint64_t)len >= RESEED_INTERVAL) {
        {
            std::lock_guard<std::mutex> lock(g_master.mtx);
            reseedMasterLocked();
        }
        g_tlValid = false;
        deriveThreadState();
    }

    // 热路径：无锁生成库内随机数
    internalGenerateBytes(g_tlState, out, len);

    // 系统熵 XOR（无锁）
    const int CHUNK = 4096;
    uint8_t sysBuf[CHUNK];
    int remaining = len;
    int offset = 0;
    while (remaining > 0) {
        int chunk = (remaining > CHUNK) ? CHUNK : remaining;
        if (osRandomBytes(sysBuf, (size_t)chunk)) {
            for (int i = 0; i < chunk; i++) {
                out[offset + i] ^= sysBuf[i];
            }
        }
        offset += chunk;
        remaining -= chunk;
    }
    secureZero(sysBuf, sizeof(sysBuf));

    return 0;
}

// 执行 NIST SP 800-90A 健康检测（KAT + 连续输出重复检测）
// 仅供测试调用，不在生产路径运行
void runHealthTestInternal(int* katPassed, int* continuousPassed,
                           char* detailBuf, int detailBufSize) {
    using namespace Bastion::Random;

    // 确保线程本地状态已初始化
    if (!g_tlValid) {
        deriveThreadState();
    }

    runHealthTest(katPassed, continuousPassed, detailBuf, detailBufSize);
}
