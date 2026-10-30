#pragma once

#include <cstdint>
#include <cstddef>

// DLL 导出宏，编译库时定义 BASTIONLIB_EXPORTS 才导出符号
#if defined(_WIN32) || defined(_WIN64)
    #ifdef BASTIONLIB_EXPORTS
        #define BASTION_API __declspec(dllexport)
    #else
        #define BASTION_API __declspec(dllimport)
    #endif
#else
    #define BASTION_API
#endif

// 算法固定尺寸，多语言实现保持一致，改一处要三端一起改
namespace Bastion {
    constexpr size_t BLOCK_SIZE = 32;   // 分组大小，256 位
    constexpr size_t KEY_SIZE = 32;     // 密钥固定 32 字节
    constexpr size_t NONCE_SIZE = 24;   // nonce，CTR/AEAD 都用这个，192 位
    constexpr size_t TAG_SIZE = 16;     // AEAD 认证标签，128 位
    constexpr int ROUNDS = 16;          // 默认轮数，别随便动
}

#ifdef __cplusplus
extern "C" {
#endif

// 统一对外接口
// 一次请求描述算法、参数、数据来源和去处；内存还是回调由库内部自己选执行方式

// 读回调：buf 至少 len 字节，返回实际读到的字节数，0 表示没有更多数据，负数表示出错
typedef int64_t (*BastionReadFn)(void* ctx, uint8_t* buf, int64_t len);
// 写回调：返回实际写入的字节数，必须等于 len 才算成功
typedef int64_t (*BastionWriteFn)(void* ctx, const uint8_t* buf, int64_t len);

// 输入来源：mem 非空走内存，否则走 read 回调
typedef struct BastionSource {
    const uint8_t* mem;
    int64_t memLen;
    BastionReadFn read;
    void* readCtx;
} BastionSource;

// 输出目标：mem 非空走内存，否则走 write 回调
typedef struct BastionSink {
    uint8_t* mem;
    int64_t memCap;
    BastionWriteFn write;
    void* writeCtx;
    int64_t* outLen;      // 实际写出的字节数，可为空
} BastionSink;

// 算法
enum BastionAlg {
    BASTION_ALG_BLOCK = 1,
    BASTION_ALG_CTR,
    BASTION_ALG_CBC,
    BASTION_ALG_XTS,
    BASTION_ALG_AEAD,
    BASTION_ALG_HASH,
    BASTION_ALG_XOF,
    BASTION_ALG_MAC,
    BASTION_ALG_KDF,
    BASTION_ALG_RANDOM
};

// 操作或子模式，按 alg 取用
enum BastionMode {
    BASTION_MODE_DEFAULT = 0,
    BASTION_MODE_ENCRYPT = 1,       // BLOCK/CBC/XTS
    BASTION_MODE_DECRYPT = 2,       // BLOCK/CBC/XTS
    BASTION_MODE_SEAL = 3,          // AEAD
    BASTION_MODE_OPEN = 4,          // AEAD
    BASTION_MODE_HKDF = 1,          // KDF
    BASTION_MODE_PBKDF2 = 2,        // KDF
    BASTION_MODE_DERIVE = 3,        // KDF
    BASTION_MODE_RANDOM_BYTES = 1,  // RANDOM
    BASTION_MODE_RANDOM_NONCE = 2,  // RANDOM
    BASTION_MODE_RANDOM_HEALTH = 3  // RANDOM
};

// 返回码
enum BastionCode {
    BASTION_OK = 0,
    BASTION_AUTH_FAIL = 1,     // AEAD 标签不匹配
    BASTION_E_ARG = -1,        // 参数不合法
    BASTION_E_IO = -2,         // 读写出错
    BASTION_E_BUFFER = -3,     // 输出容量不足
    BASTION_E_RANGE = -4,      // 长度或偏移越界
    BASTION_E_STATE = -5,      // 调用顺序不对
    BASTION_E_UNSUPPORTED = -6,// 当前算法不支持该用法
    BASTION_E_DATA = -7        // 数据本身不合法，比如填充错误或长度不对
};

typedef struct BastionResult {
    int32_t code;
    int32_t reserved;
    int64_t processed;   // 已处理的输入字节数，AEAD 解密是明文长度
} BastionResult;

// 一次请求的全部参数
typedef struct BastionRequest {
    uint32_t structSize;      // 填 sizeof(BastionRequest)
    int32_t alg;
    int32_t mode;

    const uint8_t* key;  int32_t keyLen;
    const uint8_t* key2; int32_t key2Len;    // XTS 第二个密钥
    const uint8_t* iv;   int32_t ivLen;      // CBC 32 字节，CTR/AEAD 24 字节
    const uint8_t* ad;   int32_t adLen;      // AEAD 附加数据
    const uint8_t* tag;  int32_t tagLen;     // AEAD 解密时单独传入的标签
    const uint8_t* info; int32_t infoLen;    // HKDF info 或 DeriveKey 的 context
    const uint8_t* salt; int32_t saltLen;    // HKDF salt 或 PBKDF2 salt

    int32_t iterations;      // PBKDF2 迭代次数
    int64_t outLen;          // XOF/KDF 要求的输出长度
    uint64_t sector;         // XTS 起始扇区号
    uint32_t sectorSize;     // XTS 扇区大小，0 表示按整段处理
    int64_t offset;          // CTR/AEAD 的字节偏移，XOF 的输出偏移

    BastionSource src;
    BastionSink dst;

    uint8_t* outTag;         // AEAD 加密同时输出标签，空表示把标签追加到 dst
    int32_t outTagLen;
} BastionRequest;

// 执行一次完整请求，内部按数据量和数据来源决定一次性还是分块
BASTION_API BastionResult Bastion_Execute(const BastionRequest* req);

// 增量调用，用于网络分片或断点续传
// 支持的算法：CTR、CBC、XTS、AEAD、HASH、XOF、MAC
typedef struct BastionCtx BastionCtx;

// 创建上下文，成功返回 0 并把 ctx 指向新对象；失败返回错误码且 ctx 为空
BASTION_API int32_t Bastion_Begin(const BastionRequest* req, BastionCtx** ctx);
// 喂入一段输入，source 可以是内存也可以是回调
BASTION_API BastionResult Bastion_Update(BastionCtx* ctx, const BastionSource* src);
// 收尾并写出结果，processed 是最终输出字节数
BASTION_API BastionResult Bastion_Finish(BastionCtx* ctx);
// 释放上下文，可以传空指针
BASTION_API void Bastion_Free(BastionCtx* ctx);

#ifdef __cplusplus
}
#endif
