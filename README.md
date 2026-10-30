![Version](https://img.shields.io/badge/作者-风之暇想-blue.svg)   ![Languages](https://img.shields.io/badge/Languages-C++%20|%20Go%20|%20JavaScript%20|%20Rust-orange.svg)

![app.ico](app.ico)

**Bastion 棱堡**，一款高性能的自研对称加密算法库，提供 CTR 流加密、CBC、XTS、AEAD 认证加密、HASH、HMAC、HKDF、PBKDF2 模式。

---

### 概述

Bastion 棱堡是基于 SPN（代换-置换网络）结构设计的 256 位分组密码算法库，融合 ARX（Add-Rotate-XOR）扩散组件与非循环仿射变换 S 盒；加密库提供分组密码（16 轮，支持 CTR/CBC/XTS 模式）、AEAD 认证加密（Encrypt-then-MAC）、HASH、HMAC、HKDF 密钥派生、PBKDF2 密钥派生、DeriveKey 密钥派生的密码学功能。
### 特性

- **多种加密模式**：支持CTR 流加密、CBC（PKCS#7 填充）、XTS（磁盘加密，含密文窃取）、AEAD 认证加密
- **高性能设计**：批量处理（4 块批量）、多核并行（64KB 以上启用，最多 8 worker）、SIMD 硬件加速（SSE2/AVX2，哈希 8 链与 AES-NI 无查表 S 盒）
- **跨平台支持**：提供 C++、Go、JavaScript、Rust 四种语言代码
- **丰富原语**：除分组密码外还提供哈希、HMAC、HKDF、PBKDF2、DeriveKey、XOF 可扩展输出

### 算法规范

[算法规范文档](SPECIFICATION.md)

---

## 库调用说明

### C++ 版本

**使用示例：**

```cpp
#include "BastionLib/Bastion.h"
#include <cstring>
#include <vector>

// 统一入口：先填 BastionRequest，再调用 Bastion_Execute
// structSize 必填，其余字段按算法取用；没用到的最好清零
static BastionRequest makeRequest(int32_t alg, int32_t mode) {
    BastionRequest r;
    std::memset(&r, 0, sizeof(r));
    r.structSize = sizeof(BastionRequest);
    r.alg = alg;
    r.mode = mode;
    return r;
}

int main() {
    // 准备密钥和 Nonce（用库内置密码学安全随机源生成）
    uint8_t key[32];
    BastionRequest rq = makeRequest(BASTION_ALG_RANDOM, BASTION_MODE_RANDOM_BYTES);
    rq.outLen = sizeof(key);
    rq.dst.mem = key;
    rq.dst.memCap = sizeof(key);
    Bastion_Execute(&rq);

    uint8_t nonce[Bastion::NONCE_SIZE]; // 24 字节
    rq = makeRequest(BASTION_ALG_RANDOM, BASTION_MODE_RANDOM_NONCE);
    rq.dst.mem = nonce;
    rq.dst.memCap = sizeof(nonce);
    Bastion_Execute(&rq);

    // ===== 1. 分组密码 - 单块加密/解密 =====
    uint8_t blockPlain[32] = { /* 32 字节明文块 */ };
    uint8_t blockCipher[32];
    rq = makeRequest(BASTION_ALG_BLOCK, BASTION_MODE_ENCRYPT);
    rq.key = key; rq.keyLen = 32;
    rq.src.mem = blockPlain; rq.src.memLen = 32;
    rq.dst.mem = blockCipher; rq.dst.memCap = 32;
    Bastion_Execute(&rq);

    uint8_t blockDecrypted[32];
    rq.mode = BASTION_MODE_DECRYPT;
    rq.src.mem = blockCipher;
    rq.dst.mem = blockDecrypted;
    Bastion_Execute(&rq);

    // ===== 2. CTR 流加密（加解密同一操作） =====
    std::vector<uint8_t> data = {'H', 'e', 'l', 'l', 'o'};
    std::vector<uint8_t> ctrOut(data.size());
    rq = makeRequest(BASTION_ALG_CTR, BASTION_MODE_DEFAULT);
    rq.key = key; rq.keyLen = 32;
    rq.iv = nonce; rq.ivLen = 24;
    rq.src.mem = data.data(); rq.src.memLen = data.size();
    rq.dst.mem = ctrOut.data(); rq.dst.memCap = ctrOut.size();
    Bastion_Execute(&rq);
    // ctrOut 为密文，再调用一次即还原明文
    rq.src.mem = ctrOut.data();
    rq.dst.mem = data.data();
    Bastion_Execute(&rq);

    // ===== 3. CBC 模式（PKCS#7 填充） =====
    uint8_t iv[32];
    rq = makeRequest(BASTION_ALG_RANDOM, BASTION_MODE_RANDOM_BYTES);
    rq.outLen = sizeof(iv);
    rq.dst.mem = iv; rq.dst.memCap = sizeof(iv);
    Bastion_Execute(&rq);

    std::vector<uint8_t> cbcOut(data.size() + 32);
    int64_t cbcOutLen = 0;
    rq = makeRequest(BASTION_ALG_CBC, BASTION_MODE_ENCRYPT);
    rq.key = key; rq.keyLen = 32;
    rq.iv = iv; rq.ivLen = 32;
    rq.src.mem = data.data(); rq.src.memLen = data.size();
    rq.dst.mem = cbcOut.data(); rq.dst.memCap = cbcOut.size();
    rq.dst.outLen = &cbcOutLen;
    Bastion_Execute(&rq);

    std::vector<uint8_t> cbcPlain(cbcOutLen);
    int64_t cbcPlainLen = 0;
    rq.mode = BASTION_MODE_DECRYPT;
    rq.src.mem = cbcOut.data(); rq.src.memLen = cbcOutLen;
    rq.dst.mem = cbcPlain.data(); rq.dst.memCap = cbcPlain.size();
    rq.dst.outLen = &cbcPlainLen;
    Bastion_Execute(&rq);

    // ===== 4. XTS 模式（磁盘加密，支持密文窃取，数据至少一个完整块 32 字节） =====
    uint8_t key2[32];
    rq = makeRequest(BASTION_ALG_RANDOM, BASTION_MODE_RANDOM_BYTES);
    rq.outLen = sizeof(key2);
    rq.dst.mem = key2; rq.dst.memCap = sizeof(key2);
    Bastion_Execute(&rq);

    std::vector<uint8_t> sectorData(64);   // 模拟一个 64 字节扇区
    std::vector<uint8_t> xtsCipher(sectorData.size());
    rq = makeRequest(BASTION_ALG_XTS, BASTION_MODE_ENCRYPT);
    rq.key = key; rq.keyLen = 32;
    rq.key2 = key2; rq.key2Len = 32;
    rq.sector = 0;
    rq.src.mem = sectorData.data(); rq.src.memLen = sectorData.size();
    rq.dst.mem = xtsCipher.data(); rq.dst.memCap = xtsCipher.size();
    if (Bastion_Execute(&rq).code != 0) return 1;

    std::vector<uint8_t> xtsPlain(sectorData.size());
    rq.mode = BASTION_MODE_DECRYPT;
    rq.src.mem = xtsCipher.data();
    rq.dst.mem = xtsPlain.data();
    if (Bastion_Execute(&rq).code != 0) return 1;

    // ===== 5. AEAD 认证加密（默认输出 ciphertext || tag） =====
    const uint8_t ad[] = "additional-data";
    std::vector<uint8_t> aeadOut(data.size() + Bastion::TAG_SIZE);
    rq = makeRequest(BASTION_ALG_AEAD, BASTION_MODE_SEAL);
    rq.key = key; rq.keyLen = 32;
    rq.iv = nonce; rq.ivLen = 24;
    rq.ad = ad; rq.adLen = sizeof(ad) - 1;
    rq.src.mem = data.data(); rq.src.memLen = data.size();
    rq.dst.mem = aeadOut.data(); rq.dst.memCap = aeadOut.size();
    Bastion_Execute(&rq);

    std::vector<uint8_t> aeadPlain(data.size());
    rq.mode = BASTION_MODE_OPEN;
    rq.src.mem = aeadOut.data(); rq.src.memLen = aeadOut.size();
    rq.dst.mem = aeadPlain.data(); rq.dst.memCap = aeadPlain.size();
    if (Bastion_Execute(&rq).code != 0) return 1;   // 1 表示标签不匹配

    // ===== 6. HASH =====
    const char* message = "Hello, Bastion!";
    uint8_t hash[32];
    rq = makeRequest(BASTION_ALG_HASH, BASTION_MODE_DEFAULT);
    rq.src.mem = (const uint8_t*)message; rq.src.memLen = strlen(message);
    rq.dst.mem = hash; rq.dst.memCap = sizeof(hash);
    Bastion_Execute(&rq);

    // ===== 7. XOF 可扩展输出 =====
    uint8_t xofOut[64];                       // 输出长度自定
    rq = makeRequest(BASTION_ALG_XOF, BASTION_MODE_DEFAULT);
    rq.src.mem = (const uint8_t*)message; rq.src.memLen = strlen(message);
    rq.outLen = sizeof(xofOut);
    rq.offset = 0;                            // 可选：从输出流的指定偏移开始取
    rq.dst.mem = xofOut; rq.dst.memCap = sizeof(xofOut);
    Bastion_Execute(&rq);

    // ===== 8. HMAC =====
    uint8_t hmacKey[] = "secret-key";
    uint8_t hmacOut[32];
    rq = makeRequest(BASTION_ALG_MAC, BASTION_MODE_DEFAULT);
    rq.key = hmacKey; rq.keyLen = sizeof(hmacKey) - 1;
    rq.src.mem = (const uint8_t*)message; rq.src.memLen = strlen(message);
    rq.dst.mem = hmacOut; rq.dst.memCap = sizeof(hmacOut);
    Bastion_Execute(&rq);

    // ===== 8. HKDF 密钥派生 =====
    uint8_t salt[32] = { /* 盐值 */ };
    uint8_t info[] = "my-app";
    uint8_t derivedKey[32];
    rq = makeRequest(BASTION_ALG_KDF, BASTION_MODE_HKDF);
    rq.key = key; rq.keyLen = 32;
    rq.salt = salt; rq.saltLen = sizeof(salt);
    rq.info = info; rq.infoLen = sizeof(info) - 1;
    rq.outLen = sizeof(derivedKey);
    rq.dst.mem = derivedKey; rq.dst.memCap = sizeof(derivedKey);
    Bastion_Execute(&rq);

    // ===== 9. PBKDF2 密钥派生 =====
    const char* password = "user-password";
    uint8_t pbkdf2Salt[] = "random-salt";
    uint8_t keyFromPassword[32];
    rq = makeRequest(BASTION_ALG_KDF, BASTION_MODE_PBKDF2);
    rq.key = (const uint8_t*)password; rq.keyLen = strlen(password);
    rq.salt = pbkdf2Salt; rq.saltLen = sizeof(pbkdf2Salt) - 1;
    rq.iterations = 10000;
    rq.outLen = sizeof(keyFromPassword);
    rq.dst.mem = keyFromPassword; rq.dst.memCap = sizeof(keyFromPassword);
    Bastion_Execute(&rq);

    // ===== 9. DeriveKey 密钥派生（context + 密钥材料） =====
    uint8_t material[] = "key-material";
    uint8_t deriveOut[32];
    rq = makeRequest(BASTION_ALG_KDF, BASTION_MODE_DERIVE);
    rq.info = "my-app-context"; rq.infoLen = strlen("my-app-context");
    rq.src.mem = material; rq.src.memLen = sizeof(material) - 1;
    rq.outLen = sizeof(deriveOut);
    rq.dst.mem = deriveOut; rq.dst.memCap = sizeof(deriveOut);
    Bastion_Execute(&rq);

    // ===== 10. 增量调用（网络分片、断点续传） =====
    uint8_t digest[32];
    rq = makeRequest(BASTION_ALG_HASH, BASTION_MODE_DEFAULT);
    rq.dst.mem = digest; rq.dst.memCap = sizeof(digest);
    BastionCtx* ctx = nullptr;
    if (Bastion_Begin(&rq, &ctx) == 0) {
        BastionSource part;
        std::memset(&part, 0, sizeof(part));
        part.mem = data.data();
        part.memLen = data.size();
        Bastion_Update(ctx, &part);
        Bastion_Finish(ctx);
        Bastion_Free(ctx);
    }

    // ===== 11. 随机源健康自检（KAT 已知答案测试 + 连续输出检测） =====
    char healthDetail[256];
    rq = makeRequest(BASTION_ALG_RANDOM, BASTION_MODE_RANDOM_HEALTH);
    rq.dst.mem = (uint8_t*)healthDetail; rq.dst.memCap = sizeof(healthDetail);
    BastionResult hr = Bastion_Execute(&rq);
    // hr.processed 最低位为 KAT 结果，次低位为连续输出检测结果；dst 收到细节文本
    bool healthOK = (hr.code == 0) && (hr.processed & 3) == 3;

    return 0;
}
```

---

### Go 版本

[https://pkg.go.dev/github.com/fzxx/Bastion/GO/bastion](https://pkg.go.dev/github.com/fzxx/Bastion/GO/bastion)

**使用示例：**

```go
package main

import (
    "fmt"

    bastion "bastion/bastion"
)

func main() {
    // 所有算法都走同一个 Execute，参数放进 Request
    key := make([]byte, 32)
    res := bastion.Execute(&bastion.Request{
        Alg: bastion.AlgRandom, Mode: bastion.ModeRandomBytes,
        OutLen: 32, Dst: bastion.Sink{Mem: key},
    })
    if res.Code != bastion.CodeOK {
        panic("生成密钥失败")
    }

    nonce := make([]byte, 24)
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgRandom, Mode: bastion.ModeRandomNonce,
        Dst: bastion.Sink{Mem: nonce},
    })

    // ===== CTR 流加密（加解密同一操作） =====
    plaintext := []byte("Secret message")
    ciphertext := make([]byte, len(plaintext))
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgCTR, Mode: bastion.ModeDefault,
        Key: key, IV: nonce,
        Src: bastion.Source{Mem: plaintext},
        Dst: bastion.Sink{Mem: ciphertext},
    })

    decrypted := make([]byte, len(plaintext))
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgCTR, Mode: bastion.ModeDefault,
        Key: key, IV: nonce,
        Src: bastion.Source{Mem: ciphertext},
        Dst: bastion.Sink{Mem: decrypted},
    })
    fmt.Printf("Decrypted: %s\n", decrypted)

    // ===== AEAD 认证加密 =====
    aad := []byte("context info")
    sealed := make([]byte, len(plaintext)+16)
    var sealedLen int64
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgAEAD, Mode: bastion.ModeSeal,
        Key: key, IV: nonce, AD: aad,
        Src: bastion.Source{Mem: plaintext},
        Dst: bastion.Sink{Mem: sealed, OutLen: &sealedLen},
    })

    opened := make([]byte, len(plaintext))
    var openedLen int64
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgAEAD, Mode: bastion.ModeOpen,
        Key: key, IV: nonce, AD: aad,
        Src: bastion.Source{Mem: sealed[:sealedLen]},
        Dst: bastion.Sink{Mem: opened, OutLen: &openedLen},
    })

    // ===== 哈希、XOF、HMAC、密钥派生 =====
    message := []byte("Hello, Bastion!")
    digest := make([]byte, 32)
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgHash,
        Src: bastion.Source{Mem: message},
        Dst: bastion.Sink{Mem: digest},
    })

    xofOut := make([]byte, 64) // 输出长度自定
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgXOF, OutLen: int64(len(xofOut)),
        Src: bastion.Source{Mem: message},
        Dst: bastion.Sink{Mem: xofOut},
    })

    hmacOut := make([]byte, 32)
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgMAC, Key: []byte("secret-key"),
        Src: bastion.Source{Mem: message},
        Dst: bastion.Sink{Mem: hmacOut},
    })

    derived := make([]byte, 32)
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgKDF, Mode: bastion.ModeHKDF,
        Key: key, Salt: []byte("random-salt"), Info: []byte("my-app"),
        OutLen: 32, Dst: bastion.Sink{Mem: derived},
    })

    // ===== DeriveKey 密钥派生（context + 密钥材料） =====
    derived2 := make([]byte, 32)
    bastion.Execute(&bastion.Request{
        Alg: bastion.AlgKDF, Mode: bastion.ModeDerive,
        Info: []byte("my-app-context"),
        Src: bastion.Source{Mem: []byte("key-material")},
        OutLen: 32, Dst: bastion.Sink{Mem: derived2},
    })

    // ===== 随机源健康自检（KAT 已知答案测试 + 连续输出检测） =====
    detail := make([]byte, 256)
    res := bastion.Execute(&bastion.Request{
        Alg: bastion.AlgRandom, Mode: bastion.ModeRandomHealth,
        Dst: bastion.Sink{Mem: detail},
    })
    // res.Processed 最低位为 KAT 结果，次低位为连续输出检测结果；detail 收到细节文本
    healthOK := res.Code == bastion.CodeOK && res.Processed&3 == 3

    fmt.Printf("Hash: %x\n", digest)
    fmt.Printf("Derived Key: %x\n", derived)
}
```


---

### JavaScript 版本

[https://fzxx.github.io/Bastion/](https://fzxx.github.io/Bastion/)

**CDN引用**


```
<script src="https://cdn.jsdelivr.net/gh/fzxx/Bastion/JS/Bastion.js"></script>
```

```
<script src="https://cdn.statically.io/gh/fzxx/Bastion@main/JS/Bastion.js"></script>
```

**使用示例：**

```javascript
// 浏览器环境
// <script src="Bastion.js"></script>

// Node.js环境
// const Bastion = require('./Bastion.js');

// 所有算法都走同一个 execute，参数放进请求对象
const key = new Uint8Array(32);
Bastion.execute({
    alg: Bastion.ALG_RANDOM, mode: Bastion.MODE_RANDOM_BYTES,
    outLen: key.length, dst: { mem: key },
});

const nonce = new Uint8Array(24);
Bastion.execute({
    alg: Bastion.ALG_RANDOM, mode: Bastion.MODE_RANDOM_NONCE,
    dst: { mem: nonce },
});

// ===== CTR 流加密（加解密同一操作） =====
const plaintext = new TextEncoder().encode("Secret message");
const ciphertext = new Uint8Array(plaintext.length);
Bastion.execute({
    alg: Bastion.ALG_CTR, mode: Bastion.MODE_DEFAULT,
    key, iv: nonce,
    src: { mem: plaintext }, dst: { mem: ciphertext },
});

const decrypted = new Uint8Array(plaintext.length);
Bastion.execute({
    alg: Bastion.ALG_CTR, mode: Bastion.MODE_DEFAULT,
    key, iv: nonce,
    src: { mem: ciphertext }, dst: { mem: decrypted },
});
console.log("Decrypted:", new TextDecoder().decode(decrypted));

// ===== AEAD 认证加密（默认输出 密文 || 标签） =====
const ad = new TextEncoder().encode("context info");
const sealed = new Uint8Array(plaintext.length + Bastion.TAG_SIZE);
Bastion.execute({
    alg: Bastion.ALG_AEAD, mode: Bastion.MODE_SEAL,
    key, iv: nonce, ad,
    src: { mem: plaintext }, dst: { mem: sealed },
});

const opened = new Uint8Array(plaintext.length);
const openRes = Bastion.execute({
    alg: Bastion.ALG_AEAD, mode: Bastion.MODE_OPEN,
    key, iv: nonce, ad,
    src: { mem: sealed }, dst: { mem: opened },
});
if (openRes.code !== Bastion.CODE_OK) throw new Error("认证失败");

// ===== 哈希、XOF、HMAC、密钥派生 =====
const message = new TextEncoder().encode("Hello, Bastion!");
const digest = new Uint8Array(32);
Bastion.execute({ alg: Bastion.ALG_HASH, src: { mem: message }, dst: { mem: digest } });

const xofOut = new Uint8Array(64); // 输出长度自定
Bastion.execute({
    alg: Bastion.ALG_XOF, outLen: xofOut.length,
    src: { mem: message }, dst: { mem: xofOut },
});

const hmacOut = new Uint8Array(32);
Bastion.execute({
    alg: Bastion.ALG_MAC, key: new TextEncoder().encode("secret-key"),
    src: { mem: message }, dst: { mem: hmacOut },
});

const derived = new Uint8Array(32);
Bastion.execute({
    alg: Bastion.ALG_KDF, mode: Bastion.MODE_HKDF,
    key, salt: new TextEncoder().encode("random-salt"),
    info: new TextEncoder().encode("my-app"), outLen: 32,
    dst: { mem: derived },
});

// ===== DeriveKey 密钥派生（context + 密钥材料） =====
const derived2 = new Uint8Array(32);
Bastion.execute({
    alg: Bastion.ALG_KDF, mode: Bastion.MODE_DERIVE,
    info: "my-app-context",
    src: { mem: new TextEncoder().encode("key-material") },
    outLen: 32,
    dst: { mem: derived2 },
});

// ===== 随机源健康自检（仅本地运行时可用；浏览器/Node 返回不支持） =====
const detail = new Uint8Array(256);
const healthRes = Bastion.execute({
    alg: Bastion.ALG_RANDOM, mode: Bastion.MODE_RANDOM_HEALTH,
    dst: { mem: detail },
});
// healthRes.processed 最低位为 KAT 结果，次低位为连续输出检测结果；detail 收到细节文本

console.log("Hash:", Array.from(digest).map(b => b.toString(16).padStart(2, '0')).join(''));
console.log("Derived Key:", Array.from(derived).map(b => b.toString(16).padStart(2, '0')).join(''));
```


---

### Rust 版本

**使用示例：**

```rust
use bastion::{execute, Request, Sink, Source, ALG_AEAD, ALG_CTR, ALG_HASH, ALG_KDF, ALG_RANDOM, ALG_XOF, MODE_DEFAULT, MODE_DERIVE, MODE_RANDOM_HEALTH, MODE_SEAL};

// 统一入口：填好 Request 后调用 execute
fn main() {
    let key = [7u8; 32];
    let nonce = [9u8; 24];
    let plaintext: &[u8] = b"Secret message";

    // ===== CTR 流加密（加解密同一操作） =====
    let mut ciphertext = vec![0u8; plaintext.len()];
    let mut req = Request {
        alg: ALG_CTR, mode: MODE_DEFAULT,
        key: &key, key2: &[], iv: &nonce,
        ad: &[], tag: &[], info: &[], salt: &[],
        iterations: 0, out_len: 0, sector: 0, sector_size: 0, offset: 0,
        src: Source::Mem(plaintext),
        dst: Sink::Mem(&mut ciphertext[..]),
        out_tag: None, out_len_ptr: None,
    };
    assert_eq!(execute(&mut req).code, 0);

    let mut decrypted = vec![0u8; plaintext.len()];
    let mut req = Request {
        alg: ALG_CTR, mode: MODE_DEFAULT,
        key: &key, key2: &[], iv: &nonce,
        ad: &[], tag: &[], info: &[], salt: &[],
        iterations: 0, out_len: 0, sector: 0, sector_size: 0, offset: 0,
        src: Source::Mem(&ciphertext[..]),
        dst: Sink::Mem(&mut decrypted[..]),
        out_tag: None, out_len_ptr: None,
    };
    assert_eq!(execute(&mut req).code, 0);
    assert_eq!(plaintext, &decrypted[..]);

    // ===== 哈希 =====
    let mut digest = [0u8; 32];
    let mut req = Request {
        alg: ALG_HASH, mode: MODE_DEFAULT,
        key: &[], key2: &[], iv: &[], ad: &[], tag: &[], info: &[], salt: &[],
        iterations: 0, out_len: 0, sector: 0, sector_size: 0, offset: 0,
        src: Source::Mem(plaintext),
        dst: Sink::Mem(&mut digest),
        out_tag: None, out_len_ptr: None,
    };
    assert_eq!(execute(&mut req).code, 0);

    // ===== XOF 可扩展输出（输出长度自定，offset 可选起始偏移） =====
    let mut xof_out = vec![0u8; 64];
    let mut req = Request {
        alg: ALG_XOF, mode: MODE_DEFAULT,
        key: &[], key2: &[], iv: &[], ad: &[], tag: &[], info: &[], salt: &[],
        iterations: 0, out_len: xof_out.len() as i64, sector: 0, sector_size: 0, offset: 0,
        src: Source::Mem(plaintext),
        dst: Sink::Mem(&mut xof_out),
        out_tag: None, out_len_ptr: None,
    };
    assert_eq!(execute(&mut req).code, 0);

    // ===== AEAD 认证加密（默认输出密文 || 标签） =====
    let mut sealed = vec![0u8; plaintext.len() + 16];
    let mut sealed_len = 0i64;
    let mut req = Request {
        alg: ALG_AEAD, mode: MODE_SEAL,
        key: &key, key2: &[], iv: &nonce, ad: b"context info",
        tag: &[], info: &[], salt: &[],
        iterations: 0, out_len: 0, sector: 0, sector_size: 0, offset: 0,
        src: Source::Mem(plaintext),
        dst: Sink::Mem(&mut sealed[..]),
        out_tag: None, out_len_ptr: Some(&mut sealed_len),
    };
    assert_eq!(execute(&mut req).code, 0);

    // ===== DeriveKey 密钥派生（context + 密钥材料） =====
    let mut derived = vec![0u8; 32];
    let mut req = Request {
        alg: ALG_KDF, mode: MODE_DERIVE,
        key: &[], key2: &[], iv: &[], ad: &[], tag: &[],
        info: b"my-app-context", salt: &[],
        iterations: 0, out_len: 32, sector: 0, sector_size: 0, offset: 0,
        src: Source::Mem(b"key-material"),
        dst: Sink::Mem(&mut derived),
        out_tag: None, out_len_ptr: None,
    };
    assert_eq!(execute(&mut req).code, 0);

    // ===== 随机源健康自检（KAT 已知答案测试 + 连续输出检测） =====
    let mut detail = [0u8; 256];
    let mut req = Request {
        alg: ALG_RANDOM, mode: MODE_RANDOM_HEALTH,
        key: &[], key2: &[], iv: &[], ad: &[], tag: &[], info: &[], salt: &[],
        iterations: 0, out_len: 0, sector: 0, sector_size: 0, offset: 0,
        src: Source::Mem(&[]),
        dst: Sink::Mem(&mut detail),
        out_tag: None, out_len_ptr: None,
    };
    let res = execute(&mut req);
    // res.processed 最低位为 KAT 结果，次低位为连续输出检测结果；detail 收到细节文本
    assert_eq!(res.code, 0);
}
```


---

## 📖 更新日志

[更新日志](CHANGELOG.md)

## 许可证

[GNU General Public License 3.0](https://github.com/fzxx/Bastion/blob/main/LICENSE)
