// Bastion 棱堡 算法库
// Node 与浏览器双兼容，算法逻辑跟 Go 版本完全对齐：256 位分组、16 轮、CTR/CBC/XTS/AEAD、Hash/HMAC/HKDF/PBKDF2/DeriveKey

(function (root, factory) {
    if (typeof module === 'object' && module.exports) {
        // Node 环境
        module.exports = factory();
    } else {
        // 浏览器环境，挂到全局
        root.Bastion = factory();
    }
}(typeof self !== 'undefined' ? self : this, function () {

// 常量

const BLOCK_SIZE = 32;        // 分组大小，256 位
const KEY_SIZE = 32;          // 密钥固定 32 字节
const NONCE_SIZE = 24;        // nonce，CTR/AEAD 都用这个，192 位
const TAG_SIZE = 16;          // AEAD 认证标签，128 位
const ROUNDS = 16;            // 默认轮数，别乱改
const ARX_ROUNDS = ROUNDS;    // 压缩函数使用的分组密码轮数

// 旋转常数是算法定死的，相当于这套算法的"配方"，改一个安全性就变了
const GM_R1 = 13, GM_R2 = 19, GM_R3 = 23, GM_R4 = 29;
const GM_R5 = 7,  GM_R6 = 11, GM_R7 = 5,  GM_R8 = 15;
const GM_R9 = 17;  // 折回 XOR 用的旋转量
const HM_R1 = 9,  HM_R2 = 17, HM_R3 = 21, HM_R4 = 27;
const HM_R5 = 3,  HM_R6 = 11, HM_R7 = 7,  HM_R8 = 13;
const HM_R9 = 25;

const GF8_POLY = 0x2D;  // GF(2^8) 不可约多项式 x^8 + x^5 + x^3 + x^2 + 1

// 4 个 S 盒的 delta，密钥扩展用 S0-S3
const SBOX_DELTAS = [0x00, 0x5A, 0xB4, 0x2D];

// 工具函数

// 把字符串统一编码成 UTF-8 字节，跟 Go/C/Rust 的 []byte 语义对齐；
// 已经是 Uint8Array 的直接返回，避免重复转换
function toBytes(x) {
    if (typeof x === 'string') return new TextEncoder().encode(x);
    return x;
}

// 入参规范化 + 类型校验：字符串先按 UTF-8 编码，其余必须是 Uint8Array。
// 普通数组/对象也能取出 length 和下标，但按位运算取值时会被静默转成 0 或 NaN，
// 结果是密钥、明文被悄悄换掉还不报错，所以这里直接拒绝
function toBytesStrict(x, name) {
    const b = toBytes(x);
    if (!(b instanceof Uint8Array)) {
        throw new TypeError(`${name} 必须是 Uint8Array 或字符串`);
    }
    return b;
}

// 长度/迭代次数校验：必须是有界安全整数，NaN/Infinity 这类值会造成空密钥或死循环
function requireSafeInt(value, name, min, max) {
    if (!Number.isSafeInteger(value) || value < min || (max !== undefined && value > max)) {
        const range = max === undefined ? `>= ${min}` : `${min} ~ ${max}`;
        throw new RangeError(`${name} 必须是 ${range} 的整数，当前为 ${value}`);
    }
    return value;
}

// 密钥材料用完就抹掉，减少内存里残留的明文密钥（JS 没有安全清零 API，尽力而为）
function wipe(...arrs) {
    for (const a of arrs) {
        if (a && typeof a.fill === 'function') a.fill(0);
    }
}

// 32 位无符号加法，JS 位运算是有符号的，得用 >>> 0 强制转回无符号
function addU32(a, b) { return (a + b) >>> 0; }

// 循环右移，加密方向统一用右旋；r 为 0 时直接返回原值，避免 x << 32 被截成 0
function rotr32(x, r) { return r === 0 ? x >>> 0 : ((x >>> r) | (x << (32 - r))) >>> 0; }

// 循环左移，只在解密时用，是右旋的逆运算；r 为 0 时直接返回原值
function rotl32(x, r) { return r === 0 ? x >>> 0 : ((x << r) | (x >>> (32 - r))) >>> 0; }

// xmx 乘法置换，MurmurHash3 的 finalizer，给常数增加非线性
function xmxFinalize(x) {
    // 中间步骤都在 32 位整数上做位运算，最后统一转无符号
    x ^= x >>> 16;
    // 0x45d9f3b 跟 Go 版本一致，Math.imul 返回 32 位有符号位模式
    x = Math.imul(x, 0x45d9f3b);
    x ^= x >>> 16;
    x = Math.imul(x, 0x45d9f3b);
    x ^= x >>> 16;
    return x >>> 0;
}

// 小端读 32 位
function readU32LE(buf, off) {
    return (buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16) | (buf[off + 3] << 24)) >>> 0;
}

// 平台字节序：小端时整块消息可以直接按 32 位读，省掉逐字节拼接
const IS_LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

// 小端写 32 位
function writeU32LE(buf, off, v) {
    buf[off] = v & 0xff;
    buf[off + 1] = (v >>> 8) & 0xff;
    buf[off + 2] = (v >>> 16) & 0xff;
    buf[off + 3] = (v >>> 24) & 0xff;
}

// 小端写 64 位
function writeU64LE(buf, off, v) {
    const lo = Number(v & 0xffffffffn);
    const hi = Number((v >> 32n) & 0xffffffffn);
    writeU32LE(buf, off, lo);
    writeU32LE(buf, off + 4, hi);
}

// 常量时间比较，避免被计时攻击；长度差并进结果而不是提前返回，避免泄漏长度
function constantTimeCompare(a, b) {
    const n = Math.max(a.length, b.length);
    let r = a.length ^ b.length;
    for (let i = 0; i < n; i++) {
        const x = i < a.length ? a[i] : 0;
        const y = i < b.length ? b[i] : 0;
        r |= x ^ y;
    }
    return r === 0;
}

// S 盒构造

// GF(2^8) 乘法，多项式 0x2D（约简表示，完整多项式 0x12D）
function gf8Mul(a, b) {
    let result = 0;
    for (let i = 0; i < 8; i++) {
        if (b & 1) result ^= a;
        const carry = a & 0x80;
        a = (a << 1) & 0xff;
        if (carry) a ^= GF8_POLY;
        b >>>= 1;
    }
    return result & 0xff;
}

// GF(2^8) 求逆，用 Fermat 小定理，0 的逆规定为 0
function gf8Inv(a) {
    if (a === 0) return 0;
    let result = 1;
    let base = a;
    // a^(254) = a^(-1)，因为 a^255 = 1
    for (let exp = 254; exp > 0; exp >>>= 1) {
        if (exp & 1) result = gf8Mul(result, base);
        if (exp > 1) base = gf8Mul(base, base);
    }
    return result;
}

// Bastion 仿射变换，非循环矩阵，跟 AES 的循环矩阵不一样
function affineBastion(x) {
    const b0 = (x >>> 0) & 1, b1 = (x >>> 1) & 1, b2 = (x >>> 2) & 1, b3 = (x >>> 3) & 1;
    const b4 = (x >>> 4) & 1, b5 = (x >>> 5) & 1, b6 = (x >>> 6) & 1, b7 = (x >>> 7) & 1;

    const y0 = b7 ^ b5 ^ b4 ^ b3 ^ b1 ^ 1;
    const y1 = b7 ^ b6 ^ b4 ^ b3 ^ b2;
    const y2 = b6 ^ b5 ^ b3 ^ b2 ^ b1 ^ 1;
    const y3 = b5 ^ b4 ^ b2 ^ b1 ^ b0 ^ 1;
    const y4 = b7 ^ b4 ^ b3 ^ b1 ^ b0;
    const y5 = b7 ^ b6 ^ b3 ^ b2 ^ b0 ^ 1;
    const y6 = b6 ^ b5 ^ b2 ^ b1 ^ b0;
    const y7 = b7 ^ b5 ^ b4 ^ b0 ^ 1;

    return ((y0 & 1) | ((y1 & 1) << 1) | ((y2 & 1) << 2) | ((y3 & 1) << 3) |
            ((y4 & 1) << 4) | ((y5 & 1) << 5) | ((y6 & 1) << 6) | ((y7 & 1) << 7)) & 0xff;
}

// 生成基础 S 盒：S(x) = affine(inv(x))
function genSbox() {
    const out = new Uint8Array(256);
    for (let i = 0; i < 256; i++) out[i] = affineBastion(gf8Inv(i));
    return out;
}

// 预移位 S 盒查找表，省掉运行时移位
const sbox0T0 = new Uint32Array(256);
const sbox1T8 = new Uint32Array(256);
const sbox2T16 = new Uint32Array(256);
const sbox3T24 = new Uint32Array(256);

// 圆周率 π 派生的固定轮常数，取自 π 十六进制小数部分连续截取，每 8 个字符一个 32 位字
const roundConstants = [];
for (let r = 0; r < ROUNDS; r++) roundConstants.push(new Uint32Array(8));
(function fillRoundConstants() {
    const hex = "243F6A8885A308D313198A2E03707344A4093822299F31D0082EFA98EC4E6C89" +
                "452821E638D01377BE5466CF34E90C6CC0AC29B7C97C50DD3F84D5B5B5470917" +
                "9216D5D98979FB1BD1310BA698DFB5AC2FFD72DBD01ADFB7B8E1AFED6A267E96" +
                "BA7C9045F12C7F9924A19947B3916CF70801F2E2858EFC16636920D871574E69" +
                "A458FEA3F4933D7E0D95748F728EB658718BCD5882154AEE7B54A41DC25A59B5" +
                "9C30D5392AF26013C5D1B023286085F0CA417918B8DB38EF8E79DCB0603A180E" +
                "6C9E0E8BB01E8A3ED71577C1BD314B2778AF2FDA55605C60E65525F3AA55AB94" +
                "5748986263E8144055CA396A2AAB10B6B4CC5C341141E8CEA15486AF7C72E993" +
                "B3EE1411636FBC2A2BA9C55D741831F6CE5C3E169B87931EAFD6BA336C24CF5C" +
                "7A325381289586773B8F48986B4BB9AFC4BFE81B6628219361D809CCFB21A991" +
                "487CAC605DEC8032EF845D5DE98575B1DC262302EB651B8823893E81D396ACC5" +
                "0F6D6FF383F442392E0B4482A484200469C8F04A9E1F9B5E21C66842F6E96C9A" +
                "670C9C61ABD388F06A51A0D2D8542F68960FA728AB5133A36EEF0B6C137A3BE4" +
                "BA3BF0507EFB2A98A1F1651D39AF017666CA593E82430E888CEE8619456F9FB4" +
                "7D84A5C33B8B5EBEE06F75D885C12073401A449F56C16AA64ED3AA62363F7706" +
                "1BFEDF72429B023D37D0D724D00A1248DB0FEAD349F1C09B075372C980991B7B";
    for (let r = 0; r < ROUNDS; r++) {
        for (let j = 0; j < 8; j++) {
            roundConstants[r][j] = parseInt(hex.substring(r * 64 + j * 8, r * 64 + j * 8 + 8), 16) >>> 0;
        }
    }
})();

// 末块封口常数（π 派生的固定常数）
// 末块压缩时加进待加密的链值，标记这是最后一块，阻断长度扩展
const finalConst = new Uint32Array([
    0x8F02C1BA, 0xB7ED2F35, 0x61711891, 0xDE7A9041,
    0x758EDD75, 0x47708A47, 0x07B0E7A5, 0x4B91FB25,
]);

// 前馈常数：π 十六进制小数第 129–136 个字（紧接 128 个轮常数之后）
const hashFeedConst = new Uint32Array([
    0x25D479D8, 0xF6E8DEF7, 0xE3FE501A, 0xB6794C3B,
    0x976CE0BD, 0x04C006BA, 0xC1A94FB6, 0x409F60C4,
]);

// 对 uint32 用 S0-S3 做 S 盒替换，密钥扩展里用
function sboxWordApply32(v) {
    return (sbox3T24[(v >>> 24) & 0xff] |
            sbox2T16[(v >>> 16) & 0xff] |
            sbox1T8[(v >>> 8) & 0xff] |
            sbox0T0[v & 0xff]) >>> 0;
}

// 模块初始化，加载库时跑一次，把 S 盒准备好（轮常数已写死在 roundConstants 里）
function init() {
    const base = genSbox();
    // 4 个 S 盒各自异或一个 delta
    const sboxes = [new Uint8Array(256), new Uint8Array(256), new Uint8Array(256), new Uint8Array(256)];
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 256; j++) {
            sboxes[i][j] = base[j] ^ SBOX_DELTAS[i];
        }
    }
    // 预移位表，查表时直接拿到移好位的值
    for (let i = 0; i < 256; i++) {
        sbox0T0[i]  = sboxes[0][i];
        sbox1T8[i]  = sboxes[1][i] << 8;
        sbox2T16[i] = sboxes[2][i] << 16;
        sbox3T24[i] = sboxes[3][i] << 24;
    }
}

init();

// 从 8 个密钥字展开 144 个轮密钥，分组密码与哈希压缩共用
function expandKeyWords(w) {
    const totalWords = (ROUNDS + 2) * 8;

    for (let i = 8; i < totalWords; i++) {
        let temp = w[i - 1] >>> 0;
        if (i % 8 === 0) {
            temp = rotl32(temp, 8);
            temp = sboxWordApply32(temp);
        } else if (i % 4 === 0) {
            temp = sboxWordApply32(temp);
            temp = rotl32(temp, 16);
            temp = addU32(temp, rotl32(temp, 7));
        } else {
            // 每步都注入 xmx 非线性，增强扩散
            temp = xmxFinalize(temp);
        }
        w[i] = (w[i - 8] ^ temp) >>> 0;
    }

    // 把圆周率派生的固定轮常数预合并进轮密钥，省掉运行时的查找和异或
    for (let r = 0; r < ROUNDS; r++) {
        const base = (r + 1) * 8;  // 跳过输入白化 w[0..7]
        const sc = roundConstants[r];
        for (let j = 0; j < 8; j++) {
            w[base + j] = (w[base + j] ^ sc[j]) >>> 0;
        }
    }
}

// 分组密码

// BlockCipher 实例，轮密钥存成 Uint32Array，方便按字访问
class BlockCipher {
    constructor(key) {
        // 字符串按 UTF-8 编码成字节，非字节类型直接拒绝，避免密钥被静默强转成别的值
        key = toBytesStrict(key, '密钥');
        if (key.length !== KEY_SIZE) {
            throw new Error(`密钥长度必须为 ${KEY_SIZE} 字节`);
        }
        this.rounds = ROUNDS;
        this.destroyed = false;  // 清零后置位，防止拿已销毁的实例继续加解密
        // 72 个 uint64 = 144 个 uint32
        this.roundKeys = new Uint32Array((ROUNDS + 2) * 8);
        this.expandKey(key);
    }

    // 密钥扩展，输出 144 个 uint32
    expandKey(key) {
        const w = this.roundKeys;
        // 直接按小端加载 8 个 uint32
        for (let i = 0; i < 8; i++) w[i] = readU32LE(key, i * 4);
        expandKeyWords(w);
    }

    // 单块加密，src 和 dst 都是 32 字节
    encryptBlock(src, dst) {
        // 入参不足 32 字节时读出来是 undefined（按位运算变 0）、写出会被静默丢弃，
        // 密文会错得无声无息，入口先卡长度
        if (!(src instanceof Uint8Array) || !(dst instanceof Uint8Array) ||
            src.length < BLOCK_SIZE || dst.length < BLOCK_SIZE) {
            throw new Error(`加解密输入输出都必须是不小于 ${BLOCK_SIZE} 字节的 Uint8Array`);
        }
        if (this.destroyed) {
            throw new Error('BlockCipher 已销毁，不能继续使用');
        }
        encryptBlockInlineRef(this,
            readU32LE(src, 0), readU32LE(src, 4), readU32LE(src, 8), readU32LE(src, 12),
            readU32LE(src, 16), readU32LE(src, 20), readU32LE(src, 24), readU32LE(src, 28),
            dst);
    }

    // 单块解密，加密的逆运算
    decryptBlock(src, dst) {
        if (!(src instanceof Uint8Array) || !(dst instanceof Uint8Array) ||
            src.length < BLOCK_SIZE || dst.length < BLOCK_SIZE) {
            throw new Error(`加解密输入输出都必须是不小于 ${BLOCK_SIZE} 字节的 Uint8Array`);
        }
        if (this.destroyed) {
            throw new Error('BlockCipher 已销毁，不能继续使用');
        }
        decryptBlockInlineRef(this,
            readU32LE(src, 0), readU32LE(src, 4), readU32LE(src, 8), readU32LE(src, 12),
            readU32LE(src, 16), readU32LE(src, 20), readU32LE(src, 24), readU32LE(src, 28),
            dst);
    }

    // 用完清零，别把密钥留在内存里；清零后实例作废，再调用会被上面两个入口拦下
    zeroize() {
        this.roundKeys.fill(0);
        this.rounds = 0;
        this.destroyed = true;
    }
}

// 加密主循环，写成一个独立函数让 encryptBlock 调用
// 结果直接写进 dst，省掉每块的闭包和临时数组分配
function encryptBlockInlineRef(c, s0, s1, s2, s3, s4, s5, s6, s7, dst) {
    const k = c.roundKeys;
    const rounds = c.rounds;

    // 输入白化
    s0 = (s0 ^ k[0]) >>> 0; s1 = (s1 ^ k[1]) >>> 0;
    s2 = (s2 ^ k[2]) >>> 0; s3 = (s3 ^ k[3]) >>> 0;
    s4 = (s4 ^ k[4]) >>> 0; s5 = (s5 ^ k[5]) >>> 0;
    s6 = (s6 ^ k[6]) >>> 0; s7 = (s7 ^ k[7]) >>> 0;

    let ki = 8;  // 轮密钥按 uint32 索引，跳过输入白化的 8 个字
    for (let r = 0; r < rounds; r++) {
        // ColumnMix：偶数轮 G_Mix，奇数轮 H_Mix
        if ((r & 1) === 0) {
            // G_Mix，旋转加法绑定
            s0 = addU32(s0, rotr32(s2, GM_R5)); s1 = addU32(s1, rotr32(s3, GM_R5));
            s6 = (s6 ^ s0) >>> 0; s7 = (s7 ^ s1) >>> 0;
            s6 = rotr32(s6, GM_R1); s7 = rotr32(s7, GM_R1);
            s4 = addU32(s4, rotr32(s6, GM_R6)); s5 = addU32(s5, rotr32(s7, GM_R6));
            s2 = (s2 ^ s4) >>> 0; s3 = (s3 ^ s5) >>> 0;
            s2 = rotr32(s2, GM_R2); s3 = rotr32(s3, GM_R2);
            // 折回 XOR：s4 反馈到 s0，打破单向数据流
            s0 = (s0 ^ rotr32(s4, GM_R9)) >>> 0; s1 = (s1 ^ rotr32(s5, GM_R9)) >>> 0;
            s0 = addU32(s0, rotr32(s2, GM_R7)); s1 = addU32(s1, rotr32(s3, GM_R7));
            s6 = (s6 ^ s0) >>> 0; s7 = (s7 ^ s1) >>> 0;
            s6 = rotr32(s6, GM_R3); s7 = rotr32(s7, GM_R3);
            s4 = addU32(s4, rotr32(s6, GM_R8)); s5 = addU32(s5, rotr32(s7, GM_R8));
            s2 = (s2 ^ s4) >>> 0; s3 = (s3 ^ s5) >>> 0;
            s2 = rotr32(s2, GM_R4); s3 = rotr32(s3, GM_R4);
        } else {
            // H_Mix，辅助扩散，跟 G_Mix 结构一样但旋转量不同
            s0 = addU32(s0, rotr32(s2, HM_R5)); s1 = addU32(s1, rotr32(s3, HM_R5));
            s6 = (s6 ^ s0) >>> 0; s7 = (s7 ^ s1) >>> 0;
            s6 = rotr32(s6, HM_R1); s7 = rotr32(s7, HM_R1);
            s4 = addU32(s4, rotr32(s6, HM_R6)); s5 = addU32(s5, rotr32(s7, HM_R6));
            s2 = (s2 ^ s4) >>> 0; s3 = (s3 ^ s5) >>> 0;
            s2 = rotr32(s2, HM_R2); s3 = rotr32(s3, HM_R2);
            s0 = (s0 ^ rotr32(s4, HM_R9)) >>> 0; s1 = (s1 ^ rotr32(s5, HM_R9)) >>> 0;
            s0 = addU32(s0, rotr32(s2, HM_R7)); s1 = addU32(s1, rotr32(s3, HM_R7));
            s6 = (s6 ^ s0) >>> 0; s7 = (s7 ^ s1) >>> 0;
            s6 = rotr32(s6, HM_R3); s7 = rotr32(s7, HM_R3);
            s4 = addU32(s4, rotr32(s6, HM_R8)); s5 = addU32(s5, rotr32(s7, HM_R8));
            s2 = (s2 ^ s4) >>> 0; s3 = (s3 ^ s5) >>> 0;
            s2 = rotr32(s2, HM_R4); s3 = rotr32(s3, HM_R4);
        }

        // ShiftRows，单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
        let t = s0; s0 = s2; s2 = s7; s7 = s1;
        s1 = s5; s5 = s4; s4 = s3; s3 = s6; s6 = t;

        // AddRoundKey，圆周率派生的固定轮常数已经预合并进去了
        s0 = (s0 ^ k[ki]) >>> 0; s1 = (s1 ^ k[ki + 1]) >>> 0;
        s2 = (s2 ^ k[ki + 2]) >>> 0; s3 = (s3 ^ k[ki + 3]) >>> 0;
        s4 = (s4 ^ k[ki + 4]) >>> 0; s5 = (s5 ^ k[ki + 5]) >>> 0;
        s6 = (s6 ^ k[ki + 6]) >>> 0; s7 = (s7 ^ k[ki + 7]) >>> 0;
        ki += 8;
    }

    // 输出白化，算完直接写回目标缓冲
    writeU32LE(dst, 0, (s0 ^ k[ki]) >>> 0); writeU32LE(dst, 4, (s1 ^ k[ki + 1]) >>> 0);
    writeU32LE(dst, 8, (s2 ^ k[ki + 2]) >>> 0); writeU32LE(dst, 12, (s3 ^ k[ki + 3]) >>> 0);
    writeU32LE(dst, 16, (s4 ^ k[ki + 4]) >>> 0); writeU32LE(dst, 20, (s5 ^ k[ki + 5]) >>> 0);
    writeU32LE(dst, 24, (s6 ^ k[ki + 6]) >>> 0); writeU32LE(dst, 28, (s7 ^ k[ki + 7]) >>> 0);
}

// 解密主循环，加密的逆运算
function decryptBlockInlineRef(c, s0, s1, s2, s3, s4, s5, s6, s7, dst) {
    const k = c.roundKeys;
    const rounds = c.rounds;

    // 先解除输出白化
    let ki = 8 + rounds * 8;
    s0 = (s0 ^ k[ki]) >>> 0; s1 = (s1 ^ k[ki + 1]) >>> 0;
    s2 = (s2 ^ k[ki + 2]) >>> 0; s3 = (s3 ^ k[ki + 3]) >>> 0;
    s4 = (s4 ^ k[ki + 4]) >>> 0; s5 = (s5 ^ k[ki + 5]) >>> 0;
    s6 = (s6 ^ k[ki + 6]) >>> 0; s7 = (s7 ^ k[ki + 7]) >>> 0;

    for (let r = rounds - 1; r >= 0; r--) {
        ki = 8 + r * 8;
        // 解除 AddRoundKey
        s0 = (s0 ^ k[ki]) >>> 0; s1 = (s1 ^ k[ki + 1]) >>> 0;
        s2 = (s2 ^ k[ki + 2]) >>> 0; s3 = (s3 ^ k[ki + 3]) >>> 0;
        s4 = (s4 ^ k[ki + 4]) >>> 0; s5 = (s5 ^ k[ki + 5]) >>> 0;
        s6 = (s6 ^ k[ki + 6]) >>> 0; s7 = (s7 ^ k[ki + 7]) >>> 0;

        // 逆 ShiftRows，8-循环置换的逆
        let t = s0; s0 = s6; s6 = s3; s3 = s4;
        s4 = s5; s5 = s1; s1 = s7; s7 = s2; s2 = t;

        // 逆 ColumnMix
        if ((r & 1) === 0) {
            // 逆 G_Mix，倒着把每一步还原
            s2 = (rotl32(s2, GM_R4) ^ s4) >>> 0; s3 = (rotl32(s3, GM_R4) ^ s5) >>> 0;
            s4 = (s4 - rotr32(s6, GM_R8)) >>> 0; s5 = (s5 - rotr32(s7, GM_R8)) >>> 0;
            s6 = (rotl32(s6, GM_R3) ^ s0) >>> 0; s7 = (rotl32(s7, GM_R3) ^ s1) >>> 0;
            s0 = (s0 - rotr32(s2, GM_R7)) >>> 0; s1 = (s1 - rotr32(s3, GM_R7)) >>> 0;
            // 折回 XOR 是自逆的，直接再异或一次
            s0 = (s0 ^ rotr32(s4, GM_R9)) >>> 0; s1 = (s1 ^ rotr32(s5, GM_R9)) >>> 0;
            s2 = (rotl32(s2, GM_R2) ^ s4) >>> 0; s3 = (rotl32(s3, GM_R2) ^ s5) >>> 0;
            s4 = (s4 - rotr32(s6, GM_R6)) >>> 0; s5 = (s5 - rotr32(s7, GM_R6)) >>> 0;
            s6 = (rotl32(s6, GM_R1) ^ s0) >>> 0; s7 = (rotl32(s7, GM_R1) ^ s1) >>> 0;
            s0 = (s0 - rotr32(s2, GM_R5)) >>> 0; s1 = (s1 - rotr32(s3, GM_R5)) >>> 0;
        } else {
            // 逆 H_Mix
            s2 = (rotl32(s2, HM_R4) ^ s4) >>> 0; s3 = (rotl32(s3, HM_R4) ^ s5) >>> 0;
            s4 = (s4 - rotr32(s6, HM_R8)) >>> 0; s5 = (s5 - rotr32(s7, HM_R8)) >>> 0;
            s6 = (rotl32(s6, HM_R3) ^ s0) >>> 0; s7 = (rotl32(s7, HM_R3) ^ s1) >>> 0;
            s0 = (s0 - rotr32(s2, HM_R7)) >>> 0; s1 = (s1 - rotr32(s3, HM_R7)) >>> 0;
            s0 = (s0 ^ rotr32(s4, HM_R9)) >>> 0; s1 = (s1 ^ rotr32(s5, HM_R9)) >>> 0;
            s2 = (rotl32(s2, HM_R2) ^ s4) >>> 0; s3 = (rotl32(s3, HM_R2) ^ s5) >>> 0;
            s4 = (s4 - rotr32(s6, HM_R6)) >>> 0; s5 = (s5 - rotr32(s7, HM_R6)) >>> 0;
            s6 = (rotl32(s6, HM_R1) ^ s0) >>> 0; s7 = (rotl32(s7, HM_R1) ^ s1) >>> 0;
            s0 = (s0 - rotr32(s2, HM_R5)) >>> 0; s1 = (s1 - rotr32(s3, HM_R5)) >>> 0;
        }
    }

    // 解除输入白化，算完直接写回目标缓冲
    writeU32LE(dst, 0, (s0 ^ k[0]) >>> 0); writeU32LE(dst, 4, (s1 ^ k[1]) >>> 0);
    writeU32LE(dst, 8, (s2 ^ k[2]) >>> 0); writeU32LE(dst, 12, (s3 ^ k[3]) >>> 0);
    writeU32LE(dst, 16, (s4 ^ k[4]) >>> 0); writeU32LE(dst, 20, (s5 ^ k[5]) >>> 0);
    writeU32LE(dst, 24, (s6 ^ k[6]) >>> 0); writeU32LE(dst, 28, (s7 ^ k[7]) >>> 0);
}

// 压缩函数的工作数组，模块级复用，避免每块新建
const hashRoundKeys = new Uint32Array(8);
const hashMsgWords = new Uint32Array(8);
// 64 字节块的后半块白化字与消息字
const hashRoundKeysHi = new Uint32Array(8);
const hashMsgWordsHi = new Uint32Array(8);

// 完整 chunk 的双缓冲白化字：下一块的白化字提前算，与当前块压缩错开
const hashWLoA = new Uint32Array(8);
const hashWHiA = new Uint32Array(8);
const hashWLoB = new Uint32Array(8);
const hashWHiB = new Uint32Array(8);
const hashKeyBufsLo = [hashWLoA, hashWLoB];
const hashKeyBufsHi = [hashWHiA, hashWHiB];

// 轻量密钥映射：两半消息各自经 xmx 掺搅与 S 盒混淆映射成 8 个白化字。
// 两条乘法链互不依赖，交错执行让 JIT 生成的代码同时调度两路
function hashKeyMap2(outLo, mLo, outHi, mHi) {
    const a = outLo, b = outHi;
    for (let i = 0; i < 8; i++) { a[i] = mLo[i] >>> 0; b[i] = mHi[i] >>> 0; }

    // 4 次圆周平移，让每个消息字的影响扩散到全部 8 个白化字
    for (let k = 0; k < 4; k++) {
        let ta = a[7], tb = b[7];
        for (let i = 7; i > 0; i--) {
            ta = (a[i - 1] ^ xmxFinalize(ta)) >>> 0;
            tb = (b[i - 1] ^ xmxFinalize(tb)) >>> 0;
            a[i - 1] = (a[i - 1] ^ ta) >>> 0;
            b[i - 1] = (b[i - 1] ^ tb) >>> 0;
        }
        a[7] = (a[7] ^ xmxFinalize(ta)) >>> 0;
        b[7] = (b[7] ^ xmxFinalize(tb)) >>> 0;
        // 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
        a[3] = sboxWordApply32(a[3]);
        a[6] = sboxWordApply32(a[6]);
        b[3] = sboxWordApply32(b[3]);
        b[6] = sboxWordApply32(b[6]);
    }
}

// 把 32 字节块按小端读成 8 个字；take 不足 32 时补零（长度已绑进 chunk IV）
// 整块直接读，不再为每块新建 Uint8Array
function loadBlockWords(m, data, off, take) {
    if (take === 32) {
        for (let i = 0; i < 8; i++) m[i] = readU32LE(data, off + i * 4);
    } else {
        for (let i = 0; i < 8; i++) m[i] = 0;
        for (let i = 0; i < take; i++) {
            m[i >> 2] = (m[i >> 2] | (data[off + i] << ((i & 3) * 8))) >>> 0;
        }
    }
}

// 从 data 的 off 处取一个 64 字节块，算出两半白化字
function arxKeyMapAt(data, off, wLo, wHi) {
    loadBlockWords(hashMsgWords, data, off, 32);
    loadBlockWords(hashMsgWordsHi, data, off + 32, 32);
    hashKeyMap2(wLo, hashMsgWords, wHi, hashMsgWordsHi);
}

// 小端平台：从 32 位视图直接读一个 64 字节块的两半消息字
function arxKeyMapWordsAt(words, off, wLo, wHi) {
    for (let i = 0; i < 8; i++) {
        hashMsgWords[i] = words[off + i];
        hashMsgWordsHi[i] = words[off + 8 + i];
    }
    hashKeyMap2(wLo, hashMsgWords, wHi, hashMsgWordsHi);
}

// 对一个 64 字节消息块做一次压缩：前 32 字节进前 8 轮、后 32 字节进后 8 轮，
// 链值（末块加封口常数）每轮吸收白化字加密后与旧链值异或
function arxCompress(state, block, last) {
    // 两半消息各自映射成 8 个白化字，作为两段轮函数的密钥材料
    arxKeyMapAt(block, 0, hashRoundKeys, hashRoundKeysHi);
    arxCompressWithW(state, hashRoundKeys, hashRoundKeysHi, last);
}

// 两半白化字已算好时的压缩主体
function arxCompressWithW(state, wLo, wHi, last) {
    // 保存旧状态，最后前馈要用
    const o0 = state[0], o1 = state[1], o2 = state[2], o3 = state[3];
    const o4 = state[4], o5 = state[5], o6 = state[6], o7 = state[7];

    // 末块把封口常数加进待加密的链值
    let t0 = last ? addU32(o0, finalConst[0]) : o0;
    let t1 = last ? addU32(o1, finalConst[1]) : o1;
    let t2 = last ? addU32(o2, finalConst[2]) : o2;
    let t3 = last ? addU32(o3, finalConst[3]) : o3;
    let t4 = last ? addU32(o4, finalConst[4]) : o4;
    let t5 = last ? addU32(o5, finalConst[5]) : o5;
    let t6 = last ? addU32(o6, finalConst[6]) : o6;
    let t7 = last ? addU32(o7, finalConst[7]) : o7;

    // 输入白化：两半一起异或，后半消息差也进入第 0 轮
    t0 = (t0 ^ wLo[0] ^ wHi[0]) >>> 0; t1 = (t1 ^ wLo[1] ^ wHi[1]) >>> 0;
    t2 = (t2 ^ wLo[2] ^ wHi[2]) >>> 0; t3 = (t3 ^ wLo[3] ^ wHi[3]) >>> 0;
    t4 = (t4 ^ wLo[4] ^ wHi[4]) >>> 0; t5 = (t5 ^ wLo[5] ^ wHi[5]) >>> 0;
    t6 = (t6 ^ wLo[6] ^ wHi[6]) >>> 0; t7 = (t7 ^ wLo[7] ^ wHi[7]) >>> 0;

    // 16 轮 G/H Mix + ShiftRows + 白化字注入；后半换 wHi 与 5r 注入序号
    for (let r = 0; r < ARX_ROUNDS; r++) {
        if ((r & 1) === 0) {
            // G_Mix，旋转加法绑定
            t0 = addU32(t0, rotr32(t2, GM_R5)); t1 = addU32(t1, rotr32(t3, GM_R5));
            t6 = (t6 ^ t0) >>> 0; t7 = (t7 ^ t1) >>> 0;
            t6 = rotr32(t6, GM_R1); t7 = rotr32(t7, GM_R1);
            t4 = addU32(t4, rotr32(t6, GM_R6)); t5 = addU32(t5, rotr32(t7, GM_R6));
            t2 = (t2 ^ t4) >>> 0; t3 = (t3 ^ t5) >>> 0;
            t2 = rotr32(t2, GM_R2); t3 = rotr32(t3, GM_R2);
            t0 = (t0 ^ rotr32(t4, GM_R9)) >>> 0; t1 = (t1 ^ rotr32(t5, GM_R9)) >>> 0;
            t0 = addU32(t0, rotr32(t2, GM_R7)); t1 = addU32(t1, rotr32(t3, GM_R7));
            t6 = (t6 ^ t0) >>> 0; t7 = (t7 ^ t1) >>> 0;
            t6 = rotr32(t6, GM_R3); t7 = rotr32(t7, GM_R3);
            t4 = addU32(t4, rotr32(t6, GM_R8)); t5 = addU32(t5, rotr32(t7, GM_R8));
            t2 = (t2 ^ t4) >>> 0; t3 = (t3 ^ t5) >>> 0;
            t2 = rotr32(t2, GM_R4); t3 = rotr32(t3, GM_R4);
        } else {
            // H_Mix，辅助扩散，跟 G_Mix 结构一样但旋转量不同
            t0 = addU32(t0, rotr32(t2, HM_R5)); t1 = addU32(t1, rotr32(t3, HM_R5));
            t6 = (t6 ^ t0) >>> 0; t7 = (t7 ^ t1) >>> 0;
            t6 = rotr32(t6, HM_R1); t7 = rotr32(t7, HM_R1);
            t4 = addU32(t4, rotr32(t6, HM_R6)); t5 = addU32(t5, rotr32(t7, HM_R6));
            t2 = (t2 ^ t4) >>> 0; t3 = (t3 ^ t5) >>> 0;
            t2 = rotr32(t2, HM_R2); t3 = rotr32(t3, HM_R2);
            t0 = (t0 ^ rotr32(t4, HM_R9)) >>> 0; t1 = (t1 ^ rotr32(t5, HM_R9)) >>> 0;
            t0 = addU32(t0, rotr32(t2, HM_R7)); t1 = addU32(t1, rotr32(t3, HM_R7));
            t6 = (t6 ^ t0) >>> 0; t7 = (t7 ^ t1) >>> 0;
            t6 = rotr32(t6, HM_R3); t7 = rotr32(t7, HM_R3);
            t4 = addU32(t4, rotr32(t6, HM_R8)); t5 = addU32(t5, rotr32(t7, HM_R8));
            t2 = (t2 ^ t4) >>> 0; t3 = (t3 ^ t5) >>> 0;
            t2 = rotr32(t2, HM_R4); t3 = rotr32(t3, HM_R4);
        }

        // ShiftRows，单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
        let tt = t0; t0 = t2; t2 = t7; t7 = t1;
        t1 = t5; t5 = t4; t4 = t3; t3 = t6; t6 = tt;

        // 白化字注入：前半用 wLo、注入序号 3r；后半用 wHi、注入序号 5r
        const rc = roundConstants[r];
        const kin = r < 8 ? wLo : wHi;
        const ki = r < 8 ? 3 * r : 5 * (r - 8);
        t0 = addU32(t0, (kin[ki & 7] ^ rc[0]) >>> 0);
        t1 = addU32(t1, (kin[(ki + 1) & 7] ^ rc[1]) >>> 0);
        t2 = addU32(t2, (kin[(ki + 2) & 7] ^ rc[2]) >>> 0);
        t3 = addU32(t3, (kin[(ki + 3) & 7] ^ rc[3]) >>> 0);
        t4 = addU32(t4, (kin[(ki + 4) & 7] ^ rc[4]) >>> 0);
        t5 = addU32(t5, (kin[(ki + 5) & 7] ^ rc[5]) >>> 0);
        t6 = addU32(t6, (kin[(ki + 6) & 7] ^ rc[6]) >>> 0);
        t7 = addU32(t7, (kin[(ki + 7) & 7] ^ rc[7]) >>> 0);
    }

    // 前馈：加密结果与（旧链值 + 前馈常数）异或，链值不可由摘要反推
    state[0] = (t0 ^ addU32(o0, hashFeedConst[0])) >>> 0;
    state[1] = (t1 ^ addU32(o1, hashFeedConst[1])) >>> 0;
    state[2] = (t2 ^ addU32(o2, hashFeedConst[2])) >>> 0;
    state[3] = (t3 ^ addU32(o3, hashFeedConst[3])) >>> 0;
    state[4] = (t4 ^ addU32(o4, hashFeedConst[4])) >>> 0;
    state[5] = (t5 ^ addU32(o5, hashFeedConst[5])) >>> 0;
    state[6] = (t6 ^ addU32(o6, hashFeedConst[6])) >>> 0;
    state[7] = (t7 ^ addU32(o7, hashFeedConst[7])) >>> 0;
}

// 哈希

// 树形哈希：1 KiB chunk 内部顺序压缩，chunk 之间二进制树合并
const HASH_CHUNK_SIZE = 1024;

// 哈希压缩块尺寸（64 字节），HMAC 的密钥块按这个长度补零
const HASH_BLOCK_SIZE = 64;

// 三个域分离 IV：基础 IV 分别异或 chunk/parent/root 固定常数
const HASH_IV_CHUNK = new Uint32Array([
    0xF43E9FDE, 0xC42DD290, 0xCFF23312, 0xF9A23D0E,
    0x4A8967EC, 0x579B45DD, 0x9A6813C0, 0x9952632C,
]);
const HASH_IV_PARENT = new Uint32Array([
    0x4E368CEF, 0x3EC4A656, 0x2F77795C, 0xA63F867E,
    0xF5076A5D, 0xB29A595C, 0x17AD2333, 0xB7AEA190,
]);
const HASH_IV_ROOT = new Uint32Array([
    0x2F21C781, 0x83B7BDF2, 0x823A95BD, 0x91A6F956,
    0x91A27BC8, 0x52793851, 0x20070C1E, 0xEEA7C40E,
]);

function hashCvToBytes(cv, out, off) {
    for (let i = 0; i < 8; i++) writeU32LE(out, off + i * 4, cv[i]);
}

// 一个 chunk 的链值：chunk 索引和字节长度异或进 chunk IV
// words 是小端平台下的 32 位视图，传入时整块消息直接按字读取
function hashChunkCv(data, index, words) {
    const st = new Uint32Array(HASH_IV_CHUNK);
    st[0] ^= index >>> 0;
    st[1] ^= (index / 4294967296) >>> 0;
    // Uint8Array 长度不超过 2^32-1，长度高位恒为 0
    st[2] ^= data.length >>> 0;

    if (data.length === 0) {
        arxCompress(st, new Uint8Array(64), true);
        return st;
    }

    // 完整 chunk 是主热点：下一块的白化字提前算，与当前块压缩错开，
    // 双缓冲按奇偶下标轮换，免去每块复制白化字
    if (data.length === HASH_CHUNK_SIZE) {
        const bufsLo = hashKeyBufsLo, bufsHi = hashKeyBufsHi;
        let cur = 0;
        if (words) arxKeyMapWordsAt(words, 0, bufsLo[0], bufsHi[0]);
        else arxKeyMapAt(data, 0, bufsLo[0], bufsHi[0]);
        for (let b = 0; b < HASH_CHUNK_SIZE / 64; b++) {
            const last = b === HASH_CHUNK_SIZE / 64 - 1;
            if (!last) {
                if (words) arxKeyMapWordsAt(words, (b + 1) * 16, bufsLo[cur ^ 1], bufsHi[cur ^ 1]);
                else arxKeyMapAt(data, (b + 1) * 64, bufsLo[cur ^ 1], bufsHi[cur ^ 1]);
            }
            arxCompressWithW(st, bufsLo[cur], bufsHi[cur], last);
            if (!last) cur ^= 1;
        }
        return st;
    }

    // 按 64 字节块顺序压缩，尾块补零；真实长度已绑进 chunk IV
    const blocks = Math.ceil(data.length / 64);
    for (let b = 0; b < blocks; b++) {
        const off = b * 64;
        const last = b + 1 === blocks;
        if (off + 64 <= data.length) {
            arxCompress(st, data.subarray(off, off + 64), last);
        } else {
            const tail = new Uint8Array(64);
            tail.set(data.subarray(off));
            arxCompress(st, tail, last);
        }
    }
    return st;
}

// 父节点：左右链值做域分离压缩，子树起点/块数异或进 parent IV
function hashParentCv(left, right, start, count) {
    const st = new Uint32Array(HASH_IV_PARENT);
    st[0] ^= start >>> 0;
    st[1] ^= (start / 4294967296) >>> 0;
    st[2] ^= count >>> 0;
    st[3] ^= (count / 4294967296) >>> 0;

    const block = new Uint8Array(64);
    hashCvToBytes(left, block, 0);
    hashCvToBytes(right, block, 32);

    arxCompress(st, block, true);
    return st;
}

// 流式哈希，跟 Go 的 Hash 结构对应
class Hash {
    constructor() {
        this.buf = new Uint8Array(HASH_CHUNK_SIZE);
        this.bufWords = IS_LITTLE_ENDIAN
            ? new Uint32Array(this.buf.buffer, this.buf.byteOffset, HASH_CHUNK_SIZE >> 2)
            : null;
        this.bufLen = 0;
        this.totalBytes = 0n;
        this.chunkIndex = 0;
        this.stack = [];
    }

    write(data) {
        data = toBytesStrict(data, '哈希输入');
        this.totalBytes += BigInt(data.length);

        let off = 0;
        while (off < data.length) {
            const space = HASH_CHUNK_SIZE - this.bufLen;
            const take = Math.min(space, data.length - off);
            this.buf.set(data.subarray(off, off + take), this.bufLen);
            this.bufLen += take;
            off += take;

            if (this.bufLen === HASH_CHUNK_SIZE) {
                const cv = hashChunkCv(this.buf, this.chunkIndex, this.bufWords);
                this.pushCv(cv, this.chunkIndex);
                this.chunkIndex += 1;
                this.bufLen = 0;
            }
        }
        return this;
    }

    // 压入一个 chunk 链值，凑满同高度的两棵子树就合并
    pushCv(cv, start) {
        this.stack.push({ cv, start, count: 1 });
        while (this.stack.length >= 2) {
            const right = this.stack[this.stack.length - 1];
            const left = this.stack[this.stack.length - 2];
            if (left.count !== right.count) break;

            const parent = hashParentCv(left.cv, right.cv, left.start, left.count + right.count);
            this.stack.pop();
            this.stack[this.stack.length - 1] = {
                cv: parent,
                start: left.start,
                count: left.count + right.count,
            };
        }
    }

    clone() {
        const c = new Hash();
        c.buf.set(this.buf);
        c.bufLen = this.bufLen;
        c.totalBytes = this.totalBytes;
        c.chunkIndex = this.chunkIndex;
        c.stack = this.stack.map(n => ({
            cv: new Uint32Array(n.cv),
            start: n.start,
            count: n.count,
        }));
        return c;
    }

    // 从栈顶向右折叠成根
    treeRoot() {
        let root = this.stack.pop();
        while (this.stack.length > 0) {
            const left = this.stack.pop();
            const parent = hashParentCv(left.cv, root.cv, left.start, left.count + root.count);
            root = { cv: parent, start: left.start, count: left.count + root.count };
        }
        return root.cv;
    }

    // 算出最终摘要：处理剩余 chunk，折叠树，再做根域分离
    sum() {
        const c = this.clone();

        if (c.bufLen > 0) {
            const cv = hashChunkCv(c.buf.subarray(0, c.bufLen), c.chunkIndex);
            c.pushCv(cv, c.chunkIndex);
            c.chunkIndex += 1;
        } else if (c.chunkIndex === 0) {
            // 空输入也占一个长度 0 的 chunk
            const cv = hashChunkCv(new Uint8Array(0), 0);
            c.pushCv(cv, 0);
            c.chunkIndex = 1;
        }

        const rootCv = c.treeRoot();
        // 根块 = 根链值 32 字节 + 32 字节零；零半的白化字是固定常量
        const rootBytes = new Uint8Array(64);
        hashCvToBytes(rootCv, rootBytes, 0);

        // chunk 总数和总字节数异或进 root IV
        const st = new Uint32Array(HASH_IV_ROOT);
        st[0] ^= c.chunkIndex >>> 0;
        st[1] ^= (c.chunkIndex / 4294967296) >>> 0;
        st[2] ^= Number(c.totalBytes & 0xffffffffn);
        st[3] ^= Number((c.totalBytes >> 32n) & 0xffffffffn);
        arxCompress(st, rootBytes, true);

        const out = new Uint8Array(32);
        hashCvToBytes(st, out, 0);
        return out;
    }
}

// 一次性哈希
function hashSum(data) {
    const h = new Hash();
    h.write(data);
    return h.sum();
}

// HMAC

// HMAC 密钥规范化：超过压缩块长先哈希，再右侧补零到 64 字节，得到 ipad/opad 两把填充密钥
function hmacPads(key) {
    const k = new Uint8Array(HASH_BLOCK_SIZE);
    if (key.length > HASH_BLOCK_SIZE) {
        k.set(hashSum(key));
    } else {
        k.set(key);
    }
    const ipad = new Uint8Array(HASH_BLOCK_SIZE);
    const opad = new Uint8Array(HASH_BLOCK_SIZE);
    for (let i = 0; i < HASH_BLOCK_SIZE; i++) {
        ipad[i] = k[i] ^ 0x36;
        opad[i] = k[i] ^ 0x5C;
    }
    wipe(k);
    return { ipad, opad };
}

// 标准 RFC 2104：密钥块补零到压缩块大小（64 字节），
// inner 先写 (K⊕ipad) 整块再写消息，outer 先写 (K⊕opad) 整块再写 inner 摘要
function hmacCompute(key, data) {
    // 字符串参数按 UTF-8 编码成字节，跟其他语言 []byte 语义对齐
    key = toBytesStrict(key, 'HMAC 密钥');
    data = toBytesStrict(data, 'HMAC 数据');
    const { ipad, opad } = hmacPads(key);

    // inner：H((K⊕ipad) || data)，ipad 整块作为第一条消息进压缩函数
    const innerH = new Hash();
    innerH.write(ipad);
    innerH.write(data);
    const innerHash = innerH.sum();

    // outer：H((K⊕opad) || innerHash)，opad 整块作为第一条消息进压缩函数
    const outerH = new Hash();
    outerH.write(opad);
    outerH.write(innerHash);
    const result = outerH.sum();

    // 两把填充密钥用完就抹掉
    wipe(ipad, opad);
    return result;
}

// HKDF

// HKDF 提取阶段：PRK = HMAC(salt, ikm)
function hkdfExtract(ikm, salt) {
    ikm = toBytesStrict(ikm, 'IKM');
    salt = toBytes(salt);
    if (!salt || salt.length === 0) salt = new Uint8Array(32);
    else salt = toBytesStrict(salt, 'salt');
    return hmacCompute(salt, ikm);
}

// HKDF 扩展阶段，输出指定长度
function hkdfExpand(prk, info, length) {
    prk = toBytesStrict(prk, 'PRK');
    info = info === undefined || info === null ? new Uint8Array(0) : toBytesStrict(info, 'info');
    // 上限 255 块：块计数器是单字节，超了会重复派生；同时挡住 NaN/小数，避免静默返回空密钥
    requireSafeInt(length, 'HKDF 输出长度', 1, 255 * 32);

    const result = new Uint8Array(length);
    let prev = new Uint8Array(0);
    let offset = 0;
    let counter = 1;

    while (offset < length) {
        // T(i) = HMAC(prk, T(i-1) || info || counter)
        const input = new Uint8Array(prev.length + info.length + 1);
        input.set(prev, 0);
        input.set(info, prev.length);
        input[prev.length + info.length] = counter;
        prev = hmacCompute(prk, input);

        const copyLen = Math.min(32, length - offset);
        result.set(prev.subarray(0, copyLen), offset);
        offset += 32;
        counter++;
        wipe(input);
    }

    wipe(prev);
    return result;
}

// 完整 HKDF
function hkdf(ikm, salt, info, length) {
    const prk = hkdfExtract(ikm, salt);
    return hkdfExpand(prk, info, length);
}

// PBKDF2

// PBKDF2 密码基密钥派生，块索引按 RFC 2898 用大端序
function pbkdf2(password, salt, iterations, keyLen) {
    // 字符串参数按 UTF-8 编码成字节，跟其他语言 []byte 语义对齐
    password = toBytesStrict(password, '口令');
    salt = toBytes(salt);
    if (salt === undefined || salt === null) salt = new Uint8Array(0);
    else salt = toBytesStrict(salt, 'salt');
    // 迭代次数必须是有限整数：NaN 会绕过 `< 1` 退化成只迭代一次，Infinity 会让循环永不结束；
    // 上限与 C++ 版的 int 语义对齐（2^31-1），超出后各端行为会分叉
    requireSafeInt(iterations, 'PBKDF2 迭代次数', 1, 0x7fffffff);
    // 输出长度上限与 C++ 版一致（int 最大值减一块取整余量），防止超大 keyLen 直接把内存吃爆
    requireSafeInt(keyLen, 'PBKDF2 输出长度', 1, 0x7ffffff0);
    if (password.length === 0) throw new Error('PBKDF2: 口令不能为空');

    const numBlocks = Math.ceil(keyLen / 32);
    const result = new Uint8Array(numBlocks * 32);

    for (let blockIdx = 1; blockIdx <= numBlocks; blockIdx++) {
        // U1 = HMAC(password, salt || BE(blockIdx))
        const input = new Uint8Array(salt.length + 4);
        input.set(salt, 0);
        input[salt.length] = (blockIdx >>> 24) & 0xff;
        input[salt.length + 1] = (blockIdx >>> 16) & 0xff;
        input[salt.length + 2] = (blockIdx >>> 8) & 0xff;
        input[salt.length + 3] = blockIdx & 0xff;

        let uPrev = hmacCompute(password, input);
        const accumulator = new Uint8Array(uPrev);  // 拷贝一份

        for (let j = 2; j <= iterations; j++) {
            const uCurr = hmacCompute(password, uPrev);
            for (let k = 0; k < 32; k++) accumulator[k] ^= uCurr[k];
            wipe(uPrev);
            uPrev = uCurr;
        }
        wipe(uPrev, input);
        result.set(accumulator, (blockIdx - 1) * 32);
        wipe(accumulator);
    }

    return result.subarray(0, keyLen);
}

// DeriveKey

// BLAKE3 风格的派生：context + 0x00 + keyMaterial 哈希后再 CTR 扩展
function deriveKey(context, keyMaterial, length) {
    // 输出长度必须是有界安全整数，NaN/小数一律拒绝；0 表示调用方明确不要输出
    requireSafeInt(length, 'DeriveKey 输出长度', 0, 0x7fffffff);
    if (length === 0) return new Uint8Array(0);

    // 构建 context + 0x00 + keyMaterial
    const ctxBytes = toBytesStrict(context, 'context');
    keyMaterial = toBytesStrict(keyMaterial, '密钥材料');
    const input = new Uint8Array(ctxBytes.length + 1 + keyMaterial.length);
    input.set(ctxBytes, 0);
    input[ctxBytes.length] = 0x00;
    input.set(keyMaterial, ctxBytes.length + 1);

    // 计算基础哈希作为派生密钥的根密钥
    const baseKey = hashSum(input);
    wipe(input);

    if (length <= 32) return baseKey.subarray(0, length);

    // 超过 32 字节用 CTR 扩展，零nonce；按 64KB 一段生成，避免为整个长度再分配一份零缓冲
    const nonce = new Uint8Array(NONCE_SIZE);
    const cipher = new BlockCipher(baseKey);
    const ctr = new CtrState(cipher, nonce, 0);
    const zeros = new Uint8Array(Math.min(65536, length));
    const out = new Uint8Array(length);
    let done = 0;
    while (done < length) {
        const n = Math.min(zeros.length, length - done);
        out.set(ctr.crypt(zeros.subarray(0, n)), done);
        done += n;
    }
    cipher.zeroize();
    wipe(baseKey);
    return out;
}

// CBC 模式

// CBC 加密，PKCS#7 填充
function cbcEncrypt(key, iv, plaintext) {
    key = toBytesStrict(key, '密钥');
    iv = toBytesStrict(iv, 'IV');
    plaintext = toBytesStrict(plaintext, '明文');
    // IV 必须是完整块长，短 IV 会在 prev 中静默补零，导致与其他端结果不一致
    if (iv.length !== BLOCK_SIZE) {
        throw new Error(`CBC: IV 必须 ${BLOCK_SIZE} 字节`);
    }
    const c = new BlockCipher(key);
    const out = new Uint8Array(plaintext.length + 32);  // 最坏情况多一个完整填充块
    const prev = new Uint8Array(32);
    prev.set(iv);

    const fullBlocks = Math.floor(plaintext.length / 32);
    const lastLen = plaintext.length - fullBlocks * 32;

    // 完整块：直接按字读出明文异或 prev，写回密文并更新 prev，省掉每块 subarray 视图
    const blk = new Uint8Array(32);
    for (let b = 0; b < fullBlocks; b++) {
        const o = b * 32;
        encryptBlockInlineRef(c,
            (readU32LE(plaintext, o) ^ readU32LE(prev, 0)) >>> 0,
            (readU32LE(plaintext, o + 4) ^ readU32LE(prev, 4)) >>> 0,
            (readU32LE(plaintext, o + 8) ^ readU32LE(prev, 8)) >>> 0,
            (readU32LE(plaintext, o + 12) ^ readU32LE(prev, 12)) >>> 0,
            (readU32LE(plaintext, o + 16) ^ readU32LE(prev, 16)) >>> 0,
            (readU32LE(plaintext, o + 20) ^ readU32LE(prev, 20)) >>> 0,
            (readU32LE(plaintext, o + 24) ^ readU32LE(prev, 24)) >>> 0,
            (readU32LE(plaintext, o + 28) ^ readU32LE(prev, 28)) >>> 0,
            blk);
        for (let w = 0; w < 8; w++) {
            const v = readU32LE(blk, w * 4);
            writeU32LE(out, o + w * 4, v);
            writeU32LE(prev, w * 4, v);
        }
    }

    // 最后一块带 PKCS#7 填充，空数据也要加一个完整块
    const padLen = 32 - lastLen;
    const last = new Uint8Array(32);
    last.set(plaintext.subarray(fullBlocks * 32), 0);
    for (let i = lastLen; i < 32; i++) last[i] = padLen;
    for (let i = 0; i < 32; i++) last[i] ^= prev[i];
    c.encryptBlock(last, out.subarray(fullBlocks * 32, fullBlocks * 32 + 32));

    c.zeroize();
    return out.subarray(0, (fullBlocks + 1) * 32);
}

// CBC 解密，常量时间校验填充
function cbcDecrypt(key, iv, ciphertext) {
    key = toBytesStrict(key, '密钥');
    iv = toBytesStrict(iv, 'IV');
    ciphertext = toBytesStrict(ciphertext, '密文');
    if (iv.length !== BLOCK_SIZE) {
        throw new Error(`CBC: IV 必须 ${BLOCK_SIZE} 字节`);
    }
    if (ciphertext.length === 0 || ciphertext.length % 32 !== 0) {
        throw new Error('CBC: 密文长度必须是 32 的整数倍');
    }
    const c = new BlockCipher(key);
    const out = new Uint8Array(ciphertext.length);
    const blocks = ciphertext.length / 32;

    // 逐块解密
    const prev = new Uint8Array(32);
    prev.set(iv);
    const dec = new Uint8Array(32);
    for (let b = 0; b < blocks; b++) {
        const o = b * 32;
        decryptBlockInlineRef(c,
            readU32LE(ciphertext, o), readU32LE(ciphertext, o + 4),
            readU32LE(ciphertext, o + 8), readU32LE(ciphertext, o + 12),
            readU32LE(ciphertext, o + 16), readU32LE(ciphertext, o + 20),
            readU32LE(ciphertext, o + 24), readU32LE(ciphertext, o + 28),
            dec);
        for (let w = 0; w < 8; w++) {
            writeU32LE(out, o + w * 4, (readU32LE(dec, w * 4) ^ readU32LE(prev, w * 4)) >>> 0);
            writeU32LE(prev, w * 4, readU32LE(ciphertext, o + w * 4));
        }
    }

    // 常量时间校验 PKCS#7 填充
    const lastOff = (blocks - 1) * 32;
    const padLen = out[lastOff + 31];
    let bad = ((((padLen - 1) >>> 31) | ((32 - padLen) >>> 31)) & 1);
    for (let i = 0; i < 32; i++) {
        const b = out[lastOff + 31 - i];
        const idxDiff = (padLen - i - 1) | 0;  // 转成有符号 32 位
        const mask = (0 - (((idxDiff >>> 31) ^ 1) & 0xff)) & 0xff;
        bad |= ((b ^ padLen) & mask) & 0xff;
    }
    if (bad !== 0) {
        c.zeroize();
        // 填充不对说明密文被改动过，解出来的明文不可信，别留在调用方能拿到的内存里
        out.fill(0);
        throw new Error('CBC: 填充不对');
    }

    c.zeroize();
    return out.subarray(0, ciphertext.length - padLen);
}

// XTS 模式

// GF(2^256) 乘 2，多项式 0x0425，进位时异或到倒数第二字节和最后一字节
function gfMul2_256(x) {
    const carry = x[0] >>> 7;
    for (let i = 0; i < 31; i++) {
        x[i] = ((x[i] << 1) | (x[i + 1] >>> 7)) & 0xff;
    }
    x[31] = (x[31] << 1) & 0xff;
    if (carry) {
        x[30] ^= 0x04;
        x[31] ^= 0x25;
    }
}

// XTS 处理，支持密文窃取
function xtsProcess(c1, c2, data, sector, encrypt) {
    const out = new Uint8Array(data.length);
    out.set(data);

    // tweak = E_key2(sector 小端填充 32 字节)
    const tweak = new Uint8Array(32);
    writeU64LE(tweak, 24, BigInt(sector));
    c2.encryptBlock(tweak, tweak);

    const fullBlocks = Math.floor(data.length / 32);
    const partial = data.length % 32;
    let processBlocks = fullBlocks;
    if (partial > 0) processBlocks = fullBlocks - 1;  // 留一块做密文窃取

    // 完整块
    const blk = new Uint8Array(32);
    for (let b = 0; b < processBlocks; b++) {
        const off = b * 32;
        for (let i = 0; i < 32; i++) blk[i] = out[off + i] ^ tweak[i];
        if (encrypt) c1.encryptBlock(blk, blk);
        else c1.decryptBlock(blk, blk);
        for (let i = 0; i < 32; i++) out[off + i] = blk[i] ^ tweak[i];
        gfMul2_256(tweak);
    }

    // 密文窃取处理最后的不完整块
    if (partial > 0 && fullBlocks >= 1) {
        const prevOff = (fullBlocks - 1) * 32;
        const lastOff = fullBlocks * 32;

        const Ppartial = new Uint8Array(32).fill(0);
        const Pprev = new Uint8Array(32);
        const CC = new Uint8Array(32);
        const PP = new Uint8Array(32);
        Ppartial.set(out.subarray(lastOff, lastOff + partial), 0);
        Pprev.set(out.subarray(prevOff, prevOff + 32));

        if (encrypt) {
            // 加密倒数第二块当 CC
            CC.set(Pprev);
            for (let i = 0; i < 32; i++) CC[i] ^= tweak[i];
            c1.encryptBlock(CC, CC);
            for (let i = 0; i < 32; i++) CC[i] ^= tweak[i];
            // CC 前 m 字节写到最后一块位置
            out.set(CC.subarray(0, partial), lastOff);
            // PP = CC 尾部 + Ppartial
            PP.set(CC.subarray(partial, 32), 0);
            PP.set(Ppartial.subarray(0, partial), 32 - partial);
            gfMul2_256(tweak);
            for (let i = 0; i < 32; i++) PP[i] ^= tweak[i];
            c1.encryptBlock(PP, PP);
            for (let i = 0; i < 32; i++) PP[i] ^= tweak[i];
            out.set(PP, prevOff);
        } else {
            // 解密：先算 tweakN1
            const tweakN1 = new Uint8Array(tweak);
            gfMul2_256(tweakN1);

            const Cpartial = new Uint8Array(32).fill(0);
            Cpartial.set(out.subarray(lastOff, lastOff + partial), 0);

            // 解密最后一整块（在 prevOff 位置）用 tweakN1
            PP.set(out.subarray(prevOff, prevOff + 32));
            for (let i = 0; i < 32; i++) PP[i] ^= tweakN1[i];
            c1.decryptBlock(PP, PP);
            for (let i = 0; i < 32; i++) PP[i] ^= tweakN1[i];
            // PP 尾部 m 字节是原明文尾部，写到最后一块
            out.set(PP.subarray(32 - partial, 32), lastOff);

            // CC = Cpartial + PP 前部，用 tweak 解密得倒数第二块明文
            CC.set(Cpartial.subarray(0, partial), 0);
            CC.set(PP.subarray(0, 32 - partial), partial);
            for (let i = 0; i < 32; i++) CC[i] ^= tweak[i];
            c1.decryptBlock(CC, CC);
            for (let i = 0; i < 32; i++) CC[i] ^= tweak[i];
            out.set(CC, prevOff);
        }
    }

    return out;
}

// XTS 扇区号是 uint64：Number 必须是安全整数，BigInt 要求落在 uint64 内。
// 负数和超范围值会被二进制补码悄悄回绕成另一个扇区号，直接拒绝
function requireSector(sector) {
    if (typeof sector === 'bigint') {
        if (sector < 0n || sector > 0xffffffffffffffffn) {
            throw new RangeError(`XTS: 扇区号超出 uint64 范围: ${sector}`);
        }
        return sector;
    }
    requireSafeInt(sector, 'XTS 扇区号', 0, Number.MAX_SAFE_INTEGER);
    return BigInt(sector);
}


// AEAD

// 从主密钥和 nonce 派生加密密钥和认证密钥
// nonce 当 HKDF 的 salt，不同 nonce 派生出完全独立的子密钥
function deriveAEADKeys(master, nonce) {
    const prk = hkdfExtract(master, nonce);
    const encKey = hkdfExpand(prk, new TextEncoder().encode('aead-key'), 32);
    const macKey = hkdfExpand(prk, new TextEncoder().encode('tag-key'), 32);
    return { encKey, macKey };
}

// 计算认证标签：HMAC(macKey, aad || ct || le64(aadLen) || le64(ctLen))，取前 16 字节
function aeadComputeTag(macKey, aad, ct) {
    const aadLen = aad.length;
    const ctLen = ct.length;
    const buf = new Uint8Array(aadLen + ctLen + 16);
    buf.set(aad, 0);
    buf.set(ct, aadLen);
    writeU64LE(buf, aadLen + ctLen, BigInt(aadLen));
    writeU64LE(buf, aadLen + ctLen + 8, BigInt(ctLen));
    const fullTag = hmacCompute(macKey, buf);
    return fullTag.subarray(0, 16);
}



// ==================== 统一对外接口 ====================
// 对外只有 execute 和 begin 两个入口，算法、参数、数据来源都放进一个请求对象，
// 内部按算法能力选择一次性或分块，调用方不需要关心该用哪种接口。

const ALG_BLOCK = 1;
const ALG_CTR = 2;
const ALG_CBC = 3;
const ALG_XTS = 4;
const ALG_AEAD = 5;
const ALG_HASH = 6;
const ALG_XOF = 7;
const ALG_MAC = 8;
const ALG_KDF = 9;
const ALG_RANDOM = 10;

const MODE_DEFAULT = 0;
const MODE_ENCRYPT = 1;
const MODE_DECRYPT = 2;
const MODE_SEAL = 3;
const MODE_OPEN = 4;
const MODE_HKDF = 1;
const MODE_PBKDF2 = 2;
const MODE_DERIVE = 3;
const MODE_RANDOM_BYTES = 1;
const MODE_RANDOM_NONCE = 2;
const MODE_RANDOM_HEALTH = 3;

const CODE_OK = 0;
const CODE_AUTH_FAIL = 1;
const CODE_ARG = -1;
const CODE_IO = -2;
const CODE_BUFFER = -3;
const CODE_RANGE = -4;
const CODE_STATE = -5;
const CODE_UNSUPPORTED = -6;
const CODE_DATA = -7;

const EMPTY_BYTES = new Uint8Array(0);

function asBytes(value) {
    if (value === undefined || value === null) return EMPTY_BYTES;
    return toBytesStrict(value, '请求字段');
}

// 统一输出，内存和回调走同一套计数
function makeSink(sink) {
    const mem = sink && sink.mem ? sink.mem : null;
    const write = sink && typeof sink.write === 'function' ? sink.write : null;
    return {
        mem,
        write,
        written: 0,
        writeBytes(bytes) {
            if (bytes.length === 0) return true;
            if (mem) {
                if (this.written + bytes.length > mem.length) return false;
                mem.set(bytes, this.written);
            } else if (write) {
                write(bytes);
            } else {
                return false;
            }
            this.written += bytes.length;
            return true;
        }
    };
}

// 逐个交出数据块：内存源只交一次，回调源读到 null 或空数组为止
function feedSource(src, onChunk) {
    if (src && src.mem) {
        if (src.mem.length > 0) onChunk(src.mem);
        return true;
    }
    if (src && typeof src.read === 'function') {
        while (true) {
            const chunk = src.read();
            if (chunk === undefined || chunk === null) break;
            const bytes = toBytesStrict(chunk, '读取数据');
            if (bytes.length === 0) break;
            onChunk(bytes);
        }
        return true;
    }
    return false;
}

// CTR 状态，计数器从任意块开始，块内可跳过若干字节
class CtrState {
    constructor(cipher, nonce, offset) {
        this.cipher = cipher;
        this.n0 = readU32LE(nonce, 0);
        this.n1 = readU32LE(nonce, 4);
        this.n2 = readU32LE(nonce, 8);
        this.n3 = readU32LE(nonce, 12);
        this.n4 = readU32LE(nonce, 16);
        this.n5 = readU32LE(nonce, 20);
        const base = BigInt(Math.floor(offset / 32));
        this.lo = Number(base & 0xffffffffn) >>> 0;
        this.hi = Number((base >> 32n) & 0xffffffffn) >>> 0;
        this.ks = new Uint8Array(32);
        this.ksPos = 32;
        // 起始位置在块内时，先生成这一块的密钥流，后续分片接着用
        const skip = offset % 32;
        if (skip !== 0) {
            this.nextKeystream(this.ks);
            this.ksPos = skip;
        }
    }

    nextKeystream(ks) {
        encryptBlockInlineRef(this.cipher, this.n0, this.n1, this.n2, this.n3,
                              this.n4, this.n5, this.lo, this.hi, ks);
        this.lo = (this.lo + 1) >>> 0;
        if (this.lo === 0) this.hi = (this.hi + 1) >>> 0;
    }

    crypt(data) {
        const out = new Uint8Array(data.length);
        let pos = 0;
        while (pos < data.length) {
            if (this.ksPos >= 32) {
                this.nextKeystream(this.ks);
                this.ksPos = 0;
            }
            const n = Math.min(32 - this.ksPos, data.length - pos);
            for (let i = 0; i < n; i++) {
                out[pos + i] = data[pos + i] ^ this.ks[this.ksPos + i];
            }
            this.ksPos += n;
            pos += n;
        }
        return out;
    }
}

// 连续完整块的 XTS 处理，tweak 推进到下一个块
function xtsCryptBlocks(c1, tweak, data, out, inOff, outOff, blocks, encrypt) {
    const blk = new Uint8Array(32);
    for (let b = 0; b < blocks; b++) {
        const iOff = inOff + b * 32;
        const oOff = outOff + b * 32;
        for (let i = 0; i < 32; i++) blk[i] = data[iOff + i] ^ tweak[i];
        if (encrypt) c1.encryptBlock(blk, blk);
        else c1.decryptBlock(blk, blk);
        for (let i = 0; i < 32; i++) out[oOff + i] = blk[i] ^ tweak[i];
        gfMul2_256(tweak);
    }
}

// XTS 密文窃取，tweak 是最后一个完整块的 tweak
function xtsStealBlocks(c1, data, out, baseOff, fullBlocks, partial, tweak, encrypt) {
    const prevOff = baseOff + (fullBlocks - 1) * 32;
    const lastOff = baseOff + fullBlocks * 32;

    const Ppartial = new Uint8Array(32);
    const Pprev = new Uint8Array(32);
    const CC = new Uint8Array(32);
    const PP = new Uint8Array(32);
    Ppartial.set(data.subarray(lastOff, lastOff + partial), 0);
    Pprev.set(data.subarray(prevOff, prevOff + 32));

    if (encrypt) {
        CC.set(Pprev);
        for (let i = 0; i < 32; i++) CC[i] ^= tweak[i];
        c1.encryptBlock(CC, CC);
        for (let i = 0; i < 32; i++) CC[i] ^= tweak[i];
        out.set(CC.subarray(0, partial), lastOff);
        PP.set(CC.subarray(partial, 32), 0);
        PP.set(Ppartial.subarray(0, partial), 32 - partial);
        gfMul2_256(tweak);
        for (let i = 0; i < 32; i++) PP[i] ^= tweak[i];
        c1.encryptBlock(PP, PP);
        for (let i = 0; i < 32; i++) PP[i] ^= tweak[i];
        out.set(PP, prevOff);
    } else {
        const tweakN1 = new Uint8Array(tweak);
        gfMul2_256(tweakN1);

        const Cpartial = new Uint8Array(32);
        Cpartial.set(data.subarray(lastOff, lastOff + partial), 0);

        PP.set(data.subarray(prevOff, prevOff + 32));
        for (let i = 0; i < 32; i++) PP[i] ^= tweakN1[i];
        c1.decryptBlock(PP, PP);
        for (let i = 0; i < 32; i++) PP[i] ^= tweakN1[i];
        out.set(PP.subarray(32 - partial, 32), lastOff);

        CC.set(Cpartial.subarray(0, partial), 0);
        CC.set(PP.subarray(0, 32 - partial), partial);
        for (let i = 0; i < 32; i++) CC[i] ^= tweak[i];
        c1.decryptBlock(CC, CC);
        for (let i = 0; i < 32; i++) CC[i] ^= tweak[i];
        out.set(CC, prevOff);
    }
}

// HMAC 增量状态，和 hmacCompute 的流程一致
function makeHmacState(key) {
    const { ipad, opad } = hmacPads(key);
    const inner = new Hash();
    inner.write(ipad);
    return { inner, opad };
}

function finishHmacState(state) {
    const innerHash = state.inner.sum();
    const outer = new Hash();
    outer.write(state.opad);
    outer.write(innerHash);
    return outer.sum();
}

// 未填 offset 时按 0 处理，避免 Number(undefined) 变成 NaN
function requestOffset(req) {
    return req.offset === undefined ? 0 : Number(req.offset);
}

// 请求校验，返回 0 表示通过
function validateRequest(req, requireSource) {
    if (!req || typeof req !== 'object') return CODE_ARG;
    const alg = req.alg | 0;
    const mode = req.mode | 0;
    if (alg < ALG_BLOCK || alg > ALG_RANDOM) return CODE_ARG;

    const key = asBytes(req.key);
    const key2 = asBytes(req.key2);
    const iv = asBytes(req.iv);
    const tag = asBytes(req.tag);
    const offset = req.offset === undefined ? 0 : requestOffset(req);
    if (!Number.isSafeInteger(offset) || offset < 0) return CODE_ARG;

    const dst = req.dst;
    const hasSink = dst && (dst.mem || typeof dst.write === 'function');
    if (!hasSink) return CODE_ARG;

    const src = req.src;
    const hasSource = src && (src.mem !== undefined && src.mem !== null || typeof src.read === 'function');
    if (requireSource && alg !== ALG_RANDOM && alg !== ALG_KDF && !hasSource) return CODE_ARG;

    // 内存源、内存目标和独立标签缓冲都按字节直接读写，非 Uint8Array 会被当成 0 或直接抛异常
    if (src && src.mem !== undefined && src.mem !== null && !(src.mem instanceof Uint8Array)) return CODE_ARG;
    if (dst && dst.mem !== undefined && dst.mem !== null && !(dst.mem instanceof Uint8Array)) return CODE_ARG;
    if (req.outTag !== undefined && req.outTag !== null && !(req.outTag instanceof Uint8Array)) return CODE_ARG;

    // 输出与输入同一块内存时，只有分组、CTR、XTS 和 CBC 加密允许
    if (src && src.mem && dst && dst.mem && src.mem === dst.mem) {
        if (alg === ALG_AEAD || alg === ALG_HASH || alg === ALG_MAC ||
            alg === ALG_XOF || alg === ALG_KDF) return CODE_ARG;
        if (alg === ALG_CBC && mode === MODE_DECRYPT) return CODE_ARG;
    }

    switch (alg) {
    case ALG_BLOCK:
        if (mode !== MODE_ENCRYPT && mode !== MODE_DECRYPT) return CODE_ARG;
        if (key.length !== KEY_SIZE) return CODE_ARG;
        if (!src || !src.mem || src.mem.length !== BLOCK_SIZE) return CODE_ARG;
        if (dst.mem && dst.mem.length < BLOCK_SIZE) return CODE_BUFFER;
        break;
    case ALG_CTR:
        if (key.length !== KEY_SIZE || iv.length !== NONCE_SIZE) return CODE_ARG;
        break;
    case ALG_CBC:
        if (mode !== MODE_ENCRYPT && mode !== MODE_DECRYPT) return CODE_ARG;
        if (key.length !== KEY_SIZE || iv.length !== BLOCK_SIZE) return CODE_ARG;
        if (offset !== 0) return CODE_UNSUPPORTED;
        if (src && src.mem && mode === MODE_DECRYPT && src.mem.length % BLOCK_SIZE !== 0) return CODE_DATA;
        break;
    case ALG_XTS:
        if (mode !== MODE_ENCRYPT && mode !== MODE_DECRYPT) return CODE_ARG;
        if (key.length !== KEY_SIZE || key2.length !== KEY_SIZE) return CODE_ARG;
        if (offset !== 0) return CODE_UNSUPPORTED;
        if (src && src.mem && src.mem.length < BLOCK_SIZE) return CODE_ARG;
        try {
            requireSector(req.sector === undefined ? 0 : req.sector);
        } catch (e) {
            return CODE_ARG;
        }
        break;
    case ALG_AEAD:
        if (mode !== MODE_SEAL && mode !== MODE_OPEN) return CODE_ARG;
        if (key.length !== KEY_SIZE || iv.length !== NONCE_SIZE) return CODE_ARG;
        if (mode === MODE_SEAL) {
            if (req.outTag && req.outTag.length < TAG_SIZE) return CODE_ARG;
        } else {
            if (tag.length !== 0 && tag.length !== TAG_SIZE) return CODE_ARG;
            if (tag.length === 0) {
                if (!src || !src.mem || src.mem.length < TAG_SIZE) return CODE_ARG;
                // 分块解密路径读不到尾部标签，输出也必须落在内存里走一次性验签
                if (!dst || !dst.mem) return CODE_ARG;
            }
        }
        break;
    case ALG_HASH:
        break;
    case ALG_XOF: {
        // 输出长度必须是有界安全整数，小数或超大值会让分块缓冲构造失败
        const outLen = Number(req.outLen);
        if (!Number.isSafeInteger(outLen) || outLen <= 0) return CODE_ARG;
        break;
    }
    case ALG_MAC:
        break;
    case ALG_KDF: {
        const outLen = Number(req.outLen);
        if (!Number.isSafeInteger(outLen) || outLen <= 0) return CODE_ARG;
        if (mode === MODE_HKDF) {
            if (outLen > 255 * 32) return CODE_ARG;
        } else if (mode === MODE_PBKDF2) {
            if (key.length === 0) return CODE_ARG;
            if (!(Number(req.iterations) >= 1)) return CODE_ARG;
        } else if (mode === MODE_DERIVE) {
            if (!src || !src.mem) return CODE_ARG;
            if (req.info === undefined || req.info === null) return CODE_ARG;
        } else {
            return CODE_ARG;
        }
        break;
    }
    case ALG_RANDOM:
        if (mode === MODE_RANDOM_BYTES) {
            const outLen = Number(req.outLen);
            if (!Number.isSafeInteger(outLen) || outLen < 0) return CODE_ARG;
        } else if (mode === MODE_RANDOM_NONCE) {
            if (dst.mem && dst.mem.length < NONCE_SIZE) return CODE_BUFFER;
        } else if (mode === MODE_RANDOM_HEALTH) {
            if (!dst.mem) return CODE_ARG;
        } else {
            return CODE_ARG;
        }
        break;
    default:
        return CODE_ARG;
    }
    return CODE_OK;
}

// 分块处理器基类，execute 和增量调用共用
class StreamProc {
    constructor(sink) {
        this.sink = makeSink(sink);
    }
    get written() {
        return this.sink.written;
    }
    update() {
        throw new Error('未实现');
    }
    finish() {
        return CODE_OK;
    }
    destroy() {}
}

class CtrProc extends StreamProc {
    constructor(req) {
        super(req.dst);
        this.key = asBytes(req.key);
        this.cipher = new BlockCipher(this.key);
        this.ctr = new CtrState(this.cipher, asBytes(req.iv), requestOffset(req));
    }
    update(data) {
        return this.sink.writeBytes(this.ctr.crypt(data));
    }
    destroy() {
        this.cipher.zeroize();
    }
}

class CbcEncProc extends StreamProc {
    constructor(req) {
        super(req.dst);
        this.key = asBytes(req.key);
        this.cipher = new BlockCipher(this.key);
        this.prev = new Uint8Array(BLOCK_SIZE);
        this.prev.set(asBytes(req.iv));
        this.carry = new Uint8Array(BLOCK_SIZE);
        this.carryLen = 0;
    }
    pushBlock(blk) {
        const x = new Uint8Array(BLOCK_SIZE);
        for (let i = 0; i < 32; i++) x[i] = blk[i] ^ this.prev[i];
        this.cipher.encryptBlock(x, x);
        this.prev.set(x);
        return this.sink.writeBytes(x);
    }
    update(data) {
        let off = 0;
        if (this.carryLen > 0) {
            const take = Math.min(32 - this.carryLen, data.length);
            this.carry.set(data.subarray(0, take), this.carryLen);
            this.carryLen += take;
            off = take;
            if (this.carryLen === 32) {
                if (!this.pushBlock(this.carry)) return false;
                this.carryLen = 0;
            }
        }
        while (off + 32 <= data.length) {
            if (!this.pushBlock(data.subarray(off, off + 32))) return false;
            off += 32;
        }
        if (off < data.length) {
            this.carry.set(data.subarray(off), 0);
            this.carryLen = data.length - off;
        }
        return true;
    }
    finish() {
        const padLen = 32 - this.carryLen;
        for (let i = this.carryLen; i < 32; i++) this.carry[i] = padLen;
        this.carryLen = 0;
        return this.pushBlock(this.carry) ? CODE_OK : CODE_BUFFER;
    }
    destroy() {
        this.cipher.zeroize();
    }
}

class CbcDecProc extends StreamProc {
    constructor(req) {
        super(req.dst);
        this.key = asBytes(req.key);
        this.cipher = new BlockCipher(this.key);
        this.prev = new Uint8Array(BLOCK_SIZE);
        this.prev.set(asBytes(req.iv));
        this.pending = new Uint8Array(BLOCK_SIZE);
        this.hasPending = false;
        this.carry = new Uint8Array(BLOCK_SIZE);
        this.carryLen = 0;
    }
    emit(blk) {
        const dec = new Uint8Array(BLOCK_SIZE);
        this.cipher.decryptBlock(blk, dec);
        for (let i = 0; i < 32; i++) dec[i] ^= this.prev[i];
        this.prev.set(blk);
        return this.sink.writeBytes(dec);
    }
    feedBlock(blk) {
        if (this.hasPending) {
            if (!this.emit(this.pending)) return false;
        }
        this.pending.set(blk);
        this.hasPending = true;
        return true;
    }
    update(data) {
        let off = 0;
        if (this.carryLen > 0) {
            const take = Math.min(32 - this.carryLen, data.length);
            this.carry.set(data.subarray(0, take), this.carryLen);
            this.carryLen += take;
            off = take;
            if (this.carryLen === 32) {
                if (!this.feedBlock(this.carry)) return false;
                this.carryLen = 0;
            }
        }
        while (off + 32 <= data.length) {
            if (!this.feedBlock(data.subarray(off, off + 32))) return false;
            off += 32;
        }
        if (off < data.length) {
            this.carry.set(data.subarray(off), 0);
            this.carryLen = data.length - off;
        }
        return true;
    }
    finish() {
        if (this.carryLen !== 0 || !this.hasPending) return CODE_DATA;
        const dec = new Uint8Array(BLOCK_SIZE);
        this.cipher.decryptBlock(this.pending, dec);
        for (let i = 0; i < 32; i++) dec[i] ^= this.prev[i];

        // 常量时间校验 PKCS#7 填充，与 C++/Go/Rust 的掩码写法保持一致
        const padLen = dec[31];
        let bad = ((((padLen - 1) >>> 31) | ((32 - padLen) >>> 31)) & 1);
        for (let i = 0; i < 32; i++) {
            const b = dec[31 - i];
            const idxDiff = (padLen - i - 1) | 0;  // 转成有符号 32 位
            const mask = (0 - (((idxDiff >>> 31) ^ 1) & 0xff)) & 0xff;
            bad |= ((b ^ padLen) & mask) & 0xff;
        }
        if (bad) return CODE_DATA;

        const plainLen = 32 - padLen;
        if (plainLen > 0 && !this.sink.writeBytes(dec.subarray(0, plainLen))) return CODE_BUFFER;
        return CODE_OK;
    }
    destroy() {
        this.cipher.zeroize();
    }
}

class XtsProc extends StreamProc {
    constructor(req) {
        super(req.dst);
        this.encrypt = (req.mode | 0) === MODE_ENCRYPT;
        this.c1 = new BlockCipher(asBytes(req.key));
        this.c2 = new BlockCipher(asBytes(req.key2));
        this.tweak = new Uint8Array(32);
        writeU64LE(this.tweak, 24, requireSector(req.sector === undefined ? 0 : req.sector));
        this.c2.encryptBlock(this.tweak, this.tweak);
        this.hold = new Uint8Array(64);
        this.holdLen = 0;
    }
    update(data) {
        // 先把上次留下的尾巴和新数据拼起来，再处理到只剩最后 32～63 字节
        const combined = new Uint8Array(this.holdLen + data.length);
        combined.set(this.hold.subarray(0, this.holdLen), 0);
        combined.set(data, this.holdLen);

        let view = combined;
        while (view.length > 63) {
            let procBytes = Math.floor((view.length - 32) / 32) * 32;
            if (procBytes > 1024 * 1024) procBytes = 1024 * 1024;
            const out = new Uint8Array(procBytes);
            xtsCryptBlocks(this.c1, this.tweak, view, out, 0, 0, procBytes / 32, this.encrypt);
            if (!this.sink.writeBytes(out)) return false;
            view = view.subarray(procBytes);
        }

        this.holdLen = view.length;
        this.hold.set(view, 0);
        return true;
    }
    finish() {
        if (this.holdLen < 32) return CODE_DATA;
        const out = new Uint8Array(this.holdLen);
        const fullBlocks = Math.floor(this.holdLen / 32);
        const partial = this.holdLen % 32;
        let processBlocks = fullBlocks;
        if (partial > 0) processBlocks = fullBlocks - 1;
        if (processBlocks > 0) {
            xtsCryptBlocks(this.c1, this.tweak, this.hold, out, 0, 0, processBlocks, this.encrypt);
        }
        if (partial > 0) {
            xtsStealBlocks(this.c1, this.hold, out, 0, fullBlocks, partial, this.tweak, this.encrypt);
        }
        return this.sink.writeBytes(out) ? CODE_OK : CODE_BUFFER;
    }
    destroy() {
        this.c1.zeroize();
        this.c2.zeroize();
    }
}

class HashProc extends StreamProc {
    constructor(req) {
        super(req.dst);
        this.hash = new Hash();
    }
    update(data) {
        this.hash.write(data);
        return true;
    }
    finish() {
        return this.sink.writeBytes(this.hash.sum()) ? CODE_OK : CODE_BUFFER;
    }
}

class MacProc extends StreamProc {
    constructor(req) {
        super(req.dst);
        this.hmac = makeHmacState(asBytes(req.key));
    }
    update(data) {
        this.hmac.inner.write(data);
        return true;
    }
    finish() {
        return this.sink.writeBytes(finishHmacState(this.hmac)) ? CODE_OK : CODE_BUFFER;
    }
}

class XofProc extends StreamProc {
    constructor(req) {
        super(req.dst);
        this.hash = new Hash();
        this.outLen = Number(req.outLen);
        this.offset = requestOffset(req);
    }
    update(data) {
        this.hash.write(data);
        return true;
    }
    finish() {
        if (this.outLen <= 0) return CODE_OK;
        const state = this.hash.sum();
        const cipher = new BlockCipher(state);
        const ctr = new CtrState(cipher, new Uint8Array(NONCE_SIZE), this.offset);
        const zeros = new Uint8Array(Math.min(65536, this.outLen));
        let done = 0;
        let ok = true;
        while (done < this.outLen) {
            const n = Math.min(zeros.length, this.outLen - done);
            if (!this.sink.writeBytes(ctr.crypt(zeros.subarray(0, n)))) {
                ok = false;
                break;
            }
            done += n;
        }
        cipher.zeroize();
        return ok ? CODE_OK : CODE_BUFFER;
    }
}

class AeadSealProc extends StreamProc {
    constructor(req) {
        super(req.dst);
        this.key = asBytes(req.key);
        this.nonce = asBytes(req.iv);
        this.ad = asBytes(req.ad);
        this.outTag = req.outTag || null;
        const sub = deriveAEADKeys(this.key, this.nonce);
        this.encKey = sub.encKey;
        this.macKey = sub.macKey;
        this.cipher = new BlockCipher(this.encKey);
        this.ctr = new CtrState(this.cipher, this.nonce, requestOffset(req));
        this.hmac = makeHmacState(this.macKey);
        if (this.ad.length > 0) this.hmac.inner.write(this.ad);
        this.ctLen = 0;
    }
    update(data) {
        const ct = this.ctr.crypt(data);
        if (!this.sink.writeBytes(ct)) return false;
        this.hmac.inner.write(ct);
        this.ctLen += ct.length;
        return true;
    }
    finish() {
        const lenBuf = new Uint8Array(16);
        writeU64LE(lenBuf, 0, BigInt(this.ad.length));
        writeU64LE(lenBuf, 8, BigInt(this.ctLen));
        this.hmac.inner.write(lenBuf);
        const tag = finishHmacState(this.hmac).subarray(0, TAG_SIZE);
        let ok;
        if (this.outTag) {
            this.outTag.set(tag, 0);
            ok = true;
        } else {
            ok = this.sink.writeBytes(tag);
        }
        wipe(this.encKey, this.macKey);
        return ok ? CODE_OK : CODE_BUFFER;
    }
    destroy() {
        this.cipher.zeroize();
        wipe(this.encKey, this.macKey);
    }
}

class AeadOpenProc extends StreamProc {
    constructor(req) {
        super(req.dst);
        this.key = asBytes(req.key);
        this.nonce = asBytes(req.iv);
        this.ad = asBytes(req.ad);
        this.expected = asBytes(req.tag);
        const sub = deriveAEADKeys(this.key, this.nonce);
        this.encKey = sub.encKey;
        this.macKey = sub.macKey;
        this.cipher = new BlockCipher(this.encKey);
        this.ctr = new CtrState(this.cipher, this.nonce, requestOffset(req));
        this.hmac = makeHmacState(this.macKey);
        if (this.ad.length > 0) this.hmac.inner.write(this.ad);
        this.ctLen = 0;
    }
    update(data) {
        this.hmac.inner.write(data);
        this.ctLen += data.length;
        return this.sink.writeBytes(this.ctr.crypt(data));
    }
    finish() {
        const lenBuf = new Uint8Array(16);
        writeU64LE(lenBuf, 0, BigInt(this.ad.length));
        writeU64LE(lenBuf, 8, BigInt(this.ctLen));
        this.hmac.inner.write(lenBuf);
        const tag = finishHmacState(this.hmac).subarray(0, TAG_SIZE);
        const ok = constantTimeCompare(tag, this.expected);
        wipe(this.encKey, this.macKey);
        return ok ? CODE_OK : CODE_AUTH_FAIL;
    }
    destroy() {
        this.cipher.zeroize();
        wipe(this.encKey, this.macKey);
    }
}

function createProc(req) {
    switch (req.alg | 0) {
    case ALG_CTR: return new CtrProc(req);
    case ALG_CBC:
        return (req.mode | 0) === MODE_ENCRYPT ? new CbcEncProc(req) : new CbcDecProc(req);
    case ALG_XTS: return new XtsProc(req);
    case ALG_AEAD:
        return (req.mode | 0) === MODE_SEAL ? new AeadSealProc(req) : new AeadOpenProc(req);
    case ALG_HASH: return new HashProc(req);
    case ALG_XOF: return new XofProc(req);
    case ALG_MAC: return new MacProc(req);
    default: return null;
    }
}

// 生成随机字节，依赖运行环境的 Web Crypto
function apiRandomBytes(length) {
    const out = new Uint8Array(length);
    let g = null;
    if (typeof globalThis !== 'undefined' && globalThis.crypto) g = globalThis.crypto;
    if (!g && typeof require === 'function') {
        try { g = require('crypto').webcrypto; } catch (e) { g = null; }
    }
    if (!g || typeof g.getRandomValues !== 'function') return null;
    for (let off = 0; off < length; off += 65536) {
        g.getRandomValues(out.subarray(off, Math.min(length, off + 65536)));
    }
    return out;
}

// 执行一次完整请求
function execute(req) {
    let code;
    try {
        code = validateRequest(req, true);
    } catch (e) {
        // 入参类型不对时校验函数会抛异常，这里统一折算成参数错误码
        return { code: CODE_ARG, processed: 0, written: 0 };
    }
    if (code !== CODE_OK) return { code, processed: 0, written: 0 };

    const alg = req.alg | 0;
    const mode = req.mode | 0;
    const src = req.src;
    const dst = req.dst;
    const sink = makeSink(dst);
    const memoryPair = src && src.mem && dst && dst.mem;

    try {
        if (alg === ALG_BLOCK) {
            const c = new BlockCipher(asBytes(req.key));
            const out = new Uint8Array(BLOCK_SIZE);
            if (mode === MODE_ENCRYPT) c.encryptBlock(src.mem, out);
            else c.decryptBlock(src.mem, out);
            c.zeroize();
            if (!sink.writeBytes(out)) return { code: CODE_BUFFER, processed: 0, written: sink.written };
            return { code: CODE_OK, processed: BLOCK_SIZE, written: sink.written };
        }

        if (alg === ALG_RANDOM) {
            if (mode === MODE_RANDOM_HEALTH) {
                // 浏览器/Node 没有库内 DRBG，健康检测不适用
                return { code: CODE_UNSUPPORTED, processed: 0, written: 0 };
            }
            const len = mode === MODE_RANDOM_NONCE ? NONCE_SIZE : Number(req.outLen);
            if (len <= 0) return { code: CODE_OK, processed: 0, written: 0 };
            const bytes = apiRandomBytes(len);
            if (!bytes) return { code: CODE_UNSUPPORTED, processed: 0, written: 0 };
            if (!sink.writeBytes(bytes)) return { code: CODE_BUFFER, processed: 0, written: sink.written };
            return { code: CODE_OK, processed: len, written: sink.written };
        }

        if (alg === ALG_KDF) {
            const outLen = Number(req.outLen);
            let out;
            if (mode === MODE_HKDF) {
                out = hkdf(asBytes(req.key), asBytes(req.salt), asBytes(req.info), outLen);
            } else if (mode === MODE_PBKDF2) {
                out = pbkdf2(asBytes(req.key), asBytes(req.salt), Number(req.iterations), outLen);
            } else {
                out = deriveKey(asBytes(req.info), asBytes(req.src.mem), outLen);
            }
            if (!sink.writeBytes(out)) return { code: CODE_BUFFER, processed: 0, written: sink.written };
            return { code: CODE_OK, processed: src && src.mem ? src.mem.length : 0, written: sink.written };
        }

        // 内存到内存走一次性直通，其余走分块处理器
        if (memoryPair) {
            if (alg === ALG_CTR) {
                const c = new BlockCipher(asBytes(req.key));
                const ctr = new CtrState(c, asBytes(req.iv), requestOffset(req));
                const out = ctr.crypt(src.mem);
                c.zeroize();
                if (!sink.writeBytes(out)) return { code: CODE_BUFFER, processed: 0, written: sink.written };
                return { code: CODE_OK, processed: src.mem.length, written: sink.written };
            }
            if (alg === ALG_CBC) {
                const out = mode === MODE_ENCRYPT
                    ? cbcEncrypt(asBytes(req.key), asBytes(req.iv), src.mem)
                    : cbcDecrypt(asBytes(req.key), asBytes(req.iv), src.mem);
                if (!sink.writeBytes(out)) return { code: CODE_BUFFER, processed: 0, written: sink.written };
                return { code: CODE_OK, processed: src.mem.length, written: sink.written };
            }
            if (alg === ALG_XTS) {
                const c1 = new BlockCipher(asBytes(req.key));
                const c2 = new BlockCipher(asBytes(req.key2));
                const out = xtsProcess(c1, c2, src.mem,
                    requireSector(req.sector === undefined ? 0 : req.sector), mode === MODE_ENCRYPT);
                c1.zeroize();
                c2.zeroize();
                if (!sink.writeBytes(out)) return { code: CODE_BUFFER, processed: 0, written: sink.written };
                return { code: CODE_OK, processed: src.mem.length, written: sink.written };
            }
            if (alg === ALG_AEAD) {
                const sub = deriveAEADKeys(asBytes(req.key), asBytes(req.iv));
                try {
                    if (mode === MODE_SEAL) {
                        const c = new BlockCipher(sub.encKey);
                        const ctr = new CtrState(c, asBytes(req.iv), requestOffset(req));
                        const ct = ctr.crypt(src.mem);
                        c.zeroize();
                        const tag = aeadComputeTag(sub.macKey, asBytes(req.ad), ct);
                        let ok = sink.writeBytes(ct);
                        if (ok) {
                            if (req.outTag) {
                                req.outTag.set(tag, 0);
                            } else {
                                ok = sink.writeBytes(tag);
                            }
                        }
                        if (!ok) return { code: CODE_BUFFER, processed: 0, written: sink.written };
                        return { code: CODE_OK, processed: src.mem.length, written: sink.written };
                    }
                    const tagIn = asBytes(req.tag);
                    const ctLen = tagIn.length === TAG_SIZE ? src.mem.length : src.mem.length - TAG_SIZE;
                    const ct = src.mem.subarray(0, ctLen);
                    const expected = tagIn.length === TAG_SIZE ? tagIn : src.mem.subarray(ctLen);
                    const actual = aeadComputeTag(sub.macKey, asBytes(req.ad), ct);
                    if (!constantTimeCompare(actual, expected)) {
                        return { code: CODE_AUTH_FAIL, processed: 0, written: 0 };
                    }
                    const c = new BlockCipher(sub.encKey);
                    const ctr = new CtrState(c, asBytes(req.iv), requestOffset(req));
                    const pt = ctr.crypt(ct);
                    c.zeroize();
                    if (!sink.writeBytes(pt)) return { code: CODE_BUFFER, processed: 0, written: sink.written };
                    return { code: CODE_OK, processed: ctLen, written: sink.written };
                } finally {
                    wipe(sub.encKey, sub.macKey);
                }
            }
            if (alg === ALG_HASH) {
                if (!sink.writeBytes(hashSum(src.mem))) {
                    return { code: CODE_BUFFER, processed: 0, written: sink.written };
                }
                return { code: CODE_OK, processed: src.mem.length, written: sink.written };
            }
            if (alg === ALG_MAC) {
                if (!sink.writeBytes(hmacCompute(asBytes(req.key), src.mem))) {
                    return { code: CODE_BUFFER, processed: 0, written: sink.written };
                }
                return { code: CODE_OK, processed: src.mem.length, written: sink.written };
            }
            if (alg === ALG_XOF) {
                const state = hashSum(src.mem);
                const cipher = new BlockCipher(state);
                const ctr = new CtrState(cipher, new Uint8Array(NONCE_SIZE), requestOffset(req));
                const outLen = Number(req.outLen);
                const zeros = new Uint8Array(Math.min(65536, outLen));
                let done = 0;
                let ok = true;
                while (done < outLen) {
                    const n = Math.min(zeros.length, outLen - done);
                    if (!sink.writeBytes(ctr.crypt(zeros.subarray(0, n)))) {
                        ok = false;
                        break;
                    }
                    done += n;
                }
                cipher.zeroize();
                if (!ok) return { code: CODE_BUFFER, processed: 0, written: sink.written };
                return { code: CODE_OK, processed: src.mem.length, written: sink.written };
            }
        }

        // 分块路径
        const proc = createProc(req);
        if (!proc) return { code: CODE_UNSUPPORTED, processed: 0, written: 0 };
        let processed = 0;
        let feedOk = true;
        try {
            feedSource(src, (chunk) => {
                if (!feedOk) return;
                if (!proc.update(chunk)) {
                    feedOk = false;
                    return;
                }
                processed += chunk.length;
            });
            if (!feedSourceOk(src) && processed === 0) {
                // 没有可用的数据源
                return { code: CODE_ARG, processed: 0, written: proc.written };
            }
            if (!feedOk) return { code: CODE_BUFFER, processed, written: proc.written };
            const finishCode = proc.finish();
            return { code: finishCode, processed, written: proc.written };
        } finally {
            proc.destroy();
        }
    } catch (e) {
        return { code: CODE_DATA, processed: 0, written: sink.written };
    }
}

// feedSource 是否拿到了合法数据源
function feedSourceOk(src) {
    return !!(src && (src.mem || typeof src.read === 'function'));
}

// 增量调用，只支持本身能分块的算法
function begin(req) {
    let code;
    try {
        code = validateRequest(req, false);
    } catch (e) {
        // 入参类型不对时校验函数会抛异常，这里统一折算成参数错误码
        return { code: CODE_ARG, ctx: null };
    }
    if (code !== CODE_OK) return { code, ctx: null };
    if ((req.alg | 0) === ALG_AEAD && (req.mode | 0) === MODE_OPEN &&
        asBytes(req.tag).length !== TAG_SIZE) {
        return { code: CODE_ARG, ctx: null };
    }
    const proc = createProc(req);
    if (!proc) return { code: CODE_UNSUPPORTED, ctx: null };
    const ctx = {
        proc,
        processed: 0,
        finished: false,
        destroyed: false,
        update(src) {
            if (this.finished) return { code: CODE_STATE, processed: this.processed, written: this.proc.written };
            let ok = true;
            feedSource(src, (chunk) => {
                if (!ok) return;
                if (!this.proc.update(chunk)) {
                    ok = false;
                    return;
                }
                this.processed += chunk.length;
            });
            if (!feedSourceOk(src) && this.processed === 0) {
                return { code: CODE_ARG, processed: 0, written: this.proc.written };
            }
            return { code: ok ? CODE_OK : CODE_BUFFER, processed: this.processed, written: this.proc.written };
        },
        finish() {
            if (this.finished) return { code: CODE_STATE, processed: this.processed, written: this.proc.written };
            this.finished = true;
            const finishCode = this.proc.finish();
            return { code: finishCode, processed: this.proc.written, written: this.proc.written };
        },
        free() {
            this.finished = true;
            // 收尾后也要抹掉密钥材料，重复调用只抹一次
            if (!this.destroyed) {
                this.destroyed = true;
                this.proc.destroy();
            }
        }
    };
    return { code: CODE_OK, ctx };
}

// 导出接口

return {
    // 常量
    BLOCK_SIZE,
    KEY_SIZE,
    NONCE_SIZE,
    TAG_SIZE,
    ROUNDS,

    ALG_BLOCK, ALG_CTR, ALG_CBC, ALG_XTS, ALG_AEAD, ALG_HASH, ALG_XOF, ALG_MAC, ALG_KDF, ALG_RANDOM,
    MODE_DEFAULT, MODE_ENCRYPT, MODE_DECRYPT, MODE_SEAL, MODE_OPEN,
    MODE_HKDF, MODE_PBKDF2, MODE_DERIVE,
    MODE_RANDOM_BYTES, MODE_RANDOM_NONCE, MODE_RANDOM_HEALTH,
    CODE_OK, CODE_AUTH_FAIL, CODE_ARG, CODE_IO, CODE_BUFFER, CODE_RANGE, CODE_STATE,
    CODE_UNSUPPORTED, CODE_DATA,

    // 唯一入口
    execute,
    begin,
};

}));
