// Bastion 分组密码库

package bastion

import (
	"crypto/subtle"
	"encoding/binary"
	"fmt"
	"io"
	"math/bits"
	"runtime"
	"sync"
	"unsafe"
)

// 常量

const blockSize = 32 // 256 位分组

const nonceSize = 24 // 192 位 nonce，CTR/AEAD 用

const ctrCounterSize = 24 // counter 块中 nonce 占 24 字节，后 8 字节为计数器

const (
	gcmNonceSize = 24 // 192 位 nonce
	tagSize      = 16 // 128 位认证标签，半轮 Bastion 置换 HMAC
)

const hmacBlockSize = hashBlockSize // HMAC 密钥块按哈希压缩块长度补零

const (
	hashBlockSize = 64 // 512 位压缩块
	hashSize      = 32 // 256 位摘要
)

const (
	kdfHashLen = 32 // HMAC-Bastion 输出 32 字节
)

const defaultRounds = 16 // 默认轮数

// 32字节块拆成8个uint32
const blockWords = blockSize / 4

// maxRoundKeys 够放下输入白化 + 16轮 + 输出白化
const maxRoundKeys = (defaultRounds + 2) * 4

// 并行加密相关常量：64KB 以上启用多核，每 worker 至少 1024 块，最多 8 个 worker
const (
	parallelThreshold  = 64 << 10 // 64KB 以上启用多核并行
	minBlocksPerWorker = 1024     // 每 worker 至少 1024 块（32KB），避免 goroutine 调度开销超过收益
	maxWorkers         = 8        // 最多 8 个 worker，防止过度并行
)

// maxEmptyReads 流式读取时容忍的连续空读次数：io.Reader 允许返回 (0, nil)，
// 但连续空读不代表 EOF，一直读下去就是死循环，超过次数按 io.ErrNoProgress 报错
const maxEmptyReads = 100

// GF(2^8) 不可约多项式: x^8 + x^5 + x^3 + x^2 + 1 (0x12D)
const gf8Poly byte = 0x2D

// 固定旋转常数，是这套算法的核心"配方"，改一个安全性就变了
// G_Mix: 主扩散旋转
const (
	gmR1 = 13
	gmR2 = 19
	gmR3 = 23
	gmR4 = 29
)

// G_Mix: 加法旋转绑定（消除单轮差分权重=0路径）
const (
	gmR5 = 7 // 与GM_R1=13互补
	gmR6 = 11
	gmR7 = 5
	gmR8 = 15
)

// H_Mix: 辅助扩散旋转
const (
	hmR1 = 9
	hmR2 = 17
	hmR3 = 21
	hmR4 = 27
)

// H_Mix: 加法旋转绑定
const (
	hmR5 = 3 // 与HM_R1=9互补
	hmR6 = 11
	hmR7 = 7
	hmR8 = 13
)

// G_Mix: 折回XOR旋转常数（s4→s0短路反馈，打破单向数据流）
const gmR9 = 17

// H_Mix: 折回XOR旋转常数
const hmR9 = 25

// 全局变量与初始化

// streamBufPool 4MB 缓冲池，流式加解密分块用
var streamBufPool = sync.Pool{
	New: func() interface{} {
		b := make([]byte, 4*1024*1024) // 4MB
		return &b
	},
}

// sboxDeltas 4 个 S 盒的 delta 常数（密钥扩展用前 4 个 S0-S3）
var sboxDeltas = [4]byte{0x00, 0x5A, 0xB4, 0x2D}

// 预移位 S 盒查找表，消除运行时移位，init 后 S 盒原始数据不再需要
var sbox0T0, sbox1T8, sbox2T16, sbox3T24 [256]uint32

// 圆周率 π 派生的固定轮常数，16 轮 × 8 个 uint32
// 取自 π 的十六进制小数部分连续截取，每 8 个字符一个 32 位字，全局固定公开
var roundConstants = [defaultRounds][8]uint32{
	{0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344, 0xA4093822, 0x299F31D0, 0x082EFA98, 0xEC4E6C89},
	{0x452821E6, 0x38D01377, 0xBE5466CF, 0x34E90C6C, 0xC0AC29B7, 0xC97C50DD, 0x3F84D5B5, 0xB5470917},
	{0x9216D5D9, 0x8979FB1B, 0xD1310BA6, 0x98DFB5AC, 0x2FFD72DB, 0xD01ADFB7, 0xB8E1AFED, 0x6A267E96},
	{0xBA7C9045, 0xF12C7F99, 0x24A19947, 0xB3916CF7, 0x0801F2E2, 0x858EFC16, 0x636920D8, 0x71574E69},
	{0xA458FEA3, 0xF4933D7E, 0x0D95748F, 0x728EB658, 0x718BCD58, 0x82154AEE, 0x7B54A41D, 0xC25A59B5},
	{0x9C30D539, 0x2AF26013, 0xC5D1B023, 0x286085F0, 0xCA417918, 0xB8DB38EF, 0x8E79DCB0, 0x603A180E},
	{0x6C9E0E8B, 0xB01E8A3E, 0xD71577C1, 0xBD314B27, 0x78AF2FDA, 0x55605C60, 0xE65525F3, 0xAA55AB94},
	{0x57489862, 0x63E81440, 0x55CA396A, 0x2AAB10B6, 0xB4CC5C34, 0x1141E8CE, 0xA15486AF, 0x7C72E993},
	{0xB3EE1411, 0x636FBC2A, 0x2BA9C55D, 0x741831F6, 0xCE5C3E16, 0x9B87931E, 0xAFD6BA33, 0x6C24CF5C},
	{0x7A325381, 0x28958677, 0x3B8F4898, 0x6B4BB9AF, 0xC4BFE81B, 0x66282193, 0x61D809CC, 0xFB21A991},
	{0x487CAC60, 0x5DEC8032, 0xEF845D5D, 0xE98575B1, 0xDC262302, 0xEB651B88, 0x23893E81, 0xD396ACC5},
	{0x0F6D6FF3, 0x83F44239, 0x2E0B4482, 0xA4842004, 0x69C8F04A, 0x9E1F9B5E, 0x21C66842, 0xF6E96C9A},
	{0x670C9C61, 0xABD388F0, 0x6A51A0D2, 0xD8542F68, 0x960FA728, 0xAB5133A3, 0x6EEF0B6C, 0x137A3BE4},
	{0xBA3BF050, 0x7EFB2A98, 0xA1F1651D, 0x39AF0176, 0x66CA593E, 0x82430E88, 0x8CEE8619, 0x456F9FB4},
	{0x7D84A5C3, 0x3B8B5EBE, 0xE06F75D8, 0x85C12073, 0x401A449F, 0x56C16AA6, 0x4ED3AA62, 0x363F7706},
	{0x1BFEDF72, 0x429B023D, 0x37D0D724, 0xD00A1248, 0xDB0FEAD3, 0x49F1C09B, 0x075372C9, 0x80991B7B},
}

// 末块封口常数（π 派生的固定常数）
// 末块压缩时加进待加密的链值，标记这是最后一块，阻断长度扩展
var finalConst = [8]uint32{
	0x8F02C1BA, 0xB7ED2F35, 0x61711891, 0xDE7A9041, 0x758EDD75, 0x47708A47, 0x07B0E7A5, 0x4B91FB25,
}

// hashSealT 4 条链共用的末块封口常数，按 [字][链] 布局
var hashSealT = [8][4]uint32{
	{finalConst[0], finalConst[0], finalConst[0], finalConst[0]},
	{finalConst[1], finalConst[1], finalConst[1], finalConst[1]},
	{finalConst[2], finalConst[2], finalConst[2], finalConst[2]},
	{finalConst[3], finalConst[3], finalConst[3], finalConst[3]},
	{finalConst[4], finalConst[4], finalConst[4], finalConst[4]},
	{finalConst[5], finalConst[5], finalConst[5], finalConst[5]},
	{finalConst[6], finalConst[6], finalConst[6], finalConst[6]},
	{finalConst[7], finalConst[7], finalConst[7], finalConst[7]},
}

// hashFeedConst 前馈常数：π 十六进制小数第 129–136 个字（紧接 128 个轮常数之后）
// 前馈改为异或 (旧链值 + 常数)，使置换输出为 0 时不再直接得到不动点
var hashFeedConst = [8]uint32{
	0x25D479D8, 0xF6E8DEF7, 0xE3FE501A, 0xB6794C3B,
	0x976CE0BD, 0x04C006BA, 0xC1A94FB6, 0x409F60C4,
}

// hashFeedT 4 条链共用的前馈常数，按 [字][链] 布局
var hashFeedT = [8][4]uint32{
	{hashFeedConst[0], hashFeedConst[0], hashFeedConst[0], hashFeedConst[0]},
	{hashFeedConst[1], hashFeedConst[1], hashFeedConst[1], hashFeedConst[1]},
	{hashFeedConst[2], hashFeedConst[2], hashFeedConst[2], hashFeedConst[2]},
	{hashFeedConst[3], hashFeedConst[3], hashFeedConst[3], hashFeedConst[3]},
	{hashFeedConst[4], hashFeedConst[4], hashFeedConst[4], hashFeedConst[4]},
	{hashFeedConst[5], hashFeedConst[5], hashFeedConst[5], hashFeedConst[5]},
	{hashFeedConst[6], hashFeedConst[6], hashFeedConst[6], hashFeedConst[6]},
	{hashFeedConst[7], hashFeedConst[7], hashFeedConst[7], hashFeedConst[7]},
}

func init() {
	base := genSbox()

	// 生成预移位表 S0-S3，用临时 sboxes，init 完不再保留原始 S 盒
	var sboxes [4][256]byte
	for i := 0; i < 4; i++ {
		delta := sboxDeltas[i]
		for j := 0; j < 256; j++ {
			sboxes[i][j] = base[j] ^ delta
		}
	}

	for i := 0; i < 256; i++ {
		sbox0T0[i] = uint32(sboxes[0][i])
		sbox1T8[i] = uint32(sboxes[1][i]) << 8
		sbox2T16[i] = uint32(sboxes[2][i]) << 16
		sbox3T24[i] = uint32(sboxes[3][i]) << 24
	}

	// 本包依赖小端序，大端序上 unsafe.Pointer 转 *[8]uint32 会得到错误结果，启动时断言
	if binary.LittleEndian.Uint32([]byte{0x01, 0x00, 0x00, 0x00}) != 1 {
		panic("bastion: little-endian platform required")
	}
}

// rotr32 循环右移，正向 ARX 路径统一用右旋
func rotr32(x uint32, r int) uint32 { return bits.RotateLeft32(x, -r) }

// rotl32 循环左移，解密时用，是 rotr32 的逆运算
func rotl32(x uint32, r int) uint32 { return bits.RotateLeft32(x, r) }

// xmxFinalize MurmurHash3 的 finalizer，代数次数高且常数时间
func xmxFinalize(x uint32) uint32 {
	x ^= x >> 16
	x *= 0x45d9f3b
	x ^= x >> 16
	x *= 0x45d9f3b
	x ^= x >> 16
	return x
}

// S盒构造

// gf8Mul GF(2^8) 乘法
func gf8Mul(a, b byte) byte {
	var result byte = 0
	for i := 0; i < 8; i++ {
		if (b & 1) != 0 {
			result ^= a
		}
		carry := a & 0x80
		a <<= 1
		if carry != 0 {
			a ^= gf8Poly
		}
		b >>= 1
	}
	return result
}

// gf8Inv GF(2^8) 求逆元，Fermat 小定理，0→0
func gf8Inv(a byte) byte {
	if a == 0 {
		return 0
	}
	result := byte(1)
	base := a
	for exp := 254; exp > 0; exp >>= 1 {
		if exp&1 != 0 {
			result = gf8Mul(result, base)
		}
		base = gf8Mul(base, base)
	}
	return result
}

// affineBastion Bastion 仿射变换，非循环矩阵 v2 改进版
func affineBastion(x byte) byte {
	b0 := int((x >> 0) & 1)
	b1 := int((x >> 1) & 1)
	b2 := int((x >> 2) & 1)
	b3 := int((x >> 3) & 1)
	b4 := int((x >> 4) & 1)
	b5 := int((x >> 5) & 1)
	b6 := int((x >> 6) & 1)
	b7 := int((x >> 7) & 1)

	y0 := b7 ^ b5 ^ b4 ^ b3 ^ b1 ^ 1
	y1 := b7 ^ b6 ^ b4 ^ b3 ^ b2
	y2 := b6 ^ b5 ^ b3 ^ b2 ^ b1 ^ 1
	y3 := b5 ^ b4 ^ b2 ^ b1 ^ b0 ^ 1
	y4 := b7 ^ b4 ^ b3 ^ b1 ^ b0
	y5 := b7 ^ b6 ^ b3 ^ b2 ^ b0 ^ 1
	y6 := b6 ^ b5 ^ b2 ^ b1 ^ b0
	y7 := b7 ^ b5 ^ b4 ^ b0 ^ 1

	return byte((y0 & 1) | ((y1 & 1) << 1) | ((y2 & 1) << 2) | ((y3 & 1) << 3) |
		((y4 & 1) << 4) | ((y5 & 1) << 5) | ((y6 & 1) << 6) | ((y7 & 1) << 7))
}

// genSbox 生成 Bastion 基础 S 盒：S(x) = affine(inv(x))
func genSbox() [256]byte {
	var result [256]byte
	for i := 0; i < 256; i++ {
		inv := gf8Inv(byte(i))
		result[i] = affineBastion(inv)
	}
	return result
}

// sboxWordApply32 对 uint32 做 S0-S3 S 盒替换，密钥扩展用
func sboxWordApply32(v uint32) uint32 {
	return sbox3T24[byte(v>>24)] | sbox2T16[byte(v>>16)] | sbox1T8[byte(v>>8)] | sbox0T0[byte(v)]
}

// 分组密码核心

// blockCipher Bastion 分组密码实例
type blockCipher struct {
	rounds    int
	roundKeys [(defaultRounds + 2) * 4]uint64 // (rounds+2)*4 个uint64：输入白化 + 16轮 + 输出白化
}

// newCipher 创建 Bastion 分组密码实例，仅支持 32 字节密钥
func newCipher(key []byte) (*blockCipher, error) {
	if len(key) != 32 {
		return nil, fmt.Errorf("bastion: invalid key size %d (must be 32 bytes)", len(key))
	}
	c := &blockCipher{
		rounds: defaultRounds,
	}
	c.expandKey(key)
	return c, nil
}

// encryptBlockInline 在寄存器变量上跑完整加密，供 Encrypt 和 cbcEncryptBlock 复用
func encryptBlockInline(s0, s1, s2, s3, s4, s5, s6, s7 uint32, rounds int, keys *[maxRoundKeys]uint64) (uint32, uint32, uint32, uint32, uint32, uint32, uint32, uint32) {
	// 输入白化：解包 uint64 轮密钥为 uint32
	s0 ^= uint32(keys[0])
	s1 ^= uint32(keys[0] >> 32)
	s2 ^= uint32(keys[1])
	s3 ^= uint32(keys[1] >> 32)
	s4 ^= uint32(keys[2])
	s5 ^= uint32(keys[2] >> 32)
	s6 ^= uint32(keys[3])
	s7 ^= uint32(keys[3] >> 32)

	ki := 4
	for r := 0; r < rounds; r++ {
		// ColumnMix：奇偶轮交替G/H Mix（全部在 uint32 寄存器变量上操作）
		if r&1 == 0 {
			// G_Mix(0,2,4,6) + G_Mix(1,3,5,7)（旋转加法绑定）
			s0 += rotr32(s2, gmR5)
			s1 += rotr32(s3, gmR5)
			s6 ^= s0
			s7 ^= s1
			s6 = rotr32(s6, gmR1)
			s7 = rotr32(s7, gmR1)

			s4 += rotr32(s6, gmR6)
			s5 += rotr32(s7, gmR6)
			s2 ^= s4
			s3 ^= s5
			s2 = rotr32(s2, gmR2)
			s3 = rotr32(s3, gmR2)

			// 折回XOR：s4→s0短路反馈，打破单向数据流
			s0 ^= rotr32(s4, gmR9)
			s1 ^= rotr32(s5, gmR9)

			s0 += rotr32(s2, gmR7)
			s1 += rotr32(s3, gmR7)
			s6 ^= s0
			s7 ^= s1
			s6 = rotr32(s6, gmR3)
			s7 = rotr32(s7, gmR3)

			s4 += rotr32(s6, gmR8)
			s5 += rotr32(s7, gmR8)
			s2 ^= s4
			s3 ^= s5
			s2 = rotr32(s2, gmR4)
			s3 = rotr32(s3, gmR4)
		} else {
			// H_Mix(0,2,4,6) + H_Mix(1,3,5,7)（旋转加法绑定）
			s0 += rotr32(s2, hmR5)
			s1 += rotr32(s3, hmR5)
			s6 ^= s0
			s7 ^= s1
			s6 = rotr32(s6, hmR1)
			s7 = rotr32(s7, hmR1)

			s4 += rotr32(s6, hmR6)
			s5 += rotr32(s7, hmR6)
			s2 ^= s4
			s3 ^= s5
			s2 = rotr32(s2, hmR2)
			s3 = rotr32(s3, hmR2)

			// 折回XOR：s4→s0短路反馈
			s0 ^= rotr32(s4, hmR9)
			s1 ^= rotr32(s5, hmR9)

			s0 += rotr32(s2, hmR7)
			s1 += rotr32(s3, hmR7)
			s6 ^= s0
			s7 ^= s1
			s6 = rotr32(s6, hmR3)
			s7 = rotr32(s7, hmR3)

			s4 += rotr32(s6, hmR8)
			s5 += rotr32(s7, hmR8)
			s2 ^= s4
			s3 ^= s5
			s2 = rotr32(s2, hmR4)
			s3 = rotr32(s3, hmR4)
		}

		// ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
		s0, s1, s2, s3, s4, s5, s6, s7 = s2, s5, s7, s6, s3, s4, s0, s1

		// AddRoundKey（圆周率派生的固定轮常数已预合并）
		s0 ^= uint32(keys[ki])
		s1 ^= uint32(keys[ki] >> 32)
		s2 ^= uint32(keys[ki+1])
		s3 ^= uint32(keys[ki+1] >> 32)
		s4 ^= uint32(keys[ki+2])
		s5 ^= uint32(keys[ki+2] >> 32)
		s6 ^= uint32(keys[ki+3])
		s7 ^= uint32(keys[ki+3] >> 32)
		ki += 4
	}

	// 输出白化
	s0 ^= uint32(keys[ki])
	s1 ^= uint32(keys[ki] >> 32)
	s2 ^= uint32(keys[ki+1])
	s3 ^= uint32(keys[ki+1] >> 32)
	s4 ^= uint32(keys[ki+2])
	s5 ^= uint32(keys[ki+2] >> 32)
	s6 ^= uint32(keys[ki+3])
	s7 ^= uint32(keys[ki+3] >> 32)

	return s0, s1, s2, s3, s4, s5, s6, s7
}

// Encrypt 单块加密，按小端读写，无对齐要求（调用方传非对齐子切片也安全）
// src/dst 不足 32 字节时后续按块读写会越过切片边界，入口先做长度校验
func (c *blockCipher) Encrypt(dst, src []byte) {
	if len(src) < blockSize || len(dst) < blockSize {
		panic(fmt.Sprintf("bastion: src and dst must be at least %d bytes", blockSize))
	}
	s0 := binary.LittleEndian.Uint32(src)
	s1 := binary.LittleEndian.Uint32(src[4:])
	s2 := binary.LittleEndian.Uint32(src[8:])
	s3 := binary.LittleEndian.Uint32(src[12:])
	s4 := binary.LittleEndian.Uint32(src[16:])
	s5 := binary.LittleEndian.Uint32(src[20:])
	s6 := binary.LittleEndian.Uint32(src[24:])
	s7 := binary.LittleEndian.Uint32(src[28:])

	s0, s1, s2, s3, s4, s5, s6, s7 = encryptBlockInline(
		s0, s1, s2, s3, s4, s5, s6, s7, c.rounds, &c.roundKeys)

	// 小端写回，无对齐要求
	binary.LittleEndian.PutUint32(dst, s0)
	binary.LittleEndian.PutUint32(dst[4:], s1)
	binary.LittleEndian.PutUint32(dst[8:], s2)
	binary.LittleEndian.PutUint32(dst[12:], s3)
	binary.LittleEndian.PutUint32(dst[16:], s4)
	binary.LittleEndian.PutUint32(dst[20:], s5)
	binary.LittleEndian.PutUint32(dst[24:], s6)
	binary.LittleEndian.PutUint32(dst[28:], s7)
}

// decryptBlockInline 在寄存器变量上跑完整解密，供 Decrypt 和 decryptBlocksBatch4 复用
func decryptBlockInline(s0, s1, s2, s3, s4, s5, s6, s7 uint32, rounds int, keys *[maxRoundKeys]uint64) (uint32, uint32, uint32, uint32, uint32, uint32, uint32, uint32) {
	// 输出白化解除
	ki := 4 + rounds*4
	s0 ^= uint32(keys[ki])
	s1 ^= uint32(keys[ki] >> 32)
	s2 ^= uint32(keys[ki+1])
	s3 ^= uint32(keys[ki+1] >> 32)
	s4 ^= uint32(keys[ki+2])
	s5 ^= uint32(keys[ki+2] >> 32)
	s6 ^= uint32(keys[ki+3])
	s7 ^= uint32(keys[ki+3] >> 32)

	for r := rounds - 1; r >= 0; r-- {
		ki = 4 + r*4
		// AddRoundKey解除（圆周率派生的固定轮常数已预合并）
		s0 ^= uint32(keys[ki])
		s1 ^= uint32(keys[ki] >> 32)
		s2 ^= uint32(keys[ki+1])
		s3 ^= uint32(keys[ki+1] >> 32)
		s4 ^= uint32(keys[ki+2])
		s5 ^= uint32(keys[ki+2] >> 32)
		s6 ^= uint32(keys[ki+3])
		s7 ^= uint32(keys[ki+3] >> 32)

		// InvShiftRows：8-循环置换的逆
		s0, s1, s2, s3, s4, s5, s6, s7 = s6, s7, s0, s4, s5, s1, s3, s2

		// InverseColumnMix：奇偶轮交替InvG/InvH
		if r&1 == 0 {
			// InvG_Mix(0,2,4,6) + InvG_Mix(1,3,5,7)（旋转加法绑定逆运算）
			s2 = rotl32(s2, gmR4) ^ s4
			s3 = rotl32(s3, gmR4) ^ s5
			s4 -= rotr32(s6, gmR8)
			s5 -= rotr32(s7, gmR8)

			s6 = rotl32(s6, gmR3) ^ s0
			s7 = rotl32(s7, gmR3) ^ s1
			s0 -= rotr32(s2, gmR7)
			s1 -= rotr32(s3, gmR7)

			// 折回XOR逆运算（XOR自逆）
			s0 ^= rotr32(s4, gmR9)
			s1 ^= rotr32(s5, gmR9)

			s2 = rotl32(s2, gmR2) ^ s4
			s3 = rotl32(s3, gmR2) ^ s5
			s4 -= rotr32(s6, gmR6)
			s5 -= rotr32(s7, gmR6)

			s6 = rotl32(s6, gmR1) ^ s0
			s7 = rotl32(s7, gmR1) ^ s1
			s0 -= rotr32(s2, gmR5)
			s1 -= rotr32(s3, gmR5)
		} else {
			// InvH_Mix(0,2,4,6) + InvH_Mix(1,3,5,7)（旋转加法绑定逆运算）
			s2 = rotl32(s2, hmR4) ^ s4
			s3 = rotl32(s3, hmR4) ^ s5
			s4 -= rotr32(s6, hmR8)
			s5 -= rotr32(s7, hmR8)

			s6 = rotl32(s6, hmR3) ^ s0
			s7 = rotl32(s7, hmR3) ^ s1
			s0 -= rotr32(s2, hmR7)
			s1 -= rotr32(s3, hmR7)

			// 折回XOR逆运算（XOR自逆）
			s0 ^= rotr32(s4, hmR9)
			s1 ^= rotr32(s5, hmR9)

			s2 = rotl32(s2, hmR2) ^ s4
			s3 = rotl32(s3, hmR2) ^ s5
			s4 -= rotr32(s6, hmR6)
			s5 -= rotr32(s7, hmR6)

			s6 = rotl32(s6, hmR1) ^ s0
			s7 = rotl32(s7, hmR1) ^ s1
			s0 -= rotr32(s2, hmR5)
			s1 -= rotr32(s3, hmR5)
		}
	}

	// 输入白化解除
	s0 ^= uint32(keys[0])
	s1 ^= uint32(keys[0] >> 32)
	s2 ^= uint32(keys[1])
	s3 ^= uint32(keys[1] >> 32)
	s4 ^= uint32(keys[2])
	s5 ^= uint32(keys[2] >> 32)
	s6 ^= uint32(keys[3])
	s7 ^= uint32(keys[3] >> 32)

	return s0, s1, s2, s3, s4, s5, s6, s7
}

// Decrypt 单块解密，按小端读写，无对齐要求（调用方传非对齐子切片也安全）
// src/dst 不足 32 字节时后续按块读写会越过切片边界，入口先做长度校验
func (c *blockCipher) Decrypt(dst, src []byte) {
	if len(src) < blockSize || len(dst) < blockSize {
		panic(fmt.Sprintf("bastion: src and dst must be at least %d bytes", blockSize))
	}
	s0 := binary.LittleEndian.Uint32(src)
	s1 := binary.LittleEndian.Uint32(src[4:])
	s2 := binary.LittleEndian.Uint32(src[8:])
	s3 := binary.LittleEndian.Uint32(src[12:])
	s4 := binary.LittleEndian.Uint32(src[16:])
	s5 := binary.LittleEndian.Uint32(src[20:])
	s6 := binary.LittleEndian.Uint32(src[24:])
	s7 := binary.LittleEndian.Uint32(src[28:])

	s0, s1, s2, s3, s4, s5, s6, s7 = decryptBlockInline(
		s0, s1, s2, s3, s4, s5, s6, s7, c.rounds, &c.roundKeys)

	// 小端写回，无对齐要求
	binary.LittleEndian.PutUint32(dst, s0)
	binary.LittleEndian.PutUint32(dst[4:], s1)
	binary.LittleEndian.PutUint32(dst[8:], s2)
	binary.LittleEndian.PutUint32(dst[12:], s3)
	binary.LittleEndian.PutUint32(dst[16:], s4)
	binary.LittleEndian.PutUint32(dst[20:], s5)
	binary.LittleEndian.PutUint32(dst[24:], s6)
	binary.LittleEndian.PutUint32(dst[28:], s7)
}

func (c *blockCipher) expandKey(key []byte) {
	// 2次uint64替代8次uint32加载（LittleEndian等价）
	keyU64_0 := binary.LittleEndian.Uint64(key[0:8])
	keyU64_1 := binary.LittleEndian.Uint64(key[8:16])
	keyU64_2 := binary.LittleEndian.Uint64(key[16:24])
	keyU64_3 := binary.LittleEndian.Uint64(key[24:32])
	var m [8]uint32
	m[0] = uint32(keyU64_0)
	m[1] = uint32(keyU64_0 >> 32)
	m[2] = uint32(keyU64_1)
	m[3] = uint32(keyU64_1 >> 32)
	m[4] = uint32(keyU64_2)
	m[5] = uint32(keyU64_2 >> 32)
	m[6] = uint32(keyU64_3)
	m[7] = uint32(keyU64_3 >> 32)
	expandKeyWords(&m, c.rounds, &c.roundKeys)
}

// expandKeyWords 从 8 个密钥字展开轮密钥，分组密码与哈希压缩共用
func expandKeyWords(m *[8]uint32, rounds int, keys *[maxRoundKeys]uint64) {
	totalWords := (rounds + 2) * 8 // 144个uint32字（16轮）
	// 直接在 roundKeys 上展开，把 uint64 数组 reinterpret 为 uint32 数组，依赖小端平台语义
	w := (*[maxRoundKeys * 2]uint32)(unsafe.Pointer(&keys[0]))
	copy(w[:8], m[:])

	for i := 8; i < totalWords; i++ {
		temp := w[i-1]
		if i%8 == 0 {
			temp = rotl32(temp, 8)
			temp = sboxWordApply32(temp)
		} else if i%4 == 0 {
			temp = sboxWordApply32(temp)
			temp = rotl32(temp, 16)
			temp += rotl32(temp, 7)
		} else {
			// 每步注入 xmx 非线性，增强扩散
			temp = xmxFinalize(temp)
		}
		w[i] = w[i-8] ^ temp
	}

	// 预合并圆周率派生的固定轮常数到轮密钥（消去运行时查找和XOR开销）
	for r := 0; r < rounds; r++ {
		base := (r + 1) * 8 // 跳过输入白化 w[0..7]
		sc := &roundConstants[r]
		for k := 0; k < 8; k++ {
			w[base+k] ^= sc[k]
		}
	}
}

// Zeroize 清零轮密钥，使用完立即调用防止内存残留
func (c *blockCipher) Zeroize() {
	// 轮密钥按字节交给平台安全清零（Windows 走 ntdll，其他平台走循环兜底）
	zeroizeBytes(unsafe.Slice((*byte)(unsafe.Pointer(&c.roundKeys[0])), int(unsafe.Sizeof(c.roundKeys))))
	c.rounds = 0
}

// 哈希压缩函数

// hashKeyWords 一份白化字的字数：8
const hashKeyWords = 8

// hashKeyMap 轻量密钥映射：8 个消息字经 xmx 掺搅与 S 盒混淆映射成 8 个白化字
// 成本远低于完整密钥扩展，S 盒步骤阻断消息字到白化字的高概率线性/差分通路
func hashKeyMap(out *[8]uint32, m *[8]uint32) {
	w := *m
	for k := 0; k < 4; k++ {
		temp := w[7]
		for i := 7; i > 0; i-- {
			temp = w[i-1] ^ xmxFinalize(temp)
			w[i-1] ^= temp
		}
		w[7] ^= xmxFinalize(temp)
		// 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
		w[3] = sboxWordApply32(w[3])
		w[6] = sboxWordApply32(w[6])
	}
	*out = w
}

// bastionARXCompress 对 64 字节 block 做一次压缩，更新 state；任一半消息差都从第 0 轮开始扩散
func bastionARXCompress(state *[8]uint32, block []byte, last bool) {
	// block 可能是用户数据的非对齐子切片，逐字小端加载无对齐要求
	var mlo, mhi [8]uint32
	loadBlockWordsLE(&mlo, block[:32])
	loadBlockWordsLE(&mhi, block[32:64])

	// 两半消息各自映射成 8 个白化字，分别作为前 8 轮与后 8 轮的密钥材料
	var wlo, whi [8]uint32
	hashKeyMap(&wlo, &mlo)
	hashKeyMap(&whi, &mhi)
	arxCompress64WithW(state, &wlo, &whi, last)
}

// arxCompress64WithW 两半白化字已算好时的压缩主体
func arxCompress64WithW(state *[8]uint32, wlo *[8]uint32, whi *[8]uint32, last bool) {
	// 保存旧状态用于前馈
	o := *state
	t := o
	if last {
		for i := 0; i < 8; i++ {
			t[i] += finalConst[i]
		}
	}

	// 输入白化：两半一起异或，后半消息差也进入第 0 轮
	for i := 0; i < 8; i++ {
		t[i] ^= wlo[i] ^ whi[i]
	}

	// 前 8 轮用前半密钥，后 8 轮用后半密钥；后半换 5r 注入序号
	hashRounds8(&t, wlo, 0)
	hashRounds8Stride5(&t, whi, 8)

	// 前馈：加密结果与（旧链值 + 前馈常数）异或，置换输出为 0 不再产生不动点
	for i := 0; i < 8; i++ {
		state[i] = t[i] ^ (o[i] + hashFeedConst[i])
	}
}

// hashRounds8 连做 8 轮 G/H Mix + ShiftRows + 白化字注入，base 是起始轮号（0 或 8，G/H 交替顺序相同）
// 白化字序号 (3r+j) mod 8 写成常量下标，省掉逐轮的取模与下标运算
func hashRounds8(t *[8]uint32, w *[8]uint32, base int) {
	// 第 base+0 轮：注入序号 0,1,2,3,4,5,6,7
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], true)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[0] ^ roundConstants[base][0]
	t[1] += w[1] ^ roundConstants[base][1]
	t[2] += w[2] ^ roundConstants[base][2]
	t[3] += w[3] ^ roundConstants[base][3]
	t[4] += w[4] ^ roundConstants[base][4]
	t[5] += w[5] ^ roundConstants[base][5]
	t[6] += w[6] ^ roundConstants[base][6]
	t[7] += w[7] ^ roundConstants[base][7]

	// 第 base+1 轮：注入序号 3,4,5,6,7,0,1,2
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], false)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[3] ^ roundConstants[base+1][0]
	t[1] += w[4] ^ roundConstants[base+1][1]
	t[2] += w[5] ^ roundConstants[base+1][2]
	t[3] += w[6] ^ roundConstants[base+1][3]
	t[4] += w[7] ^ roundConstants[base+1][4]
	t[5] += w[0] ^ roundConstants[base+1][5]
	t[6] += w[1] ^ roundConstants[base+1][6]
	t[7] += w[2] ^ roundConstants[base+1][7]

	// 第 base+2 轮：注入序号 6,7,0,1,2,3,4,5
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], true)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[6] ^ roundConstants[base+2][0]
	t[1] += w[7] ^ roundConstants[base+2][1]
	t[2] += w[0] ^ roundConstants[base+2][2]
	t[3] += w[1] ^ roundConstants[base+2][3]
	t[4] += w[2] ^ roundConstants[base+2][4]
	t[5] += w[3] ^ roundConstants[base+2][5]
	t[6] += w[4] ^ roundConstants[base+2][6]
	t[7] += w[5] ^ roundConstants[base+2][7]

	// 第 base+3 轮：注入序号 1,2,3,4,5,6,7,0
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], false)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[1] ^ roundConstants[base+3][0]
	t[1] += w[2] ^ roundConstants[base+3][1]
	t[2] += w[3] ^ roundConstants[base+3][2]
	t[3] += w[4] ^ roundConstants[base+3][3]
	t[4] += w[5] ^ roundConstants[base+3][4]
	t[5] += w[6] ^ roundConstants[base+3][5]
	t[6] += w[7] ^ roundConstants[base+3][6]
	t[7] += w[0] ^ roundConstants[base+3][7]

	// 第 base+4 轮：注入序号 4,5,6,7,0,1,2,3
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], true)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[4] ^ roundConstants[base+4][0]
	t[1] += w[5] ^ roundConstants[base+4][1]
	t[2] += w[6] ^ roundConstants[base+4][2]
	t[3] += w[7] ^ roundConstants[base+4][3]
	t[4] += w[0] ^ roundConstants[base+4][4]
	t[5] += w[1] ^ roundConstants[base+4][5]
	t[6] += w[2] ^ roundConstants[base+4][6]
	t[7] += w[3] ^ roundConstants[base+4][7]

	// 第 base+5 轮：注入序号 7,0,1,2,3,4,5,6
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], false)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[7] ^ roundConstants[base+5][0]
	t[1] += w[0] ^ roundConstants[base+5][1]
	t[2] += w[1] ^ roundConstants[base+5][2]
	t[3] += w[2] ^ roundConstants[base+5][3]
	t[4] += w[3] ^ roundConstants[base+5][4]
	t[5] += w[4] ^ roundConstants[base+5][5]
	t[6] += w[5] ^ roundConstants[base+5][6]
	t[7] += w[6] ^ roundConstants[base+5][7]

	// 第 base+6 轮：注入序号 2,3,4,5,6,7,0,1
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], true)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[2] ^ roundConstants[base+6][0]
	t[1] += w[3] ^ roundConstants[base+6][1]
	t[2] += w[4] ^ roundConstants[base+6][2]
	t[3] += w[5] ^ roundConstants[base+6][3]
	t[4] += w[6] ^ roundConstants[base+6][4]
	t[5] += w[7] ^ roundConstants[base+6][5]
	t[6] += w[0] ^ roundConstants[base+6][6]
	t[7] += w[1] ^ roundConstants[base+6][7]

	// 第 base+7 轮：注入序号 5,6,7,0,1,2,3,4
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], false)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[5] ^ roundConstants[base+7][0]
	t[1] += w[6] ^ roundConstants[base+7][1]
	t[2] += w[7] ^ roundConstants[base+7][2]
	t[3] += w[0] ^ roundConstants[base+7][3]
	t[4] += w[1] ^ roundConstants[base+7][4]
	t[5] += w[2] ^ roundConstants[base+7][5]
	t[6] += w[3] ^ roundConstants[base+7][6]
	t[7] += w[4] ^ roundConstants[base+7][7]
}

// hashRounds8Stride5 连做 8 轮，注入序号换成 (5r+j) mod 8。
// 后半 8 轮用不同的密钥字与不同的位置序列，打断 8+8 的骨架复用
func hashRounds8Stride5(t *[8]uint32, w *[8]uint32, base int) {
	// 第 base+0 轮：注入序号 0,1,2,3,4,5,6,7
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], true)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[0] ^ roundConstants[base][0]
	t[1] += w[1] ^ roundConstants[base][1]
	t[2] += w[2] ^ roundConstants[base][2]
	t[3] += w[3] ^ roundConstants[base][3]
	t[4] += w[4] ^ roundConstants[base][4]
	t[5] += w[5] ^ roundConstants[base][5]
	t[6] += w[6] ^ roundConstants[base][6]
	t[7] += w[7] ^ roundConstants[base][7]

	// 第 base+1 轮：注入序号 5,6,7,0,1,2,3,4
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], false)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[5] ^ roundConstants[base+1][0]
	t[1] += w[6] ^ roundConstants[base+1][1]
	t[2] += w[7] ^ roundConstants[base+1][2]
	t[3] += w[0] ^ roundConstants[base+1][3]
	t[4] += w[1] ^ roundConstants[base+1][4]
	t[5] += w[2] ^ roundConstants[base+1][5]
	t[6] += w[3] ^ roundConstants[base+1][6]
	t[7] += w[4] ^ roundConstants[base+1][7]

	// 第 base+2 轮：注入序号 2,3,4,5,6,7,0,1
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], true)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[2] ^ roundConstants[base+2][0]
	t[1] += w[3] ^ roundConstants[base+2][1]
	t[2] += w[4] ^ roundConstants[base+2][2]
	t[3] += w[5] ^ roundConstants[base+2][3]
	t[4] += w[6] ^ roundConstants[base+2][4]
	t[5] += w[7] ^ roundConstants[base+2][5]
	t[6] += w[0] ^ roundConstants[base+2][6]
	t[7] += w[1] ^ roundConstants[base+2][7]

	// 第 base+3 轮：注入序号 7,0,1,2,3,4,5,6
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], false)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[7] ^ roundConstants[base+3][0]
	t[1] += w[0] ^ roundConstants[base+3][1]
	t[2] += w[1] ^ roundConstants[base+3][2]
	t[3] += w[2] ^ roundConstants[base+3][3]
	t[4] += w[3] ^ roundConstants[base+3][4]
	t[5] += w[4] ^ roundConstants[base+3][5]
	t[6] += w[5] ^ roundConstants[base+3][6]
	t[7] += w[6] ^ roundConstants[base+3][7]

	// 第 base+4 轮：注入序号 4,5,6,7,0,1,2,3
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], true)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[4] ^ roundConstants[base+4][0]
	t[1] += w[5] ^ roundConstants[base+4][1]
	t[2] += w[6] ^ roundConstants[base+4][2]
	t[3] += w[7] ^ roundConstants[base+4][3]
	t[4] += w[0] ^ roundConstants[base+4][4]
	t[5] += w[1] ^ roundConstants[base+4][5]
	t[6] += w[2] ^ roundConstants[base+4][6]
	t[7] += w[3] ^ roundConstants[base+4][7]

	// 第 base+5 轮：注入序号 1,2,3,4,5,6,7,0
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], false)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[1] ^ roundConstants[base+5][0]
	t[1] += w[2] ^ roundConstants[base+5][1]
	t[2] += w[3] ^ roundConstants[base+5][2]
	t[3] += w[4] ^ roundConstants[base+5][3]
	t[4] += w[5] ^ roundConstants[base+5][4]
	t[5] += w[6] ^ roundConstants[base+5][5]
	t[6] += w[7] ^ roundConstants[base+5][6]
	t[7] += w[0] ^ roundConstants[base+5][7]

	// 第 base+6 轮：注入序号 6,7,0,1,2,3,4,5
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], true)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[6] ^ roundConstants[base+6][0]
	t[1] += w[7] ^ roundConstants[base+6][1]
	t[2] += w[0] ^ roundConstants[base+6][2]
	t[3] += w[1] ^ roundConstants[base+6][3]
	t[4] += w[2] ^ roundConstants[base+6][4]
	t[5] += w[3] ^ roundConstants[base+6][5]
	t[6] += w[4] ^ roundConstants[base+6][6]
	t[7] += w[5] ^ roundConstants[base+6][7]

	// 第 base+7 轮：注入序号 3,4,5,6,7,0,1,2
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = mixRound(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], false)
	t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] = t[2], t[5], t[7], t[6], t[3], t[4], t[0], t[1]
	t[0] += w[3] ^ roundConstants[base+7][0]
	t[1] += w[4] ^ roundConstants[base+7][1]
	t[2] += w[5] ^ roundConstants[base+7][2]
	t[3] += w[6] ^ roundConstants[base+7][3]
	t[4] += w[7] ^ roundConstants[base+7][4]
	t[5] += w[0] ^ roundConstants[base+7][5]
	t[6] += w[1] ^ roundConstants[base+7][6]
	t[7] += w[2] ^ roundConstants[base+7][7]
}

// mixRound 一轮 G/H Mix（isG=true 走 G_Mix，false 走 H_Mix）
func mixRound(s0, s1, s2, s3, s4, s5, s6, s7 uint32, isG bool) (uint32, uint32, uint32, uint32, uint32, uint32, uint32, uint32) {
	if isG {
		s0 += rotr32(s2, gmR5)
		s1 += rotr32(s3, gmR5)
		s6 ^= s0
		s7 ^= s1
		s6 = rotr32(s6, gmR1)
		s7 = rotr32(s7, gmR1)
		s4 += rotr32(s6, gmR6)
		s5 += rotr32(s7, gmR6)
		s2 ^= s4
		s3 ^= s5
		s2 = rotr32(s2, gmR2)
		s3 = rotr32(s3, gmR2)
		s0 ^= rotr32(s4, gmR9)
		s1 ^= rotr32(s5, gmR9)
		s0 += rotr32(s2, gmR7)
		s1 += rotr32(s3, gmR7)
		s6 ^= s0
		s7 ^= s1
		s6 = rotr32(s6, gmR3)
		s7 = rotr32(s7, gmR3)
		s4 += rotr32(s6, gmR8)
		s5 += rotr32(s7, gmR8)
		s2 ^= s4
		s3 ^= s5
		s2 = rotr32(s2, gmR4)
		s3 = rotr32(s3, gmR4)
	} else {
		s0 += rotr32(s2, hmR5)
		s1 += rotr32(s3, hmR5)
		s6 ^= s0
		s7 ^= s1
		s6 = rotr32(s6, hmR1)
		s7 = rotr32(s7, hmR1)
		s4 += rotr32(s6, hmR6)
		s5 += rotr32(s7, hmR6)
		s2 ^= s4
		s3 ^= s5
		s2 = rotr32(s2, hmR2)
		s3 = rotr32(s3, hmR2)
		s0 ^= rotr32(s4, hmR9)
		s1 ^= rotr32(s5, hmR9)
		s0 += rotr32(s2, hmR7)
		s1 += rotr32(s3, hmR7)
		s6 ^= s0
		s7 ^= s1
		s6 = rotr32(s6, hmR3)
		s7 = rotr32(s7, hmR3)
		s4 += rotr32(s6, hmR8)
		s5 += rotr32(s7, hmR8)
		s2 ^= s4
		s3 ^= s5
		s2 = rotr32(s2, hmR4)
		s3 = rotr32(s3, hmR4)
	}
	return s0, s1, s2, s3, s4, s5, s6, s7
}

// hashKeyMap4x 4 条链的消息块各自做轻量密钥映射，转置成 [字][链] 布局；off 是各链内半块起始偏移
// 4 条链交错执行，让 CPU 乱序调度 4 路串行乘法依赖链
func hashKeyMap4x(blocks *[4][64]byte, off int, wT *[8][4]uint32) {
	var w [4][8]uint32
	for lane := 0; lane < 4; lane++ {
		loadBlockWordsLE(&w[lane], blocks[lane][off:off+32])
	}

	// 4 条链各 8 个字拆成标量，循环展开后寄存器直接持有
	a0, a1, a2, a3, a4, a5, a6, a7 := w[0][0], w[0][1], w[0][2], w[0][3], w[0][4], w[0][5], w[0][6], w[0][7]
	b0, b1, b2, b3, b4, b5, b6, b7 := w[1][0], w[1][1], w[1][2], w[1][3], w[1][4], w[1][5], w[1][6], w[1][7]
	c0, c1, c2, c3, c4, c5, c6, c7 := w[2][0], w[2][1], w[2][2], w[2][3], w[2][4], w[2][5], w[2][6], w[2][7]
	d0, d1, d2, d3, d4, d5, d6, d7 := w[3][0], w[3][1], w[3][2], w[3][3], w[3][4], w[3][5], w[3][6], w[3][7]

	for k := 0; k < 4; k++ {
		ta, tb, tc, td := a7, b7, c7, d7
		ta = a6 ^ xmxFinalize(ta)
		tb = b6 ^ xmxFinalize(tb)
		tc = c6 ^ xmxFinalize(tc)
		td = d6 ^ xmxFinalize(td)
		a6 ^= ta
		b6 ^= tb
		c6 ^= tc
		d6 ^= td
		ta = a5 ^ xmxFinalize(ta)
		tb = b5 ^ xmxFinalize(tb)
		tc = c5 ^ xmxFinalize(tc)
		td = d5 ^ xmxFinalize(td)
		a5 ^= ta
		b5 ^= tb
		c5 ^= tc
		d5 ^= td
		ta = a4 ^ xmxFinalize(ta)
		tb = b4 ^ xmxFinalize(tb)
		tc = c4 ^ xmxFinalize(tc)
		td = d4 ^ xmxFinalize(td)
		a4 ^= ta
		b4 ^= tb
		c4 ^= tc
		d4 ^= td
		ta = a3 ^ xmxFinalize(ta)
		tb = b3 ^ xmxFinalize(tb)
		tc = c3 ^ xmxFinalize(tc)
		td = d3 ^ xmxFinalize(td)
		a3 ^= ta
		b3 ^= tb
		c3 ^= tc
		d3 ^= td
		ta = a2 ^ xmxFinalize(ta)
		tb = b2 ^ xmxFinalize(tb)
		tc = c2 ^ xmxFinalize(tc)
		td = d2 ^ xmxFinalize(td)
		a2 ^= ta
		b2 ^= tb
		c2 ^= tc
		d2 ^= td
		ta = a1 ^ xmxFinalize(ta)
		tb = b1 ^ xmxFinalize(tb)
		tc = c1 ^ xmxFinalize(tc)
		td = d1 ^ xmxFinalize(td)
		a1 ^= ta
		b1 ^= tb
		c1 ^= tc
		d1 ^= td
		ta = a0 ^ xmxFinalize(ta)
		tb = b0 ^ xmxFinalize(tb)
		tc = c0 ^ xmxFinalize(tc)
		td = d0 ^ xmxFinalize(td)
		a0 ^= ta
		b0 ^= tb
		c0 ^= tc
		d0 ^= td
		a7 ^= xmxFinalize(ta)
		b7 ^= xmxFinalize(tb)
		c7 ^= xmxFinalize(tc)
		d7 ^= xmxFinalize(td)
		// 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
		a3 = sboxWordApply32(a3)
		a6 = sboxWordApply32(a6)
		b3 = sboxWordApply32(b3)
		b6 = sboxWordApply32(b6)
		c3 = sboxWordApply32(c3)
		c6 = sboxWordApply32(c6)
		d3 = sboxWordApply32(d3)
		d6 = sboxWordApply32(d6)
	}

	wT[0][0], wT[0][1], wT[0][2], wT[0][3] = a0, b0, c0, d0
	wT[1][0], wT[1][1], wT[1][2], wT[1][3] = a1, b1, c1, d1
	wT[2][0], wT[2][1], wT[2][2], wT[2][3] = a2, b2, c2, d2
	wT[3][0], wT[3][1], wT[3][2], wT[3][3] = a3, b3, c3, d3
	wT[4][0], wT[4][1], wT[4][2], wT[4][3] = a4, b4, c4, d4
	wT[5][0], wT[5][1], wT[5][2], wT[5][3] = a5, b5, c5, d5
	wT[6][0], wT[6][1], wT[6][2], wT[6][3] = a6, b6, c6, d6
	wT[7][0], wT[7][1], wT[7][2], wT[7][3] = a7, b7, c7, d7
}

// hashKeyMap8x 8 条链的消息块各自做轻量密钥映射，转置成 [字][链] 布局；data 覆盖连续 8 个 chunk
// 8 条链交错后编译器可充分调度串行乘法依赖链
func hashKeyMap8x(data []byte, blockOff int, wT *[hashKeyWords][8]uint32) {
	var lw [hashKeyWords][8]uint32
	for lane := 0; lane < 8; lane++ {
		base := lane*hashChunkSize + blockOff
		for i := 0; i < 8; i++ {
			lw[lane][i] = binary.LittleEndian.Uint32(data[base+4*i:])
		}
	}

	var t [8]uint32
	for round := 0; round < 4; round++ {
		for lane := 0; lane < 8; lane++ {
			t[lane] = lw[lane][7]
		}
		for i := 7; i >= 1; i-- {
			for lane := 0; lane < 8; lane++ {
				t[lane] = lw[lane][i-1] ^ xmxFinalize(t[lane])
				lw[lane][i-1] ^= t[lane]
			}
		}
		for lane := 0; lane < 8; lane++ {
			lw[lane][7] ^= xmxFinalize(t[lane])
			// 每次平移后对两个字做 S 盒替换，切断纯 ARX 的代数结构
			lw[lane][3] = sboxWordApply32(lw[lane][3])
			lw[lane][6] = sboxWordApply32(lw[lane][6])
		}
	}

	for j := 0; j < 8; j++ {
		for lane := 0; lane < 8; lane++ {
			wT[j][lane] = lw[lane][j]
		}
	}
}

// hashKeyMap8xDisp 8 链白化字映射：8 条链各自独立跑标量乘法链，
// CPU 乱序执行可同时调度 8 路，比单条 AVX2 向量依赖链快
func hashKeyMap8xDisp(data []byte, blockOff int, wT *[hashKeyWords][8]uint32) {
	hashKeyMap8x(data, blockOff, wT)
}

// hashCompress4x 4 条独立链压缩，状态按 [字][链] 布局；有 SIMD 时走汇编。
// 每条链一个 64 字节块，前半块进前 8 轮、后半块进后 8 轮
func hashCompress4x(states *[8][4]uint32, blocks *[4][64]byte, last bool) {
	var wLo, wHi [hashKeyWords][4]uint32
	hashKeyMap4x(blocks, 0, &wLo)
	hashKeyMap4x(blocks, 32, &wHi)
	hashCompress4xPre(states, &wLo, &wHi, last)
}

// hashCompress4xPre 两半白化字已算好时的 4 链压缩
func hashCompress4xPre(states *[8][4]uint32, wLo *[hashKeyWords][4]uint32, wHi *[hashKeyWords][4]uint32, last bool) {
	if hashCompress4xPreSIMD(states, wLo, wHi, last) {
		return
	}
	var st [8]uint32
	var wl, wh [8]uint32
	for lane := 0; lane < 4; lane++ {
		for i := 0; i < 8; i++ {
			st[i] = states[i][lane]
			wl[i] = wLo[i][lane]
			wh[i] = wHi[i][lane]
		}
		arxCompress64WithW(&st, &wl, &wh, last)
		for i := 0; i < 8; i++ {
			states[i][lane] = st[i]
		}
	}
}

// hmacCtx 4 条链 HMAC 上下文：密钥相关的映射（ipad/opad 两半白化字）与根域分离 IV 只算一次，
// 迭代热点每次只做 6 次链压缩，供 PBKDF2 等同密钥高频调用
type hmacCtx struct {
	ipadKeyLo [8]uint32
	ipadKeyHi [8]uint32
	opadKeyLo [8]uint32
	opadKeyHi [8]uint32
	zeroKey   [8]uint32
	chunkBase [8]uint32
	rootBase  [8]uint32
}

// hashKeyBroadcast4x 把 8 字密钥广播到 4 条链，得到 [字][链] 布局
func hashKeyBroadcast4x(dst *[8][4]uint32, src *[8]uint32) {
	for i := 0; i < 8; i++ {
		v := src[i]
		dst[i] = [4]uint32{v, v, v, v}
	}
}

func newHmacCtx(key []byte) *hmacCtx {
	var k [hmacBlockSize]byte
	if len(key) > hmacBlockSize {
		h := sumDigest(key)
		copy(k[:], h[:])
	} else {
		copy(k[:], key)
	}
	var ipad, opad, zero [hmacBlockSize]byte
	for i := 0; i < hmacBlockSize; i++ {
		ipad[i] = k[i] ^ 0x36
		opad[i] = k[i] ^ 0x5C
	}

	// inner/outer 消息 = 64 字节密钥块 + 32 字节消息 + 32 字节零，共 96 字节
	// 索引 0、长度 96 异或进 chunk IV
	chunkBase := hashIVChunk
	chunkBase[2] ^= 2 * hmacBlockSize - 32

	c := &hmacCtx{chunkBase: chunkBase}
	var iLo, iHi, oLo, oHi, zw [8]uint32
	loadBlockWordsLE(&iLo, ipad[:32])
	loadBlockWordsLE(&iHi, ipad[32:])
	loadBlockWordsLE(&oLo, opad[:32])
	loadBlockWordsLE(&oHi, opad[32:])
	loadBlockWordsLE(&zw, zero[:])
	hashKeyMap(&c.ipadKeyLo, &iLo)
	hashKeyMap(&c.ipadKeyHi, &iHi)
	hashKeyMap(&c.opadKeyLo, &oLo)
	hashKeyMap(&c.opadKeyHi, &oHi)
	hashKeyMap(&c.zeroKey, &zw)

	// 根：chunk 总数 1、总字节数 96 异或进 root IV（与 treeRoot 一致：个数进 st[0]、字节数进 st[2]）
	c.rootBase = hashIVRoot
	c.rootBase[0] ^= 1
	c.rootBase[2] ^= 2*hmacBlockSize - 32

	zeroizeBytes(k[:])
	zeroizeBytes(ipad[:])
	zeroizeBytes(opad[:])
	return c
}

// compute 4 条链各算一个 32 字节消息的 HMAC
func (c *hmacCtx) compute(msgs *[4][32]byte) [4][32]byte {
	// inner chunk 第 1 块：整块 ipad
	var wLo, wHi [8][4]uint32
	hashKeyBroadcast4x(&wLo, &c.ipadKeyLo)
	hashKeyBroadcast4x(&wHi, &c.ipadKeyHi)

	var states [8][4]uint32
	for i := 0; i < 8; i++ {
		states[i] = [4]uint32{c.chunkBase[i], c.chunkBase[i], c.chunkBase[i], c.chunkBase[i]}
	}
	hashCompress4xPre(&states, &wLo, &wHi, false)

	// inner chunk 第 2 块：消息在前半块，后半块补零，末块
	var blocks [4][64]byte
	for lane := 0; lane < 4; lane++ {
		copy(blocks[lane][:32], msgs[lane][:])
	}
	hashKeyMap4x(&blocks, 0, &wLo)
	hashKeyBroadcast4x(&wHi, &c.zeroKey)
	hashCompress4xPre(&states, &wLo, &wHi, true)

	var innerCv [4][32]byte
	for lane := 0; lane < 4; lane++ {
		for i := 0; i < 8; i++ {
			binary.LittleEndian.PutUint32(innerCv[lane][i*4:], states[i][lane])
		}
	}

	// inner 根：前半块链值，后半块零
	var rootT [8][4]uint32
	for i := 0; i < 8; i++ {
		rootT[i] = [4]uint32{c.rootBase[i], c.rootBase[i], c.rootBase[i], c.rootBase[i]}
	}
	var rootBlocks [4][64]byte
	for lane := 0; lane < 4; lane++ {
		copy(rootBlocks[lane][:32], innerCv[lane][:])
	}
	hashKeyMap4x(&rootBlocks, 0, &wLo)
	hashKeyBroadcast4x(&wHi, &c.zeroKey)
	hashCompress4xPre(&rootT, &wLo, &wHi, true)

	var innerHash [4][32]byte
	for lane := 0; lane < 4; lane++ {
		for i := 0; i < 8; i++ {
			binary.LittleEndian.PutUint32(innerHash[lane][i*4:], rootT[i][lane])
		}
	}

	// outer chunk 第 1 块：整块 opad
	hashKeyBroadcast4x(&wLo, &c.opadKeyLo)
	hashKeyBroadcast4x(&wHi, &c.opadKeyHi)
	for i := 0; i < 8; i++ {
		states[i] = [4]uint32{c.chunkBase[i], c.chunkBase[i], c.chunkBase[i], c.chunkBase[i]}
	}
	hashCompress4xPre(&states, &wLo, &wHi, false)

	// outer chunk 第 2 块：inner 摘要在前半块，后半块补零，末块
	for lane := 0; lane < 4; lane++ {
		copy(blocks[lane][:32], innerHash[lane][:])
	}
	hashKeyMap4x(&blocks, 0, &wLo)
	hashKeyBroadcast4x(&wHi, &c.zeroKey)
	hashCompress4xPre(&states, &wLo, &wHi, true)

	var outerCv [4][32]byte
	for lane := 0; lane < 4; lane++ {
		for i := 0; i < 8; i++ {
			binary.LittleEndian.PutUint32(outerCv[lane][i*4:], states[i][lane])
		}
	}

	// outer 根
	for i := 0; i < 8; i++ {
		rootT[i] = [4]uint32{c.rootBase[i], c.rootBase[i], c.rootBase[i], c.rootBase[i]}
	}
	for lane := 0; lane < 4; lane++ {
		copy(rootBlocks[lane][:32], outerCv[lane][:])
	}
	hashKeyMap4x(&rootBlocks, 0, &wLo)
	hashKeyBroadcast4x(&wHi, &c.zeroKey)
	hashCompress4xPre(&rootT, &wLo, &wHi, true)

	var out [4][32]byte
	for lane := 0; lane < 4; lane++ {
		for i := 0; i < 8; i++ {
			binary.LittleEndian.PutUint32(out[lane][i*4:], rootT[i][lane])
		}
	}
	return out
}

// CTR模式

// ctrEncryptWithBlock 用已有 blockCipher 做批量 CTR 加密，复用轮密钥
func ctrEncryptWithBlock(c *blockCipher, nonce, dst, src []byte) {
	var ctr [blockSize]byte
	copy(ctr[:ctrCounterSize], nonce)
	ctrCryptAt(c, &ctr, 0, src, dst)
}

// getOptimalWorkerCount 根据数据量算合适的并行数，每 worker 至少 1024 块，上限 8 个
func getOptimalWorkerCount(dataSize int) int {
	cpuCount := runtime.NumCPU()
	if cpuCount <= 1 {
		return 1
	}
	blocks := dataSize / blockSize
	if blocks < cpuCount*minBlocksPerWorker {
		w := blocks / minBlocksPerWorker
		if w < 1 {
			w = 1
		}
		// 别超过上限，goroutine 开太多光调度就亏了
		if w > maxWorkers {
			w = maxWorkers
		}
		return w
	}
	if cpuCount > maxWorkers {
		return maxWorkers
	}
	return cpuCount
}

// encryptBlocksBatch4 软件 SIMD 4 块批量生成 CTR 密钥流并 XOR 写回 dst，4 组独立变量交错执行提升单核吞吐
// amd64 平台优先走汇编 SIMD（SSE2 4 块 / AVX2 8 块），arm64 平台走 NEON 4 块，尾部回退本软件实现
func encryptBlocksBatch4(c *blockCipher, dst, src, counter []byte) {
	n := len(src) / blockSize
	if n == 0 {
		return
	}
	// 下面按 n 块整块写 dst，汇编路径还会绕过切片边界检查，先挡住短缓冲
	if len(dst) < n*blockSize {
		panic(fmt.Sprintf("bastion: dst must be at least %d bytes", n*blockSize))
	}
	// 汇编路径按 32 字节计数器块读取，短 counter 会造成越界读
	if len(counter) < blockSize {
		panic(fmt.Sprintf("bastion: counter must be %d bytes", blockSize))
	}
	if encryptBlocksDispatch(c, dst, src, counter) {
		return
	}
	// 软件路径按 4 字节字重解释切片，严格对齐架构上未对齐访问会触发总线错误，
	// 基址没对齐时逐块走单块加密
	if uintptr(unsafe.Pointer(&src[0]))&3 != 0 || uintptr(unsafe.Pointer(&dst[0]))&3 != 0 {
		baseCtrUnaligned := binary.LittleEndian.Uint64(counter[24:32])
		var ks [blockSize]byte
		var ctrBuf [blockSize]byte
		copy(ctrBuf[:24], counter[:24])
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint64(ctrBuf[24:], baseCtrUnaligned+uint64(i))
			c.Encrypt(ks[:], ctrBuf[:])
			off := i * blockSize
			xorWords(dst[off:off+blockSize], src[off:off+blockSize], ks[:])
		}
		return
	}
	// nonce 前 24 字节按小端拆成 6 个 uint32
	n0 := binary.LittleEndian.Uint32(counter[0:4])
	n1 := binary.LittleEndian.Uint32(counter[4:8])
	n2 := binary.LittleEndian.Uint32(counter[8:12])
	n3 := binary.LittleEndian.Uint32(counter[12:16])
	n4 := binary.LittleEndian.Uint32(counter[16:20])
	n5 := binary.LittleEndian.Uint32(counter[20:24])
	baseCtr := binary.LittleEndian.Uint64(counter[24:32])
	keys := &c.roundKeys
	rounds := c.rounds

	// 4 块独立状态字（消除数组索引与边界检查）
	var s0_0, s0_1, s0_2, s0_3 uint32
	var s1_0, s1_1, s1_2, s1_3 uint32
	var s2_0, s2_1, s2_2, s2_3 uint32
	var s3_0, s3_1, s3_2, s3_3 uint32
	var s4_0, s4_1, s4_2, s4_3 uint32
	var s5_0, s5_1, s5_2, s5_3 uint32
	var s6_0, s6_1, s6_2, s6_3 uint32
	var s7_0, s7_1, s7_2, s7_3 uint32

	i := 0
	// 4 块批量主循环
	for ; i+3 < n; i += 4 {
		// 初始化 4 组状态字
		c0 := baseCtr + uint64(i)
		c1 := baseCtr + uint64(i+1)
		c2 := baseCtr + uint64(i+2)
		c3 := baseCtr + uint64(i+3)

		s0_0, s1_0, s2_0, s3_0 = n0, n1, n2, n3
		s4_0, s5_0, s6_0, s7_0 = n4, n5, uint32(c0), uint32(c0>>32)
		s0_1, s1_1, s2_1, s3_1 = n0, n1, n2, n3
		s4_1, s5_1, s6_1, s7_1 = n4, n5, uint32(c1), uint32(c1>>32)
		s0_2, s1_2, s2_2, s3_2 = n0, n1, n2, n3
		s4_2, s5_2, s6_2, s7_2 = n4, n5, uint32(c2), uint32(c2>>32)
		s0_3, s1_3, s2_3, s3_3 = n0, n1, n2, n3
		s4_3, s5_3, s6_3, s7_3 = n4, n5, uint32(c3), uint32(c3>>32)

		// 输入白化（4 组共享轮密钥）
		k0 := uint32(keys[0])
		k1 := uint32(keys[0] >> 32)
		k2 := uint32(keys[1])
		k3 := uint32(keys[1] >> 32)
		k4 := uint32(keys[2])
		k5 := uint32(keys[2] >> 32)
		k6 := uint32(keys[3])
		k7 := uint32(keys[3] >> 32)
		s0_0 ^= k0
		s1_0 ^= k1
		s2_0 ^= k2
		s3_0 ^= k3
		s4_0 ^= k4
		s5_0 ^= k5
		s6_0 ^= k6
		s7_0 ^= k7
		s0_1 ^= k0
		s1_1 ^= k1
		s2_1 ^= k2
		s3_1 ^= k3
		s4_1 ^= k4
		s5_1 ^= k5
		s6_1 ^= k6
		s7_1 ^= k7
		s0_2 ^= k0
		s1_2 ^= k1
		s2_2 ^= k2
		s3_2 ^= k3
		s4_2 ^= k4
		s5_2 ^= k5
		s6_2 ^= k6
		s7_2 ^= k7
		s0_3 ^= k0
		s1_3 ^= k1
		s2_3 ^= k2
		s3_3 ^= k3
		s4_3 ^= k4
		s5_3 ^= k5
		s6_3 ^= k6
		s7_3 ^= k7

		ki := 4
		for r := 0; r < rounds; r++ {
			k0 = uint32(keys[ki])
			k1 = uint32(keys[ki] >> 32)
			k2 = uint32(keys[ki+1])
			k3 = uint32(keys[ki+1] >> 32)
			k4 = uint32(keys[ki+2])
			k5 = uint32(keys[ki+2] >> 32)
			k6 = uint32(keys[ki+3])
			k7 = uint32(keys[ki+3] >> 32)

			if r&1 == 0 {
				// G_Mix 4 组（完全展开，独立变量）
				// 组0
				s0_0 += rotr32(s2_0, gmR5)
				s1_0 += rotr32(s3_0, gmR5)
				s6_0 ^= s0_0
				s7_0 ^= s1_0
				s6_0 = rotr32(s6_0, gmR1)
				s7_0 = rotr32(s7_0, gmR1)
				s4_0 += rotr32(s6_0, gmR6)
				s5_0 += rotr32(s7_0, gmR6)
				s2_0 ^= s4_0
				s3_0 ^= s5_0
				s2_0 = rotr32(s2_0, gmR2)
				s3_0 = rotr32(s3_0, gmR2)
				s0_0 ^= rotr32(s4_0, gmR9)
				s1_0 ^= rotr32(s5_0, gmR9)
				s0_0 += rotr32(s2_0, gmR7)
				s1_0 += rotr32(s3_0, gmR7)
				s6_0 ^= s0_0
				s7_0 ^= s1_0
				s6_0 = rotr32(s6_0, gmR3)
				s7_0 = rotr32(s7_0, gmR3)
				s4_0 += rotr32(s6_0, gmR8)
				s5_0 += rotr32(s7_0, gmR8)
				s2_0 ^= s4_0
				s3_0 ^= s5_0
				s2_0 = rotr32(s2_0, gmR4)
				s3_0 = rotr32(s3_0, gmR4)
				// 组1
				s0_1 += rotr32(s2_1, gmR5)
				s1_1 += rotr32(s3_1, gmR5)
				s6_1 ^= s0_1
				s7_1 ^= s1_1
				s6_1 = rotr32(s6_1, gmR1)
				s7_1 = rotr32(s7_1, gmR1)
				s4_1 += rotr32(s6_1, gmR6)
				s5_1 += rotr32(s7_1, gmR6)
				s2_1 ^= s4_1
				s3_1 ^= s5_1
				s2_1 = rotr32(s2_1, gmR2)
				s3_1 = rotr32(s3_1, gmR2)
				s0_1 ^= rotr32(s4_1, gmR9)
				s1_1 ^= rotr32(s5_1, gmR9)
				s0_1 += rotr32(s2_1, gmR7)
				s1_1 += rotr32(s3_1, gmR7)
				s6_1 ^= s0_1
				s7_1 ^= s1_1
				s6_1 = rotr32(s6_1, gmR3)
				s7_1 = rotr32(s7_1, gmR3)
				s4_1 += rotr32(s6_1, gmR8)
				s5_1 += rotr32(s7_1, gmR8)
				s2_1 ^= s4_1
				s3_1 ^= s5_1
				s2_1 = rotr32(s2_1, gmR4)
				s3_1 = rotr32(s3_1, gmR4)
				// 组2
				s0_2 += rotr32(s2_2, gmR5)
				s1_2 += rotr32(s3_2, gmR5)
				s6_2 ^= s0_2
				s7_2 ^= s1_2
				s6_2 = rotr32(s6_2, gmR1)
				s7_2 = rotr32(s7_2, gmR1)
				s4_2 += rotr32(s6_2, gmR6)
				s5_2 += rotr32(s7_2, gmR6)
				s2_2 ^= s4_2
				s3_2 ^= s5_2
				s2_2 = rotr32(s2_2, gmR2)
				s3_2 = rotr32(s3_2, gmR2)
				s0_2 ^= rotr32(s4_2, gmR9)
				s1_2 ^= rotr32(s5_2, gmR9)
				s0_2 += rotr32(s2_2, gmR7)
				s1_2 += rotr32(s3_2, gmR7)
				s6_2 ^= s0_2
				s7_2 ^= s1_2
				s6_2 = rotr32(s6_2, gmR3)
				s7_2 = rotr32(s7_2, gmR3)
				s4_2 += rotr32(s6_2, gmR8)
				s5_2 += rotr32(s7_2, gmR8)
				s2_2 ^= s4_2
				s3_2 ^= s5_2
				s2_2 = rotr32(s2_2, gmR4)
				s3_2 = rotr32(s3_2, gmR4)
				// 组3
				s0_3 += rotr32(s2_3, gmR5)
				s1_3 += rotr32(s3_3, gmR5)
				s6_3 ^= s0_3
				s7_3 ^= s1_3
				s6_3 = rotr32(s6_3, gmR1)
				s7_3 = rotr32(s7_3, gmR1)
				s4_3 += rotr32(s6_3, gmR6)
				s5_3 += rotr32(s7_3, gmR6)
				s2_3 ^= s4_3
				s3_3 ^= s5_3
				s2_3 = rotr32(s2_3, gmR2)
				s3_3 = rotr32(s3_3, gmR2)
				s0_3 ^= rotr32(s4_3, gmR9)
				s1_3 ^= rotr32(s5_3, gmR9)
				s0_3 += rotr32(s2_3, gmR7)
				s1_3 += rotr32(s3_3, gmR7)
				s6_3 ^= s0_3
				s7_3 ^= s1_3
				s6_3 = rotr32(s6_3, gmR3)
				s7_3 = rotr32(s7_3, gmR3)
				s4_3 += rotr32(s6_3, gmR8)
				s5_3 += rotr32(s7_3, gmR8)
				s2_3 ^= s4_3
				s3_3 ^= s5_3
				s2_3 = rotr32(s2_3, gmR4)
				s3_3 = rotr32(s3_3, gmR4)
			} else {
				// H_Mix 4 组（完全展开，独立变量）
				// 组0
				s0_0 += rotr32(s2_0, hmR5)
				s1_0 += rotr32(s3_0, hmR5)
				s6_0 ^= s0_0
				s7_0 ^= s1_0
				s6_0 = rotr32(s6_0, hmR1)
				s7_0 = rotr32(s7_0, hmR1)
				s4_0 += rotr32(s6_0, hmR6)
				s5_0 += rotr32(s7_0, hmR6)
				s2_0 ^= s4_0
				s3_0 ^= s5_0
				s2_0 = rotr32(s2_0, hmR2)
				s3_0 = rotr32(s3_0, hmR2)
				s0_0 ^= rotr32(s4_0, hmR9)
				s1_0 ^= rotr32(s5_0, hmR9)
				s0_0 += rotr32(s2_0, hmR7)
				s1_0 += rotr32(s3_0, hmR7)
				s6_0 ^= s0_0
				s7_0 ^= s1_0
				s6_0 = rotr32(s6_0, hmR3)
				s7_0 = rotr32(s7_0, hmR3)
				s4_0 += rotr32(s6_0, hmR8)
				s5_0 += rotr32(s7_0, hmR8)
				s2_0 ^= s4_0
				s3_0 ^= s5_0
				s2_0 = rotr32(s2_0, hmR4)
				s3_0 = rotr32(s3_0, hmR4)
				// 组1
				s0_1 += rotr32(s2_1, hmR5)
				s1_1 += rotr32(s3_1, hmR5)
				s6_1 ^= s0_1
				s7_1 ^= s1_1
				s6_1 = rotr32(s6_1, hmR1)
				s7_1 = rotr32(s7_1, hmR1)
				s4_1 += rotr32(s6_1, hmR6)
				s5_1 += rotr32(s7_1, hmR6)
				s2_1 ^= s4_1
				s3_1 ^= s5_1
				s2_1 = rotr32(s2_1, hmR2)
				s3_1 = rotr32(s3_1, hmR2)
				s0_1 ^= rotr32(s4_1, hmR9)
				s1_1 ^= rotr32(s5_1, hmR9)
				s0_1 += rotr32(s2_1, hmR7)
				s1_1 += rotr32(s3_1, hmR7)
				s6_1 ^= s0_1
				s7_1 ^= s1_1
				s6_1 = rotr32(s6_1, hmR3)
				s7_1 = rotr32(s7_1, hmR3)
				s4_1 += rotr32(s6_1, hmR8)
				s5_1 += rotr32(s7_1, hmR8)
				s2_1 ^= s4_1
				s3_1 ^= s5_1
				s2_1 = rotr32(s2_1, hmR4)
				s3_1 = rotr32(s3_1, hmR4)
				// 组2
				s0_2 += rotr32(s2_2, hmR5)
				s1_2 += rotr32(s3_2, hmR5)
				s6_2 ^= s0_2
				s7_2 ^= s1_2
				s6_2 = rotr32(s6_2, hmR1)
				s7_2 = rotr32(s7_2, hmR1)
				s4_2 += rotr32(s6_2, hmR6)
				s5_2 += rotr32(s7_2, hmR6)
				s2_2 ^= s4_2
				s3_2 ^= s5_2
				s2_2 = rotr32(s2_2, hmR2)
				s3_2 = rotr32(s3_2, hmR2)
				s0_2 ^= rotr32(s4_2, hmR9)
				s1_2 ^= rotr32(s5_2, hmR9)
				s0_2 += rotr32(s2_2, hmR7)
				s1_2 += rotr32(s3_2, hmR7)
				s6_2 ^= s0_2
				s7_2 ^= s1_2
				s6_2 = rotr32(s6_2, hmR3)
				s7_2 = rotr32(s7_2, hmR3)
				s4_2 += rotr32(s6_2, hmR8)
				s5_2 += rotr32(s7_2, hmR8)
				s2_2 ^= s4_2
				s3_2 ^= s5_2
				s2_2 = rotr32(s2_2, hmR4)
				s3_2 = rotr32(s3_2, hmR4)
				// 组3
				s0_3 += rotr32(s2_3, hmR5)
				s1_3 += rotr32(s3_3, hmR5)
				s6_3 ^= s0_3
				s7_3 ^= s1_3
				s6_3 = rotr32(s6_3, hmR1)
				s7_3 = rotr32(s7_3, hmR1)
				s4_3 += rotr32(s6_3, hmR6)
				s5_3 += rotr32(s7_3, hmR6)
				s2_3 ^= s4_3
				s3_3 ^= s5_3
				s2_3 = rotr32(s2_3, hmR2)
				s3_3 = rotr32(s3_3, hmR2)
				s0_3 ^= rotr32(s4_3, hmR9)
				s1_3 ^= rotr32(s5_3, hmR9)
				s0_3 += rotr32(s2_3, hmR7)
				s1_3 += rotr32(s3_3, hmR7)
				s6_3 ^= s0_3
				s7_3 ^= s1_3
				s6_3 = rotr32(s6_3, hmR3)
				s7_3 = rotr32(s7_3, hmR3)
				s4_3 += rotr32(s6_3, hmR8)
				s5_3 += rotr32(s7_3, hmR8)
				s2_3 ^= s4_3
				s3_3 ^= s5_3
				s2_3 = rotr32(s2_3, hmR4)
				s3_3 = rotr32(s3_3, hmR4)
			}

			// ShiftRows 4 组：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
			s0_0, s1_0, s2_0, s3_0, s4_0, s5_0, s6_0, s7_0 = s2_0, s5_0, s7_0, s6_0, s3_0, s4_0, s0_0, s1_0
			s0_1, s1_1, s2_1, s3_1, s4_1, s5_1, s6_1, s7_1 = s2_1, s5_1, s7_1, s6_1, s3_1, s4_1, s0_1, s1_1
			s0_2, s1_2, s2_2, s3_2, s4_2, s5_2, s6_2, s7_2 = s2_2, s5_2, s7_2, s6_2, s3_2, s4_2, s0_2, s1_2
			s0_3, s1_3, s2_3, s3_3, s4_3, s5_3, s6_3, s7_3 = s2_3, s5_3, s7_3, s6_3, s3_3, s4_3, s0_3, s1_3

			// AddRoundKey 4 组
			s0_0 ^= k0
			s1_0 ^= k1
			s2_0 ^= k2
			s3_0 ^= k3
			s4_0 ^= k4
			s5_0 ^= k5
			s6_0 ^= k6
			s7_0 ^= k7
			s0_1 ^= k0
			s1_1 ^= k1
			s2_1 ^= k2
			s3_1 ^= k3
			s4_1 ^= k4
			s5_1 ^= k5
			s6_1 ^= k6
			s7_1 ^= k7
			s0_2 ^= k0
			s1_2 ^= k1
			s2_2 ^= k2
			s3_2 ^= k3
			s4_2 ^= k4
			s5_2 ^= k5
			s6_2 ^= k6
			s7_2 ^= k7
			s0_3 ^= k0
			s1_3 ^= k1
			s2_3 ^= k2
			s3_3 ^= k3
			s4_3 ^= k4
			s5_3 ^= k5
			s6_3 ^= k6
			s7_3 ^= k7
			ki += 4
		}

		// 输出白化 + 写出 keystream 并 XOR src（unsafe指针批量XOR）
		k0 = uint32(keys[ki])
		k1 = uint32(keys[ki] >> 32)
		k2 = uint32(keys[ki+1])
		k3 = uint32(keys[ki+1] >> 32)
		k4 = uint32(keys[ki+2])
		k5 = uint32(keys[ki+2] >> 32)
		k6 = uint32(keys[ki+3])
		k7 = uint32(keys[ki+3] >> 32)
		s0_0 ^= k0
		s1_0 ^= k1
		s2_0 ^= k2
		s3_0 ^= k3
		s4_0 ^= k4
		s5_0 ^= k5
		s6_0 ^= k6
		s7_0 ^= k7
		s0_1 ^= k0
		s1_1 ^= k1
		s2_1 ^= k2
		s3_1 ^= k3
		s4_1 ^= k4
		s5_1 ^= k5
		s6_1 ^= k6
		s7_1 ^= k7
		s0_2 ^= k0
		s1_2 ^= k1
		s2_2 ^= k2
		s3_2 ^= k3
		s4_2 ^= k4
		s5_2 ^= k5
		s6_2 ^= k6
		s7_2 ^= k7
		s0_3 ^= k0
		s1_3 ^= k1
		s2_3 ^= k2
		s3_3 ^= k3
		s4_3 ^= k4
		s5_3 ^= k5
		s6_3 ^= k6
		s7_3 ^= k7

		// 用 unsafe 指针批量 XOR 写出 4 块
		off := i * blockSize
		dstPtr := (*[8]uint32)(unsafe.Pointer(&dst[off]))
		srcPtr := (*[8]uint32)(unsafe.Pointer(&src[off]))
		dstPtr[0] = srcPtr[0] ^ s0_0
		dstPtr[1] = srcPtr[1] ^ s1_0
		dstPtr[2] = srcPtr[2] ^ s2_0
		dstPtr[3] = srcPtr[3] ^ s3_0
		dstPtr[4] = srcPtr[4] ^ s4_0
		dstPtr[5] = srcPtr[5] ^ s5_0
		dstPtr[6] = srcPtr[6] ^ s6_0
		dstPtr[7] = srcPtr[7] ^ s7_0

		off += blockSize
		dstPtr = (*[8]uint32)(unsafe.Pointer(&dst[off]))
		srcPtr = (*[8]uint32)(unsafe.Pointer(&src[off]))
		dstPtr[0] = srcPtr[0] ^ s0_1
		dstPtr[1] = srcPtr[1] ^ s1_1
		dstPtr[2] = srcPtr[2] ^ s2_1
		dstPtr[3] = srcPtr[3] ^ s3_1
		dstPtr[4] = srcPtr[4] ^ s4_1
		dstPtr[5] = srcPtr[5] ^ s5_1
		dstPtr[6] = srcPtr[6] ^ s6_1
		dstPtr[7] = srcPtr[7] ^ s7_1

		off += blockSize
		dstPtr = (*[8]uint32)(unsafe.Pointer(&dst[off]))
		srcPtr = (*[8]uint32)(unsafe.Pointer(&src[off]))
		dstPtr[0] = srcPtr[0] ^ s0_2
		dstPtr[1] = srcPtr[1] ^ s1_2
		dstPtr[2] = srcPtr[2] ^ s2_2
		dstPtr[3] = srcPtr[3] ^ s3_2
		dstPtr[4] = srcPtr[4] ^ s4_2
		dstPtr[5] = srcPtr[5] ^ s5_2
		dstPtr[6] = srcPtr[6] ^ s6_2
		dstPtr[7] = srcPtr[7] ^ s7_2

		off += blockSize
		dstPtr = (*[8]uint32)(unsafe.Pointer(&dst[off]))
		srcPtr = (*[8]uint32)(unsafe.Pointer(&src[off]))
		dstPtr[0] = srcPtr[0] ^ s0_3
		dstPtr[1] = srcPtr[1] ^ s1_3
		dstPtr[2] = srcPtr[2] ^ s2_3
		dstPtr[3] = srcPtr[3] ^ s3_3
		dstPtr[4] = srcPtr[4] ^ s4_3
		dstPtr[5] = srcPtr[5] ^ s5_3
		dstPtr[6] = srcPtr[6] ^ s6_3
		dstPtr[7] = srcPtr[7] ^ s7_3
	}

	// 尾部不足 4 块：用单块 Encrypt 处理
	if i < n {
		var ks [blockSize]byte
		var ctrBuf [blockSize]byte
		copy(ctrBuf[:24], counter[:24])
		for ; i < n; i++ {
			binary.LittleEndian.PutUint64(ctrBuf[24:], baseCtr+uint64(i))
			c.Encrypt(ks[:], ctrBuf[:])
			off := i * blockSize
			xorWords(dst[off:off+blockSize], src[off:off+blockSize], ks[:])
		}
	}
}

// ctrCryptParallel 多核并行 CTR 加密/解密，dst/src 长度须为 blockSize 整数倍
func ctrCryptParallel(c *blockCipher, dst, src, counter []byte) {
	n := len(src)
	workers := getOptimalWorkerCount(n)
	if workers <= 1 {
		encryptBlocksBatch4(c, dst, src, counter)
		return
	}

	blocks := n / blockSize
	blocksPerWorker := (blocks + workers - 1) / workers
	var wg sync.WaitGroup
	wg.Add(workers)

	baseCtr := binary.LittleEndian.Uint64(counter[24:32])
	for w := 0; w < workers; w++ {
		startBlock := w * blocksPerWorker
		endBlock := startBlock + blocksPerWorker
		if endBlock > blocks {
			endBlock = blocks
		}
		if startBlock >= blocks {
			wg.Done()
			continue
		}

		// 每个 worker 独立的 counter 副本（前 24B nonce + 推进后的计数器）
		ctr := make([]byte, blockSize)
		copy(ctr[:24], counter[:24])
		binary.LittleEndian.PutUint64(ctr[24:], baseCtr+uint64(startBlock))

		go func(startIdx, endIdx int, ctr []byte) {
			defer wg.Done()
			startOff := startIdx * blockSize
			endOff := endIdx * blockSize
			encryptBlocksBatch4(c, dst[startOff:endOff], src[startOff:endOff], ctr)
		}(startBlock, endBlock, ctr)
	}
	wg.Wait()
}

// CBC模式

// cbcEncryptBlock src XOR prev 后内联加密，写 dst 并更新 prev。
// 合并 xorBytes + block.Encrypt + copy(prev) 为一步：unsafe 批量 XOR + 寄存器内联加密
func cbcEncryptBlock(c *blockCipher, dst, src, prev []byte) {
	// 下面按整块 32 字节读写，切片不足一块会越界读写内存，入口先拦掉
	if len(src) < blockSize || len(dst) < blockSize || len(prev) < blockSize {
		panic("bastion: cbcEncryptBlock buffer smaller than block size")
	}
	// 按 4 字节字重解释切片要求基址 4 字节对齐，严格对齐架构上未对齐访问会触发总线错误；
	// 基址没对齐时逐字小端读写，不依赖任何对齐
	if uintptr(unsafe.Pointer(&src[0]))&3 != 0 || uintptr(unsafe.Pointer(&dst[0]))&3 != 0 {
		var q [blockWords]uint32
		for i := 0; i < blockWords; i++ {
			q[i] = binary.LittleEndian.Uint32(src[i*4:]) ^ binary.LittleEndian.Uint32(prev[i*4:])
		}
		q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7] = encryptBlockInline(
			q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], c.rounds, &c.roundKeys)
		for i := 0; i < blockWords; i++ {
			binary.LittleEndian.PutUint32(dst[i*4:], q[i])
		}
		copy(prev[:], dst[:])
		return
	}
	s := *(*[blockWords]uint32)(unsafe.Pointer(&src[0]))
	// prev 逐字异或，避免把 4 字节对齐的局部数组再当成 uint64 读写
	for i := 0; i < blockWords; i++ {
		s[i] ^= binary.LittleEndian.Uint32(prev[i*4:])
	}

	s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7] = encryptBlockInline(
		s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], c.rounds, &c.roundKeys)

	*(*[blockWords]uint32)(unsafe.Pointer(&dst[0])) = s
	copy(prev[:], dst[:])
}

// decryptBlocksBatch4 4 块粒度批量解密 CBC 密文块（仅解密，不含 XOR 链），4 块之间无数据依赖
// amd64 平台优先走汇编 SIMD（SSE2 一次 4 块，尾部回退单块），arm64 平台走 NEON 4 块，不可用时走软件实现
func decryptBlocksBatch4(c *blockCipher, dst, src []byte) {
	n := len(src) / blockSize
	if n == 0 {
		return
	}
	// 下面按 n 块整块写 dst，汇编路径还会绕过切片边界检查，先挡住短缓冲
	if len(dst) < n*blockSize {
		panic(fmt.Sprintf("bastion: dst must be at least %d bytes", n*blockSize))
	}
	if decryptFromInputDispatch(c, dst, src) {
		return
	}
	// 软件路径按 4 字节字重解释切片，严格对齐架构上未对齐访问会触发总线错误，
	// 基址没对齐时先复制成局部整块再解密
	if uintptr(unsafe.Pointer(&src[0]))&3 != 0 || uintptr(unsafe.Pointer(&dst[0]))&3 != 0 {
		for i := 0; i < n; i++ {
			off := i * blockSize
			var blk [blockSize]byte
			copy(blk[:], src[off:off+blockSize])
			c.Decrypt(dst[off:off+blockSize], blk[:])
		}
		return
	}
	keys := &c.roundKeys
	rounds := c.rounds

	i := 0
	for ; i+3 < n; i += 4 {
		off0 := i * blockSize
		off1 := off0 + blockSize
		off2 := off1 + blockSize
		off3 := off2 + blockSize

		b0 := *(*[blockWords]uint32)(unsafe.Pointer(&src[off0]))
		b1 := *(*[blockWords]uint32)(unsafe.Pointer(&src[off1]))
		b2 := *(*[blockWords]uint32)(unsafe.Pointer(&src[off2]))
		b3 := *(*[blockWords]uint32)(unsafe.Pointer(&src[off3]))

		s0_0, s1_0, s2_0, s3_0, s4_0, s5_0, s6_0, s7_0 := decryptBlockInline(
			b0[0], b0[1], b0[2], b0[3], b0[4], b0[5], b0[6], b0[7], rounds, keys)
		s0_1, s1_1, s2_1, s3_1, s4_1, s5_1, s6_1, s7_1 := decryptBlockInline(
			b1[0], b1[1], b1[2], b1[3], b1[4], b1[5], b1[6], b1[7], rounds, keys)
		s0_2, s1_2, s2_2, s3_2, s4_2, s5_2, s6_2, s7_2 := decryptBlockInline(
			b2[0], b2[1], b2[2], b2[3], b2[4], b2[5], b2[6], b2[7], rounds, keys)
		s0_3, s1_3, s2_3, s3_3, s4_3, s5_3, s6_3, s7_3 := decryptBlockInline(
			b3[0], b3[1], b3[2], b3[3], b3[4], b3[5], b3[6], b3[7], rounds, keys)

		*(*[blockWords]uint32)(unsafe.Pointer(&dst[off0])) = [blockWords]uint32{s0_0, s1_0, s2_0, s3_0, s4_0, s5_0, s6_0, s7_0}
		*(*[blockWords]uint32)(unsafe.Pointer(&dst[off1])) = [blockWords]uint32{s0_1, s1_1, s2_1, s3_1, s4_1, s5_1, s6_1, s7_1}
		*(*[blockWords]uint32)(unsafe.Pointer(&dst[off2])) = [blockWords]uint32{s0_2, s1_2, s2_2, s3_2, s4_2, s5_2, s6_2, s7_2}
		*(*[blockWords]uint32)(unsafe.Pointer(&dst[off3])) = [blockWords]uint32{s0_3, s1_3, s2_3, s3_3, s4_3, s5_3, s6_3, s7_3}
	}

	// 尾部不足 4 块：用 decryptBlockInline 单块处理
	for ; i < n; i++ {
		off := i * blockSize
		b := *(*[blockWords]uint32)(unsafe.Pointer(&src[off]))
		s0, s1, s2, s3, s4, s5, s6, s7 := decryptBlockInline(
			b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], rounds, keys)
		*(*[blockWords]uint32)(unsafe.Pointer(&dst[off])) = [blockWords]uint32{s0, s1, s2, s3, s4, s5, s6, s7}
	}
}

// cbcDecryptBlocks 批量解密 CBC 密文块，解密步骤互不依赖，可并行
func cbcDecryptBlocks(c *blockCipher, dst, src []byte) {
	n := len(src)
	if n == 0 {
		return
	}
	// 大块数据启用并行，小块用串行 4 块批量 Decrypt
	if n >= parallelThreshold {
		cbcDecryptBlocksParallel(c, dst, src)
	} else {
		decryptBlocksBatch4(c, dst, src)
	}
}

// cbcDecryptBlocksParallel 多核并行解密 CBC 块，每个 worker 内部再用 4 块批量
func cbcDecryptBlocksParallel(c *blockCipher, dst, src []byte) {
	n := len(src)
	workers := getOptimalWorkerCount(n)
	if workers <= 1 {
		decryptBlocksBatch4(c, dst, src)
		return
	}

	blocks := n / blockSize
	blocksPerWorker := (blocks + workers - 1) / workers
	var wg sync.WaitGroup
	wg.Add(workers)

	for w := 0; w < workers; w++ {
		startBlock := w * blocksPerWorker
		endBlock := startBlock + blocksPerWorker
		if endBlock > blocks {
			endBlock = blocks
		}
		if startBlock >= blocks {
			wg.Done()
			continue
		}
		go func(startIdx, endIdx int) {
			defer wg.Done()
			startOff := startIdx * blockSize
			endOff := endIdx * blockSize
			decryptBlocksBatch4(c, dst[startOff:endOff], src[startOff:endOff])
		}(startBlock, endBlock)
	}
	wg.Wait()
}

// cbcDecryptBulk 批量 CBC 解密：并行解密 → 串行 XOR 链 → 去填充
func cbcDecryptBulk(c *blockCipher, iv, dst, ciphertext []byte) (int, error) {
	n := len(ciphertext)
	// 块对齐与输出容量由调用方保证，这里再挡一次，避免下面的 n-blockSize 取到负下标
	if n < blockSize || n%blockSize != 0 || len(dst) < n {
		return 0, fmt.Errorf("bastion CBC: invalid ciphertext length")
	}
	// 第一步：并行/批量解密所有块到 dst
	cbcDecryptBlocks(c, dst, ciphertext)

	// 第二步：串行 XOR prev 链
	var prev [blockSize]byte
	copy(prev[:], iv)
	var cur [blockSize]byte
	for i := 0; i < n; i += blockSize {
		// 先保存本块原始密文再写 dst：dst 与 ciphertext 同一块内存时写出会覆盖待读的密文
		copy(cur[:], ciphertext[i:i+blockSize])
		xorBytes(dst[i:i+blockSize], prev[:])
		copy(prev[:], cur[:])
	}

	// 第三步：常量时间验证 PKCS#7 填充
	last := dst[n-blockSize:]
	padLen := int(last[blockSize-1])
	pad := uint32(padLen)
	bad := byte(((pad-1)>>31)|((uint32(blockSize)-pad)>>31)) & 1
	for i := 0; i < blockSize; i++ {
		b := last[blockSize-1-i]
		idxDiff := uint32(int32(padLen - i - 1))
		mask := byte(0) - byte((idxDiff>>31)^1)
		bad |= (b ^ byte(padLen)) & mask
	}
	if subtle.ConstantTimeEq(int32(bad), 0) != 1 {
		return 0, fmt.Errorf("bastion CBC: invalid padding")
	}
	return n - padLen, nil
}

// AEAD 认证加密模式

// deriveAEADKeys 从主密钥与 nonce 派生加密和认证子密钥，实现密钥域分离与 nonce 绑定。
// nonce 作为 hkdfDerive salt，不同 nonce 产生完全独立的子密钥对
func deriveAEADKeys(master, nonce []byte) (encKey, macKey []byte, err error) {
	prk := hkdfExtract(master, nonce)
	encKey, err = hkdfExpand(prk, []byte("aead-key"), blockSize)
	if err != nil {
		return nil, nil, fmt.Errorf("bastion AEAD: derive encKey: %w", err)
	}
	macKey, err = hkdfExpand(prk, []byte("tag-key"), blockSize)
	if err != nil {
		return nil, nil, fmt.Errorf("bastion AEAD: derive macKey: %w", err)
	}
	return encKey, macKey, nil
}

// aeadWriteMACLen 写入 AEAD 尾部双长度域：le64(len_aad) || le64(len_ct)
func aeadWriteMACLen(mac *hmacState, aadLen, ctLen int) {
	var lenBuf [16]byte
	binary.LittleEndian.PutUint64(lenBuf[0:8], uint64(aadLen))
	binary.LittleEndian.PutUint64(lenBuf[8:16], uint64(ctLen))
	mac.Write(lenBuf[:])
}

// aeadTagFromHMAC 从 HMAC 输出中截取 16 字节认证标签。
func aeadTagFromHMAC(sum [hashSize]byte) [tagSize]byte {
	var tag [tagSize]byte
	copy(tag[:], sum[:])
	return tag
}

// XTS模式

// xtsProcessSegment 处理一段连续完整块：按批生成 tweak，先 XOR tweak → 批量加解密 → 再 XOR tweak。
// 批大小固定，tweak 数组在栈上复用，不再为整段数据一次性分配 tweak 数组，省掉大块内存搬运。
// 返回处理完后下一块的 tweak（密文窃取要用）
func xtsProcessSegment(c *blockCipher, buf []byte, startTweak [blockSize]byte, encrypt bool) [blockSize]byte {
	const batch = 64
	n := len(buf) / blockSize
	tweak := startTweak
	var tweaks [batch][blockSize]byte

	for off := 0; off < n; {
		cnt := n - off
		if cnt > batch {
			cnt = batch
		}
		// 批内 tweak 从批首开始逐个乘 α
		tweaks[0] = tweak
		for i := 1; i < cnt; i++ {
			tweaks[i] = tweaks[i-1]
			gfMul2_256(tweaks[i][:])
		}

		chunk := buf[off*blockSize : (off+cnt)*blockSize]

		// 第一遍：block ^= tweak
		for i := 0; i < cnt; i++ {
			xorBytes(chunk[i*blockSize:(i+1)*blockSize], tweaks[i][:])
		}

		// 批量加解密（原地），amd64/arm64 平台走汇编 SIMD，不足 4 块回退单块
		if encrypt {
			if !encryptFromInputDispatch(c, chunk, chunk) {
				for i := 0; i < cnt; i++ {
					bo := i * blockSize
					c.Encrypt(chunk[bo:bo+blockSize], chunk[bo:bo+blockSize])
				}
			}
		} else {
			if !decryptFromInputDispatch(c, chunk, chunk) {
				for i := 0; i < cnt; i++ {
					bo := i * blockSize
					c.Decrypt(chunk[bo:bo+blockSize], chunk[bo:bo+blockSize])
				}
			}
		}

		// 第二遍：block ^= tweak
		for i := 0; i < cnt; i++ {
			xorBytes(chunk[i*blockSize:(i+1)*blockSize], tweaks[i][:])
		}

		// 推进到下一批的起始 tweak
		tweak = tweaks[cnt-1]
		gfMul2_256(tweak[:])
		off += cnt
	}
	return tweak
}

// xtsProcessFullBlocksParallel 多核并行处理 XTS 完整块。
// 主线程先把 tweak 顺序推进到各 worker 的分片起点（tweak 递推有顺序依赖，不能各 worker 各推一遍），
// worker 只在分片内按批就地推进；返回 buf 处理完后下一块的 tweak
func xtsProcessFullBlocksParallel(c *blockCipher, buf []byte, startTweak [blockSize]byte, encrypt bool) [blockSize]byte {
	n := len(buf)
	workers := getOptimalWorkerCount(n)
	if workers <= 1 {
		return xtsProcessSegment(c, buf, startTweak, encrypt)
	}

	blocks := n / blockSize
	blocksPerWorker := (blocks + workers - 1) / workers

	// 分片起点 tweak：主线程顺序推进一次拿到，顺带把尾部（下一块）tweak 推到 buf 之后
	starts := make([][blockSize]byte, workers)
	next := startTweak
	k := 0
	for w := 0; w < workers; w++ {
		starts[w] = next
		for i := 0; i < blocksPerWorker && k < blocks; i++ {
			gfMul2_256(next[:])
			k++
		}
	}
	for ; k < blocks; k++ {
		gfMul2_256(next[:])
	}

	var wg sync.WaitGroup
	wg.Add(workers)

	for w := 0; w < workers; w++ {
		startBlock := w * blocksPerWorker
		endBlock := startBlock + blocksPerWorker
		if endBlock > blocks {
			endBlock = blocks
		}
		if startBlock >= blocks {
			wg.Done()
			continue
		}

		go func(startIdx, endIdx int, startTweak [blockSize]byte) {
			defer wg.Done()
			startOff := startIdx * blockSize
			endOff := endIdx * blockSize
			xtsProcessSegment(c, buf[startOff:endOff], startTweak, encrypt)
		}(startBlock, endBlock, starts[w])
	}
	wg.Wait()

	return next
}

// xtsProcessInto 把 XTS 处理结果写入调用者的 dst（容量需不小于 src），复用缓冲避免每次分配输出。
// src 不足一块时不处理并返回 false，与一次性接口的最小块约定对应
func xtsProcessInto(block1, block2 *blockCipher, dst, src []byte, sector uint64, encrypt bool) bool {
	n := len(src)
	if n < blockSize || len(dst) < n {
		return false
	}
	result := dst[:n]
	copy(result, src)

	var tweak [32]byte
	binary.LittleEndian.PutUint64(tweak[24:], sector)
	block2.Encrypt(tweak[:], tweak[:])

	fullBlocks := n / blockSize
	partial := n % blockSize

	processBlocks := fullBlocks
	if partial > 0 {
		processBlocks = fullBlocks - 1
	}

	if processBlocks > 0 {
		// 完整块部分：按批就地推进 tweak（不再为整段数据预分配 tweak 数组），
		// 大数据量多核并行，小数据量串行；返回下一块的 tweak 供密文窃取使用
		fullBytes := processBlocks * blockSize
		if fullBytes >= parallelThreshold {
			tweak = xtsProcessFullBlocksParallel(block1, result[:fullBytes], tweak, encrypt)
		} else {
			tweak = xtsProcessSegment(block1, result[:fullBytes], tweak, encrypt)
		}
	}

	if partial > 0 && fullBlocks >= 1 {
		prevOff := (fullBlocks - 1) * blockSize
		lastOff := fullBlocks * blockSize

		if encrypt {
			xtsCiphertextStealingEncrypt(block1, result, prevOff, lastOff, partial, tweak[:])
		} else {
			xtsCiphertextStealingDecrypt(block1, result, prevOff, lastOff, partial, tweak[:])
		}
	}

	return true
}

func xtsCiphertextStealingEncrypt(block *blockCipher, data []byte, prevOff, lastOff int, m int, tweak []byte) {
	// 栈上定长数组，避免每次堆分配
	var Ppartial, Pprev, CC, PP [blockSize]byte
	copy(Ppartial[:m], data[lastOff:lastOff+m])
	copy(Pprev[:], data[prevOff:prevOff+blockSize])

	CC = Pprev
	xorBytes(CC[:], tweak)
	block.Encrypt(CC[:], CC[:])
	xorBytes(CC[:], tweak)

	copy(data[lastOff:lastOff+m], CC[:m])

	copy(PP[:blockSize-m], CC[m:blockSize])
	copy(PP[blockSize-m:], Ppartial[:m])

	gfMul2_256(tweak)

	xorBytes(PP[:], tweak)
	block.Encrypt(PP[:], PP[:])
	xorBytes(PP[:], tweak)

	copy(data[prevOff:prevOff+blockSize], PP[:])
}

func xtsCiphertextStealingDecrypt(block *blockCipher, data []byte, prevOff, lastOff int, m int, tweak []byte) {
	// 栈上定长数组，避免每次堆分配
	var Cpartial, tweakN1, PP, CC [blockSize]byte
	copy(Cpartial[:m], data[lastOff:lastOff+m])

	copy(tweakN1[:], tweak)
	gfMul2_256(tweakN1[:])

	copy(PP[:], data[prevOff:prevOff+blockSize])
	xorBytes(PP[:], tweakN1[:])
	block.Decrypt(PP[:], PP[:])
	xorBytes(PP[:], tweakN1[:])

	copy(data[lastOff:lastOff+m], PP[blockSize-m:blockSize])

	copy(CC[:m], Cpartial[:m])
	copy(CC[m:], PP[:blockSize-m])

	xorBytes(CC[:], tweak)
	block.Decrypt(CC[:], CC[:])
	xorBytes(CC[:], tweak)

	copy(data[prevOff:prevOff+blockSize], CC[:])
}

// gfMul2_256 在 GF(2^256) 中乘以 α = 2
// 32 字节看作大端 256 位整数，乘 2 = 整体左移 1 位
func gfMul2_256(x []byte) {
	w0 := binary.BigEndian.Uint64(x[0:8])
	w1 := binary.BigEndian.Uint64(x[8:16])
	w2 := binary.BigEndian.Uint64(x[16:24])
	w3 := binary.BigEndian.Uint64(x[24:32])

	// 最高位（x[0] 的 bit7）决定是否做多项式约简
	carry := w0 >> 63

	// 整段左移 1 位，低一字节的高位进位补到高一字节的最低 bit
	w0 = (w0 << 1) | (w1 >> 63)
	w1 = (w1 << 1) | (w2 >> 63)
	w2 = (w2 << 1) | (w3 >> 63)
	w3 = w3 << 1

	// 无分支：carry=1 时异或多项式 0x0425（落在 x[31]/x[30]），否则掩码归零
	m := uint64(0) - uint64(carry)
	w3 ^= 0x0425 & m

	binary.BigEndian.PutUint64(x[0:8], w0)
	binary.BigEndian.PutUint64(x[8:16], w1)
	binary.BigEndian.PutUint64(x[16:24], w2)
	binary.BigEndian.PutUint64(x[24:32], w3)
}

// xorBytes dst 逐 64 位异或 src（对齐批量加速）
// 切片首地址非 8 字节对齐时退回逐字节：转 *uint64 在对齐要求严格的架构上会 panic
func xorBytes(dst, src []byte) {
	// 下面按 dst 长度做 8 字节批量读，src 更短时 unsafe.Slice 会越过 src 末尾
	if len(src) < len(dst) {
		panic("bastion: xor source is shorter than destination")
	}
	// 64位批量异或
	n := len(dst) & ^7 // 向下取整到8的倍数
	if n > 0 && (uintptr(unsafe.Pointer(&dst[0]))|uintptr(unsafe.Pointer(&src[0])))&7 != 0 {
		n = 0
	}
	if n > 0 {
		pd := unsafe.Slice((*uint64)(unsafe.Pointer(&dst[0])), n>>3)
		ps := unsafe.Slice((*uint64)(unsafe.Pointer(&src[0])), n>>3)
		for i := range pd {
			pd[i] ^= ps[i]
		}
	}
	// 处理剩余字节（非对齐回退时为整段）
	for i := n; i < len(dst); i++ {
		dst[i] ^= src[i]
	}
}

// xorWords 批量异或 dst ^= src ^ key，CTR 流用
// 任一切片首地址非 8 字节对齐时退回逐字节，理由同 xorBytes
func xorWords(dst, src, key []byte) {
	// 下面按 dst 长度做 8 字节批量读，src/key 更短时 unsafe.Slice 会越过末尾
	if len(src) < len(dst) || len(key) < len(dst) {
		panic("bastion: xor source or key is shorter than destination")
	}
	n := len(dst) & ^7
	if n > 0 && (uintptr(unsafe.Pointer(&dst[0]))|uintptr(unsafe.Pointer(&src[0]))|uintptr(unsafe.Pointer(&key[0])))&7 != 0 {
		n = 0
	}
	if n > 0 {
		pd := unsafe.Slice((*uint64)(unsafe.Pointer(&dst[0])), n>>3)
		ps := unsafe.Slice((*uint64)(unsafe.Pointer(&src[0])), n>>3)
		pk := unsafe.Slice((*uint64)(unsafe.Pointer(&key[0])), n>>3)
		for i := range pd {
			pd[i] = ps[i] ^ pk[i]
		}
	}
	for i := n; i < len(dst); i++ {
		dst[i] = src[i] ^ key[i]
	}
}

// 哈希

// 树形哈希：1 KiB chunk 内部顺序压缩，chunk 之间用 8 链 SIMD 并行（无 AVX2 时按
// 两个 4 链半区或标量），最后二进制树合并
const (
	hashChunkSize    = 1024
	hashGroupChunks  = 8
	hashGroupSize    = hashChunkSize * hashGroupChunks
	hashTreeMaxDepth = 64
)

// 三个域分离 IV：基础 IV 分别异或 chunk/parent/root 固定常数
var hashIVChunk = [8]uint32{
	0xF43E9FDE, 0xC42DD290, 0xCFF23312, 0xF9A23D0E,
	0x4A8967EC, 0x579B45DD, 0x9A6813C0, 0x9952632C,
}
var hashIVParent = [8]uint32{
	0x4E368CEF, 0x3EC4A656, 0x2F77795C, 0xA63F867E,
	0xF5076A5D, 0xB29A595C, 0x17AD2333, 0xB7AEA190,
}
var hashIVRoot = [8]uint32{
	0x2F21C781, 0x83B7BDF2, 0x823A95BD, 0x91A6F956,
	0x91A27BC8, 0x52793851, 0x20070C1E, 0xEEA7C40E,
}

type hashNode struct {
	cv    [8]uint32
	start uint64
	count uint64
}

// Hash 树形哈希，缓冲区装 4 个 chunk，栈保存已完成的子树
type hashState struct {
	buf        [hashGroupSize]byte
	bufLen     int
	totalBytes uint64
	chunkIndex uint64
	stack      [hashTreeMaxDepth]hashNode
	stackLen   int
	// groups 复用的攒组列表，避免每次 Write 重新分配
	groups [][]byte
}

// newHash 创建哈希
func newHash() *hashState {
	h := &hashState{}
	h.Reset()
	return h
}

// loadBlockWordsLE 从 src 按小端序加载 8 个 uint32 到 dst
func loadBlockWordsLE(dst *[8]uint32, src []byte) {
	for i := 0; i < 8; i++ {
		dst[i] = binary.LittleEndian.Uint32(src[i*4:])
	}
}

func (h *hashState) Reset() {
	h.bufLen = 0
	h.totalBytes = 0
	h.chunkIndex = 0
	h.stackLen = 0
}

func hashCvToBytes(cv *[8]uint32, out *[32]byte) {
	for i := 0; i < 8; i++ {
		binary.LittleEndian.PutUint32(out[i*4:], cv[i])
	}
}

// hashChunkCV 一个 chunk 的链值：chunk 索引和字节长度异或进 chunk IV
// 按 64 字节块顺序压缩，尾块补零；长度已经绑进 chunk IV
func hashChunkCV(data []byte, length int, index uint64, out *[8]uint32) {
	st := hashIVChunk
	st[0] ^= uint32(index)
	st[1] ^= uint32(index >> 32)
	st[2] ^= uint32(length)
	st[3] ^= uint32(uint64(length) >> 32)

	if length == 0 {
		var zero [64]byte
		bastionARXCompress(&st, zero[:], true)
		*out = st
		return
	}

	blocks := (length + 63) / 64
	for b := 0; b < blocks; b++ {
		off := b * 64
		last := b+1 == blocks
		if off+64 <= length {
			bastionARXCompress(&st, data[off:off+64], last)
		} else {
			// 尾块不足 64 字节的部分补零，真实长度已绑进 chunk IV
			var tail [64]byte
			copy(tail[:], data[off:length])
			bastionARXCompress(&st, tail[:], last)
		}
	}
	*out = st
}

// hashChunkCV4x 4 个完整 chunk 并行算链值，复用 4 链 SIMD 压缩；
// data 覆盖连续 4 个 chunk（4 KiB）
func hashChunkCV4x(data []byte, firstIndex uint64) [4][8]uint32 {
	var states [8][4]uint32
	for i := 0; i < 8; i++ {
		for lane := 0; lane < 4; lane++ {
			states[i][lane] = hashIVChunk[i]
		}
	}
	// chunk 索引和长度异或进各自链的 chunk IV
	for lane := 0; lane < 4; lane++ {
		index := firstIndex + uint64(lane)
		states[0][lane] ^= uint32(index)
		states[1][lane] ^= uint32(index >> 32)
		states[2][lane] ^= uint32(hashChunkSize)
	}

	// 4 条链的白化字都只依赖消息块，下一块提前算，4 路乘法链与当前块压缩错开；
	// 双缓冲按奇偶下标轮换，免去每块整体复制白化字
	var blocks [4][64]byte
	var wBufLo, wBufHi [2][hashKeyWords][4]uint32
	cur := 0
	for lane := 0; lane < 4; lane++ {
		copy(blocks[lane][:], data[lane*hashChunkSize:lane*hashChunkSize+64])
	}
	hashKeyMap4x(&blocks, 0, &wBufLo[cur])
	hashKeyMap4x(&blocks, 32, &wBufHi[cur])

	for b := 0; b < hashChunkSize/64; b++ {
		last := b == hashChunkSize/64-1
		if !last {
			for lane := 0; lane < 4; lane++ {
				off := lane*hashChunkSize + (b+1)*64
				copy(blocks[lane][:], data[off:off+64])
			}
			hashKeyMap4x(&blocks, 0, &wBufLo[cur^1])
			hashKeyMap4x(&blocks, 32, &wBufHi[cur^1])
		}
		hashCompress4xPre(&states, &wBufLo[cur], &wBufHi[cur], last)
		if !last {
			cur ^= 1
		}
	}

	var cvs [4][8]uint32
	for lane := 0; lane < 4; lane++ {
		for i := 0; i < 8; i++ {
			cvs[lane][i] = states[i][lane]
		}
	}
	return cvs
}

// hashChunkCV8x 8 个完整 chunk 并行算链值：AVX2 走 8 链压缩，其余平台按两个 4 链半区（无 SIMD 走标量）
// data 覆盖连续 8 个 chunk（8 KiB）
func hashChunkCV8x(data []byte, firstIndex uint64) [8][8]uint32 {
	var cvs [8][8]uint32
	if hashCompress8xAvailable() {
		// 状态按 [字][链] 布局，chunk 索引和长度异或进各自链的 chunk IV
		var stW [hashKeyWords][8]uint32
		var wBufLo, wBufHi [2][hashKeyWords][8]uint32
		cur := 0
		for i := 0; i < 8; i++ {
			for lane := 0; lane < 8; lane++ {
				stW[i][lane] = hashIVChunk[i]
			}
		}
		for lane := 0; lane < 8; lane++ {
			index := firstIndex + uint64(lane)
			stW[0][lane] ^= uint32(index)
			stW[1][lane] ^= uint32(index >> 32)
			stW[2][lane] ^= uint32(hashChunkSize)
		}

		// 8 条链的两半白化字只依赖消息块，下一块提前算，与当前块的压缩错开；
		// 双缓冲按奇偶下标轮换，免去每块整体复制白化字
		hashKeyMap8xDisp(data, 0, &wBufLo[cur])
		hashKeyMap8xDisp(data, 32, &wBufHi[cur])
		for b := 0; b < hashChunkSize/64; b++ {
			last := b == hashChunkSize/64-1
			if !last {
				hashKeyMap8xDisp(data, (b+1)*64, &wBufLo[cur^1])
				hashKeyMap8xDisp(data, (b+1)*64+32, &wBufHi[cur^1])
			}
			hashCompress8xSIMD(&stW, &wBufLo[cur], &wBufHi[cur], last)
			if !last {
				cur ^= 1
			}
		}
		for lane := 0; lane < 8; lane++ {
			for i := 0; i < 8; i++ {
				cvs[lane][i] = stW[i][lane]
			}
		}
		return cvs
	}

	// 无 AVX2：两个 4 链半区
	half := hashChunkCV4x(data[:4*hashChunkSize], firstIndex)
	copy(cvs[:4], half[:])
	half = hashChunkCV4x(data[4*hashChunkSize:], firstIndex+4)
	copy(cvs[4:], half[:])
	return cvs
}

// hashParentCV 父节点：左右链值拼成一个 64 字节块做域分离压缩，
// 子树起点/块数异或进 parent IV
func hashParentCV(left, right *[8]uint32, start, count uint64, out *[8]uint32) {
	st := hashIVParent
	st[0] ^= uint32(start)
	st[1] ^= uint32(start >> 32)
	st[2] ^= uint32(count)
	st[3] ^= uint32(count >> 32)

	var block [64]byte
	hashCvToBytes(left, (*[32]byte)(block[:32]))
	hashCvToBytes(right, (*[32]byte)(block[32:]))
	bastionARXCompress(&st, block[:], true)
	*out = st
}

// hashParentCV4x 4 对父节点批量合并：每对的左右链值拼成一个 64 字节块，
// 4 条链同拍压缩，对与对之间相互独立
func hashParentCV4x(lefts, rights *[4][8]uint32, firstStart, count uint64) [4][8]uint32 {
	var states [8][4]uint32
	for i := 0; i < 4; i++ {
		start := firstStart + uint64(2*i)
		for w := 0; w < 8; w++ {
			states[w][i] = hashIVParent[w]
		}
		states[0][i] ^= uint32(start)
		states[1][i] ^= uint32(start >> 32)
		states[2][i] ^= uint32(count)
		states[3][i] ^= uint32(count >> 32)
	}

	var blocks [4][64]byte
	for i := 0; i < 4; i++ {
		hashCvToBytes(&lefts[i], (*[32]byte)(blocks[i][:32]))
		hashCvToBytes(&rights[i], (*[32]byte)(blocks[i][32:]))
	}

	hashCompress4x(&states, &blocks, true)

	var out [4][8]uint32
	for i := 0; i < 4; i++ {
		for w := 0; w < 8; w++ {
			out[i][w] = states[w][i]
		}
	}
	return out
}

// pushCV 压入一个 chunk 链值，凑满同高度的两棵子树就合并
func (h *hashState) pushCV(cv *[8]uint32, start uint64) {
	h.stack[h.stackLen] = hashNode{cv: *cv, start: start, count: 1}
	h.stackLen++
	for h.stackLen >= 2 {
		left := &h.stack[h.stackLen-2]
		right := &h.stack[h.stackLen-1]
		if left.count != right.count {
			break
		}
		var parent [8]uint32
		hashParentCV(&left.cv, &right.cv, left.start, left.count+right.count, &parent)
		left.cv = parent
		left.count += right.count
		h.stackLen--
	}
}

// treeRoot 从栈顶向右折叠成根，再做根域分离
func (h *hashState) treeRoot(out *[32]byte) {
	root := h.stack[h.stackLen-1]
	h.stackLen--
	for h.stackLen > 0 {
		left := h.stack[h.stackLen-1]
		h.stackLen--
		var parent [8]uint32
		hashParentCV(&left.cv, &root.cv, left.start, left.count+root.count, &parent)
		root.cv = parent
		root.count += left.count
		root.start = left.start
	}

	// 从栈顶向右折叠成根，再做根域分离（chunk 总数和总字节数异或进 root IV）
	st := hashIVRoot
	st[0] ^= uint32(h.chunkIndex)
	st[1] ^= uint32(h.chunkIndex >> 32)
	st[2] ^= uint32(h.totalBytes)
	st[3] ^= uint32(h.totalBytes >> 32)

	// 根块 = 根链值 32 字节 + 32 字节零；零半的白化字是固定常量
	var rootBlock [64]byte
	hashCvToBytes(&root.cv, (*[32]byte)(rootBlock[:32]))
	bastionARXCompress(&st, rootBlock[:], true)
	hashCvToBytes(&st, out)
}

// hashMinGroupsForParallel 哈希并行批次达到这么多组（即这么多个 4KiB）才值得
// 跨 goroutine 分发，小批次同步开销超过收益，直接在当前 goroutine 算完
const hashMinGroupsForParallel = 16

func (h *hashState) Write(data []byte) (int, error) {
	n := len(data)
	h.totalBytes += uint64(n)

	// 缓冲区有残留先补成一组；之后 data 的对齐部分直接按组切片引用，
	// 零拷贝攒组，只有尾部不满一组才进缓冲区
	groups := h.groups[:0]
	if h.bufLen > 0 {
		take := hashGroupSize - h.bufLen
		if take > len(data) {
			take = len(data)
		}
		copy(h.buf[h.bufLen:], data[:take])
		h.bufLen += take
		data = data[take:]
		if h.bufLen == hashGroupSize {
			// 缓冲区拼满一组立即吸收：后续尾部还要复用 h.buf，
			// 组列表里若还引用 h.buf 会被覆写污染
			h.absorbSlice(h.buf[:])
			h.bufLen = 0
		}
	}

	// 对齐部分逐组直接引用 data，不经过缓冲区
	for len(data) >= hashGroupSize {
		groups = append(groups, data[:hashGroupSize])
		data = data[hashGroupSize:]
		// 单次 Write 攒组上限：超过就先吸收，防止大块输入时组列表无限涨
		if len(groups) >= hashMinGroupsForParallel*hashGroupChunks {
			h.absorbGroupsParallel(groups)
			// 先清掉这一批的切片引用再复用底层数组，否则实例会一直持有已经处理完的输入缓冲
			for i := range groups {
				groups[i] = nil
			}
			groups = groups[:0]
		}
	}

	// 尾部零头进缓冲区；data 已耗尽且缓冲区有残留时保持原样不动
	if len(data) > 0 {
		copy(h.buf[:], data[:])
		h.bufLen = len(data)
	}

	if len(groups) >= hashMinGroupsForParallel {
		h.absorbGroupsParallel(groups)
	} else {
		for i := range groups {
			h.absorbSlice(groups[i])
		}
	}
	// 清掉攒组表里的切片引用，避免实例长期持有上一次 Write 的大缓冲
	for i := range groups {
		groups[i] = nil
	}
	h.groups = groups[:0]
	return n, nil
}

// absorbSlice 吸收一组 8 个完整 chunk：8 链并行算链值，栈顶子树块数足够时
// 组内批量配对合并，否则退回逐 chunk 压栈（两种节奏都与逐 chunk 参考一致）
func (h *hashState) absorbSlice(data []byte) {
	cvs := hashChunkCV8x(data, h.chunkIndex)
	h.pushGroupCVs(&cvs)
	h.chunkIndex += hashGroupChunks
}

// pushGroupCVs 压入一组 chunk 链值：栈顶子树块数不小于组块数时，组内 4 对同高度链值批量合并成父节点再压栈
// 栈顶块数更小时逐 chunk 的贪婪配对会抢在组内配对之前发生，退回逐 chunk 压栈保持树形状一致
func (h *hashState) pushGroupCVs(cvs *[8][8]uint32) {
	firstStart := h.chunkIndex
	if h.stackLen > 0 && h.stack[h.stackLen-1].count < hashGroupChunks {
		for lane := 0; lane < 8; lane++ {
			h.pushCV(&cvs[lane], firstStart+uint64(lane))
		}
		return
	}
	var lefts, rights [4][8]uint32
	for i := 0; i < 4; i++ {
		lefts[i] = cvs[2*i]
		rights[i] = cvs[2*i+1]
	}
	parents := hashParentCV4x(&lefts, &rights, firstStart, 2)
	for i := 0; i < 4; i++ {
		h.pushNode(hashNode{cv: parents[i], start: firstStart + uint64(2*i), count: 2})
	}
}

// pushGroupCVs4 压入 4 个 chunk 链值：栈顶子树块数不小于 4 时 2 对批量合并（批量函数只用前 2 条链），
// 否则逐 chunk 压栈，供缓冲区余量（不足一组）的尾部批量化
func (h *hashState) pushGroupCVs4(cvs *[4][8]uint32) {
	firstStart := h.chunkIndex
	if h.stackLen > 0 && h.stack[h.stackLen-1].count < 4 {
		for lane := 0; lane < 4; lane++ {
			h.pushCV(&cvs[lane], firstStart+uint64(lane))
		}
		return
	}
	lefts := [4][8]uint32{cvs[0], cvs[2], cvs[0], cvs[0]}
	rights := [4][8]uint32{cvs[1], cvs[3], cvs[0], cvs[0]}
	parents := hashParentCV4x(&lefts, &rights, firstStart, 2)
	for i := 0; i < 2; i++ {
		h.pushNode(hashNode{cv: parents[i], start: firstStart + uint64(2*i), count: 2})
	}
}

// absorbGroupsParallel 并行处理 chunkIndex 起连续组的组序列，每个并行段必须覆盖 2 的幂个组（约束见 maxGpw）
// 长度为 2 的幂的段在 worker 本地折叠成单个满树根后按段顺序 push，树形状与逐 chunk 串行一致，余数组走串行
func (h *hashState) absorbGroupsParallel(groups [][]byte) {
	if len(groups) == 0 {
		return
	}
	baseIndex := h.chunkIndex

	// 段长（gpw 组 × 每组 chunk 数）必须不超过栈顶子树块数，否则逐 chunk 压栈会在段中途与栈顶合并，
	// 段根本地折叠无法等价替换这种合并节奏；栈顶块数不足一组时整批退回串行
	topCount := ^uint64(0) // 空栈视为无约束
	if h.stackLen > 0 {
		topCount = h.stack[h.stackLen-1].count
	}
	maxGpw := topCount / hashGroupChunks
	if maxGpw == 0 {
		for g := 0; g < len(groups); g++ {
			h.absorbSlice(groups[g])
		}
		return
	}

	spawned := getOptimalWorkerCount(len(groups) * hashGroupSize)
	gpw := 1
	for gpw*2 <= len(groups) && len(groups)/gpw > spawned && uint64(gpw*2) <= maxGpw {
		gpw *= 2
	}
	fullGroups := len(groups) / gpw * gpw

	if fullGroups > 0 {
		segments := fullGroups / gpw
		roots := make([]hashNode, segments)
		var wg sync.WaitGroup
		wg.Add(segments)
		for s := 0; s < segments; s++ {
			go func(s int) {
				defer wg.Done()
				first := s * gpw
				// 轻量本地栈：只折叠本段的 chunk，不开完整 Hash 状态
				var localStack [hashTreeMaxDepth]hashNode
				localLen := 0
				localIndex := baseIndex + uint64(first)*hashGroupChunks
				for g := first; g < first+gpw; g++ {
					cvs := hashChunkCV8x(groups[g], localIndex)
					for lane := 0; lane < 8; lane++ {
						// 与 Hash.pushCV 相同的树折叠，只是操作本地栈
						localStack[localLen] = hashNode{cv: cvs[lane], start: localIndex + uint64(lane), count: 1}
						localLen++
						for localLen >= 2 {
							left := &localStack[localLen-2]
							right := &localStack[localLen-1]
							if left.count != right.count {
								break
							}
							var parent [8]uint32
							hashParentCV(&left.cv, &right.cv, left.start, left.count+right.count, &parent)
							left.cv = parent
							left.count += right.count
							localLen--
						}
					}
					localIndex += hashGroupChunks
				}
				roots[s] = localStack[0]
			}(s)
		}
		wg.Wait()

		for i := range roots {
			h.pushNode(roots[i])
		}
		h.chunkIndex = baseIndex + uint64(fullGroups)*hashGroupChunks
	}

	// 余数组走原串行路径
	for g := fullGroups; g < len(groups); g++ {
		h.absorbSlice(groups[g])
	}
}

// pushNode 压入一个已完成子树节点，凑满同高度的两棵子树就合并
func (h *hashState) pushNode(node hashNode) {
	h.stack[h.stackLen] = node
	h.stackLen++
	for h.stackLen >= 2 {
		left := &h.stack[h.stackLen-2]
		right := &h.stack[h.stackLen-1]
		if left.count != right.count {
			break
		}
		var parent [8]uint32
		hashParentCV(&left.cv, &right.cv, left.start, left.count+right.count, &parent)
		left.cv = parent
		left.count += right.count
		h.stackLen--
	}
}

// sumDigest 算最终摘要：处理缓冲区剩余 chunk，折叠树，输出 32 字节
func (h *hashState) sumDigest() [hashSize]byte {
	c := *h

	// 缓冲区里的完整 chunk 每 4 个一批并行算链值（不足一组最多 7 个，余 1-3 个串行），
	// 短输入整体落在缓冲区时这条路径就是主热点
	off := 0
	for c.bufLen-off >= 4*hashChunkSize {
		cvs := hashChunkCV4x(c.buf[off:off+4*hashChunkSize], c.chunkIndex)
		c.pushGroupCVs4(&cvs)
		c.chunkIndex += 4
		off += 4 * hashChunkSize
	}

	for c.bufLen-off >= hashChunkSize {
		var cv [8]uint32
		hashChunkCV(c.buf[off:off+hashChunkSize], hashChunkSize, c.chunkIndex, &cv)
		c.pushCV(&cv, c.chunkIndex)
		c.chunkIndex++
		off += hashChunkSize
	}

	if off < c.bufLen {
		var cv [8]uint32
		hashChunkCV(c.buf[off:c.bufLen], c.bufLen-off, c.chunkIndex, &cv)
		c.pushCV(&cv, c.chunkIndex)
		c.chunkIndex++
	} else if c.chunkIndex == 0 {
		// 空输入也占一个长度 0 的 chunk
		var cv [8]uint32
		hashChunkCV(nil, 0, 0, &cv)
		c.pushCV(&cv, 0)
		c.chunkIndex = 1
	}

	var out [hashSize]byte
	c.treeRoot(&out)
	return out
}

// sumDigest 一次性计算哈希
func sumDigest(data []byte) [hashSize]byte {
	h := newHash()
	h.Write(data)
	return h.sumDigest()
}

// HMAC消息认证码

// HMAC 标准 RFC 2104 构造，inner/outer 两把 Hash 各自写入 ipad/opad 块
type hmacState struct {
	inner *hashState
	outer *hashState
	ipad  [hmacBlockSize]byte
	opad  [hmacBlockSize]byte
}

// newHMAC 创建 HMAC
func newHMAC(key []byte) *hmacState {
	h := &hmacState{}
	var k [hmacBlockSize]byte
	if len(key) > hmacBlockSize {
		hashed := sumDigest(key)
		copy(k[:], hashed[:])
	} else {
		copy(k[:], key)
	}

	for i := 0; i < hmacBlockSize; i++ {
		h.ipad[i] = k[i] ^ 0x36
		h.opad[i] = k[i] ^ 0x5C
	}

	h.inner = newHash()
	h.outer = newHash()
	h.Reset()
	return h
}

// Reset 复位到密钥初始状态
func (h *hmacState) Reset() {
	h.inner.Reset()
	h.inner.Write(h.ipad[:])
	h.outer.Reset()
	h.outer.Write(h.opad[:])
}

func (h *hmacState) Write(data []byte) (int, error) {
	return h.inner.Write(data)
}

func (h *hmacState) sumDigest() [32]byte {
	innerHash := h.inner.sumDigest()

	// outer 每次重新写入 opad 与 inner 摘要，sumDigest 可重复调用
	h.outer.Reset()
	h.outer.Write(h.opad[:])
	h.outer.Write(innerHash[:])
	return h.outer.sumDigest()
}

// computeHMAC 一次性计算 HMAC
func computeHMAC(key, message []byte) [32]byte {
	h := newHMAC(key)
	h.Write(message)
	return h.sumDigest()
}

// 密钥派生函数

// hkdfExtract hkdfDerive 提取，HMAC(salt, ikm)
func hkdfExtract(ikm, salt []byte) [kdfHashLen]byte {
	if salt == nil {
		salt = make([]byte, kdfHashLen)
	}
	return computeHMAC(salt, ikm)
}

// hkdfExpand hkdfDerive 扩展
func hkdfExpand(prk [kdfHashLen]byte, info []byte, length int) ([]byte, error) {
	if length <= 0 {
		return nil, fmt.Errorf("bastion hkdfDerive expand: invalid length %d", length)
	}
	if length > 255*kdfHashLen {
		return nil, fmt.Errorf("bastion hkdfDerive expand: length %d exceeds max %d", length, 255*kdfHashLen)
	}

	result := make([]byte, 0, length)
	var prev [kdfHashLen]byte
	hasPrev := false

	// HMAC 实例复用一个：每轮 Reset 后重新吸收，省掉每轮构造底层 Hash 的分配
	h := newHMAC(prk[:])
	for counter := byte(1); len(result) < length; counter++ {
		h.Reset()
		if hasPrev {
			h.Write(prev[:])
		}
		h.Write(info)
		h.Write([]byte{counter})
		prev = h.sumDigest()
		hasPrev = true
		result = append(result, prev[:]...)
	}

	return result[:length], nil
}

// hkdfDerive 完整的 hkdfDerive 派生
func hkdfDerive(ikm, salt, info []byte, length int) ([]byte, error) {
	prk := hkdfExtract(ikm, salt)
	return hkdfExpand(prk, info, length)
}

// PBKDF2 密码基密钥派生，按 RFC 2898
func pbkdf2Derive(password, salt []byte, iterations, keyLen int) ([]byte, error) {
	if iterations < 1 {
		return nil, fmt.Errorf("bastion PBKDF2: iterations must be >= 1, got %d", iterations)
	}
	if keyLen < 1 {
		return nil, fmt.Errorf("bastion PBKDF2: keyLen must be >= 1, got %d", keyLen)
	}
	if len(password) == 0 {
		return nil, fmt.Errorf("bastion PBKDF2: password must not be empty")
	}

	// 输出长度上限与 C++ 一致（int 最大值减一块取整余量），保证下面的块数乘法不会溢出，
	// 32 位平台上超大 keyLen 会让 numBlocks*kdfHashLen 溢出成负数导致 make 直接 panic
	if keyLen > (1<<31)-32 {
		return nil, fmt.Errorf("bastion PBKDF2: keyLen too large")
	}

	numBlocks := (keyLen + kdfHashLen - 1) / kdfHashLen

	result := make([]byte, numBlocks*kdfHashLen)

	// 块数不足 4 时并行只有开销没有收益，直接串行
	if numBlocks < 4 {
		for blockIdx := 1; blockIdx <= numBlocks; blockIdx++ {
			acc := pbkdf2Block(password, salt, iterations, blockIdx)
			copy(result[(blockIdx-1)*kdfHashLen:], acc[:])
		}
		return result[:keyLen], nil
	}

	// RFC 2898 各输出块链完全独立，多核并行每个 worker 处理一段块区间
	// 每个 worker 至少 4 块，迭代热点才能走 4 链 SIMD
	workers := getOptimalWorkerCount(numBlocks * kdfHashLen)
	if workers > numBlocks/4 {
		workers = numBlocks / 4
	}
	if workers < 1 {
		workers = 1
	}
	var wg sync.WaitGroup
	blocksPerWorker := (numBlocks + workers - 1) / workers
	for w := 0; w < workers; w++ {
		start := w*blocksPerWorker + 1
		end := (w+1)*blocksPerWorker + 1
		if end > numBlocks+1 {
			end = numBlocks + 1
		}
		if start >= end {
			continue
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			idx := s
			for idx+3 < e {
				acc := pbkdf2Block4(password, salt, iterations, [4]int{idx, idx + 1, idx + 2, idx + 3})
				for lane := 0; lane < 4; lane++ {
					copy(result[(idx-1+lane)*kdfHashLen:], acc[lane][:])
				}
				idx += 4
			}
			for ; idx < e; idx++ {
				acc := pbkdf2Block(password, salt, iterations, idx)
				copy(result[(idx-1)*kdfHashLen:], acc[:])
			}
		}(start, end)
	}
	wg.Wait()

	return result[:keyLen], nil
}

// pbkdf2Block 计算 PBKDF2 的第 blockIdx 个输出块（各块独立，可并行）
func pbkdf2Block(password, salt []byte, iterations, blockIdx int) [kdfHashLen]byte {
	h := newHMAC(password)
	h.Write(salt)
	// PBKDF2 块索引按 RFC 2898 使用大端序编码，保持与标准兼容。
	var beBlock [4]byte
	binary.BigEndian.PutUint32(beBlock[:], uint32(blockIdx))
	h.Write(beBlock[:])
	uPrev := h.sumDigest()

	var accumulator [kdfHashLen]byte
	copy(accumulator[:], uPrev[:])

	// 用 j < iterations 计数：32 位平台上 j 取到 MaxInt32 时 j++ 会溢出成负数
	for j := 1; j < iterations; j++ {
		h.Reset()
		h.Write(uPrev[:])
		uCurr := h.sumDigest()

		for k := 0; k < kdfHashLen; k++ {
			accumulator[k] ^= uCurr[k]
		}
		uPrev = uCurr
	}
	return accumulator
}

// pbkdf2Block4 一次算 4 个输出块，迭代热点走 4 链 SIMD
func pbkdf2Block4(password, salt []byte, iterations int, blockIdx [4]int) [4][kdfHashLen]byte {
	var acc, u [4][kdfHashLen]byte

	// U1 = HMAC(password, salt || BE32(idx))，salt 长度不固定，走标量 HMAC
	for lane := 0; lane < 4; lane++ {
		h := newHMAC(password)
		h.Write(salt)
		var beBlock [4]byte
		binary.BigEndian.PutUint32(beBlock[:], uint32(blockIdx[lane]))
		h.Write(beBlock[:])
		u[lane] = h.sumDigest()
		acc[lane] = u[lane]
	}

	// 迭代热点：密钥不变量只算一次，U 都是 32 字节，4 条链同拍压缩
	ctx := newHmacCtx(password)
	for j := 1; j < iterations; j++ {
		u = ctx.compute(&u)
		for lane := 0; lane < 4; lane++ {
			for k := 0; k < kdfHashLen; k++ {
				acc[lane][k] ^= u[lane][k]
			}
		}
	}

	for lane := 0; lane < 4; lane++ {
		zeroizeBytes(u[lane][:])
	}
	return acc
}

// ==================== 统一对外接口 ====================
// 算法编号
const (
	AlgBlock  int32 = 1
	AlgCTR    int32 = 2
	AlgCBC    int32 = 3
	AlgXTS    int32 = 4
	AlgAEAD   int32 = 5
	AlgHash   int32 = 6
	AlgXOF    int32 = 7
	AlgMAC    int32 = 8
	AlgKDF    int32 = 9
	AlgRandom int32 = 10
)

// 操作或子模式，按 Alg 取用
const (
	ModeDefault int32 = 0
	ModeEncrypt int32 = 1
	ModeDecrypt int32 = 2
	ModeSeal    int32 = 3
	ModeOpen    int32 = 4
)

// KDF 子模式
const (
	ModeHKDF   int32 = 1
	ModePBKDF2 int32 = 2
	ModeDerive int32 = 3
)

// RANDOM 子模式
const (
	ModeRandomBytes  int32 = 1
	ModeRandomNonce  int32 = 2
	ModeRandomHealth int32 = 3
)

// 返回码
const (
	CodeOK          int32 = 0
	CodeAuthFail    int32 = 1
	CodeArg         int32 = -1
	CodeIO          int32 = -2
	CodeBuffer      int32 = -3
	CodeRange       int32 = -4
	CodeState       int32 = -5
	CodeUnsupported int32 = -6
	CodeData        int32 = -7
)

// 流式处理单块大小
const (
	kStreamChunk = 4 * 1024 * 1024
	kProcChunk   = 1024 * 1024
)

// Source 输入来源，Mem 非 nil 走内存，否则走 Reader
type Source struct {
	Mem    []byte
	Reader io.Reader
}

// Sink 输出目标，Mem 非 nil 走内存，否则走 Writer
type Sink struct {
	Mem    []byte
	Writer io.Writer
	OutLen *int64
}

// Request 一次请求的全部参数
type Request struct {
	Alg, Mode  int32
	Key, Key2  []byte
	IV, AD     []byte
	Tag, Info  []byte
	Salt       []byte
	Iterations int32
	OutLen     int64
	Sector     uint64
	SectorSize uint32
	Offset     int64
	Src        Source
	Dst        Sink
	OutTag     []byte
}

// Result 执行结果，Processed 是已处理的输入字节数，Written 是实际输出字节数
type Result struct {
	Code      int32
	Processed int64
	Written   int64
}

// Ctx 增量调用上下文
type Ctx struct {
	proc      streamProc
	alg       int32
	processed int64
	outLen    *int64
	finished  bool
	failed    bool
}

// sinkWriter 统一输出，内存和 Writer 两种目标走同一套计数
type sinkWriter struct {
	mem     []byte
	w       io.Writer
	written int64
	err     int32
}

func (s *sinkWriter) write(p []byte) bool {
	if len(p) == 0 {
		return true
	}
	n := int64(len(p))
	if s.mem != nil {
		if n > int64(len(s.mem))-s.written {
			s.err = CodeBuffer
			return false
		}
		copy(s.mem[s.written:s.written+n], p)
	} else if s.w != nil {
		wn, err := s.w.Write(p)
		if err != nil || int64(wn) != n {
			s.err = CodeIO
			return false
		}
	} else {
		s.err = CodeArg
		return false
	}
	s.written += n
	return true
}

// sourceReader 统一输入，内存模式直接按位置取，Reader 模式负责把缓冲读满
type sourceReader struct {
	mem     []byte
	memMode bool
	pos     int64
	r       io.Reader
}

func (s *sourceReader) init(src Source) {
	s.memMode = src.Mem != nil
	s.mem = src.Mem
	s.r = src.Reader
}

// read 返回实际读到的字节数，eof 表示数据已经读完，ok 为 false 表示读出错
func (s *sourceReader) read(buf []byte) (n int, eof bool, ok bool) {
	if len(buf) == 0 {
		return 0, true, true
	}
	if s.memMode {
		remain := int64(len(s.mem)) - s.pos
		if remain <= 0 {
			return 0, true, true
		}
		n = len(buf)
		if int64(n) > remain {
			n = int(remain)
		}
		copy(buf[:n], s.mem[s.pos:s.pos+int64(n)])
		s.pos += int64(n)
		return n, s.pos >= int64(len(s.mem)), true
	}
	if s.r == nil {
		return 0, false, false
	}
	got := 0
	empty := 0
	for got < len(buf) {
		m, err := s.r.Read(buf[got:])
		if m < 0 || m > len(buf)-got {
			return got, false, false
		}
		if m > 0 {
			got += m
			empty = 0
		}
		if err != nil {
			if err == io.EOF {
				return got, true, true
			}
			return got, false, false
		}
		if m == 0 {
			empty++
			if empty > maxEmptyReads {
				return got, false, false
			}
		}
	}
	return got, false, true
}

func hasSource(r *Request) bool {
	return r.Src.Mem != nil || r.Src.Reader != nil
}

func hasSink(r *Request) bool {
	return r.Dst.Mem != nil || r.Dst.Writer != nil
}

// validateRequest 检查算法参数，requireSource 为 false 时只检查算法参数，供增量入口使用
func validateRequest(r *Request, requireSource bool) int32 {
	if r.Alg < AlgBlock || r.Alg > AlgRandom {
		return CodeArg
	}
	if !hasSink(r) {
		return CodeArg
	}
	if requireSource && r.Alg != AlgRandom && r.Alg != AlgKDF && !hasSource(r) {
		return CodeArg
	}
	if r.Offset < 0 {
		return CodeArg
	}

	// 输出与输入重叠的规则：只有分组、CTR、XTS 和 CBC 加密允许原地处理
	if r.Src.Mem != nil && r.Dst.Mem != nil && len(r.Src.Mem) > 0 && len(r.Dst.Mem) > 0 &&
		&r.Src.Mem[0] == &r.Dst.Mem[0] {
		switch r.Alg {
		case AlgAEAD, AlgHash, AlgMAC, AlgXOF, AlgKDF:
			return CodeArg
		}
		if r.Alg == AlgCBC && r.Mode == ModeDecrypt {
			return CodeArg
		}
	}

	switch r.Alg {
	case AlgBlock:
		if r.Mode != ModeEncrypt && r.Mode != ModeDecrypt {
			return CodeArg
		}
		if len(r.Key) != blockSize {
			return CodeArg
		}
		if r.Src.Mem == nil || len(r.Src.Mem) != blockSize {
			return CodeArg
		}
		if r.Dst.Mem != nil && len(r.Dst.Mem) < blockSize {
			return CodeBuffer
		}

	case AlgCTR:
		if len(r.Key) != blockSize {
			return CodeArg
		}
		if len(r.IV) != nonceSize {
			return CodeArg
		}

	case AlgCBC:
		if r.Mode != ModeEncrypt && r.Mode != ModeDecrypt {
			return CodeArg
		}
		if len(r.Key) != blockSize {
			return CodeArg
		}
		if len(r.IV) != blockSize {
			return CodeArg
		}
		if r.Offset != 0 {
			return CodeUnsupported
		}
		if r.Src.Mem != nil && r.Mode == ModeDecrypt && len(r.Src.Mem)%blockSize != 0 {
			return CodeData
		}

	case AlgXTS:
		if r.Mode != ModeEncrypt && r.Mode != ModeDecrypt {
			return CodeArg
		}
		if len(r.Key) != blockSize || len(r.Key2) != blockSize {
			return CodeArg
		}
		if r.Offset != 0 {
			return CodeUnsupported
		}

	case AlgAEAD:
		if r.Mode != ModeSeal && r.Mode != ModeOpen {
			return CodeArg
		}
		if len(r.Key) != blockSize {
			return CodeArg
		}
		if len(r.IV) != nonceSize {
			return CodeArg
		}
		if r.Mode == ModeSeal {
			if r.OutTag != nil && len(r.OutTag) < tagSize {
				return CodeArg
			}
		} else {
			if r.Tag != nil && len(r.Tag) != tagSize {
				return CodeArg
			}
			if r.Tag == nil && (r.Src.Mem == nil || len(r.Src.Mem) < tagSize) {
				return CodeArg
			}
		}

	case AlgHash:
		// 无额外参数

	case AlgXOF:
		if r.OutLen <= 0 {
			return CodeArg
		}

	case AlgMAC:
		// 密钥长度不固定，超过 32 字节时内部先做一次哈希

	case AlgKDF:
		if r.OutLen <= 0 {
			return CodeArg
		}
		switch r.Mode {
		case ModeHKDF:
			if r.OutLen > 255*kdfHashLen {
				return CodeArg
			}
		case ModePBKDF2:
			if len(r.Key) == 0 {
				return CodeArg
			}
			if r.Iterations < 1 {
				return CodeArg
			}
			if r.OutLen > 0x7FFFFFFF-31 {
				return CodeArg
			}
		case ModeDerive:
			if r.Src.Mem == nil {
				return CodeArg
			}
		default:
			return CodeArg
		}

	case AlgRandom:
		switch r.Mode {
		case ModeRandomBytes:
			if r.OutLen < 0 {
				return CodeArg
			}
		case ModeRandomNonce:
			if r.Dst.Mem != nil && len(r.Dst.Mem) < nonceSize {
				return CodeBuffer
			}
		case ModeRandomHealth:
			if r.Dst.Mem == nil || len(r.Dst.Mem) < 1 {
				return CodeArg
			}
		default:
			return CodeArg
		}
	}
	return CodeOK
}

// ctrCryptChunk 从指定 counter 块开始做整段 CTR 异或
func ctrCryptChunk(c *blockCipher, counter, dst, src []byte) {
	if len(src) == 0 {
		return
	}
	blocks := len(src) / blockSize
	fullBytes := blocks * blockSize
	if fullBytes >= parallelThreshold {
		ctrCryptParallel(c, dst[:fullBytes], src[:fullBytes], counter)
	} else if fullBytes > 0 {
		encryptBlocksBatch4(c, dst[:fullBytes], src[:fullBytes], counter)
	}
	if fullBytes < len(src) {
		var tailCtr [blockSize]byte
		copy(tailCtr[:], counter)
		base := binary.LittleEndian.Uint64(counter[ctrCounterSize:]) + uint64(blocks)
		binary.LittleEndian.PutUint64(tailCtr[ctrCounterSize:], base)
		var ks [blockSize]byte
		c.Encrypt(ks[:], tailCtr[:])
		xorWords(dst[fullBytes:], src[fullBytes:], ks[:len(src)-fullBytes])
	}
}

// ctrCryptAt 从任意字节偏移开始异或，counter 前 24 字节是 nonce，后 8 字节是起始计数器
func ctrCryptAt(c *blockCipher, baseCounter *[blockSize]byte, byteOffset int64, in, out []byte) {
	if len(in) == 0 {
		return
	}
	// 累计偏移按无符号计算：偏移相加溢出成负数时也不会得到负的块内偏移
	off := uint64(byteOffset)
	base := binary.LittleEndian.Uint64(baseCounter[ctrCounterSize:]) + off/blockSize
	skip := int(off % blockSize)
	pos := 0

	// 起始位置不在块边界，先取一个密钥流块把块内剩余部分消化掉
	if skip != 0 {
		var ctr [blockSize]byte
		copy(ctr[:ctrCounterSize], baseCounter[:ctrCounterSize])
		binary.LittleEndian.PutUint64(ctr[ctrCounterSize:], base)
		var ks [blockSize]byte
		c.Encrypt(ks[:], ctr[:])
		n := blockSize - skip
		if n > len(in) {
			n = len(in)
		}
		xorWords(out[:n], in[:n], ks[skip:skip+n])
		pos = n
		base++
	}

	// 剩余部分按 64MB 一段交给批量 CTR，内部自己再按 SIMD 和多核分发
	for pos < len(in) {
		remain := len(in) - pos
		chunk := remain
		if chunk > 64*1024*1024 {
			chunk = 64 * 1024 * 1024
		}
		var ctr [blockSize]byte
		copy(ctr[:ctrCounterSize], baseCounter[:ctrCounterSize])
		binary.LittleEndian.PutUint64(ctr[ctrCounterSize:], base)
		ctrCryptChunk(c, ctr[:], out[pos:pos+chunk], in[pos:pos+chunk])
		base += uint64((chunk + blockSize - 1) / blockSize)
		pos += chunk
	}
}

// streamProc 分块处理器，一次性执行和增量执行共用同一套状态机
type streamProc interface {
	update(in []byte) bool
	finish() int32
	written() int64
	failCode() int32
	close()
}

type procBase struct {
	out sinkWriter
}

func (p *procBase) written() int64 { return p.out.written }

func (p *procBase) failCode() int32 {
	if p.out.err != CodeOK {
		return p.out.err
	}
	return CodeIO
}

func (p *procBase) close() {}

// ctrProc CTR 计数器和偏移一起推进，天然可以任意分块
type ctrProc struct {
	procBase
	cipher     *blockCipher
	counter    [blockSize]byte
	baseOffset int64
	consumed   int64
	buf        []byte
}

func newCtrProc(r *Request) *ctrProc {
	c, _ := newCipher(r.Key)
	p := &ctrProc{
		cipher:     c,
		buf:        make([]byte, kProcChunk),
		baseOffset: r.Offset,
	}
	p.out.mem = r.Dst.Mem
	p.out.w = r.Dst.Writer
	copy(p.counter[:ctrCounterSize], r.IV)
	return p
}

func (p *ctrProc) update(in []byte) bool {
	for len(in) > 0 {
		n := len(in)
		if n > len(p.buf) {
			n = len(p.buf)
		}
		ctrCryptAt(p.cipher, &p.counter, p.baseOffset+p.consumed, in[:n], p.buf[:n])
		if !p.out.write(p.buf[:n]) {
			return false
		}
		p.consumed += int64(n)
		in = in[n:]
	}
	return true
}

func (p *ctrProc) finish() int32 { return CodeOK }

func (p *ctrProc) close() { p.cipher.Zeroize() }

// cbcEncProc CBC 加密，不足一块的尾巴留到 finish，最后补 PKCS#7
type cbcEncProc struct {
	procBase
	cipher   *blockCipher
	prev     [blockSize]byte
	carry    [blockSize]byte
	carryLen int
	buf      []byte
	bufLen   int
}

func newCbcEncProc(r *Request) *cbcEncProc {
	c, _ := newCipher(r.Key)
	p := &cbcEncProc{cipher: c, buf: make([]byte, kProcChunk)}
	p.out.mem = r.Dst.Mem
	p.out.w = r.Dst.Writer
	copy(p.prev[:], r.IV)
	return p
}

func (p *cbcEncProc) flush() bool {
	if p.bufLen == 0 {
		return true
	}
	ok := p.out.write(p.buf[:p.bufLen])
	p.bufLen = 0
	return ok
}

func (p *cbcEncProc) pushBlock(blk []byte) bool {
	if p.bufLen+blockSize > len(p.buf) && !p.flush() {
		return false
	}
	cbcEncryptBlock(p.cipher, p.buf[p.bufLen:p.bufLen+blockSize], blk, p.prev[:])
	p.bufLen += blockSize
	return true
}

func (p *cbcEncProc) update(in []byte) bool {
	if p.carryLen > 0 {
		take := blockSize - p.carryLen
		if take > len(in) {
			take = len(in)
		}
		copy(p.carry[p.carryLen:], in[:take])
		p.carryLen += take
		in = in[take:]
		if p.carryLen == blockSize {
			if !p.pushBlock(p.carry[:]) {
				return false
			}
			p.carryLen = 0
		}
	}
	fullBytes := (len(in) / blockSize) * blockSize
	for off := 0; off < fullBytes; off += blockSize {
		if !p.pushBlock(in[off : off+blockSize]) {
			return false
		}
	}
	if remain := len(in) - fullBytes; remain > 0 {
		copy(p.carry[:], in[fullBytes:])
		p.carryLen = remain
	}
	return true
}

func (p *cbcEncProc) finish() int32 {
	padLen := blockSize - p.carryLen
	for i := p.carryLen; i < blockSize; i++ {
		p.carry[i] = byte(padLen)
	}
	if !p.pushBlock(p.carry[:]) {
		return p.out.err
	}
	p.carryLen = 0
	if !p.flush() {
		return p.out.err
	}
	return CodeOK
}

func (p *cbcEncProc) close() { p.cipher.Zeroize() }

// cbcDecProc CBC 解密，最后一块先扣住，收尾时才能校验填充
type cbcDecProc struct {
	procBase
	cipher     *blockCipher
	prev       [blockSize]byte
	pending    [blockSize]byte
	hasPending bool
	carry      [blockSize]byte
	carryLen   int
	batchSrc   []byte
	batchDst   []byte
	batchCount int
}

func newCbcDecProc(r *Request) *cbcDecProc {
	c, _ := newCipher(r.Key)
	p := &cbcDecProc{
		cipher:   c,
		batchSrc: make([]byte, kProcChunk),
		batchDst: make([]byte, kProcChunk),
	}
	p.out.mem = r.Dst.Mem
	p.out.w = r.Dst.Writer
	copy(p.prev[:], r.IV)
	return p
}

func (p *cbcDecProc) flushBatch() bool {
	if p.batchCount == 0 {
		return true
	}
	n := p.batchCount * blockSize
	cbcDecryptBlocks(p.cipher, p.batchDst[:n], p.batchSrc[:n])
	for i := 0; i < p.batchCount; i++ {
		off := i * blockSize
		xorBytes(p.batchDst[off:off+blockSize], p.prev[:])
		copy(p.prev[:], p.batchSrc[off:off+blockSize])
	}
	ok := p.out.write(p.batchDst[:n])
	p.batchCount = 0
	return ok
}

func (p *cbcDecProc) feedBlock(blk []byte) bool {
	if p.hasPending {
		if p.batchCount*blockSize+blockSize > len(p.batchSrc) && !p.flushBatch() {
			return false
		}
		off := p.batchCount * blockSize
		copy(p.batchSrc[off:off+blockSize], p.pending[:])
		p.batchCount++
	}
	copy(p.pending[:], blk)
	p.hasPending = true
	return true
}

func (p *cbcDecProc) update(in []byte) bool {
	if p.carryLen > 0 {
		take := blockSize - p.carryLen
		if take > len(in) {
			take = len(in)
		}
		copy(p.carry[p.carryLen:], in[:take])
		p.carryLen += take
		in = in[take:]
		if p.carryLen == blockSize {
			if !p.feedBlock(p.carry[:]) {
				return false
			}
			p.carryLen = 0
		}
	}
	fullBytes := (len(in) / blockSize) * blockSize
	for off := 0; off < fullBytes; off += blockSize {
		if !p.feedBlock(in[off : off+blockSize]) {
			return false
		}
	}
	if remain := len(in) - fullBytes; remain > 0 {
		copy(p.carry[:], in[fullBytes:])
		p.carryLen = remain
	}
	return true
}

func (p *cbcDecProc) finish() int32 {
	// 密文必须是 32 的整数倍，尾部零头说明数据被截断
	if p.carryLen != 0 || !p.hasPending {
		return CodeData
	}
	if !p.flushBatch() {
		return p.out.err
	}

	var plain [blockSize]byte
	p.cipher.Decrypt(plain[:], p.pending[:])
	xorBytes(plain[:], p.prev[:])

	// 常量时间校验 PKCS#7 填充
	padLen := int(plain[blockSize-1])
	pad := uint32(padLen)
	bad := byte(((pad-1)>>31)|((uint32(blockSize)-pad)>>31)) & 1
	for i := 0; i < blockSize; i++ {
		b := plain[blockSize-1-i]
		idxDiff := uint32(int32(padLen - i - 1))
		mask := byte(0) - byte((idxDiff>>31)^1)
		bad |= (b ^ byte(padLen)) & mask
	}
	if subtle.ConstantTimeEq(int32(bad), 0) != 1 {
		return CodeData
	}

	writeLen := blockSize - padLen
	if writeLen > 0 && !p.out.write(plain[:writeLen]) {
		return p.out.err
	}
	return CodeOK
}

func (p *cbcDecProc) close() { p.cipher.Zeroize() }

// xtsProc XTS 始终扣住最后 32 字节，收尾时再做密文窃取
type xtsProc struct {
	procBase
	c1      *blockCipher
	c2      *blockCipher
	tweak   [blockSize]byte
	pending []byte
	encrypt bool
}

func newXtsProc(r *Request) *xtsProc {
	c1, _ := newCipher(r.Key)
	c2, _ := newCipher(r.Key2)
	p := &xtsProc{
		c1:      c1,
		c2:      c2,
		encrypt: r.Mode == ModeEncrypt,
		pending: make([]byte, 0, blockSize),
	}
	p.out.mem = r.Dst.Mem
	p.out.w = r.Dst.Writer
	binary.LittleEndian.PutUint64(p.tweak[24:], r.Sector)
	c2.Encrypt(p.tweak[:], p.tweak[:])
	return p
}

func (p *xtsProc) update(in []byte) bool {
	p.pending = append(p.pending, in...)
	if len(p.pending) <= blockSize {
		return true
	}

	// 只放出前面的完整块，尾部至少留 32 字节给密文窃取
	emit := ((len(p.pending) - blockSize) / blockSize) * blockSize
	if emit >= parallelThreshold {
		p.tweak = xtsProcessFullBlocksParallel(p.c1, p.pending[:emit], p.tweak, p.encrypt)
	} else {
		p.tweak = xtsProcessSegment(p.c1, p.pending[:emit], p.tweak, p.encrypt)
	}
	if !p.out.write(p.pending[:emit]) {
		return false
	}
	remain := copy(p.pending, p.pending[emit:])
	p.pending = p.pending[:remain]
	return true
}

func (p *xtsProc) finish() int32 {
	if len(p.pending) < blockSize {
		return CodeData
	}
	var tmp [64]byte
	copy(tmp[:], p.pending)

	fullBlocks := len(p.pending) / blockSize
	partial := len(p.pending) % blockSize
	processBlocks := fullBlocks
	if partial > 0 {
		processBlocks = fullBlocks - 1
	}
	t := p.tweak
	if processBlocks > 0 {
		t = xtsProcessSegment(p.c1, tmp[:processBlocks*blockSize], t, p.encrypt)
	}
	if partial > 0 {
		if p.encrypt {
			xtsCiphertextStealingEncrypt(p.c1, tmp[:], (fullBlocks-1)*blockSize, fullBlocks*blockSize, partial, t[:])
		} else {
			xtsCiphertextStealingDecrypt(p.c1, tmp[:], (fullBlocks-1)*blockSize, fullBlocks*blockSize, partial, t[:])
		}
	}
	p.tweak = t
	if !p.out.write(tmp[:len(p.pending)]) {
		return p.out.err
	}
	return CodeOK
}

func (p *xtsProc) close() {
	p.c1.Zeroize()
	p.c2.Zeroize()
}

// hashProc 哈希：吸收完在收尾时输出 32 字节摘要
type hashProc struct {
	procBase
	h *hashState
}

func newHashProc(r *Request) *hashProc {
	p := &hashProc{h: newHash()}
	p.out.mem = r.Dst.Mem
	p.out.w = r.Dst.Writer
	return p
}

func (p *hashProc) update(in []byte) bool {
	p.h.Write(in)
	return true
}

func (p *hashProc) finish() int32 {
	d := p.h.sumDigest()
	if !p.out.write(d[:]) {
		return p.out.err
	}
	return CodeOK
}

// xofProc 输入边吸收，收尾时再按指定长度和偏移展开输出
type xofProc struct {
	procBase
	h      *hashState
	outLen int64
	offset int64
}

func newXofProc(r *Request) *xofProc {
	p := &xofProc{h: newHash(), outLen: r.OutLen, offset: r.Offset}
	p.out.mem = r.Dst.Mem
	p.out.w = r.Dst.Writer
	return p
}

func (p *xofProc) update(in []byte) bool {
	p.h.Write(in)
	return true
}

func (p *xofProc) finish() int32 {
	if p.outLen <= 0 {
		return CodeOK
	}
	state := p.h.sumDigest()
	var ctr [blockSize]byte
	c, _ := newCipher(state[:])
	zeros := make([]byte, kProcChunk)
	buf := make([]byte, kProcChunk)
	ok := true
	for done := int64(0); done < p.outLen; {
		n := p.outLen - done
		if n > int64(len(buf)) {
			n = int64(len(buf))
		}
		ctrCryptAt(c, &ctr, p.offset+done, zeros[:n], buf[:n])
		if !p.out.write(buf[:n]) {
			ok = false
			break
		}
		done += n
	}
	c.Zeroize()
	zeroizeBytes(zeros)
	zeroizeBytes(buf)
	zeroizeBytes(state[:])
	if !ok {
		if p.out.err != CodeOK {
			return p.out.err
		}
		return CodeBuffer
	}
	return CodeOK
}

// macProc MAC：吸收完在收尾时输出 32 字节认证码
type macProc struct {
	procBase
	h *hmacState
}

func newMacProc(r *Request) *macProc {
	p := &macProc{h: newHMAC(r.Key)}
	p.out.mem = r.Dst.Mem
	p.out.w = r.Dst.Writer
	return p
}

func (p *macProc) update(in []byte) bool {
	p.h.Write(in)
	return true
}

func (p *macProc) finish() int32 {
	d := p.h.sumDigest()
	if !p.out.write(d[:]) {
		return p.out.err
	}
	return CodeOK
}

// aeadJob 一块待认证的密文，done 关闭表示 HMAC 已经消费完这块缓冲
type aeadJob struct {
	data []byte
	done chan struct{}
}

// aeadSealProc AEAD 加密：加密和算标签放在两个 goroutine 里流水
type aeadSealProc struct {
	procBase
	cipher   *blockCipher
	mac      *hmacState
	counter  [blockSize]byte
	offset   int64
	consumed int64
	adLen    int64
	outTag   []byte

	bufs     [2][]byte
	dones    [2]chan struct{}
	cur      int
	jobs     chan aeadJob
	drained  chan struct{}
	stopOnce sync.Once
}

func newAeadSealProc(r *Request) *aeadSealProc {
	encKey, macKey, _ := deriveAEADKeys(r.Key, r.IV)
	c, _ := newCipher(encKey)
	p := &aeadSealProc{
		cipher:  c,
		mac:     newHMAC(macKey),
		offset:  r.Offset,
		adLen:   int64(len(r.AD)),
		outTag:  r.OutTag,
		jobs:    make(chan aeadJob, 2),
		drained: make(chan struct{}),
	}
	p.out.mem = r.Dst.Mem
	p.out.w = r.Dst.Writer
	p.mac.Write(r.AD)
	copy(p.counter[:ctrCounterSize], r.IV)
	for i := 0; i < 2; i++ {
		p.bufs[i] = make([]byte, kProcChunk)
		p.dones[i] = make(chan struct{})
		close(p.dones[i])
	}
	zeroizeBytes(encKey)
	zeroizeBytes(macKey)
	go p.worker()
	return p
}

func (p *aeadSealProc) worker() {
	for job := range p.jobs {
		p.mac.Write(job.data)
		close(job.done)
	}
	close(p.drained)
}

func (p *aeadSealProc) stop() {
	p.stopOnce.Do(func() {
		close(p.jobs)
		<-p.drained
	})
}

func (p *aeadSealProc) update(in []byte) bool {
	for len(in) > 0 {
		n := len(in)
		if n > len(p.bufs[0]) {
			n = len(p.bufs[0])
		}
		cur := p.cur
		<-p.dones[cur]
		ctrCryptAt(p.cipher, &p.counter, p.offset+p.consumed, in[:n], p.bufs[cur][:n])
		if !p.out.write(p.bufs[cur][:n]) {
			return false
		}
		done := make(chan struct{})
		p.dones[cur] = done
		p.jobs <- aeadJob{data: p.bufs[cur][:n], done: done}
		p.consumed += int64(n)
		p.cur ^= 1
		in = in[n:]
	}
	return true
}

func (p *aeadSealProc) finish() int32 {
	p.stop()
	if p.out.err != CodeOK {
		return p.out.err
	}
	var lenBuf [16]byte
	binary.LittleEndian.PutUint64(lenBuf[0:8], uint64(p.adLen))
	binary.LittleEndian.PutUint64(lenBuf[8:16], uint64(p.out.written))
	p.mac.Write(lenBuf[:])
	full := p.mac.sumDigest()
	var tag [tagSize]byte
	copy(tag[:], full[:tagSize])
	zeroizeBytes(full[:])
	if p.outTag != nil {
		if len(p.outTag) < tagSize {
			return CodeArg
		}
		copy(p.outTag, tag[:])
		return CodeOK
	}
	if !p.out.write(tag[:]) {
		return p.out.err
	}
	return CodeOK
}

func (p *aeadSealProc) close() {
	p.stop()
	p.cipher.Zeroize()
}

// aeadOpenProc AEAD 解密：密文一边算标签一边解密，收尾时比较标签
type aeadOpenProc struct {
	procBase
	cipher   *blockCipher
	mac      *hmacState
	counter  [blockSize]byte
	offset   int64
	consumed int64
	adLen    int64
	expected [tagSize]byte

	ctBufs   [2][]byte
	ptBufs   [2][]byte
	dones    [2]chan struct{}
	cur      int
	jobs     chan aeadJob
	drained  chan struct{}
	stopOnce sync.Once
}

func newAeadOpenProc(r *Request) *aeadOpenProc {
	encKey, macKey, _ := deriveAEADKeys(r.Key, r.IV)
	c, _ := newCipher(encKey)
	p := &aeadOpenProc{
		cipher:  c,
		mac:     newHMAC(macKey),
		offset:  r.Offset,
		adLen:   int64(len(r.AD)),
		jobs:    make(chan aeadJob, 2),
		drained: make(chan struct{}),
	}
	p.out.mem = r.Dst.Mem
	p.out.w = r.Dst.Writer
	copy(p.expected[:], r.Tag)
	p.mac.Write(r.AD)
	copy(p.counter[:ctrCounterSize], r.IV)
	for i := 0; i < 2; i++ {
		p.ctBufs[i] = make([]byte, kProcChunk)
		p.ptBufs[i] = make([]byte, kProcChunk)
		p.dones[i] = make(chan struct{})
		close(p.dones[i])
	}
	zeroizeBytes(encKey)
	zeroizeBytes(macKey)
	go p.worker()
	return p
}

func (p *aeadOpenProc) worker() {
	for job := range p.jobs {
		p.mac.Write(job.data)
		close(job.done)
	}
	close(p.drained)
}

func (p *aeadOpenProc) stop() {
	p.stopOnce.Do(func() {
		close(p.jobs)
		<-p.drained
	})
}

func (p *aeadOpenProc) update(in []byte) bool {
	for len(in) > 0 {
		n := len(in)
		if n > len(p.ctBufs[0]) {
			n = len(p.ctBufs[0])
		}
		cur := p.cur
		<-p.dones[cur]
		copy(p.ctBufs[cur][:n], in[:n])
		done := make(chan struct{})
		p.dones[cur] = done
		p.jobs <- aeadJob{data: p.ctBufs[cur][:n], done: done}
		ctrCryptAt(p.cipher, &p.counter, p.offset+p.consumed, in[:n], p.ptBufs[cur][:n])
		if !p.out.write(p.ptBufs[cur][:n]) {
			return false
		}
		p.consumed += int64(n)
		p.cur ^= 1
		in = in[n:]
	}
	return true
}

func (p *aeadOpenProc) finish() int32 {
	p.stop()
	if p.out.err != CodeOK {
		return p.out.err
	}
	var lenBuf [16]byte
	binary.LittleEndian.PutUint64(lenBuf[0:8], uint64(p.adLen))
	binary.LittleEndian.PutUint64(lenBuf[8:16], uint64(p.consumed))
	p.mac.Write(lenBuf[:])
	full := p.mac.sumDigest()
	ok := subtle.ConstantTimeCompare(full[:tagSize], p.expected[:]) == 1
	zeroizeBytes(full[:])
	if !ok {
		return CodeAuthFail
	}
	return CodeOK
}

func (p *aeadOpenProc) close() {
	p.stop()
	p.cipher.Zeroize()
}

// createProc 增量入口只支持本身就能分块的算法
func createProc(r *Request) (streamProc, int32) {
	switch r.Alg {
	case AlgCTR:
		return newCtrProc(r), CodeOK
	case AlgCBC:
		if r.Mode == ModeEncrypt {
			return newCbcEncProc(r), CodeOK
		}
		return newCbcDecProc(r), CodeOK
	case AlgXTS:
		return newXtsProc(r), CodeOK
	case AlgAEAD:
		if r.Mode == ModeSeal {
			return newAeadSealProc(r), CodeOK
		}
		return newAeadOpenProc(r), CodeOK
	case AlgHash:
		return newHashProc(r), CodeOK
	case AlgXOF:
		return newXofProc(r), CodeOK
	case AlgMAC:
		return newMacProc(r), CodeOK
	default:
		return nil, CodeUnsupported
	}
}

// runProc 用分块处理器跑完整个输入
func runProc(proc streamProc, r *Request) (int32, int64, int64) {
	code := CodeOK
	var processed int64

	// 内存输入不用再开 4MB 中转缓冲，直接把整块交给处理器
	if r.Src.Mem != nil {
		if len(r.Src.Mem) > 0 && !proc.update(r.Src.Mem) {
			code = proc.failCode()
		} else {
			processed = int64(len(r.Src.Mem))
		}
		if code == CodeOK {
			code = proc.finish()
		}
		return code, processed, proc.written()
	}

	sr := sourceReader{}
	sr.init(r.Src)
	bufPtr := streamBufPool.Get().(*[]byte)
	defer streamBufPool.Put(bufPtr)
	buf := *bufPtr
	for {
		n, eof, ok := sr.read(buf)
		if !ok {
			code = CodeIO
			break
		}
		if n > 0 {
			if !proc.update(buf[:n]) {
				code = proc.failCode()
				break
			}
			processed += int64(n)
		}
		if eof {
			break
		}
	}
	if code == CodeOK {
		code = proc.finish()
	}
	return code, processed, proc.written()
}

// cbcEncryptInto 一次性 CBC 加密，返回输出长度
func cbcEncryptInto(c *blockCipher, iv, dst, src []byte) int {
	var prev [blockSize]byte
	copy(prev[:], iv)
	n := len(src)
	full := (n / blockSize) * blockSize
	for i := 0; i < full; i += blockSize {
		cbcEncryptBlock(c, dst[i:i+blockSize], src[i:i+blockSize], prev[:])
	}
	var final [blockSize]byte
	copy(final[:], src[full:])
	padLen := blockSize - (n - full)
	for i := n - full; i < blockSize; i++ {
		final[i] = byte(padLen)
	}
	cbcEncryptBlock(c, dst[full:full+blockSize], final[:], prev[:])
	return full + blockSize
}

// aeadComputeTag 计算 ad||ct||le64(adLen)||le64(ctLen) 的 HMAC，取前 16 字节
func aeadComputeTag(macKey, ad, ct []byte) [tagSize]byte {
	mac := newHMAC(macKey)
	mac.Write(ad)
	mac.Write(ct)
	aeadWriteMACLen(mac, len(ad), len(ct))
	full := mac.sumDigest()
	tag := aeadTagFromHMAC(full)
	zeroizeBytes(full[:])
	return tag
}

// executeKDF 执行密钥派生
func executeKDF(r *Request) (int32, int64, int64) {
	w := &sinkWriter{mem: r.Dst.Mem, w: r.Dst.Writer}
	var written int64

	switch r.Mode {
	case ModeHKDF:
		prk := hkdfExtract(r.Key, r.Salt)
		buf, err := hkdfExpand(prk, r.Info, int(r.OutLen))
		zeroizeBytes(prk[:])
		if err != nil {
			return CodeArg, 0, 0
		}
		ok := w.write(buf)
		zeroizeBytes(buf)
		if !ok {
			return w.err, 0, w.written
		}
		written = w.written

	case ModePBKDF2:
		buf, err := pbkdf2Derive(r.Key, r.Salt, int(r.Iterations), int(r.OutLen))
		if err != nil {
			return CodeArg, 0, 0
		}
		ok := w.write(buf)
		zeroizeBytes(buf)
		if !ok {
			return w.err, 0, w.written
		}
		written = w.written

	case ModeDerive:
		input := make([]byte, len(r.Info)+1+len(r.Src.Mem))
		copy(input, r.Info)
		input[len(r.Info)] = 0x00
		copy(input[len(r.Info)+1:], r.Src.Mem)
		baseKey := sumDigest(input)
		zeroizeBytes(input)

		if r.OutLen <= hashSize {
			if !w.write(baseKey[:r.OutLen]) {
				zeroizeBytes(baseKey[:])
				return w.err, int64(len(r.Src.Mem)), 0
			}
		} else {
			c, _ := newCipher(baseKey[:])
			var ctr [blockSize]byte
			zeros := make([]byte, kProcChunk)
			buf := make([]byte, kProcChunk)
			ok := true
			for done := int64(0); done < r.OutLen; {
				n := r.OutLen - done
				if n > int64(len(buf)) {
					n = int64(len(buf))
				}
				// 偏移随已生成字节数推进，超过一个分块（1MB）时不会回到同一段密钥流
				ctrCryptAt(c, &ctr, done, zeros[:n], buf[:n])
				if !w.write(buf[:n]) {
					ok = false
					break
				}
				done += n
			}
			c.Zeroize()
			zeroizeBytes(zeros)
			zeroizeBytes(buf)
			if !ok {
				zeroizeBytes(baseKey[:])
				return w.err, int64(len(r.Src.Mem)), w.written
			}
		}
		zeroizeBytes(baseKey[:])
		written = w.written

	default:
		return CodeArg, 0, 0
	}

	return CodeOK, int64(len(r.Src.Mem)), written
}

// executeRandom 执行随机数或健康检测
func executeRandom(r *Request) (int32, int64, int64) {
	if r.Mode == ModeRandomHealth {
		kat, continuous, detail := runHealthTest()
		dst := r.Dst.Mem
		n := copy(dst, detail)
		if n < len(dst) {
			dst[n] = 0
		}
		var processed int64
		if kat {
			processed |= 1
		}
		if continuous {
			processed |= 2
		}
		return CodeOK, processed, 0
	}

	length := r.OutLen
	if r.Mode == ModeRandomNonce {
		length = nonceSize
	}
	if length <= 0 {
		return CodeOK, 0, 0
	}

	if r.Dst.Mem != nil {
		if int64(len(r.Dst.Mem)) < length {
			return CodeBuffer, 0, 0
		}
		for done := int64(0); done < length; {
			n := length - done
			if n > kProcChunk {
				n = kProcChunk
			}
			if err := randomFillInto(r.Dst.Mem[done : done+n]); err != nil {
				return CodeIO, done, done
			}
			done += n
		}
		return CodeOK, length, length
	}

	w := &sinkWriter{w: r.Dst.Writer}
	buf := make([]byte, kProcChunk)
	for done := int64(0); done < length; {
		n := length - done
		if n > int64(len(buf)) {
			n = int64(len(buf))
		}
		if err := randomFillInto(buf[:n]); err != nil {
			zeroizeBytes(buf)
			return CodeIO, done, w.written
		}
		if !w.write(buf[:n]) {
			zeroizeBytes(buf)
			return w.err, done, w.written
		}
		done += n
	}
	zeroizeBytes(buf)
	return CodeOK, length, w.written
}

// executeRequest 按算法分发一次完整执行，内存与内存之间走零拷贝直通
func executeRequest(r *Request) (int32, int64, int64) {
	switch r.Alg {
	case AlgBlock:
		c, _ := newCipher(r.Key)
		var out [blockSize]byte
		if r.Mode == ModeEncrypt {
			c.Encrypt(out[:], r.Src.Mem)
		} else {
			c.Decrypt(out[:], r.Src.Mem)
		}
		c.Zeroize()
		w := &sinkWriter{mem: r.Dst.Mem, w: r.Dst.Writer}
		if !w.write(out[:]) {
			return w.err, blockSize, w.written
		}
		return CodeOK, blockSize, w.written

	case AlgCTR:
		if r.Src.Mem != nil && r.Dst.Mem != nil {
			if len(r.Dst.Mem) < len(r.Src.Mem) {
				return CodeBuffer, 0, 0
			}
			c, _ := newCipher(r.Key)
			var counter [blockSize]byte
			copy(counter[:ctrCounterSize], r.IV)
			ctrCryptAt(c, &counter, r.Offset, r.Src.Mem, r.Dst.Mem)
			c.Zeroize()
			n := int64(len(r.Src.Mem))
			return CodeOK, n, n
		}
		proc := newCtrProc(r)
		code, processed, written := runProc(proc, r)
		proc.close()
		return code, processed, written

	case AlgCBC:
		if r.Src.Mem != nil && r.Dst.Mem != nil {
			c, _ := newCipher(r.Key)
			n := len(r.Src.Mem)
			if r.Mode == ModeEncrypt {
				need := (n/blockSize + 1) * blockSize
				if len(r.Dst.Mem) < need {
					c.Zeroize()
					return CodeBuffer, 0, 0
				}
				outLen := cbcEncryptInto(c, r.IV, r.Dst.Mem, r.Src.Mem)
				c.Zeroize()
				return CodeOK, int64(n), int64(outLen)
			}
			if len(r.Dst.Mem) < n {
				c.Zeroize()
				return CodeBuffer, 0, 0
			}
			plainLen, err := cbcDecryptBulk(c, r.IV, r.Dst.Mem, r.Src.Mem)
			c.Zeroize()
			if err != nil {
				return CodeData, int64(n), 0
			}
			return CodeOK, int64(n), int64(plainLen)
		}
		var proc streamProc
		if r.Mode == ModeEncrypt {
			proc = newCbcEncProc(r)
		} else {
			proc = newCbcDecProc(r)
		}
		code, processed, written := runProc(proc, r)
		proc.close()
		return code, processed, written

	case AlgXTS:
		encrypt := r.Mode == ModeEncrypt
		if r.Src.Mem != nil && r.Dst.Mem != nil {
			n := len(r.Src.Mem)
			if n < blockSize {
				return CodeArg, 0, 0
			}
			if len(r.Dst.Mem) < n {
				return CodeBuffer, 0, 0
			}
			c1, _ := newCipher(r.Key)
			c2, _ := newCipher(r.Key2)
			xtsProcessInto(c1, c2, r.Dst.Mem, r.Src.Mem, r.Sector, encrypt)
			c1.Zeroize()
			c2.Zeroize()
			return CodeOK, int64(n), int64(n)
		}
		proc := newXtsProc(r)
		code, processed, written := runProc(proc, r)
		proc.close()
		return code, processed, written

	case AlgAEAD:
		return executeAEAD(r)

	case AlgHash:
		if r.Src.Mem != nil {
			d := sumDigest(r.Src.Mem)
			w := &sinkWriter{mem: r.Dst.Mem, w: r.Dst.Writer}
			if !w.write(d[:]) {
				return w.err, int64(len(r.Src.Mem)), w.written
			}
			return CodeOK, int64(len(r.Src.Mem)), w.written
		}
		proc := newHashProc(r)
		code, processed, written := runProc(proc, r)
		proc.close()
		return code, processed, written

	case AlgXOF:
		proc := newXofProc(r)
		code, processed, written := runProc(proc, r)
		proc.close()
		return code, processed, written

	case AlgMAC:
		if r.Src.Mem != nil {
			d := computeHMAC(r.Key, r.Src.Mem)
			w := &sinkWriter{mem: r.Dst.Mem, w: r.Dst.Writer}
			if !w.write(d[:]) {
				return w.err, int64(len(r.Src.Mem)), w.written
			}
			return CodeOK, int64(len(r.Src.Mem)), w.written
		}
		proc := newMacProc(r)
		code, processed, written := runProc(proc, r)
		proc.close()
		return code, processed, written

	case AlgKDF:
		return executeKDF(r)

	case AlgRandom:
		return executeRandom(r)
	}
	return CodeArg, 0, 0
}

// executeAEAD AEAD 的内存直通与流式两条路径
func executeAEAD(r *Request) (int32, int64, int64) {
	seal := r.Mode == ModeSeal
	if r.Src.Mem != nil && r.Dst.Mem != nil {
		n := int64(len(r.Src.Mem))
		encKey, macKey, _ := deriveAEADKeys(r.Key, r.IV)
		c, _ := newCipher(encKey)

		if seal {
			need := n
			if r.OutTag == nil {
				need += tagSize
			}
			if int64(len(r.Dst.Mem)) < need {
				c.Zeroize()
				zeroizeBytes(encKey)
				zeroizeBytes(macKey)
				return CodeBuffer, 0, 0
			}
			var counter [blockSize]byte
			copy(counter[:ctrCounterSize], r.IV)
			ctrCryptAt(c, &counter, r.Offset, r.Src.Mem, r.Dst.Mem[:n])
			tag := aeadComputeTag(macKey, r.AD, r.Dst.Mem[:n])
			if r.OutTag != nil {
				copy(r.OutTag, tag[:])
			} else {
				copy(r.Dst.Mem[n:], tag[:])
			}
			c.Zeroize()
			zeroizeBytes(encKey)
			zeroizeBytes(macKey)
			return CodeOK, n, need
		}

		tagPtr := r.Tag
		ctLen := n
		if tagPtr == nil {
			ctLen = n - tagSize
			tagPtr = r.Src.Mem[ctLen:]
		}
		if int64(len(r.Dst.Mem)) < ctLen {
			c.Zeroize()
			zeroizeBytes(encKey)
			zeroizeBytes(macKey)
			return CodeBuffer, 0, 0
		}
		actual := aeadComputeTag(macKey, r.AD, r.Src.Mem[:ctLen])
		if subtle.ConstantTimeCompare(actual[:], tagPtr[:tagSize]) != 1 {
			c.Zeroize()
			zeroizeBytes(encKey)
			zeroizeBytes(macKey)
			return CodeAuthFail, 0, 0
		}
		var counter [blockSize]byte
		copy(counter[:ctrCounterSize], r.IV)
		ctrCryptAt(c, &counter, r.Offset, r.Src.Mem[:ctLen], r.Dst.Mem[:ctLen])
		c.Zeroize()
		zeroizeBytes(encKey)
		zeroizeBytes(macKey)
		return CodeOK, ctLen, ctLen
	}

	var proc streamProc
	if seal {
		proc = newAeadSealProc(r)
	} else if r.Tag == nil {
		// 内存输入但输出走 Writer 时，标签仍在输入尾部
		ctLen := len(r.Src.Mem) - tagSize
		rr := *r
		rr.Tag = r.Src.Mem[ctLen:]
		rr.Src.Mem = r.Src.Mem[:ctLen]
		proc = newAeadOpenProc(&rr)
		code, processed, written := runProc(proc, &rr)
		proc.close()
		return code, processed, written
	} else {
		proc = newAeadOpenProc(r)
	}
	code, processed, written := runProc(proc, r)
	proc.close()
	return code, processed, written
}

// Execute 执行一次完整请求
func Execute(req *Request) Result {
	if req == nil {
		return Result{Code: CodeArg}
	}
	if v := validateRequest(req, true); v != CodeOK {
		return Result{Code: v}
	}
	code, processed, written := executeRequest(req)
	if req.Dst.OutLen != nil {
		*req.Dst.OutLen = written
	}
	return Result{Code: code, Processed: processed, Written: written}
}

// Begin 创建增量上下文
func Begin(req *Request) (*Ctx, int32) {
	if req == nil {
		return nil, CodeArg
	}
	if v := validateRequest(req, false); v != CodeOK {
		return nil, v
	}
	// 流式模式下标签必须单独给，密文尾部定位不了
	if req.Alg == AlgAEAD && req.Mode == ModeOpen && req.Tag == nil {
		return nil, CodeArg
	}
	proc, code := createProc(req)
	if code != CodeOK {
		return nil, code
	}
	return &Ctx{proc: proc, alg: req.Alg, outLen: req.Dst.OutLen}, CodeOK
}

// Update 喂入一段输入
func (c *Ctx) Update(src Source) Result {
	if c == nil {
		return Result{Code: CodeArg}
	}
	if c.finished || c.failed {
		return Result{Code: CodeState, Processed: c.processed}
	}
	if src.Mem == nil && src.Reader == nil {
		return Result{Code: CodeArg, Processed: c.processed}
	}

	// 内存输入直接交给处理器，不再经过中间缓冲
	if src.Mem != nil {
		if len(src.Mem) > 0 && !c.proc.update(src.Mem) {
			c.failed = true
			return Result{Code: c.proc.failCode(), Processed: c.processed, Written: c.proc.written()}
		}
		c.processed += int64(len(src.Mem))
		return Result{Code: CodeOK, Processed: c.processed, Written: c.proc.written()}
	}

	sr := sourceReader{}
	sr.init(src)
	bufPtr := streamBufPool.Get().(*[]byte)
	defer streamBufPool.Put(bufPtr)
	buf := *bufPtr
	for {
		n, eof, ok := sr.read(buf)
		if !ok {
			c.failed = true
			return Result{Code: CodeIO, Processed: c.processed, Written: c.proc.written()}
		}
		if n > 0 {
			if !c.proc.update(buf[:n]) {
				c.failed = true
				return Result{Code: c.proc.failCode(), Processed: c.processed, Written: c.proc.written()}
			}
			c.processed += int64(n)
		}
		if eof {
			break
		}
	}
	return Result{Code: CodeOK, Processed: c.processed, Written: c.proc.written()}
}

// Finish 收尾并写出结果，Processed 是最终输出字节数
func (c *Ctx) Finish() Result {
	if c == nil {
		return Result{Code: CodeArg}
	}
	if c.finished || c.failed {
		return Result{Code: CodeState, Processed: c.processed}
	}
	code := c.proc.finish()
	c.finished = true
	written := c.proc.written()
	if c.outLen != nil {
		*c.outLen = written
	}
	return Result{Code: code, Processed: written, Written: written}
}

// Close 释放上下文
func (c *Ctx) Close() {
	if c == nil {
		return
	}
	if c.proc != nil {
		c.proc.close()
		c.proc = nil
	}
	c.finished = true
}
