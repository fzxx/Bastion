//go:build arm64

// arm64 平台 NEON 批量加密入口：128 位 NEON 一次 4 块，寄存器布局与 amd64 汇编一致
package bastion

import (
	"encoding/binary"
	"unsafe"
)

// simdLevel arm64 的 NEON 是架构必选特性，无需运行时检测，等价 SSE2 级别 1
const simdLevel = 1

//go:noescape
func asmEncryptBlocks4CTR(keys *[maxRoundKeys]uint64, rounds int, counter *[32]byte, in, out unsafe.Pointer, blocks int)

// asmEncryptBlocks4FromInput NEON 从输入加载 4 块批量加密（XTS 加密用），允许 in == out
//
//go:noescape
func asmEncryptBlocks4FromInput(keys *[maxRoundKeys]uint64, rounds int, in, out unsafe.Pointer, blocks int)

// asmDecryptBlocks4FromInput NEON 从输入加载 4 块批量解密（CBC/XTS 解密用），允许 in == out
//
//go:noescape
func asmDecryptBlocks4FromInput(keys *[maxRoundKeys]uint64, rounds int, in, out unsafe.Pointer, blocks int)

// hashCompress4xPreSIMD arm64 的 NEON 哈希内核尚未按双半密钥压缩更新，返回 false 走标量保证结果一致
func hashCompress4xPreSIMD(states *[8][4]uint32, wLo *[hashKeyWords][4]uint32, wHi *[hashKeyWords][4]uint32, last bool) bool {
	return false
}

// hashCompress8xAvailable arm64 没有 AVX2，恒返回 false，8 链按两个 4 链半区处理
func hashCompress8xAvailable() bool {
	return false
}

// hashCompress8xSIMD arm64 没有 AVX2 汇编实现，返回 false 走两个 4 链半区
func hashCompress8xSIMD(states *[hashKeyWords][8]uint32, wLo *[hashKeyWords][8]uint32, wHi *[hashKeyWords][8]uint32, last bool) bool {
	return false
}

// encryptFromInputDispatch 从输入加载的批量加密（XTS 加密用），块数不足 4 返回 false，尾部回退单块
func encryptFromInputDispatch(c *blockCipher, dst, src []byte) bool {
	n := len(src) / blockSize
	if n == 0 {
		return false
	}
	if simdLevel >= 1 && n >= 4 {
		full := n &^ 3
		// 汇编按裸指针直写 dst，尾部单块循环也要写 dst，入口按实际写入总长度拦掉
		if len(dst) < n*blockSize {
			panic("bastion: encryptFromInputDispatch dst too short")
		}
		asmEncryptBlocks4FromInput(&c.roundKeys, c.rounds,
			unsafe.Pointer(&src[0]), unsafe.Pointer(&dst[0]), full)
		for i := full; i < n; i++ {
			off := i * blockSize
			c.Encrypt(dst[off:off+blockSize], src[off:off+blockSize])
		}
		return true
	}
	return false
}

// decryptFromInputDispatch 从输入加载的批量解密（CBC/XTS 解密用），尾部不足 4 块回退单块
func decryptFromInputDispatch(c *blockCipher, dst, src []byte) bool {
	n := len(src) / blockSize
	if n == 0 {
		return false
	}
	if simdLevel >= 1 && n >= 4 {
		full := n &^ 3
		// 汇编按裸指针直写 dst，尾部单块循环也要写 dst，入口按实际写入总长度拦掉
		if len(dst) < n*blockSize {
			panic("bastion: decryptFromInputDispatch dst too short")
		}
		asmDecryptBlocks4FromInput(&c.roundKeys, c.rounds,
			unsafe.Pointer(&src[0]), unsafe.Pointer(&dst[0]), full)
		for i := full; i < n; i++ {
			off := i * blockSize
			c.Decrypt(dst[off:off+blockSize], src[off:off+blockSize])
		}
		return true
	}
	return false
}

// encryptBlocksDispatch 优先走 NEON 批量加密，块数不足 4 返回 false，尾部不足一个批次回退软件版
func encryptBlocksDispatch(c *blockCipher, dst, src, counter []byte) bool {
	n := len(src) / blockSize
	if n == 0 {
		return false
	}
	// 汇编按裸指针直写 dst 并按 counter 读 32 字节，长度不足会越过切片尾部，入口先拦掉
	if len(dst) < n*blockSize || len(counter) < blockSize {
		panic("bastion: encryptBlocksDispatch dst/counter too short")
	}
	if simdLevel >= 1 && n >= 4 {
		full := n &^ 3
		asmEncryptBlocks4CTR(&c.roundKeys, c.rounds,
			(*[32]byte)(unsafe.Pointer(&counter[0])),
			unsafe.Pointer(&src[0]), unsafe.Pointer(&dst[0]), full)
		if n > full {
			encryptBlocksBatch4(c, dst[full*blockSize:], src[full*blockSize:], nextCounter(counter, full))
		}
		return true
	}
	return false
}

// nextCounter 从 counter 推进 full 块，返回新 counter（前 24B nonce 不变，计数器加 full）
func nextCounter(counter []byte, full int) []byte {
	ctr := make([]byte, blockSize)
	copy(ctr[:24], counter[:24])
	binary.LittleEndian.PutUint64(ctr[24:], binary.LittleEndian.Uint64(counter[24:])+uint64(full))
	return ctr
}
