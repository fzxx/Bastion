//go:build amd64

// amd64 平台 SIMD 批量加密入口：SSE2 一次 4 块、AVX2 一次 8 块，寄存器布局 r_k = [N 块的同一个 s_k]
package bastion

import (
	"encoding/binary"
	"unsafe"
)

// simdLevel 进程启动时 CPUID 检测一次：1=SSE2（amd64 必然支持），2=AVX2
var simdLevel = detectSIMD()

//go:noescape
func detectSIMD() int

// asmEncryptBlocks4CTR 用 SSE2 一次加密 blocks 块（blocks 为 4 的整数倍），允许 in == out
// counter 指向首块 32 字节计数器块（前 24B nonce + 后 8B 小端计数器），in/out 长度 = blocks*32
//
//go:noescape
func asmEncryptBlocks4CTR(keys *[maxRoundKeys]uint64, rounds int, counter *[32]byte, in, out unsafe.Pointer, blocks int)

// asmEncryptBlocks8CTR 用 AVX2 一次加密 blocks 块（blocks 必须是 8 的整数倍），语义同 4 块版
//
//go:noescape
func asmEncryptBlocks8CTR(keys *[maxRoundKeys]uint64, rounds int, counter *[32]byte, in, out unsafe.Pointer, blocks int)

// asmEncryptBlocks4FromInput SSE2 从输入加载 4 块批量加密（XTS 加密用），允许 in == out
//
//go:noescape
func asmEncryptBlocks4FromInput(keys *[maxRoundKeys]uint64, rounds int, in, out unsafe.Pointer, blocks int)

// asmDecryptBlocks4FromInput SSE2 从输入加载 4 块批量解密（CBC/XTS 解密用），允许 in == out
//
//go:noescape
func asmDecryptBlocks4FromInput(keys *[maxRoundKeys]uint64, rounds int, in, out unsafe.Pointer, blocks int)

// asmHashCompress4x SSE2 4 条独立链哈希压缩，注入材料按 [轮+1][8 字][链] 布局；
// 前 9 组用前半密钥（输入白化 + 8 轮），后 8 组用后半密钥
//
//go:noescape
func asmHashCompress4x(injLo *[9][8][4]uint32, injHi *[9][8][4]uint32, states *[8][4]uint32, seal *[8][4]uint32, feed *[8][4]uint32, last int)

// asmHashInjBuild4x SSE2 构建注入材料：inj[0]=wT，
// inj[r+1][j]=wT[(stride*r+j)&7]^广播(轮常数[roundBase+r][j])，共 8 轮
//
//go:noescape
func asmHashInjBuild4x(wT *[hashKeyWords][4]uint32, roundConsts *[defaultRounds][8]uint32, inj *[9][8][4]uint32, stride int, roundBase int)

// asmHashCompress8x AVX2 8 条独立链哈希压缩：两半白化字行轮内直读，
// 轮常数广播后寄存器内复合，注入材料不预生成整表
//
//go:noescape
func asmHashCompress8x(wLo *[hashKeyWords][8]uint32, wHi *[hashKeyWords][8]uint32, roundConsts *[defaultRounds][8]uint32, states *[hashKeyWords][8]uint32, seal *[8]uint32, feed *[8]uint32, last int)

// hashCompress8xAvailable 哈希能否走 AVX2 8 链路径（与加密的 AVX2 检测同一套）
func hashCompress8xAvailable() bool {
	return simdLevel >= 2
}

// hashCompress8xSIMD 8 条链压缩走 AVX2，状态与两半白化字都按 [字][链] 布局；
// 返回 true 表示已处理
func hashCompress8xSIMD(states *[hashKeyWords][8]uint32, wLo *[hashKeyWords][8]uint32, wHi *[hashKeyWords][8]uint32, last bool) bool {
	if simdLevel < 2 {
		return false
	}
	l := 0
	if last {
		l = 1
	}
	asmHashCompress8x(wLo, wHi, &roundConstants, states, &finalConst, &hashFeedConst, l)
	return true
}

// hashCompress4xPreSIMD 两半白化字已算好时的 4 链 SSE2 压缩：每半密钥与轮常数复合成 9 组注入材料，
// 汇编前 8 轮用前半表、后 8 轮用后半表，每组注入按 8 字一组连续异或
func hashCompress4xPreSIMD(states *[8][4]uint32, wLo *[hashKeyWords][4]uint32, wHi *[hashKeyWords][4]uint32, last bool) bool {
	if simdLevel < 1 {
		return false
	}
	var injLo, injHi [9][8][4]uint32
	asmHashInjBuild4x(wLo, &roundConstants, &injLo, 3, 0)
	asmHashInjBuild4x(wHi, &roundConstants, &injHi, 5, 8)
	// 输入白化用 wLo ^ wHi，注入表第 0 组只带了 wLo，这里补上 wHi
	for j := 0; j < hashKeyWords; j++ {
		for lane := 0; lane < 4; lane++ {
			injLo[0][j][lane] ^= wHi[j][lane]
		}
	}

	l := 0
	if last {
		l = 1
	}
	asmHashCompress4x(&injLo, &injHi, states, &hashSealT, &hashFeedT, l)
	return true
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

// encryptBlocksDispatch 优先走 SIMD 批量加密（AVX2 8 块 / SSE2 4 块），块数不足返回 false，尾部回退软件版
func encryptBlocksDispatch(c *blockCipher, dst, src, counter []byte) bool {
	n := len(src) / blockSize
	if n == 0 {
		return false
	}
	// 汇编按裸指针直写 dst 并按 counter 读 32 字节，长度不足会越过切片尾部，入口先拦掉
	if len(dst) < n*blockSize || len(counter) < blockSize {
		panic("bastion: encryptBlocksDispatch dst/counter too short")
	}
	if simdLevel >= 2 && n >= 8 {
		full := n &^ 7
		asmEncryptBlocks8CTR(&c.roundKeys, c.rounds,
			(*[32]byte)(unsafe.Pointer(&counter[0])),
			unsafe.Pointer(&src[0]), unsafe.Pointer(&dst[0]), full)
		if n > full {
			encryptBlocksBatch4(c, dst[full*blockSize:], src[full*blockSize:], nextCounter(counter, full))
		}
		return true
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
