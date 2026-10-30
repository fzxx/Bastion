//go:build !amd64 && !arm64

// amd64/arm64 以外的平台没有汇编 SIMD 实现，批量加密全部走软件路径
package bastion

// encryptBlocksDispatch 非 amd64/arm64 平台恒返回 false，由调用者走软件批量加密
func encryptBlocksDispatch(c *blockCipher, dst, src, counter []byte) bool {
	return false
}

// encryptFromInputDispatch 非 amd64/arm64 平台恒返回 false
func encryptFromInputDispatch(c *blockCipher, dst, src []byte) bool {
	return false
}

// decryptFromInputDispatch 非 amd64/arm64 平台恒返回 false
func decryptFromInputDispatch(c *blockCipher, dst, src []byte) bool {
	return false
}

// hashCompress4xPreSIMD 非 amd64/arm64 平台没有汇编实现，返回 false 走标量
func hashCompress4xPreSIMD(states *[8][4]uint32, wLo *[hashKeyWords][4]uint32, wHi *[hashKeyWords][4]uint32, last bool) bool {
	return false
}

// hashCompress8xAvailable 非 amd64/arm64 平台没有 AVX2，恒返回 false
func hashCompress8xAvailable() bool {
	return false
}

// hashCompress8xSIMD 非 amd64/arm64 平台没有汇编实现，返回 false 走半区/标量
func hashCompress8xSIMD(states *[hashKeyWords][8]uint32, wLo *[hashKeyWords][8]uint32, wHi *[hashKeyWords][8]uint32, last bool) bool {
	return false
}
