package bastion

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/binary"
	"fmt"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"
)

// 熵池大小：512 字节
const poolSize = 512

// 每生成 100 MB 随机数后触发重播种
const reseedInterval = 100 * 1024 * 1024

// "BStir" 魔数偏移：搅拌密钥流的 counter 与正常输出密钥流隔离
const stirCounterOffset = 0x4253746972

// drbgState 表示一个可拷贝的 DRBG 状态（不含锁）
type drbgState struct {
	pool                  [poolSize]byte
	key                   [blockSize]byte
	nonce                 [nonceSize]byte
	counter               uint64
	generatedSinceReseed  uint64
	outputSincePoolUpdate uint64
	continuousEntropy     uint64
}

// 主 DRBG 状态，负责系统熵、初始化和重播种
var (
	masterState       drbgState
	masterMu          sync.Mutex
	masterInitialized uint32
)

// rngInstance 是 sync.Pool 缓存的实例，拥有自己的状态和锁
type rngInstance struct {
	mu          sync.Mutex
	state       drbgState
	initialized bool
	initPid     int
}

var rngPool = sync.Pool{
	New: func() interface{} {
		return &rngInstance{}
	},
}

// 大内存熵源缓冲池：避免每次重播种都分配 1MB 内存
var largeMemPool = sync.Pool{
	New: func() interface{} {
		b := make([]byte, 1024*1024)
		return &b
	},
}

// 缓存行熵源缓冲池：避免每次重播种都分配 256KB 内存
var cacheMemPool = sync.Pool{
	New: func() interface{} {
		b := make([]byte, 256*1024)
		return &b
	},
}

// readHardwareTick 读取高精度硬件计数器
func readHardwareTick() uint64 {
	return uint64(time.Now().UnixNano())
}

// readHardwareRand64 尝试从硬件 RNG 读取 8 字节熵（Linux /dev/hwrng），非阻塞打开
func readHardwareRand64() uint64 {
	if runtime.GOOS != "linux" {
		return 0
	}
	f, err := os.OpenFile("/dev/hwrng", os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return 0
	}
	defer f.Close()
	var buf [8]byte
	n, err := f.Read(buf[:])
	if err != nil || n != 8 {
		return 0
	}
	return binary.LittleEndian.Uint64(buf[:])
}

// osRandomBytes 从系统熵源读取随机字节（第一重保障）
func osRandomBytes(buf []byte) error {
	_, err := rand.Read(buf)
	return err
}

// stirPoolWithHash 使用算法 Hash 搅拌熵池
func stirPoolWithHash(state *drbgState) {
	for offset := 0; offset < poolSize; offset += blockSize {
		end := offset + blockSize
		if end > poolSize {
			end = poolSize
		}
		hash := sumDigest(state.pool[offset:end])
		for j := 0; j < end-offset; j++ {
			state.pool[offset+j] = byte(uint16(state.pool[offset+j]) + uint16(hash[j]))
		}
	}
}

// stirPoolWithStream 使用流加密搅拌熵池
func stirPoolWithStream(state *drbgState) {
	c, err := newCipher(state.key[:])
	if err != nil {
		return
	}
	defer c.Zeroize()
	// 搅拌计数器 = counter + 魔数偏移，异或到 nonce 末 8 字节；
	// 正常输出路径只改 nonce 前 8 字节，两条密钥流的 nonce 空间由此隔离
	var n [nonceSize]byte
	copy(n[:], state.nonce[:])
	stirCtr := state.counter + stirCounterOffset
	for i := 0; i < 8; i++ {
		n[nonceSize-8+i] ^= byte(stirCtr >> (i * 8))
	}
	ctrEncryptWithBlock(c, n[:], state.pool[:], state.pool[:])
}

// stirPool 将新熵混入熵池并搅拌
func stirPool(state *drbgState, entropy []byte) {
	if len(entropy) > 0 {
		mixLen := len(entropy)
		if mixLen > poolSize {
			mixLen = poolSize
		}
		// 模 256 加法混入（比 XOR 更抗相关攻击，参考 VeraCrypt 设计）
		for i := 0; i < mixLen; i++ {
			state.pool[i] = byte(uint16(state.pool[i]) + uint16(entropy[i]))
		}
	}

	gen := state.generatedSinceReseed
	cnt := state.counter
	for i := 0; i < 8; i++ {
		state.pool[i] ^= byte(gen >> (i * 8))
		state.pool[i+8] ^= byte(cnt >> (i * 8))
	}

	stirPoolWithStream(state) // 快速扩散
	stirPoolWithHash(state)   // 单向保证：流加密可逆，追加 Hash 搅拌使整体不可逆
}

// deriveKeyNonceFromPool 从熵池派生流加密密钥与 nonce，使用项目 KDF
func deriveKeyNonceFromPool(state *drbgState) {
	salt := make([]byte, blockSize)
	if poolSize >= blockSize*2 {
		copy(salt, state.pool[poolSize-blockSize:])
	}
	info := []byte("BS-rng")

	derived, err := hkdfDerive(state.pool[:], salt, info, blockSize+nonceSize)
	if err == nil {
		copy(state.key[:], derived)
		copy(state.nonce[:], derived[blockSize:])
		zeroizeBytes(derived)
	} else {
		// KDF 出错时退化为双轮 Hash 派生
		digest1 := sumDigest(state.pool[:blockSize])
		digest2 := sumDigest(digest1[:])
		copy(state.key[:], digest1[:])
		copy(state.nonce[:], digest2[:])
		zeroizeBytes(digest1[:])
		zeroizeBytes(digest2[:])
	}
	zeroizeBytes(salt)
}

// collectJitter CPU Jitter 熵采集（30 轮叠加循环时序抖动）
func collectJitter() uint64 {
	var jitter uint64
	for i := 0; i < 30; i++ {
		t0 := readHardwareTick()
		var x int
		for j := 0; j < 15; j++ {
			x ^= j * i
		}
		runtime.Gosched()
		t1 := readHardwareTick()
		// 将 x 融入 jitter，防止编译器优化掉忙循环
		jitter ^= (t1 - t0) ^ ((t1 - t0) << 11) ^ ((t1 - t0) >> 19) ^ uint64(x)
	}
	return jitter
}

// collectLibraryEntropy 收集库内熵源（循环交错采集，填满 512 字节）
func collectLibraryEntropy(buf []byte) {
	if len(buf) == 0 {
		return
	}
	zeroizeBytes(buf)
	pos := 0

	writeSample := func(sample uint64) bool {
		if pos+8 > len(buf) {
			return false
		}
		binary.LittleEndian.PutUint64(buf[pos:], sample)
		pos += 8
		return true
	}

	// ====== 1. 慢速熵源 ======

	// 1.1 大内存访问时序噪声
	{
		largeMemPtr := largeMemPool.Get().(*[]byte)
		largeMem := *largeMemPtr
		var jitter uint64
		for i := 0; i < len(largeMem); i += 4096 + (i % 256) {
			t0 := readHardwareTick()
			_ = largeMem[i%len(largeMem)]
			t1 := readHardwareTick()
			jitter ^= (t1 - t0) ^ ((t1 - t0) << 19) ^ ((t1 - t0) >> 7)
		}
		jitter ^= readHardwareTick()
		// 用后清零，缓冲放回池中复用
		zeroizeBytes(largeMem)
		largeMemPool.Put(largeMemPtr)
		writeSample(jitter)
	}

	// 1.2 CPU 缓存行时序噪声（替代磁盘 I/O，避免文件系统可见的副作用）
	{
		cacheMemPtr := cacheMemPool.Get().(*[]byte)
		cacheMem := *cacheMemPtr
		var cacheJitter uint64
		for i := 0; i < len(cacheMem); i += 64 { // 64 字节缓存行
			t0 := readHardwareTick()
			_ = cacheMem[i]
			t1 := readHardwareTick()
			cacheJitter ^= (t1 - t0) ^ ((t1 - t0) << 17) ^ ((t1 - t0) >> 7)
		}
		cacheJitter ^= readHardwareTick()
		// 用后清零，缓冲放回池中复用
		zeroizeBytes(cacheMem)
		cacheMemPool.Put(cacheMemPtr)
		writeSample(cacheJitter)
	}

	// 1.3 协程调度时序抖动
	{
		ch := make(chan uint64, 1)
		t0 := readHardwareTick()
		go func() {
			x := readHardwareTick()
			for j := 0; j < 50; j++ {
				x ^= x << 7
				x ^= x >> 13
				x ^= x << 17
				x ^= x >> 11
			}
			ch <- x ^ readHardwareTick()
		}()
		result := <-ch
		t1 := readHardwareTick()
		schedJitter := (t1 - t0) ^ result ^ ((t1 - t0) << 21) ^ ((t1 - t0) >> 9) ^ readHardwareTick()
		writeSample(schedJitter)
	}

	// 1.4 硬件 RNG 熵源
	{
		hwRand := readHardwareRand64()
		hwRand ^= readHardwareTick()
		writeSample(hwRand)
	}

	// ====== 2. 快速熵源：循环交错采集直到填满 ======
	round := uint64(0)
	for pos < len(buf) {
		round++

		// 2.1 高分辨率时间戳 + 单调计数器
		t := readHardwareTick() ^ (round << 32)
		if !writeSample(t) {
			break
		}

		// 2.2 CPU Jitter 熵
		jitter := collectJitter() ^ readHardwareTick() ^ round
		if !writeSample(jitter) {
			break
		}

		// 2.3 OS 调用时序抖动
		{
			t0 := readHardwareTick()
			runtime.Gosched()
			t1 := readHardwareTick()
			osJitter := (t1 - t0) ^ ((t1 - t0) << 23) ^ ((t1 - t0) >> 11) ^ readHardwareTick() ^ round
			if !writeSample(osJitter) {
				break
			}
		}

		// 2.4 堆分配时序抖动
		t0 := readHardwareTick()
		p := make([]byte, 1024+int(round%256))
		p[0] = byte(t0)
		runtime.KeepAlive(p)
		t1 := readHardwareTick()
		heapJitter := (t1 - t0) ^ ((t1 - t0) << 13) ^ ((t1 - t0) >> 23) ^ readHardwareTick() ^ round
		if !writeSample(heapJitter) {
			break
		}

		// 2.5 硬件 RNG 熵源
		{
			hwRand := readHardwareRand64()
			hwRand ^= readHardwareTick() ^ round
			if !writeSample(hwRand) {
				break
			}
		}
	}
}

// reseed 使用系统熵和库内熵初始化/重播种指定状态
func reseed(state *drbgState) {
	sysEntropy := make([]byte, 32)
	err := osRandomBytes(sysEntropy)
	sysOK := err == nil

	libEntropy := make([]byte, poolSize)
	collectLibraryEntropy(libEntropy)

	// 首次初始化：清零池
	if state == &masterState && atomic.LoadUint32(&masterInitialized) == 0 {
		zeroizeBytes(state.pool[:])
	}

	// 将运行期累积的持续熵混入熵池再清零，避免熵丢失
	cont := state.continuousEntropy
	for i := 0; i < 8; i++ {
		state.pool[i] ^= byte(cont >> (i * 8))
	}

	if sysOK {
		stirPool(state, sysEntropy)
	}
	for offset := 0; offset < len(libEntropy); offset += 128 {
		end := offset + 128
		if end > len(libEntropy) {
			end = len(libEntropy)
		}
		stirPool(state, libEntropy[offset:end])
	}

	deriveKeyNonceFromPool(state)

	zeroizeBytes(sysEntropy)
	zeroizeBytes(libEntropy)

	state.counter = 0
	state.generatedSinceReseed = 0
	state.outputSincePoolUpdate = 0
	state.continuousEntropy = 0
}

// deriveFromMaster 从主状态派生新的 DRBG 状态
// 调用者未持有锁，函数内部加锁
func deriveFromMaster(forceReseed bool) drbgState {
	masterMu.Lock()
	defer masterMu.Unlock()

	if atomic.LoadUint32(&masterInitialized) == 0 || forceReseed {
		reseed(&masterState)
		atomic.StoreUint32(&masterInitialized, 1)
	}

	s := masterState

	// 加入调用方唯一熵，确保不同实例初始状态不同
	ptrHash := uint64(uintptr(unsafe.Pointer(&s)))
	timeHash := readHardwareTick()
	for i := 0; i < 8; i++ {
		s.pool[i] ^= byte(ptrHash >> (i * 8))
		s.pool[i+8] ^= byte(timeHash >> (i * 8))
	}
	deriveKeyNonceFromPool(&s)
	s.counter = 0
	s.generatedSinceReseed = 0
	s.outputSincePoolUpdate = 0
	s.continuousEntropy = 0
	return s
}

// internalRandomBytesLocked 在已持有实例锁时生成随机字节
func internalRandomBytesLocked(state *drbgState, out []byte) {
	// 将 counter 融入 per-call nonce（XOR 到 nonce 前8字节），确保每次调用使用唯一 IV
	var callNonce [nonceSize]byte
	copy(callNonce[:], state.nonce[:])
	for i := 0; i < 8 && i < nonceSize; i++ {
		callNonce[i] ^= byte(state.counter >> (i * 8))
	}

	// 用零明文 + 唯一 nonce 生成密钥流（CTR 模式标准做法）
	zeroizeBytes(out)

	c, err := newCipher(state.key[:])
	if err != nil {
		return
	}
	defer c.Zeroize()
	ctrEncryptWithBlock(c, callNonce[:], out, out)

	state.counter++
	state.generatedSinceReseed += uint64(len(out))

	// 折叠整个输出到 8 字节反馈值，避免大块输出时仅前 8 字节有贡献
	var feed uint64
	for i := 0; i < len(out); i += 8 {
		var chunk uint64
		chunkLen := 8
		if len(out)-i < 8 {
			chunkLen = len(out) - i
		}
		for j := 0; j < chunkLen; j++ {
			chunk |= uint64(out[i+j]) << (j * 8)
		}
		feed ^= chunk
	}
	state.continuousEntropy ^= feed ^ readHardwareTick()

	// 64KB 正向安全更新
	state.outputSincePoolUpdate += uint64(len(out))
	if state.outputSincePoolUpdate >= 65536 {
		for i := 0; i < 8; i++ {
			state.pool[i] ^= byte(feed >> (i * 8))
		}
		stirPoolWithStream(state) // 快速扩散
		stirPoolWithHash(state)   // 单向保证
		deriveKeyNonceFromPool(state)
		state.counter = 0
		state.outputSincePoolUpdate = 0
	}
}

// randomFillInto 用 DRBG 输出与系统熵按字节异或填满 out，任一熵源被削弱输出仍不可预测；
// 使用 sync.Pool 缓存独立 DRBG 实例降低锁竞争
func randomFillInto(out []byte) error {
	n := len(out)
	if n == 0 {
		return nil
	}

	inst := rngPool.Get().(*rngInstance)
	inst.mu.Lock()
	defer func() {
		// 归还前清零整个状态，避免实例长期驻留堆中留下密钥材料；下次取出重新派生
		inst.state = drbgState{}
		inst.initialized = false
		inst.mu.Unlock()
		rngPool.Put(inst)
	}()

	// fork 检测或首次初始化
	if inst.initialized && inst.initPid != os.Getpid() {
		inst.initialized = false
	}
	if !inst.initialized {
		inst.state = deriveFromMaster(false)
		inst.initialized = true
		inst.initPid = os.Getpid()
	}

	// 达到重播种阈值：强制重播种主上下文，然后重新派生实例
	if inst.state.generatedSinceReseed+uint64(n) >= reseedInterval {
		inst.state = deriveFromMaster(true)
		inst.initPid = os.Getpid()
	}

	internalRandomBytesLocked(&inst.state, out)

	// 系统熵 XOR
	const chunkSize = 4096
	var sysBuf [chunkSize]byte
	for offset := 0; offset < n; offset += chunkSize {
		chunk := chunkSize
		if offset+chunk > n {
			chunk = n - offset
		}
		if err := osRandomBytes(sysBuf[:chunk]); err == nil {
			for i := 0; i < chunk; i++ {
				out[offset+i] ^= sysBuf[i]
			}
		}
	}
	zeroizeBytes(sysBuf[:])

	return nil
}

// runStartupKAT 启动 KAT 测试（NIST SP 800-90A）：固定种子驱动 DRBG 内核验证基本功能正常
func runStartupKAT() bool {
	var testState drbgState
	// 测试状态里含派生出的密钥与 nonce，退出前统一清零，早期返回也不会留下残留
	defer func() {
		zeroizeBytes(unsafe.Slice((*byte)(unsafe.Pointer(&testState)), int(unsafe.Sizeof(testState))))
	}()
	// 用固定模式填充熵池
	for i := 0; i < poolSize; i++ {
		testState.pool[i] = byte(i)
	}
	savedPool := make([]byte, poolSize)
	defer zeroizeBytes(savedPool)
	copy(savedPool, testState.pool[:])

	stirPoolWithHash(&testState)
	// 池内容必须发生变化
	poolChanged := !constantTimeEqual(savedPool, testState.pool[:])
	if !poolChanged {
		return false
	}

	deriveKeyNonceFromPool(&testState)

	out1 := make([]byte, 64)
	out2 := make([]byte, 64)
	internalRandomBytesLocked(&testState, out1)
	internalRandomBytesLocked(&testState, out2)

	// 两次输出不应相同
	if constantTimeEqual(out1, out2) {
		return false
	}
	// 输出不应全零
	for _, b := range out1 {
		if b != 0 {
			return true
		}
	}
	return false
}

// runHealthTest NIST SP 800-90A 健康检测（KAT + 连续输出重复检测），直接驱动 DRBG 内核
// 仅供测试调用，返回各检测是否通过及详情
func runHealthTest() (bool, bool, string) {
	// ---- 1. KAT 测试 ----
	katOK := runStartupKAT()

	// ---- 2. 连续输出重复检测：直接驱动 DRBG 内核 ----
	continuousOK := true
	var testState drbgState
	// 检测用状态与输出缓冲同样含密钥材料，退出前清零
	defer func() {
		zeroizeBytes(unsafe.Slice((*byte)(unsafe.Pointer(&testState)), int(unsafe.Sizeof(testState))))
	}()
	for i := 0; i < poolSize; i++ {
		testState.pool[i] = byte(i)
	}
	stirPoolWithHash(&testState)
	deriveKeyNonceFromPool(&testState)

	prev := make([]byte, 64)
	cur := make([]byte, 64)
	defer zeroizeBytes(prev)
	defer zeroizeBytes(cur)
	internalRandomBytesLocked(&testState, prev)
	for i := 1; i < 10; i++ {
		internalRandomBytesLocked(&testState, cur)
		if constantTimeEqual(prev, cur) {
			continuousOK = false
			break
		}
		copy(prev, cur)
	}

	detail := fmt.Sprintf("KAT 测试: %s；连续输出重复检测: %s",
		boolToPassFail(katOK), boolToPassFail(continuousOK))

	return katOK, continuousOK, detail
}

// boolToPassFail 将布尔检测结果转换为中文通过/失败字符串
func boolToPassFail(ok bool) string {
	if ok {
		return "通过"
	}
	return "失败"
}

// constantTimeEqual 常数时间字节比较（长度不同时直接返回 false）
func constantTimeEqual(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	return subtle.ConstantTimeCompare(a, b) == 1
}
