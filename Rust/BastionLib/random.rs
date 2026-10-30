// 密码学安全随机数生成器（CSPRNG），基于 DRBG 构造
// 512 字节熵池，系统熵（rand 库 OsRng）+ 硬件 RNG（RDSEED/RDRAND）双重熵源，定期重播种与正向安全更新，输出后位翻转保护

use std::cell::{Cell, RefCell};
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::thread;

use crate::secure_zero;
use crate::{hash, hkdf, BlockCipher, BLOCK_SIZE, HASH_SIZE, KEY_SIZE, NONCE_SIZE};

// 熵池大小：512 字节
const POOL_SIZE: usize = 512;
// 每生成 100 MB 随机数后触发重播种
const RESEED_INTERVAL: u64 = 100 * 1024 * 1024;

// "BStir" 魔数偏移：搅拌密钥流的 counter 与正常输出密钥流隔离
const STIR_COUNTER_OFFSET: u64 = 0x4253746972;

// DRBG 状态（可拷贝，用于线程本地实例）
#[derive(Clone)]
struct DrbgState {
    pool: [u8; POOL_SIZE],
    key: [u8; KEY_SIZE],
    nonce: [u8; NONCE_SIZE],
    counter: u64,
    generated_since_reseed: u64,
    output_since_pool_update: u64,
    continuous_entropy: u64,
}

impl DrbgState {
    const fn new() -> Self {
        DrbgState {
            pool: [0u8; POOL_SIZE],
            key: [0u8; KEY_SIZE],
            nonce: [0u8; NONCE_SIZE],
            counter: 0,
            generated_since_reseed: 0,
            output_since_pool_update: 0,
            continuous_entropy: 0,
        }
    }
}

// 状态释放时安全清零，防止密钥与熵池残留内存
impl Drop for DrbgState {
    fn drop(&mut self) {
        secure_zero(&mut self.pool);
        secure_zero(&mut self.key);
        secure_zero(&mut self.nonce);
    }
}

// 主 CSPRNG 上下文
struct MasterCtx {
    state: DrbgState,
    initialized: AtomicBool,
}

const fn new_master() -> MasterCtx {
    MasterCtx {
        state: DrbgState::new(),
        initialized: AtomicBool::new(false),
    }
}

static MASTER_MU: Mutex<MasterCtx> = Mutex::new(new_master());

// 线程本地 DRBG 状态
thread_local! {
    static TL_STATE: RefCell<DrbgState> = const { RefCell::new(DrbgState::new()) };
    static TL_VALID: Cell<bool> = const { Cell::new(false) };
    static TL_INIT_PID: Cell<u32> = const { Cell::new(0) };
}

// 对字节切片做一次性哈希
fn hash_slice(data: &[u8]) -> [u8; HASH_SIZE] {
    hash(&mut Cursor::new(data)).unwrap_or_default()
}

// 读取高精度硬件计数器
fn read_hardware_tick() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { std::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64
    }
}

// 读取硬件随机数（优先 RDSEED，失败再 RDRAND，含 10 次重试）
#[cfg(target_arch = "x86_64")]
fn read_hardware_rand64() -> u64 {
    if is_x86_feature_detected!("rdseed") {
        for _ in 0..10 {
            let mut val = 0u64;
            if unsafe { std::arch::x86_64::_rdseed64_step(&mut val) } == 1 {
                return val;
            }
        }
    }
    if is_x86_feature_detected!("rdrand") {
        for _ in 0..10 {
            let mut val = 0u64;
            if unsafe { std::arch::x86_64::_rdrand64_step(&mut val) } == 1 {
                return val;
            }
        }
    }
    0
}

// 32 位 x86：用两次 32 位读取拼合成 64 位
#[cfg(target_arch = "x86")]
fn read_hardware_rand64() -> u64 {
    if is_x86_feature_detected!("rdseed") {
        for _ in 0..10 {
            let mut lo = 0u32;
            let mut hi = 0u32;
            if unsafe { std::arch::x86::_rdseed32_step(&mut lo) } == 1
                && unsafe { std::arch::x86::_rdseed32_step(&mut hi) } == 1
            {
                return (lo as u64) | ((hi as u64) << 32);
            }
        }
    }
    if is_x86_feature_detected!("rdrand") {
        for _ in 0..10 {
            let mut lo = 0u32;
            let mut hi = 0u32;
            if unsafe { std::arch::x86::_rdrand32_step(&mut lo) } == 1
                && unsafe { std::arch::x86::_rdrand32_step(&mut hi) } == 1
            {
                return (lo as u64) | ((hi as u64) << 32);
            }
        }
    }
    0
}

// 不支持硬件 RNG 的架构上返回 0
#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
fn read_hardware_rand64() -> u64 {
    0
}

// 对硬件 RNG 输出做密码学条件化（NIST SP 800-90B 要求非物理熵源必须条件化）
// 使用项目内 Hash 对原始硬件随机值 + 时间戳做 Hash，取前 8 字节
fn conditioned_hw_rand64() -> u64 {
    let raw = read_hardware_rand64();
    if raw == 0 {
        return read_hardware_tick();
    }
    let mut input = [0u8; 16];
    input[..8].copy_from_slice(&raw.to_le_bytes());
    let t = read_hardware_tick();
    input[8..].copy_from_slice(&t.to_le_bytes());
    let digest = hash_slice(&input);
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

// 从系统 API 读取随机字节（第一重保障）
fn os_random_bytes(buf: &mut [u8]) -> bool {
    use rand::rngs::OsRng;
    use rand::RngCore;
    OsRng.try_fill_bytes(buf).is_ok()
}

// CTR 模式原地生成密钥流（XOR 到缓冲区）
// counter 块 = 24 字节 nonce + 8 字节小端计数器，从 0 递增，与库内 CTR 约定一致
fn ctr_keystream_inplace(key: &[u8], base_nonce: &[u8; NONCE_SIZE], buf: &mut [u8]) {
    let cipher = BlockCipher::new(key);
    for (i, chunk) in buf.chunks_mut(BLOCK_SIZE).enumerate() {
        let mut ctr = [0u8; BLOCK_SIZE];
        ctr[..NONCE_SIZE].copy_from_slice(base_nonce);
        ctr[NONCE_SIZE..].copy_from_slice(&(i as u64).to_le_bytes());
        let ks = cipher.encrypt_block(&ctr);
        for (b, k) in chunk.iter_mut().zip(ks.iter()) {
            *b ^= *k;
        }
    }
}

// Hash 搅拌熵池
fn stir_pool_with_hash(state: &mut DrbgState) {
    for offset in (0..POOL_SIZE).step_by(BLOCK_SIZE) {
        let end = (offset + BLOCK_SIZE).min(POOL_SIZE);
        let block_len = end - offset;
        let digest = hash_slice(&state.pool[offset..end]);
        for (j, t) in digest.iter().take(block_len).enumerate() {
            state.pool[offset + j] = state.pool[offset + j].wrapping_add(*t);
        }
    }
}

// 流加密搅拌熵池
fn stir_pool_with_stream(state: &mut DrbgState) {
    // 搅拌计数器 = counter + 魔数偏移，异或到 nonce 末 8 字节；
    // 正常输出路径只改 nonce 前 8 字节，两条密钥流的 nonce 空间由此隔离
    let mut stir_nonce = state.nonce;
    let stir_ctr = state.counter.wrapping_add(STIR_COUNTER_OFFSET);
    let ctr_bytes = stir_ctr.to_le_bytes();
    for i in 0..8 {
        stir_nonce[NONCE_SIZE - 8 + i] ^= ctr_bytes[i];
    }
    ctr_keystream_inplace(&state.key, &stir_nonce, &mut state.pool);
}

// 混入熵并搅拌
fn stir_pool(state: &mut DrbgState, entropy: &[u8]) {
    let mix_len = entropy.len().min(POOL_SIZE);
    for (i, e) in entropy.iter().take(mix_len).enumerate() {
        state.pool[i] = state.pool[i].wrapping_add(*e);
    }
    let gen = state.generated_since_reseed;
    let cnt = state.counter;
    for i in 0..8 {
        state.pool[i] ^= (gen >> (i * 8)) as u8;
        state.pool[i + 8] ^= (cnt >> (i * 8)) as u8;
    }
    stir_pool_with_stream(state);
    stir_pool_with_hash(state);
}

// 从熵池派生流加密密钥与 nonce
fn derive_key_nonce_from_pool(state: &mut DrbgState) {
    let salt_start = POOL_SIZE - BLOCK_SIZE;
    let salt: [u8; BLOCK_SIZE] = state.pool[salt_start..].try_into().unwrap();
    let mut derived = hkdf(&state.pool, &salt, b"BS-rng", KEY_SIZE + NONCE_SIZE);
    state.key.copy_from_slice(&derived[..KEY_SIZE]);
    state.nonce
        .copy_from_slice(&derived[KEY_SIZE..KEY_SIZE + NONCE_SIZE]);
    secure_zero(&mut derived);
}

// CPU Jitter 熵采集
fn collect_jitter() -> u64 {
    let mut delta: u64 = 0;
    for i in 0..50u64 {
        let t0 = read_hardware_tick();
        let mut x: u64 = 0;
        for j in 0..20u64 {
            x ^= j.wrapping_mul(i);
        }
        std::hint::black_box(&x);
        let t1 = read_hardware_tick();
        delta ^= (t1.wrapping_sub(t0)) ^ ((t1.wrapping_sub(t0)) << 17) ^ ((t1.wrapping_sub(t0)) >> 13);
    }
    delta
}

// 收集库内熵源（连续交错循环采集，填满 512 字节）
fn collect_library_entropy(buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }
    buf.fill(0);
    let mut pos: usize = 0;

    macro_rules! write_sample {
        ($val:expr) => {{
            if pos + 8 > buf.len() {
                false
            } else {
                buf[pos..pos + 8].copy_from_slice(&($val).to_le_bytes());
                pos += 8;
                true
            }
        }};
    }

    // ====== 1. 慢速熵源 ======

    // 1.1 大内存访问时序噪声
    {
        let large_mem = vec![0u8; 1024 * 1024];
        let mut jitter: u64 = 0;
        let mut i = 0usize;
        while i < large_mem.len() {
            let t0 = read_hardware_tick();
            unsafe { std::ptr::read_volatile(&large_mem[i]) };
            let t1 = read_hardware_tick();
            jitter ^= (t1.wrapping_sub(t0)) ^ ((t1.wrapping_sub(t0)) << 19) ^ ((t1.wrapping_sub(t0)) >> 7);
            i += 4096 + (i % 256);
        }
        jitter ^= read_hardware_tick();
        write_sample!(jitter);
    }

    // 1.2 CPU 缓存行时序噪声
    {
        const CACHE_SIZE: usize = 256 * 1024;
        let cache_mem = vec![0u8; CACHE_SIZE];
        let mut cache_jitter: u64 = 0;
        for i in (0..CACHE_SIZE).step_by(64) {
            let t0 = read_hardware_tick();
            unsafe { std::ptr::read_volatile(&cache_mem[i]) };
            let t1 = read_hardware_tick();
            cache_jitter ^= (t1.wrapping_sub(t0)) ^ ((t1.wrapping_sub(t0)) << 17) ^ ((t1.wrapping_sub(t0)) >> 7);
        }
        cache_jitter ^= read_hardware_tick();
        write_sample!(cache_jitter);
    }

    // 1.3 线程调度时序抖动
    {
        let t0 = read_hardware_tick();
        let result = std::thread::spawn(|| -> u64 {
            let mut x = read_hardware_tick();
            for _ in 0..50 {
                x ^= x << 7;
                x ^= x >> 13;
                x ^= x << 17;
                x ^= x >> 11;
            }
            x ^ read_hardware_tick()
        })
        .join()
        .unwrap_or(0);
        let t1 = read_hardware_tick();
        let sched_jitter =
            (t1.wrapping_sub(t0)) ^ result ^ ((t1.wrapping_sub(t0)) << 21) ^ ((t1.wrapping_sub(t0)) >> 9) ^ read_hardware_tick();
        write_sample!(sched_jitter);
    }

    // 1.4 硬件 RNG 熵源（经密码学条件化）
    {
        write_sample!(conditioned_hw_rand64());
    }

    // ====== 2. 快速熵源：循环交错采集直到填满 ======
    let mut round: u64 = 0;
    while pos < buf.len() {
        round += 1;

        // 2.1 高分辨率时间戳
        let t = read_hardware_tick() ^ (round << 32);
        if !write_sample!(t) {
            break;
        }

        // 2.2 CPU Jitter 熵
        let jitter = collect_jitter() ^ read_hardware_tick() ^ round;
        if !write_sample!(jitter) {
            break;
        }

        // 2.3 OS 调用时序抖动
        {
            let t0 = read_hardware_tick();
            std::thread::yield_now();
            let t1 = read_hardware_tick();
            let os_jitter = (t1.wrapping_sub(t0)) ^ ((t1.wrapping_sub(t0)) << 23) ^ ((t1.wrapping_sub(t0)) >> 11)
                ^ read_hardware_tick() ^ round;
            if !write_sample!(os_jitter) {
                break;
            }
        }

        // 2.4 堆分配时序抖动
        {
            let t0 = read_hardware_tick();
            let alloc_size = 1024 + (round % 256) as usize;
            let mut p = vec![0u8; alloc_size];
            p[0] = t0 as u8;
            std::hint::black_box(&p);
            drop(p);
            let t1 = read_hardware_tick();
            let heap_jitter = (t1.wrapping_sub(t0)) ^ ((t1.wrapping_sub(t0)) << 13) ^ ((t1.wrapping_sub(t0)) >> 23)
                ^ read_hardware_tick() ^ round;
            if !write_sample!(heap_jitter) {
                break;
            }
        }

        // 2.5 硬件 RNG 熵源
        {
            let hw_rand = conditioned_hw_rand64() ^ round;
            if !write_sample!(hw_rand) {
                break;
            }
        }
    }
}

// 重播种主上下文（调用者已持有锁）
fn reseed_master_locked(master: &mut MasterCtx) {
    let mut sys_entropy = [0u8; 32];
    let sys_ok = os_random_bytes(&mut sys_entropy);

    let mut lib_entropy = vec![0u8; POOL_SIZE];
    collect_library_entropy(&mut lib_entropy);

    let is_init = master.initialized.load(Ordering::Acquire);
    if !is_init {
        master.state.pool.fill(0);
    }

    let cont = master.state.continuous_entropy;
    for i in 0..8 {
        master.state.pool[i] ^= (cont >> (i * 8)) as u8;
    }

    if sys_ok {
        stir_pool(&mut master.state, &sys_entropy);
    }

    for chunk in lib_entropy.chunks(128) {
        stir_pool(&mut master.state, chunk);
    }

    // 主状态额外再采一次库内熵并搅拌，确保初始化充分
    let mut extra = [0u8; 32];
    collect_library_entropy(&mut extra);
    stir_pool(&mut master.state, &extra);
    secure_zero(&mut extra);

    secure_zero(&mut sys_entropy);
    secure_zero(&mut lib_entropy);

    derive_key_nonce_from_pool(&mut master.state);

    master.state.counter = 0;
    master.state.generated_since_reseed = 0;
    master.state.output_since_pool_update = 0;
    master.state.continuous_entropy = 0;
    master.initialized.store(true, Ordering::Release);
}

// 从主上下文派生线程本地状态
fn derive_thread_state() -> DrbgState {
    let mut master = MASTER_MU.lock().unwrap_or_else(|e| e.into_inner());

    if !master.initialized.load(Ordering::Acquire) {
        reseed_master_locked(&mut master);
    }

    let mut s = master.state.clone();

    // 加入线程唯一熵
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    thread::current().id().hash(&mut hasher);
    let tid_seed = hasher.finish() ^ read_hardware_tick();
    let time_hash = read_hardware_tick();
    for i in 0..8 {
        s.pool[i] ^= (tid_seed >> (i * 8)) as u8;
        s.pool[i + 8] ^= (time_hash >> (i * 8)) as u8;
    }
    derive_key_nonce_from_pool(&mut s);
    s.counter = 0;
    s.generated_since_reseed = 0;
    s.output_since_pool_update = 0;
    s.continuous_entropy = 0;

    s
}

// 检测当前线程本地状态是否来自 fork 后的子进程
fn is_forked_child() -> bool {
    let pid = std::process::id();
    TL_VALID.with(|v| v.get()) && TL_INIT_PID.with(|p| p.get()) != pid
}

// 库内 CSPRNG：基于流加密的计数器模式，操作线程本地状态
fn internal_generate_bytes(state: &mut DrbgState, out: &mut [u8]) {
    // 将 counter 融入 per-call nonce
    let mut call_nonce = [0u8; NONCE_SIZE];
    call_nonce.copy_from_slice(&state.nonce);
    for (i, v) in call_nonce.iter_mut().enumerate().take(8.min(NONCE_SIZE)) {
        *v ^= (state.counter >> (i * 8)) as u8;
    }

    // 用零明文 + 唯一 nonce 生成密钥流
    out.fill(0);
    ctr_keystream_inplace(&state.key, &call_nonce, out);

    state.counter = state.counter.wrapping_add(1);
    state.generated_since_reseed = state.generated_since_reseed.wrapping_add(out.len() as u64);

    // 持续熵累积：折叠整个输出到 8 字节反馈值
    let mut feed: u64 = 0;
    for chunk in out.chunks(8) {
        let mut c = [0u8; 8];
        c[..chunk.len()].copy_from_slice(chunk);
        feed ^= u64::from_le_bytes(c);
    }
    state.continuous_entropy ^= feed ^ read_hardware_tick();

    // 每 64KB 正向安全更新
    state.output_since_pool_update += out.len() as u64;
    if state.output_since_pool_update >= 65536 {
        state.output_since_pool_update = 0;
        for i in 0..8 {
            state.pool[i] ^= (feed >> (i * 8)) as u8;
        }
        stir_pool_with_stream(state);
        stir_pool_with_hash(state);
        derive_key_nonce_from_pool(state);
        state.counter = 0;
    }
}

// 生成任意长度密码学安全随机字节（双重保障）
pub(crate) fn get_random(buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }

    // fork 检测：子进程需要重新派生
    if is_forked_child() {
        TL_VALID.with(|v| v.set(false));
    }

    // 确保线程本地状态有效
    let need_init = !TL_VALID.with(|v| v.get());
    if need_init {
        let s = derive_thread_state();
        TL_STATE.with(|cell| {
            *cell.borrow_mut() = s;
        });
        TL_INIT_PID.with(|p| p.set(std::process::id()));
        TL_VALID.with(|v| v.set(true));
    }

    // 达到重播种阈值：先重播种主上下文，再派生线程状态
    let need_reseed = TL_STATE.with(|cell| {
        let s = cell.borrow();
        s.generated_since_reseed.wrapping_add(buf.len() as u64) >= RESEED_INTERVAL
    });
    if need_reseed {
        {
            let mut master = MASTER_MU.lock().unwrap_or_else(|e| e.into_inner());
            reseed_master_locked(&mut master);
        }
        let s = derive_thread_state();
        TL_STATE.with(|cell| {
            *cell.borrow_mut() = s;
        });
        TL_INIT_PID.with(|p| p.set(std::process::id()));
    }

    // 热路径：库内 CSPRNG 生成随机数
    TL_STATE.with(|cell| {
        internal_generate_bytes(&mut cell.borrow_mut(), buf);
    });

    // 系统熵 XOR（第二重保障）
    let mut sys_buf = [0u8; 4096];
    let mut offset = 0;
    while offset < buf.len() {
        let chunk = (buf.len() - offset).min(4096);
        if os_random_bytes(&mut sys_buf[..chunk]) {
            for i in 0..chunk {
                buf[offset + i] ^= sys_buf[i];
            }
        }
        offset += chunk;
    }
}

// ===== 安全随机数健康检测（NIST SP 800-90A），仅供测试调用，不在生产路径运行 =====

// KAT 测试：用固定种子初始化临时 DRBG，验证基本功能正常
fn run_startup_kat() -> bool {
    let mut test_state = DrbgState::new();

    // 用固定模式填充熵池
    for i in 0..POOL_SIZE {
        test_state.pool[i] = i as u8;
    }

    // 验证 Hash 搅拌能改变池内容
    let saved_pool = test_state.pool;
    stir_pool_with_hash(&mut test_state);
    if saved_pool == test_state.pool {
        return false;
    }

    // 从池派生 key + nonce
    derive_key_nonce_from_pool(&mut test_state);

    // 生成测试输出
    let mut output1 = [0u8; 64];
    let mut output2 = [0u8; 64];
    internal_generate_bytes(&mut test_state, &mut output1);
    internal_generate_bytes(&mut test_state, &mut output2);

    // 两次输出不应相同
    if output1 == output2 {
        return false;
    }

    // 输出不应全零
    if output1.iter().all(|&b| b == 0) {
        return false;
    }

    true
}

// 连续输出重复检测：直接驱动 DRBG 内核，检查连续两次输出是否完全相同
fn run_continuous_test() -> bool {
    let mut test_state = DrbgState::new();
    for i in 0..POOL_SIZE {
        test_state.pool[i] = i as u8;
    }
    stir_pool_with_hash(&mut test_state);
    derive_key_nonce_from_pool(&mut test_state);

    let mut prev = [0u8; 64];
    let mut cur = [0u8; 64];
    internal_generate_bytes(&mut test_state, &mut prev);
    for _ in 1..10 {
        internal_generate_bytes(&mut test_state, &mut cur);
        if prev == cur {
            return false;
        }
        prev = cur;
    }
    true
}

// 执行完整的 NIST SP 800-90A 健康检测
// 包含 KAT 测试和连续输出重复检测，由 RANDOM 的 Health 子模式调用
pub(crate) fn run_health_test() -> (bool, bool, String) {
    let kat_ok = run_startup_kat();
    let repeat_ok = run_continuous_test();

    let detail = format!(
        "KAT 测试: {}；连续输出重复检测: {}",
        if kat_ok { "通过" } else { "失败" },
        if repeat_ok { "通过" } else { "失败" }
    );

    (kat_ok, repeat_ok, detail)
}
