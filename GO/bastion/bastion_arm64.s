// arm64 NEON 批量加密：128 位 NEON 一次 4 块，寄存器布局 r_k = [4 块的同一个 s_k]
// 汇编函数只使用临时寄存器（R0-R17），不触碰 callee-saved 的 R19-R28
// plan9 ARM64 指令形式：三操作数指令最后一个是目的（VADD Vx, Vy, Vz 表示 Vz = Vy + Vx）

#include "textflag.h"

// rotr32(x, R) = (x >> R) | (x << (32-R))，结果放 dst（dst 可与 x 相同）
#define ROTR32_NEON(x, R, dst) \
	VUSHR $R, x, V8.S4; \
	VSHL $(32-R), x, V9.S4; \
	VORR V9.B16, V8.B16, dst.B16

// rotl32(x, R) = (x << R) | (x >> (32-R))，结果放 dst，解密逆 ColumnMix 用
#define ROTL32_NEON(x, R, dst) \
	VSHL $R, x, V8.S4; \
	VUSHR $(32-R), x, V9.S4; \
	VORR V9.B16, V8.B16, dst.B16

// G_Mix：主扩散（旋转常数 GM_R1..GM_R9），逐行对应 amd64 的 GMIX_SSE
#define GMIX_NEON(r0,r1,r2,r3,r4,r5,r6,r7) \
	ROTR32_NEON(r2.S4, 7, V8); \
	VADD V8.S4, r0.S4, r0.S4; \
	ROTR32_NEON(r3.S4, 7, V8); \
	VADD V8.S4, r1.S4, r1.S4; \
	VEOR r0.B16, r6.B16, r6.B16; \
	VEOR r1.B16, r7.B16, r7.B16; \
	ROTR32_NEON(r6.S4, 13, r6); \
	ROTR32_NEON(r7.S4, 13, r7); \
	ROTR32_NEON(r6.S4, 11, V8); \
	VADD V8.S4, r4.S4, r4.S4; \
	ROTR32_NEON(r7.S4, 11, V8); \
	VADD V8.S4, r5.S4, r5.S4; \
	VEOR r4.B16, r2.B16, r2.B16; \
	VEOR r5.B16, r3.B16, r3.B16; \
	ROTR32_NEON(r2.S4, 19, r2); \
	ROTR32_NEON(r3.S4, 19, r3); \
	ROTR32_NEON(r4.S4, 17, V8); \
	VEOR V8.B16, r0.B16, r0.B16; \
	ROTR32_NEON(r5.S4, 17, V8); \
	VEOR V8.B16, r1.B16, r1.B16; \
	ROTR32_NEON(r2.S4, 5, V8); \
	VADD V8.S4, r0.S4, r0.S4; \
	ROTR32_NEON(r3.S4, 5, V8); \
	VADD V8.S4, r1.S4, r1.S4; \
	VEOR r0.B16, r6.B16, r6.B16; \
	VEOR r1.B16, r7.B16, r7.B16; \
	ROTR32_NEON(r6.S4, 23, r6); \
	ROTR32_NEON(r7.S4, 23, r7); \
	ROTR32_NEON(r6.S4, 15, V8); \
	VADD V8.S4, r4.S4, r4.S4; \
	ROTR32_NEON(r7.S4, 15, V8); \
	VADD V8.S4, r5.S4, r5.S4; \
	VEOR r4.B16, r2.B16, r2.B16; \
	VEOR r5.B16, r3.B16, r3.B16; \
	ROTR32_NEON(r2.S4, 29, r2); \
	ROTR32_NEON(r3.S4, 29, r3)

// H_Mix：辅助扩散（旋转常数 HM_R1..HM_R9）
#define HMIX_NEON(r0,r1,r2,r3,r4,r5,r6,r7) \
	ROTR32_NEON(r2.S4, 3, V8); \
	VADD V8.S4, r0.S4, r0.S4; \
	ROTR32_NEON(r3.S4, 3, V8); \
	VADD V8.S4, r1.S4, r1.S4; \
	VEOR r0.B16, r6.B16, r6.B16; \
	VEOR r1.B16, r7.B16, r7.B16; \
	ROTR32_NEON(r6.S4, 9, r6); \
	ROTR32_NEON(r7.S4, 9, r7); \
	ROTR32_NEON(r6.S4, 11, V8); \
	VADD V8.S4, r4.S4, r4.S4; \
	ROTR32_NEON(r7.S4, 11, V8); \
	VADD V8.S4, r5.S4, r5.S4; \
	VEOR r4.B16, r2.B16, r2.B16; \
	VEOR r5.B16, r3.B16, r3.B16; \
	ROTR32_NEON(r2.S4, 17, r2); \
	ROTR32_NEON(r3.S4, 17, r3); \
	ROTR32_NEON(r4.S4, 25, V8); \
	VEOR V8.B16, r0.B16, r0.B16; \
	ROTR32_NEON(r5.S4, 25, V8); \
	VEOR V8.B16, r1.B16, r1.B16; \
	ROTR32_NEON(r2.S4, 7, V8); \
	VADD V8.S4, r0.S4, r0.S4; \
	ROTR32_NEON(r3.S4, 7, V8); \
	VADD V8.S4, r1.S4, r1.S4; \
	VEOR r0.B16, r6.B16, r6.B16; \
	VEOR r1.B16, r7.B16, r7.B16; \
	ROTR32_NEON(r6.S4, 21, r6); \
	ROTR32_NEON(r7.S4, 21, r7); \
	ROTR32_NEON(r6.S4, 13, V8); \
	VADD V8.S4, r4.S4, r4.S4; \
	ROTR32_NEON(r7.S4, 13, V8); \
	VADD V8.S4, r5.S4, r5.S4; \
	VEOR r4.B16, r2.B16, r2.B16; \
	VEOR r5.B16, r3.B16, r3.B16; \
	ROTR32_NEON(r2.S4, 27, r2); \
	ROTR32_NEON(r3.S4, 27, r3)

// 逆 G_Mix（解密）：左旋 + 减法，顺序严格按标量逆运算（每步用前一步新值）
#define INV_GMIX_NEON(r0,r1,r2,r3,r4,r5,r6,r7) \
	ROTL32_NEON(r2.S4, 29, V8); \
	VEOR r4.B16, V8.B16, r2.B16; \
	ROTL32_NEON(r3.S4, 29, V8); \
	VEOR r5.B16, V8.B16, r3.B16; \
	ROTR32_NEON(r6.S4, 15, V8); \
	VSUB V8.S4, r4.S4, r4.S4; \
	ROTR32_NEON(r7.S4, 15, V8); \
	VSUB V8.S4, r5.S4, r5.S4; \
	ROTL32_NEON(r6.S4, 23, V8); \
	VEOR r0.B16, V8.B16, r6.B16; \
	ROTL32_NEON(r7.S4, 23, V8); \
	VEOR r1.B16, V8.B16, r7.B16; \
	ROTR32_NEON(r2.S4, 5, V8); \
	VSUB V8.S4, r0.S4, r0.S4; \
	ROTR32_NEON(r3.S4, 5, V8); \
	VSUB V8.S4, r1.S4, r1.S4; \
	ROTR32_NEON(r4.S4, 17, V8); \
	VEOR V8.B16, r0.B16, r0.B16; \
	ROTR32_NEON(r5.S4, 17, V8); \
	VEOR V8.B16, r1.B16, r1.B16; \
	ROTL32_NEON(r2.S4, 19, V8); \
	VEOR r4.B16, V8.B16, r2.B16; \
	ROTL32_NEON(r3.S4, 19, V8); \
	VEOR r5.B16, V8.B16, r3.B16; \
	ROTR32_NEON(r6.S4, 11, V8); \
	VSUB V8.S4, r4.S4, r4.S4; \
	ROTR32_NEON(r7.S4, 11, V8); \
	VSUB V8.S4, r5.S4, r5.S4; \
	ROTL32_NEON(r6.S4, 13, V8); \
	VEOR r0.B16, V8.B16, r6.B16; \
	ROTL32_NEON(r7.S4, 13, V8); \
	VEOR r1.B16, V8.B16, r7.B16; \
	ROTR32_NEON(r2.S4, 7, V8); \
	VSUB V8.S4, r0.S4, r0.S4; \
	ROTR32_NEON(r3.S4, 7, V8); \
	VSUB V8.S4, r1.S4, r1.S4

// 逆 H_Mix（解密），旋转常数换 HM_R1..R9
#define INV_HMIX_NEON(r0,r1,r2,r3,r4,r5,r6,r7) \
	ROTL32_NEON(r2.S4, 27, V8); \
	VEOR r4.B16, V8.B16, r2.B16; \
	ROTL32_NEON(r3.S4, 27, V8); \
	VEOR r5.B16, V8.B16, r3.B16; \
	ROTR32_NEON(r6.S4, 13, V8); \
	VSUB V8.S4, r4.S4, r4.S4; \
	ROTR32_NEON(r7.S4, 13, V8); \
	VSUB V8.S4, r5.S4, r5.S4; \
	ROTL32_NEON(r6.S4, 21, V8); \
	VEOR r0.B16, V8.B16, r6.B16; \
	ROTL32_NEON(r7.S4, 21, V8); \
	VEOR r1.B16, V8.B16, r7.B16; \
	ROTR32_NEON(r2.S4, 7, V8); \
	VSUB V8.S4, r0.S4, r0.S4; \
	ROTR32_NEON(r3.S4, 7, V8); \
	VSUB V8.S4, r1.S4, r1.S4; \
	ROTR32_NEON(r4.S4, 25, V8); \
	VEOR V8.B16, r0.B16, r0.B16; \
	ROTR32_NEON(r5.S4, 25, V8); \
	VEOR V8.B16, r1.B16, r1.B16; \
	ROTL32_NEON(r2.S4, 17, V8); \
	VEOR r4.B16, V8.B16, r2.B16; \
	ROTL32_NEON(r3.S4, 17, V8); \
	VEOR r5.B16, V8.B16, r3.B16; \
	ROTR32_NEON(r6.S4, 11, V8); \
	VSUB V8.S4, r4.S4, r4.S4; \
	ROTR32_NEON(r7.S4, 11, V8); \
	VSUB V8.S4, r5.S4, r5.S4; \
	ROTL32_NEON(r6.S4, 9, V8); \
	VEOR r0.B16, V8.B16, r6.B16; \
	ROTL32_NEON(r7.S4, 9, V8); \
	VEOR r1.B16, V8.B16, r7.B16; \
	ROTR32_NEON(r2.S4, 3, V8); \
	VSUB V8.S4, r0.S4, r0.S4; \
	ROTR32_NEON(r3.S4, 3, V8); \
	VSUB V8.S4, r1.S4, r1.S4

// 4x4 转置：块序 V0-V7 ↔ 状态字序（zip 按 32 位元素两两交错 + 按 64 位元素组合）
// lo0..lo3 = 4 块的前 16B，hi0..hi3 = 后 16B；转置两次互为逆
#define TRANSPOSE4_NEON(lo0,lo1,lo2,lo3,hi0,hi1,hi2,hi3) \
	VZIP1 lo1.S4, lo0.S4, V8.S4; \
	VZIP2 lo1.S4, lo0.S4, V9.S4; \
	VZIP1 lo3.S4, lo2.S4, V10.S4; \
	VZIP2 lo3.S4, lo2.S4, V11.S4; \
	VZIP1 V10.D2, V8.D2, lo0.D2; \
	VZIP2 V10.D2, V8.D2, lo1.D2; \
	VZIP1 V11.D2, V9.D2, lo2.D2; \
	VZIP2 V11.D2, V9.D2, lo3.D2; \
	VZIP1 hi1.S4, hi0.S4, V8.S4; \
	VZIP2 hi1.S4, hi0.S4, V9.S4; \
	VZIP1 hi3.S4, hi2.S4, V10.S4; \
	VZIP2 hi3.S4, hi2.S4, V11.S4; \
	VZIP1 V10.D2, V8.D2, hi0.D2; \
	VZIP2 V10.D2, V8.D2, hi1.D2; \
	VZIP1 V11.D2, V9.D2, hi2.D2; \
	VZIP2 V11.D2, V9.D2, hi3.D2

// 密钥白化/AddRoundKey：R0=keys 基址，R10=ki（uint64 索引）
// VLD1R 不支持立即偏移，先把 4 个 uint64 的地址算到寄存器再逐个广播加载
#define ADDKEY8_NEON(r0,r1,r2,r3,r4,r5,r6,r7) \
	LSL $3, R10, R12; \
	ADD R12, R0, R13; \
	ADD $8, R13, R14; \
	ADD $16, R13, R15; \
	ADD $24, R13, R16; \
	VLD1R (R13), [V8.S4]; \
	VEOR V8.B16, r0.B16, r0.B16; \
	ADD $4, R13, R17; \
	VLD1R (R17), [V8.S4]; \
	VEOR V8.B16, r1.B16, r1.B16; \
	VLD1R (R14), [V8.S4]; \
	VEOR V8.B16, r2.B16, r2.B16; \
	ADD $4, R14, R17; \
	VLD1R (R17), [V8.S4]; \
	VEOR V8.B16, r3.B16, r3.B16; \
	VLD1R (R15), [V8.S4]; \
	VEOR V8.B16, r4.B16, r4.B16; \
	ADD $4, R15, R17; \
	VLD1R (R17), [V8.S4]; \
	VEOR V8.B16, r5.B16, r5.B16; \
	VLD1R (R16), [V8.S4]; \
	VEOR V8.B16, r6.B16, r6.B16; \
	ADD $4, R16, R17; \
	VLD1R (R17), [V8.S4]; \
	VEOR V8.B16, r7.B16, r7.B16

// asmEncryptBlocks4CTR NEON 一次加密 blocks 块（4 的整数倍）；参数 keys(0) rounds(8) counter(16) in(24) out(32) blocks(40)
// 通用寄存器：R0=keys R3=in R4=out R5=blocks R6=i R7=baseCtr R10=ki R11=ki_end
// 向量：V0-V7=状态字 V8/V9=旋转临时 V10=ShiftRows 临时 V12-V17=nonce 广播常驻
TEXT ·asmEncryptBlocks4CTR(SB), NOSPLIT, $0-48
	MOVD keys+0(FP), R0
	MOVD rounds+8(FP), R1
	MOVD counter+16(FP), R2
	MOVD in+24(FP), R3
	MOVD out+32(FP), R4
	MOVD blocks+40(FP), R5

	// ki_end = 4 + 4*rounds（AddRoundKey 结束偏移）
	LSL $2, R1, R11
	ADD $4, R11

	// baseCtr = counter 尾部 8 字节小端计数器
	MOVD 24(R2), R7

	// nonce 前 6 个字广播到 V12-V17 常驻（每批开始恢复到 V0-V5）
	VLD1R (R2), [V12.S4]
	ADD $4, R2, R9
	VLD1R (R9), [V13.S4]
	ADD $8, R2, R9
	VLD1R (R9), [V14.S4]
	ADD $12, R2, R9
	VLD1R (R9), [V15.S4]
	ADD $16, R2, R9
	VLD1R (R9), [V16.S4]
	ADD $20, R2, R9
	VLD1R (R9), [V17.S4]

	MOVD $0, R6                       // i = 0

loop:
	CMP R5, R6                        // i >= blocks?
	BGE done

	// 恢复本批 nonce 广播状态
	VMOV V12.B16, V0.B16
	VMOV V13.B16, V1.B16
	VMOV V14.B16, V2.B16
	VMOV V15.B16, V3.B16
	VMOV V16.B16, V4.B16
	VMOV V17.B16, V5.B16

	// 组装 V6=[c0lo,c1lo,c2lo,c3lo]，V7=[c0hi,c1hi,c2hi,c3hi]
	MOVD R7, R8
	ADD R6, R8, R8                    // c0 = baseCtr + i
	VMOV R8, V6.S[0]
	LSR $32, R8, R9
	VMOV R9, V7.S[0]
	ADD $1, R8, R8
	VMOV R8, V6.S[1]
	LSR $32, R8, R9
	VMOV R9, V7.S[1]
	ADD $1, R8, R8
	VMOV R8, V6.S[2]
	LSR $32, R8, R9
	VMOV R9, V7.S[2]
	ADD $1, R8, R8
	VMOV R8, V6.S[3]
	LSR $32, R8, R9
	VMOV R9, V7.S[3]

	// 输入白化：keys[0..3] 的 8 个 uint32 广播 XOR
	MOVD $0, R10
	ADDKEY8_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 16 轮：r = (ki-4)/4，偶轮 G_Mix，奇轮 H_Mix，每轮 ShiftRows + AddRoundKey
	MOVD $4, R10                      // ki = 4
round_loop:
	CMP R11, R10                      // ki >= ki_end?
	BGE round_done
	MOVD R10, R9
	SUB $4, R9, R9
	LSR $2, R9, R9                    // R9 = r
	AND $1, R9, R9
	CBNZ R9, use_hmix
	GMIX_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
	JMP after_mix
use_hmix:
	HMIX_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
after_mix:
	// ShiftRows：单个 8-循环置换，循环 (0 2 7 1 5 4 3 6)
	VMOV V0.B16, V10.B16
	VMOV V2.B16, V0.B16
	VMOV V7.B16, V2.B16
	VMOV V1.B16, V7.B16
	VMOV V5.B16, V1.B16
	VMOV V4.B16, V5.B16
	VMOV V3.B16, V4.B16
	VMOV V6.B16, V3.B16
	VMOV V10.B16, V6.B16
	// AddRoundKey：keys[ki..ki+3] 的 8 个 uint32 广播 XOR
	ADDKEY8_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
	ADD $4, R10
	JMP round_loop
round_done:
	// 输出白化（ki 已到 ki_end）
	ADDKEY8_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 4x4 转置：r0-r3 → 块0..3 前 16B，r4-r7 → 块0..3 后 16B
	TRANSPOSE4_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 与输入异或写出 4 块（每块 2 个 16B）
	VLD1.P 16(R3), [V8.B16]
	VEOR V0.B16, V8.B16, V8.B16
	VST1.P [V8.B16], 16(R4)
	VLD1.P 16(R3), [V8.B16]
	VEOR V4.B16, V8.B16, V8.B16
	VST1.P [V8.B16], 16(R4)
	VLD1.P 16(R3), [V8.B16]
	VEOR V1.B16, V8.B16, V8.B16
	VST1.P [V8.B16], 16(R4)
	VLD1.P 16(R3), [V8.B16]
	VEOR V5.B16, V8.B16, V8.B16
	VST1.P [V8.B16], 16(R4)
	VLD1.P 16(R3), [V8.B16]
	VEOR V2.B16, V8.B16, V8.B16
	VST1.P [V8.B16], 16(R4)
	VLD1.P 16(R3), [V8.B16]
	VEOR V6.B16, V8.B16, V8.B16
	VST1.P [V8.B16], 16(R4)
	VLD1.P 16(R3), [V8.B16]
	VEOR V3.B16, V8.B16, V8.B16
	VST1.P [V8.B16], 16(R4)
	VLD1.P 16(R3), [V8.B16]
	VEOR V7.B16, V8.B16, V8.B16
	VST1.P [V8.B16], 16(R4)

	ADD $4, R6
	JMP loop
done:
	RET

// asmEncryptBlocks4FromInput NEON 从输入加载 4 块批量加密（XTS 加密用）
// 参数：keys(0) rounds(8) in(16) out(24) blocks(32)，共 40 字节参数区
TEXT ·asmEncryptBlocks4FromInput(SB), NOSPLIT, $0-40
	MOVD keys+0(FP), R0
	MOVD rounds+8(FP), R1
	MOVD in+16(FP), R3
	MOVD out+24(FP), R4
	MOVD blocks+32(FP), R5

	LSL $2, R1, R11
	ADD $4, R11

	MOVD $0, R6
loop_enc_in:
	CMP R5, R6
	BGE done_enc_in

	// 加载 4 块：前 16B 到 V0-V3，后 16B 到 V4-V7（stride 32B，手动推进指针）
	ADD $16, R3, R17
	VLD1 (R3), [V0.B16]
	ADD $32, R3, R3
	VLD1 (R3), [V1.B16]
	ADD $32, R3, R3
	VLD1 (R3), [V2.B16]
	ADD $32, R3, R3
	VLD1 (R3), [V3.B16]
	ADD $32, R3, R3
	VLD1 (R17), [V4.B16]
	ADD $32, R17, R17
	VLD1 (R17), [V5.B16]
	ADD $32, R17, R17
	VLD1 (R17), [V6.B16]
	ADD $32, R17, R17
	VLD1 (R17), [V7.B16]
	ADD $32, R17, R17
	TRANSPOSE4_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 输入白化
	MOVD $0, R10
	ADDKEY8_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 16 轮正向
	MOVD $4, R10
round_enc_in:
	CMP R11, R10
	BGE round_done_enc_in
	MOVD R10, R9
	SUB $4, R9, R9
	LSR $2, R9, R9
	AND $1, R9, R9
	CBNZ R9, use_hmix_enc_in
	GMIX_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
	JMP after_mix_enc_in
use_hmix_enc_in:
	HMIX_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
after_mix_enc_in:
	// ShiftRows
	VMOV V0.B16, V10.B16
	VMOV V2.B16, V0.B16
	VMOV V7.B16, V2.B16
	VMOV V1.B16, V7.B16
	VMOV V5.B16, V1.B16
	VMOV V4.B16, V5.B16
	VMOV V3.B16, V4.B16
	VMOV V6.B16, V3.B16
	VMOV V10.B16, V6.B16
	ADDKEY8_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
	ADD $4, R10
	JMP round_enc_in
round_done_enc_in:
	// 输出白化（ki 已到 ki_end）
	ADDKEY8_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 转置回块序
	TRANSPOSE4_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 写出 4 块
	VST1.P [V0.B16], 16(R4)
	VST1.P [V4.B16], 16(R4)
	VST1.P [V1.B16], 16(R4)
	VST1.P [V5.B16], 16(R4)
	VST1.P [V2.B16], 16(R4)
	VST1.P [V6.B16], 16(R4)
	VST1.P [V3.B16], 16(R4)
	VST1.P [V7.B16], 16(R4)

	ADD $4, R6
	JMP loop_enc_in
done_enc_in:
	RET

// asmDecryptBlocks4FromInput NEON 从输入加载 4 块批量解密（CBC/XTS 解密用）
// 参数：keys(0) rounds(8) in(16) out(24) blocks(32)，共 40 字节参数区
TEXT ·asmDecryptBlocks4FromInput(SB), NOSPLIT, $0-40
	MOVD keys+0(FP), R0
	MOVD rounds+8(FP), R1
	MOVD in+16(FP), R3
	MOVD out+24(FP), R4
	MOVD blocks+32(FP), R5

	LSL $2, R1, R11
	ADD $4, R11

	MOVD $0, R6
loop_dec_in:
	CMP R5, R6
	BGE done_dec_in

	// 加载 4 块
	ADD $16, R3, R17
	VLD1 (R3), [V0.B16]
	ADD $32, R3, R3
	VLD1 (R3), [V1.B16]
	ADD $32, R3, R3
	VLD1 (R3), [V2.B16]
	ADD $32, R3, R3
	VLD1 (R3), [V3.B16]
	ADD $32, R3, R3
	VLD1 (R17), [V4.B16]
	ADD $32, R17, R17
	VLD1 (R17), [V5.B16]
	ADD $32, R17, R17
	VLD1 (R17), [V6.B16]
	ADD $32, R17, R17
	VLD1 (R17), [V7.B16]
	ADD $32, R17, R17
	TRANSPOSE4_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 解除输出白化（ki = ki_end）
	MOVD R11, R10
	ADDKEY8_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 倒序轮：r = rounds-1 .. 0，每轮 AddRoundKey → ShiftRows → 逆 Mix
	SUB $4, R10, R10                  // R10 = ki_end - 4
round_dec_in:
	// AddRoundKey（解密第一步，XOR 自逆）
	ADDKEY8_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
	// ShiftRows（置换，逆）：8-循环置换的逆
	VMOV V0.B16, V10.B16
	VMOV V6.B16, V0.B16
	VMOV V3.B16, V6.B16
	VMOV V4.B16, V3.B16
	VMOV V5.B16, V4.B16
	VMOV V1.B16, V5.B16
	VMOV V7.B16, V1.B16
	VMOV V2.B16, V7.B16
	VMOV V10.B16, V2.B16
	// 逆 Mix：r = ki/4 - 1，偶数 r 用逆 G，奇数用逆 H
	MOVD R10, R9
	SUB $4, R9, R9
	LSR $2, R9, R9
	AND $1, R9, R9
	CBNZ R9, use_inv_h
	INV_GMIX_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
	JMP after_inv
use_inv_h:
	INV_HMIX_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
after_inv:
	SUB $4, R10, R10
	MOVD $4, R9
	CMP R9, R10                       // ki >= 4?
	BGE round_dec_in

	// 解除输入白化
	MOVD $0, R10
	ADDKEY8_NEON(V0, V1, V2, V3, V4, V5, V6, V7)

	// 转置回块序并写出
	TRANSPOSE4_NEON(V0, V1, V2, V3, V4, V5, V6, V7)
	VST1.P [V0.B16], 16(R4)
	VST1.P [V4.B16], 16(R4)
	VST1.P [V1.B16], 16(R4)
	VST1.P [V5.B16], 16(R4)
	VST1.P [V2.B16], 16(R4)
	VST1.P [V6.B16], 16(R4)
	VST1.P [V3.B16], 16(R4)
	VST1.P [V7.B16], 16(R4)

	ADD $4, R6
	JMP loop_dec_in
done_dec_in:
	RET
