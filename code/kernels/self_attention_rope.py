import triton
import triton.language as tl


@triton.jit
def self_attn_fwd(
    Q, K, V, O,
    Cos, Sin,
    stride_q_b, stride_q_h, stride_q_n, stride_q_d,
    stride_k_b, stride_k_h, stride_k_n, stride_k_d,
    stride_v_b, stride_v_h, stride_v_n, stride_v_d,
    stride_o_b, stride_o_h, stride_o_n, stride_o_d,
    stride_cos_n, stride_cos_d,
    stride_sin_n, stride_sin_d,
    scale,
    B, H, N, D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Q/K/V/O: [B, H, N, D]; Cos/Sin: [N, D], with identical halves.
    # Launch grid: (triton.cdiv(N, BLOCK_Q), B * H).
    tl.static_assert(D == BLOCK_D)
    tl.static_assert(D % 2 == 0)
    HALF: tl.constexpr = BLOCK_D // 2

    # Query tile and split-half RoPE
    block_row = tl.program_id(0)
    batch_head_idx = tl.program_id(1)
    batch_idx = batch_head_idx // H
    head_idx = batch_head_idx % H
    q_offset = batch_idx * stride_q_b + head_idx * stride_q_h
    k_offset = batch_idx * stride_k_b + head_idx * stride_k_h
    v_offset = batch_idx * stride_v_b + head_idx * stride_v_h
    o_offset = batch_idx * stride_o_b + head_idx * stride_o_h

    q1_ptr = tl.make_block_ptr(
        base=Q + q_offset, shape=(N, D), strides=(stride_q_n, stride_q_d),
        offsets=(block_row * BLOCK_Q, 0), block_shape=(BLOCK_Q, HALF), order=(1, 0))
    q2_ptr = tl.make_block_ptr(
        base=Q + q_offset, shape=(N, D), strides=(stride_q_n, stride_q_d),
        offsets=(block_row * BLOCK_Q, HALF), block_shape=(BLOCK_Q, HALF), order=(1, 0))
    cosq_ptr = tl.make_block_ptr(
        base=Cos, shape=(N, D), strides=(stride_cos_n, stride_cos_d),
        offsets=(block_row * BLOCK_Q, 0), block_shape=(BLOCK_Q, HALF), order=(1, 0))
    sinq_ptr = tl.make_block_ptr(
        base=Sin, shape=(N, D), strides=(stride_sin_n, stride_sin_d),
        offsets=(block_row * BLOCK_Q, 0), block_shape=(BLOCK_Q, HALF), order=(1, 0))
    q1 = tl.load(q1_ptr, boundary_check=(0, 1), padding_option="zero")
    q2 = tl.load(q2_ptr, boundary_check=(0, 1), padding_option="zero")
    cos_q = tl.load(cosq_ptr, boundary_check=(0, 1), padding_option="zero")
    sin_q = tl.load(sinq_ptr, boundary_check=(0, 1), padding_option="zero")
    q_rot1 = (q1 * cos_q - q2 * sin_q).to(q1.dtype)
    q_rot2 = (q2 * cos_q + q1 * sin_q).to(q1.dtype)

    # Persistent state and key/value windows
    mi = tl.full([BLOCK_Q], float("-inf"), tl.float32)
    li = tl.zeros([BLOCK_Q], dtype=tl.float32)
    o_acc = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)
    q_idx = block_row * BLOCK_Q + tl.arange(0, BLOCK_Q)
    qk_scale = scale * 1.44269504089

    k1_ptr = tl.make_block_ptr(
        base=K + k_offset, shape=(N, D), strides=(stride_k_n, stride_k_d),
        offsets=(0, 0), block_shape=(BLOCK_KV, HALF), order=(1, 0))
    k2_ptr = tl.make_block_ptr(
        base=K + k_offset, shape=(N, D), strides=(stride_k_n, stride_k_d),
        offsets=(0, HALF), block_shape=(BLOCK_KV, HALF), order=(1, 0))
    v_block_ptr = tl.make_block_ptr(
        base=V + v_offset, shape=(N, D), strides=(stride_v_n, stride_v_d),
        offsets=(0, 0), block_shape=(BLOCK_KV, BLOCK_D), order=(1, 0))
    cosk_ptr = tl.make_block_ptr(
        base=Cos, shape=(N, D), strides=(stride_cos_n, stride_cos_d),
        offsets=(0, 0), block_shape=(BLOCK_KV, HALF), order=(1, 0))
    sink_ptr = tl.make_block_ptr(
        base=Sin, shape=(N, D), strides=(stride_sin_n, stride_sin_d),
        offsets=(0, 0), block_shape=(BLOCK_KV, HALF), order=(1, 0))
    kv_end = tl.minimum((block_row + 1) * BLOCK_Q, N)

    # Key rotation, score tiles, and causal visibility
    for start_kv in range(0, kv_end, BLOCK_KV):
        k1 = tl.load(k1_ptr, boundary_check=(0, 1), padding_option="zero")
        k2 = tl.load(k2_ptr, boundary_check=(0, 1), padding_option="zero")
        v_ptr = tl.load(v_block_ptr, boundary_check=(0, 1), padding_option="zero")
        cos_k = tl.load(cosk_ptr, boundary_check=(0, 1), padding_option="zero")
        sin_k = tl.load(sink_ptr, boundary_check=(0, 1), padding_option="zero")
        k_idx = start_kv + tl.arange(0, BLOCK_KV)
        k_rot1 = (k1 * cos_k - k2 * sin_k).to(k1.dtype)
        k_rot2 = (k2 * cos_k + k1 * sin_k).to(k1.dtype)
        qk = tl.dot(q_rot1, tl.trans(k_rot1)) + tl.dot(q_rot2, tl.trans(k_rot2))
        qk = qk * qk_scale
        visible = (q_idx[:, None] >= k_idx[None, :]) & (k_idx[None, :] < N)
        qk = tl.where(visible, qk, float("-inf"))

        # Online Softmax and value accumulation
        new_mi = tl.maximum(mi, tl.max(qk, axis=1))
        alpha = tl.math.exp2(mi - new_mi)
        p = tl.math.exp2(qk - new_mi[:, None])
        o_acc = o_acc * alpha[:, None] + tl.dot(p.to(v_ptr.dtype), v_ptr)
        mi = new_mi
        li = li * alpha + tl.sum(p, axis=1)

        k1_ptr = tl.advance(k1_ptr, (BLOCK_KV, 0))
        k2_ptr = tl.advance(k2_ptr, (BLOCK_KV, 0))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_KV, 0))
        cosk_ptr = tl.advance(cosk_ptr, (BLOCK_KV, 0))
        sink_ptr = tl.advance(sink_ptr, (BLOCK_KV, 0))

    o_acc = o_acc / li[:, None]
    o_block_ptr = tl.make_block_ptr(
        base=O + o_offset, shape=(N, D), strides=(stride_o_n, stride_o_d),
        offsets=(block_row * BLOCK_Q, 0), block_shape=(BLOCK_Q, BLOCK_D), order=(1, 0))
    tl.store(o_block_ptr, o_acc.to(O.dtype.element_ty), boundary_check=(0, 1))
