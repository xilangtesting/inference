#include io
#include arr
#include str
#include map
#include mem
#include bytes
#include math
#include simd
#include thread
#include rand
#include res
#include err
#include os
#include gfx
#include time
#include bit

shader f gpu_embed(int32 i, array<dec32> token_emb) {
    int32 token = param(0).x as int32;
    int32 dim = param(0).y as int32;
    return token_emb[token * dim + i];
}

shader f gpu_embed_q8(int32 i, array<uint32> wq, array<dec32> ws, array<int32> st) {
    int32 token = st[0];
    int32 n_words = param(0).y as int32;
    int32 n_blocks = param(0).z as int32;
    uint32 packed = wq[token * n_words + i / 4];
    uint32 sh = ((i % 4) * 8) as uint32;
    dec32 q = (((bit::shr(packed, sh) & (255 as uint32)) as int32) - 128) as dec32;
    return q * ws[token * n_blocks + i / 64];
}

shader f gpu_wg_rmsnorm(int32 i, array<dec32> x, array<dec32> weight) {
    int32 dim = param(0).x as int32;
    int32 layer = param(0).y as int32;
    dec32 eps = param(0).z;
    int32 lid = local_id();
    dec32 ss = 0.0;
    int32 j = lid;
    while (j < dim) {
        dec32 v = x[j];
        ss = ss + v * v;
        j = j + 64;
    }
    dec32 total_ss = wg_sum(ss);
    dec32 inv = 1.0 / sqrt(total_ss / (dim as dec32) + eps);
    return x[i] * weight[layer * dim + i] * inv;
}

shader f gpu_rmsnorm(int32 i, array<dec32> x, array<dec32> weight) {
    int32 dim = param(0).x as int32;
    int32 layer = param(0).y as int32;
    dec32 eps = param(0).z;
    dec32 ss = 0.0;
    for (int32 j = 0; j < dim; j = j + 1) {
        dec32 v = x[j];
        ss = ss + v * v;
    }
    dec32 inv = 1.0 / sqrt(ss / (dim as dec32) + eps);
    return x[i] * weight[layer * dim + i] * inv;
}

shader f wg_sum(dec32 v) {
    dec32 s = subgroup_add(v);
    int32 sg = subgroup_size();
    if (sg >= 64) { return s; }
    int32 lid = local_id();
    if (lid % sg == 0) { shared_set(lid / sg, s); }
    barrier();
    dec32 acc = 0.0;
    int32 n_sg = 64 / sg;
    for (int32 k = 0; k < n_sg; k = k + 1) { acc = acc + shared_get(k); }
    barrier();
    return acc;
}

shader f wg_max(dec32 v) {
    dec32 s = subgroup_max(v);
    int32 sg = subgroup_size();
    if (sg >= 64) { return s; }
    int32 lid = local_id();
    if (lid % sg == 0) { shared_set(lid / sg, s); }
    barrier();
    dec32 acc = shared_get(0);
    int32 n_sg = 64 / sg;
    for (int32 k = 1; k < n_sg; k = k + 1) { acc = max(acc, shared_get(k)); }
    barrier();
    return acc;
}

shader f gpu_wg_q8_matvec(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x) {
    int32 n_words = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 sum = 0.0;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 packed = wq[qbase + wi];
        int32 j = wi * 4;
        dec32 a0 = (((packed & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a1 = (((bit::shr(packed, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a2 = (((bit::shr(packed, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a3 = (((bit::shr(packed, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 sc = ws[sbase + wi / 16];
        sum = sum + (a0 * x[j] + a1 * x[j + 1] + a2 * x[j + 2] + a3 * x[j + 3]) * sc;
        wi = wi + 64;
    }
    return wg_sum(sum);
}

shader f gpu_wg_q8_matvec_add(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x, array<dec32> res) {
    int32 n_words = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 sum = 0.0;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 packed = wq[qbase + wi];
        int32 j = wi * 4;
        dec32 a0 = (((packed & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a1 = (((bit::shr(packed, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a2 = (((bit::shr(packed, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a3 = (((bit::shr(packed, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 sc = ws[sbase + wi / 16];
        sum = sum + (a0 * x[j] + a1 * x[j + 1] + a2 * x[j + 2] + a3 * x[j + 3]) * sc;
        wi = wi + 64;
    }
    dec32 total = wg_sum(sum);
    return total + res[row];
}

shader f gpu_wg_q8_swiglu(int32 row, array<uint32> w1q, array<dec32> w1s, array<uint32> w3q, array<dec32> w3s, array<dec32> x) {
    int32 n_words = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 g = 0.0;
    dec32 u = 0.0;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 p1 = w1q[qbase + wi];
        uint32 p3 = w3q[qbase + wi];
        int32 j = wi * 4;
        dec32 x0 = x[j];
        dec32 x1 = x[j + 1];
        dec32 x2 = x[j + 2];
        dec32 x3 = x[j + 3];
        int32 sidx = sbase + wi / 16;
        dec32 dg = ((((p1 & (255 as uint32)) as int32) - 128) as dec32) * x0
            + ((((bit::shr(p1, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x1
            + ((((bit::shr(p1, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x2
            + ((((bit::shr(p1, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x3;
        dec32 du = ((((p3 & (255 as uint32)) as int32) - 128) as dec32) * x0
            + ((((bit::shr(p3, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x1
            + ((((bit::shr(p3, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x2
            + ((((bit::shr(p3, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x3;
        g = g + dg * w1s[sidx];
        u = u + du * w3s[sidx];
        wi = wi + 64;
    }
    dec32 gsum = wg_sum(g);
    dec32 usum = wg_sum(u);
    dec32 silu = gsum / (1.0 + exp(-gsum));
    return silu * usum;
}

shader f gpu_q8_matvec_t(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x) {
    int32 rows = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    dec32 sum = 0.0;
    for (int32 b = 0; b < n_blocks; b = b + 1) {
        dec32 bsum = 0.0;
        int32 b16 = b * 16;
        int32 b64 = b * 64;
        for (int32 k = 0; k < 16; k = k + 1) {
            uint32 packed = wq[(b16 + k) * rows + row];
            int32 j = b64 + k * 4;
            dec32 w0 = (((packed & (255 as uint32)) as int32) - 128) as dec32;
            dec32 w1 = (((bit::shr(packed, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
            dec32 w2 = (((bit::shr(packed, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
            dec32 w3 = (((bit::shr(packed, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
            bsum = bsum + w0 * x[j] + w1 * x[j + 1] + w2 * x[j + 2] + w3 * x[j + 3];
        }
        sum = sum + bsum * ws[b * rows + row];
    }
    return sum;
}

shader f gpu_q8_matvec_add_t(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x, array<dec32> res) {
    int32 rows = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    dec32 sum = res[row];
    for (int32 b = 0; b < n_blocks; b = b + 1) {
        dec32 bsum = 0.0;
        int32 b16 = b * 16;
        int32 b64 = b * 64;
        for (int32 k = 0; k < 16; k = k + 1) {
            uint32 packed = wq[(b16 + k) * rows + row];
            int32 j = b64 + k * 4;
            dec32 w0 = (((packed & (255 as uint32)) as int32) - 128) as dec32;
            dec32 w1 = (((bit::shr(packed, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
            dec32 w2 = (((bit::shr(packed, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
            dec32 w3 = (((bit::shr(packed, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
            bsum = bsum + w0 * x[j] + w1 * x[j + 1] + w2 * x[j + 2] + w3 * x[j + 3];
        }
        sum = sum + bsum * ws[b * rows + row];
    }
    return sum;
}

shader f gpu_q8_swiglu_t(int32 row, array<uint32> w1q, array<dec32> w1s, array<uint32> w3q, array<dec32> w3s, array<dec32> x) {
    int32 rows = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    dec32 g = 0.0;
    dec32 u = 0.0;
    for (int32 b = 0; b < n_blocks; b = b + 1) {
        dec32 bg = 0.0;
        dec32 bu = 0.0;
        int32 b16 = b * 16;
        int32 b64 = b * 64;
        for (int32 k = 0; k < 16; k = k + 1) {
            int32 idx = (b16 + k) * rows + row;
            uint32 p1 = w1q[idx];
            uint32 p3 = w3q[idx];
            int32 j = b64 + k * 4;
            dec32 x0 = x[j];
            dec32 x1 = x[j + 1];
            dec32 x2 = x[j + 2];
            dec32 x3 = x[j + 3];
            bg = bg + ((((p1 & (255 as uint32)) as int32) - 128) as dec32) * x0
                + ((((bit::shr(p1, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x1
                + ((((bit::shr(p1, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x2
                + ((((bit::shr(p1, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x3;
            bu = bu + ((((p3 & (255 as uint32)) as int32) - 128) as dec32) * x0
                + ((((bit::shr(p3, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x1
                + ((((bit::shr(p3, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x2
                + ((((bit::shr(p3, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32) * x3;
        }
        int32 sidx = b * rows + row;
        g = g + bg * w1s[sidx];
        u = u + bu * w3s[sidx];
    }
    dec32 silu = g / (1.0 + exp(-g));
    return silu * u;
}

shader f gpu_q8_matvec_splitk_t(int32 tid, array<uint32> wq, array<dec32> ws, array<dec32> x) {
    int32 rows = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 splits = param(0).z as int32;
    int32 s = tid / rows;
    int32 row = tid % rows;
    int32 b_chunk = (n_blocks + splits - 1) / splits;
    int32 b0 = s * b_chunk;
    int32 b1 = b0 + b_chunk;
    if (b1 > n_blocks) { b1 = n_blocks; }
    dec32 sum = 0.0;
    for (int32 b = b0; b < b1; b = b + 1) {
        dec32 bsum = 0.0;
        int32 b16 = b * 16;
        int32 b64 = b * 64;
        for (int32 k = 0; k < 16; k = k + 1) {
            uint32 packed = wq[(b16 + k) * rows + row];
            int32 j = b64 + k * 4;
            dec32 w0 = (((packed & (255 as uint32)) as int32) - 128) as dec32;
            dec32 w1 = (((bit::shr(packed, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
            dec32 w2 = (((bit::shr(packed, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
            dec32 w3 = (((bit::shr(packed, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
            bsum = bsum + w0 * x[j] + w1 * x[j + 1] + w2 * x[j + 2] + w3 * x[j + 3];
        }
        sum = sum + bsum * ws[b * rows + row];
    }
    return sum;
}

shader f gpu_splitk_reduce_rope(int32 i, array<dec32> partial, array<dec32> rope_cos, array<dec32> rope_sin) {
    int32 dim = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 head_size = param(0).z as int32;
    int32 pos = param(0).w as int32;
    int32 splits = param(1).x as int32;
    int32 rows = dim + 2 * kv_dim;

    if (i >= dim + kv_dim) {
        dec32 vsum = 0.0;
        for (int32 s = 0; s < splits; s = s + 1) { vsum = vsum + partial[s * rows + i]; }
        return vsum;
    }

    int32 local_i = i;
    if (i >= dim) { local_i = i - dim; }
    int32 lane = local_i % head_size;
    int32 half = head_size / 2;
    int32 hbase = i - lane;
    int32 partner = hbase + lane + half;
    int32 rk = lane;
    if (lane >= half) {
        partner = hbase + lane - half;
        rk = lane - half;
    }

    dec32 x_self = 0.0;
    dec32 x_part = 0.0;
    for (int32 s = 0; s < splits; s = s + 1) {
        int32 sbase = s * rows;
        x_self = x_self + partial[sbase + i];
        x_part = x_part + partial[sbase + partner];
    }

    dec32 c = rope_cos[pos * half + rk];
    dec32 sn = rope_sin[pos * half + rk];
    if (lane < half) {
        return x_self * c - x_part * sn;
    } else {
        return x_self * c + x_part * sn;
    }
}

shader f gpu_splitk_reduce_add(int32 row, array<dec32> partial, array<dec32> res) {
    int32 rows = param(0).x as int32;
    int32 splits = param(0).y as int32;
    dec32 sum = res[row];
    for (int32 s = 0; s < splits; s = s + 1) {
        sum = sum + partial[s * rows + row];
    }
    return sum;
}

shader f gpu_splitk_swiglu(int32 row, array<dec32> pg, array<dec32> pu) {
    int32 rows = param(0).x as int32;
    int32 splits = param(0).y as int32;
    dec32 g = 0.0;
    dec32 u = 0.0;
    for (int32 s = 0; s < splits; s = s + 1) {
        int32 idx = s * rows + row;
        g = g + pg[idx];
        u = u + pu[idx];
    }
    dec32 silu = g / (1.0 + exp(-g));
    return silu * u;
}

shader f gpu_qknorm_rope_qkv(int32 i, array<dec32> qkv, array<dec32> q_norm, array<dec32> k_norm, array<dec32> rope_cos, array<dec32> rope_sin, array<int32> st) {
    int32 dim = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 head_size = param(0).z as int32;
    int32 pos = st[1];
    int32 ai = param(1).x as int32;
    dec32 eps = param(1).y;

    if (i >= dim + kv_dim) {
        return qkv[i];
    }
    bool is_q = (i < dim);
    int32 local_i = i;
    if (!is_q) { local_i = i - dim; }
    int32 lane = local_i % head_size;
    int32 half = head_size / 2;
    int32 hbase = i - lane;

    dec32 ss = 0.0;
    for (int32 k = 0; k < head_size; k = k + 1) {
        dec32 v = qkv[hbase + k];
        ss = ss + v * v;
    }
    dec32 inv = 1.0 / sqrt(ss / (head_size as dec32) + eps);
    int32 nbase = ai * head_size;

    if (lane < half) {
        dec32 x0 = qkv[hbase + lane] * inv;
        dec32 x1 = qkv[hbase + lane + half] * inv;
        if (is_q) {
            x0 = x0 * q_norm[nbase + lane];
            x1 = x1 * q_norm[nbase + lane + half];
        } else {
            x0 = x0 * k_norm[nbase + lane];
            x1 = x1 * k_norm[nbase + lane + half];
        }
        dec32 c = rope_cos[pos * half + lane];
        dec32 s = rope_sin[pos * half + lane];
        return x0 * c - x1 * s;
    } else {
        int32 k = lane - half;
        dec32 x0 = qkv[hbase + k] * inv;
        dec32 x1 = qkv[hbase + lane] * inv;
        if (is_q) {
            x0 = x0 * q_norm[nbase + k];
            x1 = x1 * q_norm[nbase + lane];
        } else {
            x0 = x0 * k_norm[nbase + k];
            x1 = x1 * k_norm[nbase + lane];
        }
        dec32 c = rope_cos[pos * half + k];
        dec32 s = rope_sin[pos * half + k];
        return x1 * c + x0 * s;
    }
}

shader f gpu_conv_step(int32 i, array<dec32> bcx, array<dec32> conv_w, array<dec32> s0, array<dec32> s1, array<int32> st) {
    int32 dim = param(0).x as int32;
    int32 ci = param(0).y as int32;
    int32 pos = st[1];
    dec32 bx = bcx[i] * bcx[2 * dim + i];
    dec32 h0 = 0.0;
    dec32 h1 = 0.0;
    if (pos >= 2) { h0 = s0[i]; }
    if (pos >= 1) { h1 = s1[i]; }
    int32 wbase = (ci * dim + i) * 3;
    dec32 cv = conv_w[wbase] * h0 + conv_w[wbase + 1] * h1 + conv_w[wbase + 2] * bx;
    return bcx[dim + i] * cv;
}

shader f gpu_conv_bx(int32 i, array<dec32> bcx) {
    int32 dim = param(0).x as int32;
    return bcx[i] * bcx[2 * dim + i];
}

shader f gpu_wg_q8_matmat(int32 g, array<uint32> wq, array<dec32> ws, array<dec32> x) {
    int32 n_words = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 rows = param(0).z as int32;
    int32 nt = param(0).w as int32;
    int32 row = g / 8;
    int32 t0 = (g % 8) * 8;
    if (t0 >= nt) { return 0.0; }
    int32 cols = n_words * 4;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 s0 = 0.0;
    int32 o0 = (t0 + 0) * cols;
    dec32 s1 = 0.0;
    int32 o1 = (t0 + 1) * cols;
    dec32 s2 = 0.0;
    int32 o2 = (t0 + 2) * cols;
    dec32 s3 = 0.0;
    int32 o3 = (t0 + 3) * cols;
    dec32 s4 = 0.0;
    int32 o4 = (t0 + 4) * cols;
    dec32 s5 = 0.0;
    int32 o5 = (t0 + 5) * cols;
    dec32 s6 = 0.0;
    int32 o6 = (t0 + 6) * cols;
    dec32 s7 = 0.0;
    int32 o7 = (t0 + 7) * cols;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 packed = wq[qbase + wi];
        int32 j = wi * 4;
        dec32 a0 = (((packed & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a1 = (((bit::shr(packed, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a2 = (((bit::shr(packed, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a3 = (((bit::shr(packed, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 sc = ws[sbase + wi / 16];
        s0 = s0 + (a0 * x[o0 + j] + a1 * x[o0 + j + 1] + a2 * x[o0 + j + 2] + a3 * x[o0 + j + 3]) * sc;
        s1 = s1 + (a0 * x[o1 + j] + a1 * x[o1 + j + 1] + a2 * x[o1 + j + 2] + a3 * x[o1 + j + 3]) * sc;
        s2 = s2 + (a0 * x[o2 + j] + a1 * x[o2 + j + 1] + a2 * x[o2 + j + 2] + a3 * x[o2 + j + 3]) * sc;
        s3 = s3 + (a0 * x[o3 + j] + a1 * x[o3 + j + 1] + a2 * x[o3 + j + 2] + a3 * x[o3 + j + 3]) * sc;
        s4 = s4 + (a0 * x[o4 + j] + a1 * x[o4 + j + 1] + a2 * x[o4 + j + 2] + a3 * x[o4 + j + 3]) * sc;
        s5 = s5 + (a0 * x[o5 + j] + a1 * x[o5 + j + 1] + a2 * x[o5 + j + 2] + a3 * x[o5 + j + 3]) * sc;
        s6 = s6 + (a0 * x[o6 + j] + a1 * x[o6 + j + 1] + a2 * x[o6 + j + 2] + a3 * x[o6 + j + 3]) * sc;
        s7 = s7 + (a0 * x[o7 + j] + a1 * x[o7 + j + 1] + a2 * x[o7 + j + 2] + a3 * x[o7 + j + 3]) * sc;
        wi = wi + 64;
    }
    dec32 r0 = wg_sum(s0);
    dec32 r1 = wg_sum(s1);
    dec32 r2 = wg_sum(s2);
    dec32 r3 = wg_sum(s3);
    dec32 r4 = wg_sum(s4);
    dec32 r5 = wg_sum(s5);
    dec32 r6 = wg_sum(s6);
    dec32 r7 = wg_sum(s7);
    if (lid == 0) {
        out_at((t0 + 0) * rows + row, r0);
        if (t0 + 1 < nt) { out_at((t0 + 1) * rows + row, r1); }
        if (t0 + 2 < nt) { out_at((t0 + 2) * rows + row, r2); }
        if (t0 + 3 < nt) { out_at((t0 + 3) * rows + row, r3); }
        if (t0 + 4 < nt) { out_at((t0 + 4) * rows + row, r4); }
        if (t0 + 5 < nt) { out_at((t0 + 5) * rows + row, r5); }
        if (t0 + 6 < nt) { out_at((t0 + 6) * rows + row, r6); }
        if (t0 + 7 < nt) { out_at((t0 + 7) * rows + row, r7); }
    }
    return 0.0;
}

shader f gpu_wg_q8_matmat_add(int32 g, array<uint32> wq, array<dec32> ws, array<dec32> x, array<dec32> res) {
    int32 n_words = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 rows = param(0).z as int32;
    int32 nt = param(0).w as int32;
    int32 row = g / 8;
    int32 t0 = (g % 8) * 8;
    if (t0 >= nt) { return 0.0; }
    int32 cols = n_words * 4;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 s0 = 0.0;
    int32 o0 = (t0 + 0) * cols;
    dec32 s1 = 0.0;
    int32 o1 = (t0 + 1) * cols;
    dec32 s2 = 0.0;
    int32 o2 = (t0 + 2) * cols;
    dec32 s3 = 0.0;
    int32 o3 = (t0 + 3) * cols;
    dec32 s4 = 0.0;
    int32 o4 = (t0 + 4) * cols;
    dec32 s5 = 0.0;
    int32 o5 = (t0 + 5) * cols;
    dec32 s6 = 0.0;
    int32 o6 = (t0 + 6) * cols;
    dec32 s7 = 0.0;
    int32 o7 = (t0 + 7) * cols;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 packed = wq[qbase + wi];
        int32 j = wi * 4;
        dec32 a0 = (((packed & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a1 = (((bit::shr(packed, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a2 = (((bit::shr(packed, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a3 = (((bit::shr(packed, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 sc = ws[sbase + wi / 16];
        s0 = s0 + (a0 * x[o0 + j] + a1 * x[o0 + j + 1] + a2 * x[o0 + j + 2] + a3 * x[o0 + j + 3]) * sc;
        s1 = s1 + (a0 * x[o1 + j] + a1 * x[o1 + j + 1] + a2 * x[o1 + j + 2] + a3 * x[o1 + j + 3]) * sc;
        s2 = s2 + (a0 * x[o2 + j] + a1 * x[o2 + j + 1] + a2 * x[o2 + j + 2] + a3 * x[o2 + j + 3]) * sc;
        s3 = s3 + (a0 * x[o3 + j] + a1 * x[o3 + j + 1] + a2 * x[o3 + j + 2] + a3 * x[o3 + j + 3]) * sc;
        s4 = s4 + (a0 * x[o4 + j] + a1 * x[o4 + j + 1] + a2 * x[o4 + j + 2] + a3 * x[o4 + j + 3]) * sc;
        s5 = s5 + (a0 * x[o5 + j] + a1 * x[o5 + j + 1] + a2 * x[o5 + j + 2] + a3 * x[o5 + j + 3]) * sc;
        s6 = s6 + (a0 * x[o6 + j] + a1 * x[o6 + j + 1] + a2 * x[o6 + j + 2] + a3 * x[o6 + j + 3]) * sc;
        s7 = s7 + (a0 * x[o7 + j] + a1 * x[o7 + j + 1] + a2 * x[o7 + j + 2] + a3 * x[o7 + j + 3]) * sc;
        wi = wi + 64;
    }
    dec32 r0 = wg_sum(s0);
    dec32 r1 = wg_sum(s1);
    dec32 r2 = wg_sum(s2);
    dec32 r3 = wg_sum(s3);
    dec32 r4 = wg_sum(s4);
    dec32 r5 = wg_sum(s5);
    dec32 r6 = wg_sum(s6);
    dec32 r7 = wg_sum(s7);
    if (lid == 0) {
        out_at((t0 + 0) * rows + row, r0 + res[(t0 + 0) * rows + row]);
        if (t0 + 1 < nt) { out_at((t0 + 1) * rows + row, r1 + res[(t0 + 1) * rows + row]); }
        if (t0 + 2 < nt) { out_at((t0 + 2) * rows + row, r2 + res[(t0 + 2) * rows + row]); }
        if (t0 + 3 < nt) { out_at((t0 + 3) * rows + row, r3 + res[(t0 + 3) * rows + row]); }
        if (t0 + 4 < nt) { out_at((t0 + 4) * rows + row, r4 + res[(t0 + 4) * rows + row]); }
        if (t0 + 5 < nt) { out_at((t0 + 5) * rows + row, r5 + res[(t0 + 5) * rows + row]); }
        if (t0 + 6 < nt) { out_at((t0 + 6) * rows + row, r6 + res[(t0 + 6) * rows + row]); }
        if (t0 + 7 < nt) { out_at((t0 + 7) * rows + row, r7 + res[(t0 + 7) * rows + row]); }
    }
    return 0.0;
}

shader f gpu_wg_q8_swiglu_mm(int32 g, array<uint32> w1q, array<dec32> w1s, array<uint32> w3q, array<dec32> w3s, array<dec32> x) {
    int32 n_words = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 rows = param(0).z as int32;
    int32 nt = param(0).w as int32;
    int32 row = g / 8;
    int32 t0 = (g % 8) * 8;
    if (t0 >= nt) { return 0.0; }
    int32 cols = n_words * 4;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 g0 = 0.0;
    dec32 u0 = 0.0;
    int32 o0 = (t0 + 0) * cols;
    dec32 g1 = 0.0;
    dec32 u1 = 0.0;
    int32 o1 = (t0 + 1) * cols;
    dec32 g2 = 0.0;
    dec32 u2 = 0.0;
    int32 o2 = (t0 + 2) * cols;
    dec32 g3 = 0.0;
    dec32 u3 = 0.0;
    int32 o3 = (t0 + 3) * cols;
    dec32 g4 = 0.0;
    dec32 u4 = 0.0;
    int32 o4 = (t0 + 4) * cols;
    dec32 g5 = 0.0;
    dec32 u5 = 0.0;
    int32 o5 = (t0 + 5) * cols;
    dec32 g6 = 0.0;
    dec32 u6 = 0.0;
    int32 o6 = (t0 + 6) * cols;
    dec32 g7 = 0.0;
    dec32 u7 = 0.0;
    int32 o7 = (t0 + 7) * cols;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 p1 = w1q[qbase + wi];
        uint32 p3 = w3q[qbase + wi];
        int32 j = wi * 4;
        int32 sidx = sbase + wi / 16;
        dec32 b0 = (((p1 & (255 as uint32)) as int32) - 128) as dec32;
        dec32 b1 = (((bit::shr(p1, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 b2 = (((bit::shr(p1, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 b3 = (((bit::shr(p1, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 c0 = (((p3 & (255 as uint32)) as int32) - 128) as dec32;
        dec32 c1 = (((bit::shr(p3, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 c2 = (((bit::shr(p3, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 c3 = (((bit::shr(p3, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 sg = w1s[sidx];
        dec32 su = w3s[sidx];
        g0 = g0 + (b0 * x[o0 + j] + b1 * x[o0 + j + 1] + b2 * x[o0 + j + 2] + b3 * x[o0 + j + 3]) * sg;
        u0 = u0 + (c0 * x[o0 + j] + c1 * x[o0 + j + 1] + c2 * x[o0 + j + 2] + c3 * x[o0 + j + 3]) * su;
        g1 = g1 + (b0 * x[o1 + j] + b1 * x[o1 + j + 1] + b2 * x[o1 + j + 2] + b3 * x[o1 + j + 3]) * sg;
        u1 = u1 + (c0 * x[o1 + j] + c1 * x[o1 + j + 1] + c2 * x[o1 + j + 2] + c3 * x[o1 + j + 3]) * su;
        g2 = g2 + (b0 * x[o2 + j] + b1 * x[o2 + j + 1] + b2 * x[o2 + j + 2] + b3 * x[o2 + j + 3]) * sg;
        u2 = u2 + (c0 * x[o2 + j] + c1 * x[o2 + j + 1] + c2 * x[o2 + j + 2] + c3 * x[o2 + j + 3]) * su;
        g3 = g3 + (b0 * x[o3 + j] + b1 * x[o3 + j + 1] + b2 * x[o3 + j + 2] + b3 * x[o3 + j + 3]) * sg;
        u3 = u3 + (c0 * x[o3 + j] + c1 * x[o3 + j + 1] + c2 * x[o3 + j + 2] + c3 * x[o3 + j + 3]) * su;
        g4 = g4 + (b0 * x[o4 + j] + b1 * x[o4 + j + 1] + b2 * x[o4 + j + 2] + b3 * x[o4 + j + 3]) * sg;
        u4 = u4 + (c0 * x[o4 + j] + c1 * x[o4 + j + 1] + c2 * x[o4 + j + 2] + c3 * x[o4 + j + 3]) * su;
        g5 = g5 + (b0 * x[o5 + j] + b1 * x[o5 + j + 1] + b2 * x[o5 + j + 2] + b3 * x[o5 + j + 3]) * sg;
        u5 = u5 + (c0 * x[o5 + j] + c1 * x[o5 + j + 1] + c2 * x[o5 + j + 2] + c3 * x[o5 + j + 3]) * su;
        g6 = g6 + (b0 * x[o6 + j] + b1 * x[o6 + j + 1] + b2 * x[o6 + j + 2] + b3 * x[o6 + j + 3]) * sg;
        u6 = u6 + (c0 * x[o6 + j] + c1 * x[o6 + j + 1] + c2 * x[o6 + j + 2] + c3 * x[o6 + j + 3]) * su;
        g7 = g7 + (b0 * x[o7 + j] + b1 * x[o7 + j + 1] + b2 * x[o7 + j + 2] + b3 * x[o7 + j + 3]) * sg;
        u7 = u7 + (c0 * x[o7 + j] + c1 * x[o7 + j + 1] + c2 * x[o7 + j + 2] + c3 * x[o7 + j + 3]) * su;
        wi = wi + 64;
    }
    dec32 gs0 = wg_sum(g0);
    dec32 us0 = wg_sum(u0);
    dec32 gs1 = wg_sum(g1);
    dec32 us1 = wg_sum(u1);
    dec32 gs2 = wg_sum(g2);
    dec32 us2 = wg_sum(u2);
    dec32 gs3 = wg_sum(g3);
    dec32 us3 = wg_sum(u3);
    dec32 gs4 = wg_sum(g4);
    dec32 us4 = wg_sum(u4);
    dec32 gs5 = wg_sum(g5);
    dec32 us5 = wg_sum(u5);
    dec32 gs6 = wg_sum(g6);
    dec32 us6 = wg_sum(u6);
    dec32 gs7 = wg_sum(g7);
    dec32 us7 = wg_sum(u7);
    if (lid == 0) {
        out_at((t0 + 0) * rows + row, gs0 / (1.0 + exp(-gs0)) * us0);
        if (t0 + 1 < nt) { out_at((t0 + 1) * rows + row, gs1 / (1.0 + exp(-gs1)) * us1); }
        if (t0 + 2 < nt) { out_at((t0 + 2) * rows + row, gs2 / (1.0 + exp(-gs2)) * us2); }
        if (t0 + 3 < nt) { out_at((t0 + 3) * rows + row, gs3 / (1.0 + exp(-gs3)) * us3); }
        if (t0 + 4 < nt) { out_at((t0 + 4) * rows + row, gs4 / (1.0 + exp(-gs4)) * us4); }
        if (t0 + 5 < nt) { out_at((t0 + 5) * rows + row, gs5 / (1.0 + exp(-gs5)) * us5); }
        if (t0 + 6 < nt) { out_at((t0 + 6) * rows + row, gs6 / (1.0 + exp(-gs6)) * us6); }
        if (t0 + 7 < nt) { out_at((t0 + 7) * rows + row, gs7 / (1.0 + exp(-gs7)) * us7); }
    }
    return 0.0;
}

shader f gpu_embed_q8_t(int32 i, array<uint32> wq, array<dec32> ws, array<int32> toks) {
    int32 n_words = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 dim = param(0).z as int32;
    int32 r = i / dim;
    int32 e = i % dim;
    int32 token = toks[r];
    uint32 packed = wq[token * n_words + e / 4];
    uint32 sh = ((e % 4) * 8) as uint32;
    dec32 q = (((bit::shr(packed, sh) & (255 as uint32)) as int32) - 128) as dec32;
    return q * ws[token * n_blocks + e / 64];
}

shader f gpu_wg_rmsnorm_rows(int32 r, array<dec32> x, array<dec32> weight) {
    int32 dim = param(0).x as int32;
    int32 layer = param(0).y as int32;
    dec32 eps = param(0).z;
    int32 nt = param(0).w as int32;
    int32 ibase = (param(1).x as int32) * dim;
    if (r >= nt) { return 0.0; }
    int32 base = ibase + r * dim;
    int32 lid = local_id();
    dec32 ss = 0.0;
    int32 j = lid;
    while (j < dim) {
        dec32 v = x[base + j];
        ss = ss + v * v;
        j = j + 64;
    }
    dec32 total_ss = wg_sum(ss);
    dec32 inv = 1.0 / sqrt(total_ss / (dim as dec32) + eps);
    int32 e = lid;
    while (e < dim) {
        out_at(r * dim + e, x[base + e] * weight[layer * dim + e] * inv);
        e = e + 64;
    }
    return 0.0;
}

shader f gpu_qknorm_rope_qkv_t(int32 i, array<dec32> qkv, array<dec32> q_norm, array<dec32> k_norm, array<dec32> rope_cos, array<dec32> rope_sin) {
    int32 dim = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 head_size = param(0).z as int32;
    int32 pos0 = param(0).w as int32;
    int32 ai = param(1).x as int32;
    dec32 eps = param(1).y;
    int32 max_seq = param(1).z as int32;
    int32 rows = dim + 2 * kv_dim;
    int32 r = i / rows;
    int32 li = i % rows;
    int32 pos = min(pos0 + r, max_seq - 1);

    if (li >= dim + kv_dim) {
        return qkv[i];
    }
    bool is_q = (li < dim);
    int32 local_i = li;
    if (!is_q) { local_i = li - dim; }
    int32 lane = local_i % head_size;
    int32 half = head_size / 2;
    int32 hbase = i - lane;

    dec32 ss = 0.0;
    for (int32 k = 0; k < head_size; k = k + 1) {
        dec32 v = qkv[hbase + k];
        ss = ss + v * v;
    }
    dec32 inv = 1.0 / sqrt(ss / (head_size as dec32) + eps);
    int32 nbase = ai * head_size;

    if (lane < half) {
        dec32 x0 = qkv[hbase + lane] * inv;
        dec32 x1 = qkv[hbase + lane + half] * inv;
        if (is_q) {
            x0 = x0 * q_norm[nbase + lane];
            x1 = x1 * q_norm[nbase + lane + half];
        } else {
            x0 = x0 * k_norm[nbase + lane];
            x1 = x1 * k_norm[nbase + lane + half];
        }
        dec32 c = rope_cos[pos * half + lane];
        dec32 s = rope_sin[pos * half + lane];
        return x0 * c - x1 * s;
    } else {
        int32 k = lane - half;
        dec32 x0 = qkv[hbase + k] * inv;
        dec32 x1 = qkv[hbase + lane] * inv;
        if (is_q) {
            x0 = x0 * q_norm[nbase + k];
            x1 = x1 * q_norm[nbase + lane];
        } else {
            x0 = x0 * k_norm[nbase + k];
            x1 = x1 * k_norm[nbase + lane];
        }
        dec32 c = rope_cos[pos * half + k];
        dec32 s = rope_sin[pos * half + k];
        return x1 * c + x0 * s;
    }
}

shader f gpu_rope_qkv_t(int32 i, array<dec32> qkv, array<dec32> rope_cos, array<dec32> rope_sin) {
    int32 dim = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 head_size = param(0).z as int32;
    int32 pos0 = param(0).w as int32;
    int32 max_seq = param(1).z as int32;
    int32 rows = dim + 2 * kv_dim;
    int32 r = i / rows;
    int32 li = i % rows;
    int32 pos = min(pos0 + r, max_seq - 1);
    if (li >= dim + kv_dim) {
        return qkv[i];
    }
    int32 local_i = li;
    if (li >= dim) { local_i = li - dim; }
    int32 lane = local_i % head_size;
    int32 half = head_size / 2;
    int32 hbase = i - lane;
    if (lane < half) {
        dec32 c = rope_cos[pos * half + lane];
        dec32 s = rope_sin[pos * half + lane];
        return qkv[hbase + lane] * c - qkv[hbase + lane + half] * s;
    } else {
        int32 k = lane - half;
        dec32 c = rope_cos[pos * half + k];
        dec32 s = rope_sin[pos * half + k];
        return qkv[hbase + lane] * c + qkv[hbase + k] * s;
    }
}

shader f gpu_kv_store_t(int32 i, array<dec32> qkv) {
    int32 kv_dim = param(0).x as int32;
    int32 base = param(0).y as int32;
    int32 pos0 = param(0).z as int32;
    int32 nt = param(0).w as int32;
    int32 rows = param(1).x as int32;
    int32 r = i / kv_dim;
    int32 e = i % kv_dim;
    if (r < nt) {
        out_at((pos0 + r) * kv_dim + e, qkv[r * rows + base + e]);
    }
    return 0.0;
}

shader f gpu_attn_scores_t(int32 idx, array<dec32> qkv, array<dec32> k_cache) {
    int32 head_size = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 kv_mul = param(0).z as int32;
    int32 pos0 = param(0).w as int32;
    dec32 inv_sqrt_head = param(1).x;
    int32 max_seq = param(1).y as int32;
    int32 rows = param(1).z as int32;
    int32 nt = param(1).w as int32;
    int32 n_heads = param(2).x as int32;
    int32 per = n_heads * max_seq;
    int32 r = idx / per;
    int32 rem = idx % per;
    int32 h = rem / max_seq;
    int32 t = rem % max_seq;
    if (r >= nt || t > pos0 + r) {
        return -1000000000.0;
    }
    int32 qoff = r * rows + h * head_size;
    int32 koff = t * kv_dim + (h / kv_mul) * head_size;
    dec32 score = 0.0;
    for (int32 k = 0; k < head_size; k = k + 1) {
        score = score + qkv[qoff + k] * k_cache[koff + k];
    }
    return score * inv_sqrt_head;
}

shader f gpu_wg_attn_apply_t(int32 i, array<dec32> scores, array<dec32> v_cache) {
    int32 head_size = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 kv_mul = param(0).z as int32;
    int32 pos0 = param(0).w as int32;
    int32 max_seq = param(1).y as int32;
    int32 nt = param(1).w as int32;
    int32 n_heads = param(2).x as int32;
    int32 dim = param(2).y as int32;
    int32 r = i / dim;
    if (r >= nt) { return 0.0; }
    int32 e = i % dim;
    int32 pos = pos0 + r;
    int32 lid = local_id();
    int32 h = e / head_size;
    int32 d = e % head_size;
    int32 sbase = (r * n_heads + h) * max_seq;
    int32 kv_head_off = (h / kv_mul) * head_size;
    dec32 max_s = -1000000000.0;
    dec32 sum_e = 0.0;
    dec32 out_v = 0.0;
    int32 t = lid;
    while (t <= pos) {
        dec32 score = scores[sbase + t];
        dec32 vval = v_cache[t * kv_dim + kv_head_off + d];
        if (score > max_s) {
            dec32 scale = exp(max_s - score);
            sum_e = sum_e * scale + 1.0;
            out_v = out_v * scale + vval;
            max_s = score;
        } else {
            dec32 w = exp(score - max_s);
            sum_e = sum_e + w;
            out_v = out_v + w * vval;
        }
        t = t + 64;
    }
    dec32 gmax = wg_max(max_s);
    dec32 corr = 0.0;
    if (sum_e > 0.0) { corr = exp(max_s - gmax); }
    dec32 total_sum = wg_sum(sum_e * corr);
    dec32 total_out = wg_sum(out_v * corr);
    return total_out / total_sum;
}

shader f gpu_conv_step_t(int32 i, array<dec32> bcx, array<dec32> conv_w, array<dec32> s0, array<dec32> s1) {
    int32 dim = param(0).x as int32;
    int32 ci = param(0).y as int32;
    int32 pos0 = param(0).z as int32;
    int32 nt = param(0).w as int32;
    int32 r = i / dim;
    if (r >= nt) { return 0.0; }
    int32 e = i % dim;
    int32 pos = pos0 + r;
    int32 w3 = 3 * dim;
    int32 rb = r * w3;
    dec32 bx = bcx[rb + e] * bcx[rb + 2 * dim + e];
    dec32 h0 = 0.0;
    dec32 h1 = 0.0;
    if (pos >= 1) {
        if (r >= 1) {
            h1 = bcx[rb - w3 + e] * bcx[rb - w3 + 2 * dim + e];
        } else if ((pos - 1) % 2 == 0) {
            h1 = s0[e];
        } else {
            h1 = s1[e];
        }
    }
    if (pos >= 2) {
        if (r >= 2) {
            h0 = bcx[rb - 2 * w3 + e] * bcx[rb - 2 * w3 + 2 * dim + e];
        } else if ((pos - 2) % 2 == 0) {
            h0 = s0[e];
        } else {
            h0 = s1[e];
        }
    }
    int32 wbase = (ci * dim + e) * 3;
    dec32 cv = conv_w[wbase] * h0 + conv_w[wbase + 1] * h1 + conv_w[wbase + 2] * bx;
    return bcx[rb + dim + e] * cv;
}

shader f gpu_conv_bx_row(int32 i, array<dec32> bcx) {
    int32 dim = param(0).x as int32;
    int32 rb = (param(0).y as int32) * 3 * dim;
    return bcx[rb + i] * bcx[rb + 2 * dim + i];
}

shader f gpu_kv_store(int32 i, array<dec32> qkv, array<int32> st) {
    int32 kv_dim = param(0).x as int32;
    int32 base = param(0).y as int32;
    out_at(st[1] * kv_dim + i, qkv[base + i]);
    return 0.0;
}

shader f gpu_attn_scores_st(int32 idx, array<dec32> qkv, array<dec32> k_cache, array<int32> st) {
    int32 head_size = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 kv_mul = param(0).z as int32;
    int32 pos = st[1];
    dec32 inv_sqrt_head = param(1).x;
    int32 max_seq = param(1).y as int32;
    int32 h = idx / max_seq;
    int32 t = idx % max_seq;
    if (t > pos) {
        return -1000000000.0;
    }
    int32 qoff = h * head_size;
    int32 koff = t * kv_dim + (h / kv_mul) * head_size;
    dec32 score = 0.0;
    for (int32 k = 0; k < head_size; k = k + 1) {
        score = score + qkv[qoff + k] * k_cache[koff + k];
    }
    return score * inv_sqrt_head;
}

shader f gpu_wg_attn_apply_st(int32 i, array<dec32> scores, array<dec32> v_cache, array<int32> st) {
    int32 head_size = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 kv_mul = param(0).z as int32;
    int32 pos = st[1];
    int32 max_seq = param(1).y as int32;
    int32 lid = local_id();
    int32 h = i / head_size;
    int32 d = i % head_size;
    int32 sbase = h * max_seq;
    int32 kv_head_off = (h / kv_mul) * head_size;
    dec32 max_s = -1000000000.0;
    dec32 sum_e = 0.0;
    dec32 out_v = 0.0;
    int32 t = lid;
    while (t <= pos) {
        dec32 score = scores[sbase + t];
        dec32 vval = v_cache[t * kv_dim + kv_head_off + d];
        if (score > max_s) {
            dec32 scale = exp(max_s - score);
            sum_e = sum_e * scale + 1.0;
            out_v = out_v * scale + vval;
            max_s = score;
        } else {
            dec32 w = exp(score - max_s);
            sum_e = sum_e + w;
            out_v = out_v + w * vval;
        }
        t = t + 64;
    }
    dec32 gmax = wg_max(max_s);
    dec32 corr = 0.0;
    if (sum_e > 0.0) { corr = exp(max_s - gmax); }
    dec32 total_sum = wg_sum(sum_e * corr);
    dec32 total_out = wg_sum(out_v * corr);
    return total_out / total_sum;
}

shader f gpu_wg_topk1(int32 g, array<dec32> logits, array<int32> st) {
    int32 n = param(0).x as int32;
    int32 chunk = param(0).y as int32;
    int32 kk = st[2];
    int32 lid = local_id();
    int32 a0 = g * chunk;
    int32 a1 = min(a0 + chunk, n);
    dec32 pv = 3.0e38;
    int32 pi = -1;
    for (int32 r = 0; r < kk; r = r + 1) {
        dec32 bv = -3.0e38;
        int32 bi = 2000000000;
        int32 j = a0 + lid;
        while (j < a1) {
            dec32 v = logits[j];
            if (v < pv || (v == pv && j > pi)) {
                if (v > bv || (v == bv && j < bi)) {
                    bv = v;
                    bi = j;
                }
            }
            j = j + 64;
        }
        dec32 gm = wg_max(bv);
        dec32 c = -3.0e38;
        if (bv == gm) { c = 0.0 - (bi as dec32); }
        dec32 gi = 0.0 - wg_max(c);
        if (lid == 0) {
            out_at(g * 256 + 2 * r, gm);
            out_at(g * 256 + 2 * r + 1, gi);
        }
        pv = gm;
        pi = gi as int32;
    }
    return 0.0;
}

shader f gpu_wg_topk2(int32 g, array<dec32> cand, array<int32> st) {
    int32 groups = param(0).x as int32;
    int32 kk = st[2];
    int32 lid = local_id();
    int32 total = groups * kk;
    dec32 pv = 3.0e38;
    int32 pi = -1;
    for (int32 r = 0; r < kk; r = r + 1) {
        dec32 bv = -3.0e38;
        int32 bi = 2000000000;
        int32 e = lid;
        while (e < total) {
            int32 at = (e / kk) * 256 + 2 * (e % kk);
            dec32 v = cand[at];
            int32 j = cand[at + 1] as int32;
            if (v < pv || (v == pv && j > pi)) {
                if (v > bv || (v == bv && j < bi)) {
                    bv = v;
                    bi = j;
                }
            }
            e = e + 64;
        }
        dec32 gm = wg_max(bv);
        dec32 c = -3.0e38;
        if (bv == gm) { c = 0.0 - (bi as dec32); }
        dec32 gi = 0.0 - wg_max(c);
        if (lid == 0) {
            out_at(2 * r, gm);
            out_at(2 * r + 1, gi);
        }
        pv = gm;
        pi = gi as int32;
    }
    return 0.0;
}

shader f gpu_rope_qkv(int32 i, array<dec32> qkv, array<dec32> rope_cos, array<dec32> rope_sin, array<int32> st) {
    int32 dim = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 head_size = param(0).z as int32;
    int32 pos = st[1];
    if (i >= dim + kv_dim) {
        return qkv[i];
    }
    int32 local_i = i;
    if (i >= dim) { local_i = i - dim; }
    int32 lane = local_i % head_size;
    int32 half = head_size / 2;
    int32 hbase = i - lane;
    if (lane < half) {
        dec32 c = rope_cos[pos * half + lane];
        dec32 s = rope_sin[pos * half + lane];
        return qkv[hbase + lane] * c - qkv[hbase + lane + half] * s;
    } else {
        int32 k = lane - half;
        dec32 c = rope_cos[pos * half + k];
        dec32 s = rope_sin[pos * half + k];
        return qkv[hbase + lane] * c + qkv[hbase + k] * s;
    }
}

shader f gpu_attn_scores(int32 idx, array<dec32> qkv, array<dec32> k_cache) {
    int32 head_size = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 kv_mul = param(0).z as int32;
    int32 pos = param(0).w as int32;
    dec32 inv_sqrt_head = param(1).x;
    int32 max_seq = param(1).y as int32;

    int32 h = idx / max_seq;
    int32 t = idx % max_seq;
    if (t > pos) {
        return -1000000000.0;
    }
    int32 qoff = h * head_size;
    int32 koff = t * kv_dim + (h / kv_mul) * head_size;
    dec32 score = 0.0;
    for (int32 k = 0; k < head_size; k = k + 1) {
        score = score + qkv[qoff + k] * k_cache[koff + k];
    }
    return score * inv_sqrt_head;
}

shader f gpu_wg_attn_apply(int32 i, array<dec32> scores, array<dec32> v_cache) {
    int32 head_size = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 kv_mul = param(0).z as int32;
    int32 pos = param(0).w as int32;
    int32 max_seq = param(1).y as int32;

    int32 lid = local_id();
    int32 h = i / head_size;
    int32 d = i % head_size;
    int32 sbase = h * max_seq;
    int32 kv_head_off = (h / kv_mul) * head_size;

    dec32 max_s = -1000000000.0;
    dec32 sum_e = 0.0;
    dec32 out_v = 0.0;
    int32 t = lid;
    while (t <= pos) {
        dec32 score = scores[sbase + t];
        dec32 vval = v_cache[t * kv_dim + kv_head_off + d];
        if (score > max_s) {
            dec32 scale = exp(max_s - score);
            sum_e = sum_e * scale + 1.0;
            out_v = out_v * scale + vval;
            max_s = score;
        } else {
            dec32 w = exp(score - max_s);
            sum_e = sum_e + w;
            out_v = out_v + w * vval;
        }
        t = t + 64;
    }

    dec32 gmax = wg_max(max_s);
    dec32 corr = 0.0;
    if (sum_e > 0.0) { corr = exp(max_s - gmax); }
    dec32 total_sum = wg_sum(sum_e * corr);
    dec32 total_out = wg_sum(out_v * corr);
    return total_out / total_sum;
}

shader f gpu_wg_attention(int32 i, array<dec32> qkv, array<dec32> k_cache, array<dec32> v_cache) {
    int32 head_size = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 kv_mul = param(0).z as int32;
    int32 pos = param(0).w as int32;
    dec32 inv_sqrt_head = param(1).x;

    int32 lid = local_id();
    int32 h = i / head_size;
    int32 d = i % head_size;
    int32 qoff = h * head_size;
    int32 kv_head_off = (h / kv_mul) * head_size;

    dec32 max_s = -1000000000.0;
    dec32 sum_e = 0.0;
    dec32 out_v = 0.0;
    int32 t = lid;
    while (t <= pos) {
        int32 koff = t * kv_dim + kv_head_off;
        dec32 score = 0.0;
        for (int32 k = 0; k < head_size; k = k + 1) {
            score = score + qkv[qoff + k] * k_cache[koff + k];
        }
        score = score * inv_sqrt_head;
        if (score > max_s) {
            dec32 scale = exp(max_s - score);
            sum_e = sum_e * scale + 1.0;
            out_v = out_v * scale + v_cache[koff + d];
            max_s = score;
        } else {
            dec32 w = exp(score - max_s);
            sum_e = sum_e + w;
            out_v = out_v + w * v_cache[koff + d];
        }
        t = t + 64;
    }

    dec32 gmax = wg_max(max_s);
    dec32 corr = 0.0;
    if (sum_e > 0.0) { corr = exp(max_s - gmax); }
    dec32 total_sum = wg_sum(sum_e * corr);
    dec32 total_out = wg_sum(out_v * corr);
    return total_out / total_sum;
}

shader f gpu_attention(int32 i, array<dec32> qkv, array<dec32> k_cache, array<dec32> v_cache) {
    int32 head_size = param(0).x as int32;
    int32 kv_dim = param(0).y as int32;
    int32 kv_mul = param(0).z as int32;
    int32 pos = param(0).w as int32;
    dec32 inv_sqrt_head = param(1).x;

    int32 h = i / head_size;
    int32 d = i % head_size;
    int32 qoff = h * head_size;
    int32 kv_head_off = (h / kv_mul) * head_size;

    dec32 max_s = -1000000000.0;
    dec32 sum_e = 0.0;
    dec32 out_v = 0.0;
    for (int32 t = 0; t <= pos; t = t + 1) {
        int32 koff = t * kv_dim + kv_head_off;
        dec32 score = 0.0;
        for (int32 k = 0; k < head_size; k = k + 1) {
            score = score + qkv[qoff + k] * k_cache[koff + k];
        }
        score = score * inv_sqrt_head;
        if (score > max_s) {
            dec32 scale = exp(max_s - score);
            sum_e = sum_e * scale + 1.0;
            out_v = out_v * scale + v_cache[koff + d];
            max_s = score;
        } else {
            dec32 w = exp(score - max_s);
            sum_e = sum_e + w;
            out_v = out_v + w * v_cache[koff + d];
        }
    }
    return out_v / sum_e;
}

shader f gpu_swiglu_t(int32 row, array<dec32> w1t, array<dec32> w3t, array<dec32> x) {
    int32 rows = param(0).x as int32;
    int32 cols = param(0).y as int32;
    dec32 g = 0.0;
    dec32 u = 0.0;
    for (int32 j = 0; j < cols; j = j + 1) {
        dec32 xj = x[j];
        int32 idx = j * rows + row;
        g = g + w1t[idx] * xj;
        u = u + w3t[idx] * xj;
    }
    dec32 silu = g / (1.0 + exp(-g));
    return silu * u;
}

shader f gpu_silu_mul(int32 i, array<dec32> g, array<dec32> u) {
    dec32 gv = g[i];
    return (gv / (1.0 + exp(-gv))) * u[i];
}

shader f gpu_rope_vec(int32 i, array<dec32> vec_in, array<dec32> rope_cos, array<dec32> rope_sin) {
    int32 head_size = param(0).x as int32;
    int32 pos = param(0).y as int32;
    int32 rope_type = param(0).z as int32;
    int32 lane = i % head_size;
    int32 half = head_size / 2;
    int32 hbase = i - lane;
    if (rope_type == 1) {
        int32 pair = lane / 2;
        int32 idx0 = hbase + pair * 2;
        dec32 c = rope_cos[pos * half + pair];
        dec32 s = rope_sin[pos * half + pair];
        dec32 x0 = vec_in[idx0];
        dec32 x1 = vec_in[idx0 + 1];
        if (lane % 2 == 0) {
            return x0 * c - x1 * s;
        }
        return x0 * s + x1 * c;
    }
    if (lane < half) {
        dec32 c = rope_cos[pos * half + lane];
        dec32 s = rope_sin[pos * half + lane];
        return vec_in[i] * c - vec_in[hbase + lane + half] * s;
    }
    int32 k = lane - half;
    dec32 c = rope_cos[pos * half + k];
    dec32 s = rope_sin[pos * half + k];
    return vec_in[i] * c + vec_in[hbase + k] * s;
}

shader f gpu_wg_q3k_matvec(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x) {
    int32 n_blocks = param(0).x as int32;
    int32 lid = local_id();
    int32 b_lane = lid / 16;
    int32 sub_tid = lid % 16;
    int32 n = sub_tid / 8;
    int32 l4 = sub_tid % 8;
    int32 is_hi = l4 / 4;
    int32 q_word = 8 + n * 8 + l4;
    int32 sw_off = 24 + n * 2;
    uint32 sc_sh0 = (is_hi * 8) as uint32;
    uint32 sc_sh1 = ((2 + is_hi) * 8) as uint32;
    uint32 hm_sh = (n * 4) as uint32;
    int32 x_off0 = n * 128 + l4 * 4;
    int32 row_blk = row * n_blocks;
    dec32 sum = 0.0;
    int32 b = b_lane;
    while (b < n_blocks) {
        int32 bidx = row_blk + b;
        int32 qbase = bidx * 28;
        dec32 d = ws[bidx];
        uint32 hmw = wq[qbase + l4];
        uint32 qw = wq[qbase + q_word];
        uint32 sw0 = wq[qbase + sw_off];
        uint32 sw1 = wq[qbase + sw_off + 1];
        dec32 sc0 = d * ((((bit::shr(sw0, sc_sh0) & (255 as uint32)) as int32) - 32) as dec32);
        dec32 sc1 = d * ((((bit::shr(sw0, sc_sh1) & (255 as uint32)) as int32) - 32) as dec32);
        dec32 sc2 = d * ((((bit::shr(sw1, sc_sh0) & (255 as uint32)) as int32) - 32) as dec32);
        dec32 sc3 = d * ((((bit::shr(sw1, sc_sh1) & (255 as uint32)) as int32) - 32) as dec32);
        int32 xb = b * 256 + x_off0;
        uint32 hm0 = bit::shr(hmw & (255 as uint32), hm_sh);
        uint32 qb0 = qw & (255 as uint32);
        uint32 hm1 = bit::shr(bit::shr(hmw, 8 as uint32) & (255 as uint32), hm_sh);
        uint32 qb1 = bit::shr(qw, 8 as uint32) & (255 as uint32);
        uint32 hm2 = bit::shr(bit::shr(hmw, 16 as uint32) & (255 as uint32), hm_sh);
        uint32 qb2 = bit::shr(qw, 16 as uint32) & (255 as uint32);
        uint32 hm3 = bit::shr(bit::shr(hmw, 24 as uint32), hm_sh);
        uint32 qb3 = bit::shr(qw, 24 as uint32);
        dec32 s0 = (((((qb0 & (3 as uint32)) | bit::shl(hm0 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb]
            + (((((qb1 & (3 as uint32)) | bit::shl(hm1 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 1]
            + (((((qb2 & (3 as uint32)) | bit::shl(hm2 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 2]
            + (((((qb3 & (3 as uint32)) | bit::shl(hm3 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 3];
        dec32 s1 = (((((bit::shr(qb0, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm0, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 32]
            + (((((bit::shr(qb1, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm1, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 33]
            + (((((bit::shr(qb2, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm2, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 34]
            + (((((bit::shr(qb3, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm3, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 35];
        dec32 s2 = (((((bit::shr(qb0, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm0, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 64]
            + (((((bit::shr(qb1, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm1, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 65]
            + (((((bit::shr(qb2, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm2, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 66]
            + (((((bit::shr(qb3, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm3, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 67];
        dec32 s3 = (((((bit::shr(qb0, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm0, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 96]
            + (((((bit::shr(qb1, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm1, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 97]
            + (((((bit::shr(qb2, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm2, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 98]
            + (((((bit::shr(qb3, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm3, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 99];
        sum = sum + sc0 * s0 + sc1 * s1 + sc2 * s2 + sc3 * s3;
        b = b + 4;
    }
    return wg_sum(sum);
}

shader f gpu_wg_q3k_matvec_add(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x, array<dec32> res) {
    int32 n_blocks = param(0).x as int32;
    int32 lid = local_id();
    int32 b_lane = lid / 16;
    int32 sub_tid = lid % 16;
    int32 n = sub_tid / 8;
    int32 l4 = sub_tid % 8;
    int32 is_hi = l4 / 4;
    int32 q_word = 8 + n * 8 + l4;
    int32 sw_off = 24 + n * 2;
    uint32 sc_sh0 = (is_hi * 8) as uint32;
    uint32 sc_sh1 = ((2 + is_hi) * 8) as uint32;
    uint32 hm_sh = (n * 4) as uint32;
    int32 x_off0 = n * 128 + l4 * 4;
    int32 row_blk = row * n_blocks;
    dec32 sum = 0.0;
    int32 b = b_lane;
    while (b < n_blocks) {
        int32 bidx = row_blk + b;
        int32 qbase = bidx * 28;
        dec32 d = ws[bidx];
        uint32 hmw = wq[qbase + l4];
        uint32 qw = wq[qbase + q_word];
        uint32 sw0 = wq[qbase + sw_off];
        uint32 sw1 = wq[qbase + sw_off + 1];
        dec32 sc0 = d * ((((bit::shr(sw0, sc_sh0) & (255 as uint32)) as int32) - 32) as dec32);
        dec32 sc1 = d * ((((bit::shr(sw0, sc_sh1) & (255 as uint32)) as int32) - 32) as dec32);
        dec32 sc2 = d * ((((bit::shr(sw1, sc_sh0) & (255 as uint32)) as int32) - 32) as dec32);
        dec32 sc3 = d * ((((bit::shr(sw1, sc_sh1) & (255 as uint32)) as int32) - 32) as dec32);
        int32 xb = b * 256 + x_off0;
        uint32 hm0 = bit::shr(hmw & (255 as uint32), hm_sh);
        uint32 qb0 = qw & (255 as uint32);
        uint32 hm1 = bit::shr(bit::shr(hmw, 8 as uint32) & (255 as uint32), hm_sh);
        uint32 qb1 = bit::shr(qw, 8 as uint32) & (255 as uint32);
        uint32 hm2 = bit::shr(bit::shr(hmw, 16 as uint32) & (255 as uint32), hm_sh);
        uint32 qb2 = bit::shr(qw, 16 as uint32) & (255 as uint32);
        uint32 hm3 = bit::shr(bit::shr(hmw, 24 as uint32), hm_sh);
        uint32 qb3 = bit::shr(qw, 24 as uint32);
        dec32 s0 = (((((qb0 & (3 as uint32)) | bit::shl(hm0 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb]
            + (((((qb1 & (3 as uint32)) | bit::shl(hm1 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 1]
            + (((((qb2 & (3 as uint32)) | bit::shl(hm2 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 2]
            + (((((qb3 & (3 as uint32)) | bit::shl(hm3 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 3];
        dec32 s1 = (((((bit::shr(qb0, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm0, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 32]
            + (((((bit::shr(qb1, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm1, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 33]
            + (((((bit::shr(qb2, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm2, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 34]
            + (((((bit::shr(qb3, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm3, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 35];
        dec32 s2 = (((((bit::shr(qb0, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm0, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 64]
            + (((((bit::shr(qb1, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm1, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 65]
            + (((((bit::shr(qb2, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm2, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 66]
            + (((((bit::shr(qb3, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm3, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 67];
        dec32 s3 = (((((bit::shr(qb0, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm0, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 96]
            + (((((bit::shr(qb1, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm1, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 97]
            + (((((bit::shr(qb2, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm2, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 98]
            + (((((bit::shr(qb3, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(hm3, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x[xb + 99];
        sum = sum + sc0 * s0 + sc1 * s1 + sc2 * s2 + sc3 * s3;
        b = b + 4;
    }
    return wg_sum(sum) + res[row];
}

shader f gpu_wg_q3k_swiglu(int32 row, array<uint32> w1q, array<dec32> w1s, array<uint32> w3q, array<dec32> w3s, array<dec32> x) {
    int32 n_blocks = param(0).x as int32;
    int32 lid = local_id();
    int32 b_lane = lid / 16;
    int32 sub_tid = lid % 16;
    int32 n = sub_tid / 8;
    int32 l4 = sub_tid % 8;
    int32 is_hi = l4 / 4;
    int32 q_word = 8 + n * 8 + l4;
    int32 sw_off = 24 + n * 2;
    uint32 sc_sh0 = (is_hi * 8) as uint32;
    uint32 sc_sh1 = ((2 + is_hi) * 8) as uint32;
    uint32 hm_sh = (n * 4) as uint32;
    int32 x_off0 = n * 128 + l4 * 4;
    int32 row_blk = row * n_blocks;
    dec32 g = 0.0;
    dec32 u = 0.0;
    int32 b = b_lane;
    while (b < n_blocks) {
        int32 bidx = row_blk + b;
        int32 qbase = bidx * 28;
        int32 xb = b * 256 + x_off0;

        dec32 x00 = x[xb]; dec32 x01 = x[xb + 1]; dec32 x02 = x[xb + 2]; dec32 x03 = x[xb + 3];
        dec32 x10 = x[xb + 32]; dec32 x11 = x[xb + 33]; dec32 x12 = x[xb + 34]; dec32 x13 = x[xb + 35];
        dec32 x20 = x[xb + 64]; dec32 x21 = x[xb + 65]; dec32 x22 = x[xb + 66]; dec32 x23 = x[xb + 67];
        dec32 x30 = x[xb + 96]; dec32 x31 = x[xb + 97]; dec32 x32 = x[xb + 98]; dec32 x33 = x[xb + 99];

        dec32 d1 = w1s[bidx];
        uint32 hm1w = w1q[qbase + l4];
        uint32 q1w = w1q[qbase + q_word];
        uint32 s1w0 = w1q[qbase + sw_off];
        uint32 s1w1 = w1q[qbase + sw_off + 1];
        uint32 h10 = bit::shr(hm1w & (255 as uint32), hm_sh);
        uint32 q10 = q1w & (255 as uint32);
        uint32 h11 = bit::shr(bit::shr(hm1w, 8 as uint32) & (255 as uint32), hm_sh);
        uint32 q11 = bit::shr(q1w, 8 as uint32) & (255 as uint32);
        uint32 h12 = bit::shr(bit::shr(hm1w, 16 as uint32) & (255 as uint32), hm_sh);
        uint32 q12 = bit::shr(q1w, 16 as uint32) & (255 as uint32);
        uint32 h13 = bit::shr(bit::shr(hm1w, 24 as uint32), hm_sh);
        uint32 q13 = bit::shr(q1w, 24 as uint32);
        dec32 g0 = (((((q10 & (3 as uint32)) | bit::shl(h10 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x00
            + (((((q11 & (3 as uint32)) | bit::shl(h11 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x01
            + (((((q12 & (3 as uint32)) | bit::shl(h12 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x02
            + (((((q13 & (3 as uint32)) | bit::shl(h13 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x03;
        dec32 g1 = (((((bit::shr(q10, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h10, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x10
            + (((((bit::shr(q11, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h11, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x11
            + (((((bit::shr(q12, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h12, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x12
            + (((((bit::shr(q13, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h13, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x13;
        dec32 g2 = (((((bit::shr(q10, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h10, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x20
            + (((((bit::shr(q11, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h11, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x21
            + (((((bit::shr(q12, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h12, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x22
            + (((((bit::shr(q13, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h13, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x23;
        dec32 g3 = (((((bit::shr(q10, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h10, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x30
            + (((((bit::shr(q11, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h11, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x31
            + (((((bit::shr(q12, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h12, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x32
            + (((((bit::shr(q13, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h13, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x33;
        g = g + d1 * (((((bit::shr(s1w0, sc_sh0) & (255 as uint32)) as int32) - 32) as dec32) * g0
                      + ((((bit::shr(s1w0, sc_sh1) & (255 as uint32)) as int32) - 32) as dec32) * g1
                      + ((((bit::shr(s1w1, sc_sh0) & (255 as uint32)) as int32) - 32) as dec32) * g2
                      + ((((bit::shr(s1w1, sc_sh1) & (255 as uint32)) as int32) - 32) as dec32) * g3);

        dec32 d3 = w3s[bidx];
        uint32 hm3w = w3q[qbase + l4];
        uint32 q3w = w3q[qbase + q_word];
        uint32 s3w0 = w3q[qbase + sw_off];
        uint32 s3w1 = w3q[qbase + sw_off + 1];
        uint32 h30 = bit::shr(hm3w & (255 as uint32), hm_sh);
        uint32 q30 = q3w & (255 as uint32);
        uint32 h31 = bit::shr(bit::shr(hm3w, 8 as uint32) & (255 as uint32), hm_sh);
        uint32 q31 = bit::shr(q3w, 8 as uint32) & (255 as uint32);
        uint32 h32 = bit::shr(bit::shr(hm3w, 16 as uint32) & (255 as uint32), hm_sh);
        uint32 q32 = bit::shr(q3w, 16 as uint32) & (255 as uint32);
        uint32 h33 = bit::shr(bit::shr(hm3w, 24 as uint32), hm_sh);
        uint32 q33 = bit::shr(q3w, 24 as uint32);
        dec32 u0 = (((((q30 & (3 as uint32)) | bit::shl(h30 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x00
            + (((((q31 & (3 as uint32)) | bit::shl(h31 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x01
            + (((((q32 & (3 as uint32)) | bit::shl(h32 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x02
            + (((((q33 & (3 as uint32)) | bit::shl(h33 & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x03;
        dec32 u1 = (((((bit::shr(q30, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h30, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x10
            + (((((bit::shr(q31, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h31, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x11
            + (((((bit::shr(q32, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h32, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x12
            + (((((bit::shr(q33, 2 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h33, 1 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x13;
        dec32 u2 = (((((bit::shr(q30, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h30, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x20
            + (((((bit::shr(q31, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h31, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x21
            + (((((bit::shr(q32, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h32, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x22
            + (((((bit::shr(q33, 4 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h33, 2 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x23;
        dec32 u3 = (((((bit::shr(q30, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h30, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x30
            + (((((bit::shr(q31, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h31, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x31
            + (((((bit::shr(q32, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h32, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x32
            + (((((bit::shr(q33, 6 as uint32) & (3 as uint32)) | bit::shl(bit::shr(h33, 3 as uint32) & (1 as uint32), 2 as uint32)) as int32) - 4) as dec32) * x33;
        u = u + d3 * (((((bit::shr(s3w0, sc_sh0) & (255 as uint32)) as int32) - 32) as dec32) * u0
                      + ((((bit::shr(s3w0, sc_sh1) & (255 as uint32)) as int32) - 32) as dec32) * u1
                      + ((((bit::shr(s3w1, sc_sh0) & (255 as uint32)) as int32) - 32) as dec32) * u2
                      + ((((bit::shr(s3w1, sc_sh1) & (255 as uint32)) as int32) - 32) as dec32) * u3);
        b = b + 4;
    }
    dec32 sg = subgroup_add(g);
    dec32 su = subgroup_add(u);
    int32 sgs = subgroup_size();
    if (sgs < 64) {
        if (lid % sgs == 0) {
            int32 wid = lid / sgs;
            shared_set(wid, sg);
            shared_set(wid + 16, su);
        }
        barrier();
        if (sgs == 32) {
            sg = shared_get(0) + shared_get(1);
            su = shared_get(16) + shared_get(17);
        } else {
            dec32 ag = 0.0;
            dec32 au = 0.0;
            int32 n_sg = 64 / sgs;
            for (int32 k = 0; k < n_sg; k = k + 1) {
                ag = ag + shared_get(k);
                au = au + shared_get(k + 16);
            }
            sg = ag;
            su = au;
        }
    }
    return (sg / (1.0 + exp(-sg))) * su;
}

shader f gpu_embed_q3k(int32 i, array<uint32> wq, array<dec32> ws) {
    int32 token = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 b = i / 256;
    int32 rem = i % 256;
    int32 n = rem / 128;
    int32 r128 = rem % 128;
    int32 j = r128 / 32;
    int32 l = r128 % 32;
    int32 bidx = token * n_blocks + b;
    int32 qbase = bidx * 28;
    dec32 d = ws[bidx];
    uint32 l_shift = ((l % 4) * 8) as uint32;
    uint32 hm_byte = bit::shr(wq[qbase + l / 4], l_shift) & (255 as uint32);
    uint32 q_byte = bit::shr(wq[qbase + 8 + (n * 32 + l) / 4], l_shift) & (255 as uint32);
    int32 sub = n * 8 + j * 2 + l / 16;
    dec32 sc = (((bit::shr(wq[qbase + 24 + sub / 4], ((sub % 4) * 8) as uint32) & (255 as uint32)) as int32) - 32) as dec32;
    int32 q2 = (bit::shr(q_byte, (j * 2) as uint32) & (3 as uint32)) as int32;
    int32 hm = 4 - 4 * ((bit::shr(hm_byte, (n * 4 + j) as uint32) & (1 as uint32)) as int32);
    return d * sc * ((q2 - hm) as dec32);
}

shader f gpu_wg_q6k_matvec(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x) {
    int32 n_blocks = param(0).x as int32;
    int32 lid = local_id();
    int32 b_lane = lid / 16;
    int32 sub_tid = lid % 16;
    int32 n = sub_tid / 8;
    int32 l4 = sub_tid % 8;
    int32 is_hi = l4 / 4;
    int32 ql_w0 = n * 16 + l4;
    int32 ql_w1 = n * 16 + 8 + l4;
    int32 qh_w = 32 + n * 8 + l4;
    int32 sw_off = 48 + n * 2;
    uint32 sc_sh0 = (is_hi * 8) as uint32;
    uint32 sc_sh1 = ((2 + is_hi) * 8) as uint32;
    int32 x_off0 = n * 128 + l4 * 4;
    int32 row_blk = row * n_blocks;
    dec32 sum = 0.0;
    int32 b = b_lane;
    while (b < n_blocks) {
        int32 bidx = row_blk + b;
        int32 qbase = bidx * 52;
        dec32 d = ws[bidx];
        uint32 ql0w = wq[qbase + ql_w0];
        uint32 ql1w = wq[qbase + ql_w1];
        uint32 qhw = wq[qbase + qh_w];
        uint32 sw0 = wq[qbase + sw_off];
        uint32 sw1 = wq[qbase + sw_off + 1];
        dec32 sc0 = d * ((((bit::shr(sw0, sc_sh0) & (255 as uint32)) as int32) - 128) as dec32);
        dec32 sc1 = d * ((((bit::shr(sw0, sc_sh1) & (255 as uint32)) as int32) - 128) as dec32);
        dec32 sc2 = d * ((((bit::shr(sw1, sc_sh0) & (255 as uint32)) as int32) - 128) as dec32);
        dec32 sc3 = d * ((((bit::shr(sw1, sc_sh1) & (255 as uint32)) as int32) - 128) as dec32);
        int32 xb = b * 256 + x_off0;
        dec32 s0 = 0.0;
        dec32 s1 = 0.0;
        dec32 s2 = 0.0;
        dec32 s3 = 0.0;
        for (int32 m = 0; m < 4; m = m + 1) {
            uint32 sh = (m * 8) as uint32;
            uint32 ql0 = bit::shr(ql0w, sh) & (255 as uint32);
            uint32 ql1 = bit::shr(ql1w, sh) & (255 as uint32);
            uint32 qh = bit::shr(qhw, sh) & (255 as uint32);
            dec32 q1 = ((((ql0 & (15 as uint32)) | bit::shl(qh & (3 as uint32), 4 as uint32)) as int32) - 32) as dec32;
            dec32 q2 = ((((ql1 & (15 as uint32)) | bit::shl(bit::shr(qh, 2 as uint32) & (3 as uint32), 4 as uint32)) as int32) - 32) as dec32;
            dec32 q3 = ((((bit::shr(ql0, 4 as uint32) & (15 as uint32)) | bit::shl(bit::shr(qh, 4 as uint32) & (3 as uint32), 4 as uint32)) as int32) - 32) as dec32;
            dec32 q4 = ((((bit::shr(ql1, 4 as uint32) & (15 as uint32)) | bit::shl(bit::shr(qh, 6 as uint32) & (3 as uint32), 4 as uint32)) as int32) - 32) as dec32;
            s0 = s0 + q1 * x[xb + m];
            s1 = s1 + q2 * x[xb + 32 + m];
            s2 = s2 + q3 * x[xb + 64 + m];
            s3 = s3 + q4 * x[xb + 96 + m];
        }
        sum = sum + sc0 * s0 + sc1 * s1 + sc2 * s2 + sc3 * s3;
        b = b + 4;
    }
    return wg_sum(sum);
}

shader f gpu_wg_q6k_matvec_add(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x, array<dec32> res) {
    int32 n_blocks = param(0).x as int32;
    int32 lid = local_id();
    int32 b_lane = lid / 16;
    int32 sub_tid = lid % 16;
    int32 n = sub_tid / 8;
    int32 l4 = sub_tid % 8;
    int32 is_hi = l4 / 4;
    int32 ql_w0 = n * 16 + l4;
    int32 ql_w1 = n * 16 + 8 + l4;
    int32 qh_w = 32 + n * 8 + l4;
    int32 sw_off = 48 + n * 2;
    uint32 sc_sh0 = (is_hi * 8) as uint32;
    uint32 sc_sh1 = ((2 + is_hi) * 8) as uint32;
    int32 x_off0 = n * 128 + l4 * 4;
    int32 row_blk = row * n_blocks;
    dec32 sum = 0.0;
    int32 b = b_lane;
    while (b < n_blocks) {
        int32 bidx = row_blk + b;
        int32 qbase = bidx * 52;
        dec32 d = ws[bidx];
        uint32 ql0w = wq[qbase + ql_w0];
        uint32 ql1w = wq[qbase + ql_w1];
        uint32 qhw = wq[qbase + qh_w];
        uint32 sw0 = wq[qbase + sw_off];
        uint32 sw1 = wq[qbase + sw_off + 1];
        dec32 sc0 = d * ((((bit::shr(sw0, sc_sh0) & (255 as uint32)) as int32) - 128) as dec32);
        dec32 sc1 = d * ((((bit::shr(sw0, sc_sh1) & (255 as uint32)) as int32) - 128) as dec32);
        dec32 sc2 = d * ((((bit::shr(sw1, sc_sh0) & (255 as uint32)) as int32) - 128) as dec32);
        dec32 sc3 = d * ((((bit::shr(sw1, sc_sh1) & (255 as uint32)) as int32) - 128) as dec32);
        int32 xb = b * 256 + x_off0;
        dec32 s0 = 0.0;
        dec32 s1 = 0.0;
        dec32 s2 = 0.0;
        dec32 s3 = 0.0;
        for (int32 m = 0; m < 4; m = m + 1) {
            uint32 sh = (m * 8) as uint32;
            uint32 ql0 = bit::shr(ql0w, sh) & (255 as uint32);
            uint32 ql1 = bit::shr(ql1w, sh) & (255 as uint32);
            uint32 qh = bit::shr(qhw, sh) & (255 as uint32);
            dec32 q1 = ((((ql0 & (15 as uint32)) | bit::shl(qh & (3 as uint32), 4 as uint32)) as int32) - 32) as dec32;
            dec32 q2 = ((((ql1 & (15 as uint32)) | bit::shl(bit::shr(qh, 2 as uint32) & (3 as uint32), 4 as uint32)) as int32) - 32) as dec32;
            dec32 q3 = ((((bit::shr(ql0, 4 as uint32) & (15 as uint32)) | bit::shl(bit::shr(qh, 4 as uint32) & (3 as uint32), 4 as uint32)) as int32) - 32) as dec32;
            dec32 q4 = ((((bit::shr(ql1, 4 as uint32) & (15 as uint32)) | bit::shl(bit::shr(qh, 6 as uint32) & (3 as uint32), 4 as uint32)) as int32) - 32) as dec32;
            s0 = s0 + q1 * x[xb + m];
            s1 = s1 + q2 * x[xb + 32 + m];
            s2 = s2 + q3 * x[xb + 64 + m];
            s3 = s3 + q4 * x[xb + 96 + m];
        }
        sum = sum + sc0 * s0 + sc1 * s1 + sc2 * s2 + sc3 * s3;
        b = b + 4;
    }
    return wg_sum(sum) + res[row];
}

shader f gpu_embed_q6k(int32 i, array<uint32> wq, array<dec32> ws) {
    int32 token = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 b = i / 256;
    int32 rem = i % 256;
    int32 n = rem / 128;
    int32 r128 = rem % 128;
    int32 grp = r128 / 32;
    int32 l = r128 % 32;
    int32 bidx = token * n_blocks + b;
    int32 qbase = bidx * 52;
    dec32 d = ws[bidx];
    uint32 l_shift = ((l % 4) * 8) as uint32;
    int32 ql_off = n * 64 + l + (grp % 2) * 32;
    uint32 ql = bit::shr(wq[qbase + ql_off / 4], l_shift) & (255 as uint32);
    uint32 qh = bit::shr(wq[qbase + 32 + (n * 32 + l) / 4], l_shift) & (255 as uint32);
    uint32 lo4 = ql & (15 as uint32);
    if (grp >= 2) { lo4 = bit::shr(ql, 4 as uint32) & (15 as uint32); }
    uint32 hi2 = bit::shr(qh, (grp * 2) as uint32) & (3 as uint32);
    dec32 qv = (((lo4 | bit::shl(hi2, 4 as uint32)) as int32) - 32) as dec32;
    int32 sub = n * 8 + grp * 2 + l / 16;
    dec32 sc = (((bit::shr(wq[qbase + 48 + sub / 4], ((sub % 4) * 8) as uint32) & (255 as uint32)) as int32) - 128) as dec32;
    return d * sc * qv;
}

shader f gpu_wg_q4k_matvec(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x) {
    int32 n_blocks = param(0).x as int32;
    int32 lid = local_id();
    int32 l = lid % 32;
    int32 pair = lid / 32;
    int32 j0 = pair * 2;
    int32 j1 = pair * 2 + 1;
    uint32 l_shift = ((l % 4) * 8) as uint32;
    int32 w_j0 = 4 + (j0 * 32 + l) / 4;
    int32 w_j1 = 4 + (j1 * 32 + l) / 4;
    int32 row_blk = row * n_blocks;
    dec32 sum = 0.0;
    for (int32 b = 0; b < n_blocks; b = b + 1) {
        int32 bidx = row_blk + b;
        int32 qbase = bidx * 36;
        dec32 d = ws[bidx * 2];
        dec32 dmin = ws[bidx * 2 + 1];
        uint32 sw = wq[qbase + pair];
        uint32 mw = wq[qbase + 2 + pair];
        dec32 s0 = ((sw & (255 as uint32)) as int32) as dec32;
        dec32 s1 = ((bit::shr(sw, 8 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 s2 = ((bit::shr(sw, 16 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 s3 = ((bit::shr(sw, 24 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 m0 = ((mw & (255 as uint32)) as int32) as dec32;
        dec32 m1 = ((bit::shr(mw, 8 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 m2 = ((bit::shr(mw, 16 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 m3 = ((bit::shr(mw, 24 as uint32) & (255 as uint32)) as int32) as dec32;
        uint32 qb0 = bit::shr(wq[qbase + w_j0], l_shift) & (255 as uint32);
        uint32 qb1 = bit::shr(wq[qbase + w_j1], l_shift) & (255 as uint32);
        dec32 q0 = ((qb0 & (15 as uint32)) as int32) as dec32;
        dec32 q1 = ((bit::shr(qb0, 4 as uint32) & (15 as uint32)) as int32) as dec32;
        dec32 q2 = ((qb1 & (15 as uint32)) as int32) as dec32;
        dec32 q3 = ((bit::shr(qb1, 4 as uint32) & (15 as uint32)) as int32) as dec32;
        int32 xb = b * 256 + pair * 128 + l;
        sum = sum + (d * s0 * q0 - dmin * m0) * x[xb]
            + (d * s1 * q1 - dmin * m1) * x[xb + 32]
            + (d * s2 * q2 - dmin * m2) * x[xb + 64]
            + (d * s3 * q3 - dmin * m3) * x[xb + 96];
    }
    return wg_sum(sum);
}

shader f gpu_wg_q4k_matvec_add(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x, array<dec32> res) {
    int32 n_blocks = param(0).x as int32;
    int32 lid = local_id();
    int32 l = lid % 32;
    int32 pair = lid / 32;
    int32 j0 = pair * 2;
    int32 j1 = pair * 2 + 1;
    uint32 l_shift = ((l % 4) * 8) as uint32;
    int32 w_j0 = 4 + (j0 * 32 + l) / 4;
    int32 w_j1 = 4 + (j1 * 32 + l) / 4;
    int32 row_blk = row * n_blocks;
    dec32 sum = 0.0;
    for (int32 b = 0; b < n_blocks; b = b + 1) {
        int32 bidx = row_blk + b;
        int32 qbase = bidx * 36;
        dec32 d = ws[bidx * 2];
        dec32 dmin = ws[bidx * 2 + 1];
        uint32 sw = wq[qbase + pair];
        uint32 mw = wq[qbase + 2 + pair];
        dec32 s0 = ((sw & (255 as uint32)) as int32) as dec32;
        dec32 s1 = ((bit::shr(sw, 8 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 s2 = ((bit::shr(sw, 16 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 s3 = ((bit::shr(sw, 24 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 m0 = ((mw & (255 as uint32)) as int32) as dec32;
        dec32 m1 = ((bit::shr(mw, 8 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 m2 = ((bit::shr(mw, 16 as uint32) & (255 as uint32)) as int32) as dec32;
        dec32 m3 = ((bit::shr(mw, 24 as uint32) & (255 as uint32)) as int32) as dec32;
        uint32 qb0 = bit::shr(wq[qbase + w_j0], l_shift) & (255 as uint32);
        uint32 qb1 = bit::shr(wq[qbase + w_j1], l_shift) & (255 as uint32);
        dec32 q0 = ((qb0 & (15 as uint32)) as int32) as dec32;
        dec32 q1 = ((bit::shr(qb0, 4 as uint32) & (15 as uint32)) as int32) as dec32;
        dec32 q2 = ((qb1 & (15 as uint32)) as int32) as dec32;
        dec32 q3 = ((bit::shr(qb1, 4 as uint32) & (15 as uint32)) as int32) as dec32;
        int32 xb = b * 256 + pair * 128 + l;
        sum = sum + (d * s0 * q0 - dmin * m0) * x[xb]
            + (d * s1 * q1 - dmin * m1) * x[xb + 32]
            + (d * s2 * q2 - dmin * m2) * x[xb + 64]
            + (d * s3 * q3 - dmin * m3) * x[xb + 96];
    }
    return wg_sum(sum) + res[row];
}

shader f gpu_embed_q4k(int32 i, array<uint32> wq, array<dec32> ws) {
    int32 token = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 b = i / 256;
    int32 rem = i % 256;
    int32 j = rem / 64;
    int32 r64 = rem % 64;
    int32 is_hi = r64 / 32;
    int32 l = r64 % 32;
    int32 bidx = token * n_blocks + b;
    int32 qbase = bidx * 36;
    dec32 d = ws[bidx * 2];
    dec32 dmin = ws[bidx * 2 + 1];
    int32 sub = j * 2 + is_hi;
    dec32 sc = ((bit::shr(wq[qbase + sub / 4], ((sub % 4) * 8) as uint32) & (255 as uint32)) as int32) as dec32;
    dec32 mn = ((bit::shr(wq[qbase + 2 + sub / 4], ((sub % 4) * 8) as uint32) & (255 as uint32)) as int32) as dec32;
    uint32 qb = bit::shr(wq[qbase + 4 + (j * 32 + l) / 4], ((l % 4) * 8) as uint32) & (255 as uint32);
    uint32 qn = qb & (15 as uint32);
    if (is_hi == 1) { qn = bit::shr(qb, 4 as uint32) & (15 as uint32); }
    return d * sc * ((qn as int32) as dec32) - dmin * mn;
}

shader f gpu_wg_q4_0_matvec(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x) {
    int32 n_blocks = param(0).x as int32;
    int32 n_words = n_blocks * 4;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 sum = 0.0;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 packed = wq[qbase + wi];
        int32 b = wi / 4;
        int32 sw = wi % 4;
        int32 xb = b * 32 + sw * 4;
        dec32 d = ws[sbase + b];
        dec32 bsum = ((((packed & (15 as uint32)) as int32) - 8) as dec32) * x[xb]
            + ((((bit::shr(packed, 4 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 16]
            + ((((bit::shr(packed, 8 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 1]
            + ((((bit::shr(packed, 12 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 17]
            + ((((bit::shr(packed, 16 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 2]
            + ((((bit::shr(packed, 20 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 18]
            + ((((bit::shr(packed, 24 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 3]
            + ((((bit::shr(packed, 28 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 19];
        sum = sum + d * bsum;
        wi = wi + 64;
    }
    return wg_sum(sum);
}

shader f gpu_wg_q4_0_matvec_add(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x, array<dec32> res) {
    int32 n_blocks = param(0).x as int32;
    int32 n_words = n_blocks * 4;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 sum = 0.0;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 packed = wq[qbase + wi];
        int32 b = wi / 4;
        int32 sw = wi % 4;
        int32 xb = b * 32 + sw * 4;
        dec32 d = ws[sbase + b];
        dec32 bsum = ((((packed & (15 as uint32)) as int32) - 8) as dec32) * x[xb]
            + ((((bit::shr(packed, 4 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 16]
            + ((((bit::shr(packed, 8 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 1]
            + ((((bit::shr(packed, 12 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 17]
            + ((((bit::shr(packed, 16 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 2]
            + ((((bit::shr(packed, 20 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 18]
            + ((((bit::shr(packed, 24 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 3]
            + ((((bit::shr(packed, 28 as uint32) & (15 as uint32)) as int32) - 8) as dec32) * x[xb + 19];
        sum = sum + d * bsum;
        wi = wi + 64;
    }
    return wg_sum(sum) + res[row];
}

shader f gpu_embed_q4_0(int32 i, array<uint32> wq, array<dec32> ws) {
    int32 token = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 b = i / 32;
    int32 rem = i % 32;
    int32 l = rem % 16;
    int32 bidx = token * n_blocks + b;
    uint32 qb = bit::shr(wq[bidx * 4 + l / 4], ((l % 4) * 8) as uint32) & (255 as uint32);
    uint32 qn = qb & (15 as uint32);
    if (rem >= 16) { qn = bit::shr(qb, 4 as uint32) & (15 as uint32); }
    return ws[bidx] * (((qn as int32) - 8) as dec32);
}

shader f gpu_wg_q8_0_matvec(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x) {
    int32 n_blocks = param(0).x as int32;
    int32 n_words = n_blocks * 8;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 sum = 0.0;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 packed = wq[qbase + wi];
        int32 j = wi * 4;
        dec32 a0 = (((packed & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a1 = (((bit::shr(packed, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a2 = (((bit::shr(packed, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a3 = (((bit::shr(packed, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        sum = sum + (a0 * x[j] + a1 * x[j + 1] + a2 * x[j + 2] + a3 * x[j + 3]) * ws[sbase + wi / 8];
        wi = wi + 64;
    }
    return wg_sum(sum);
}

shader f gpu_wg_q8_0_matvec_add(int32 row, array<uint32> wq, array<dec32> ws, array<dec32> x, array<dec32> res) {
    int32 n_blocks = param(0).x as int32;
    int32 n_words = n_blocks * 8;
    int32 lid = local_id();
    int32 qbase = row * n_words;
    int32 sbase = row * n_blocks;
    dec32 sum = 0.0;
    int32 wi = lid;
    while (wi < n_words) {
        uint32 packed = wq[qbase + wi];
        int32 j = wi * 4;
        dec32 a0 = (((packed & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a1 = (((bit::shr(packed, 8 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a2 = (((bit::shr(packed, 16 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        dec32 a3 = (((bit::shr(packed, 24 as uint32) & (255 as uint32)) as int32) - 128) as dec32;
        sum = sum + (a0 * x[j] + a1 * x[j + 1] + a2 * x[j + 2] + a3 * x[j + 3]) * ws[sbase + wi / 8];
        wi = wi + 64;
    }
    return wg_sum(sum) + res[row];
}

shader f gpu_embed_q8_0(int32 i, array<uint32> wq, array<dec32> ws) {
    int32 token = param(0).x as int32;
    int32 n_blocks = param(0).y as int32;
    int32 b = i / 32;
    int32 rem = i % 32;
    int32 bidx = token * n_blocks + b;
    uint32 qb = bit::shr(wq[bidx * 8 + rem / 4], ((rem % 4) * 8) as uint32) & (255 as uint32);
    return ws[bidx] * (((qb as int32) - 128) as dec32);
}

struct GgufTensor {
    Buffer wq;
    Buffer ws;
    int64 qtype;
    int64 rows;
    int64 cols;
}

struct Config {
    string name;
    int64 dim;
    int64 q_dim;
    int64 hidden_dim;
    int64 n_layers;
    int64 n_heads;
    int64 n_kv_heads;
    int64 head_size;
    int64 kv_dim;
    int64 kv_mul;
    int64 vocab_size;
    int64 max_seq_len;
    dec64 rope_theta;
    dec64 rms_eps;
    int64 tie_embeddings;
    int64 im_start_id;
    int64 im_end_id;
    int64 eos_id;
    int64 arch_type;
    int64 bos_id;
    int64 conv_kernel;
    int64 has_qk_norm;
    int64 rope_type;
    int64 chat_format;
    int64 sys_start_id;
    int64 sys_end_id;
    int64 inst_start_id;
    int64 inst_end_id;
    array<int64> layer_types;
    array<int64> attn_idx;
    array<int64> conv_idx;
    int64 n_attn;
    int64 n_conv;
}

struct Tokenizer {
    array<int64> byte_to_tid;
    array<string> vocab;
    map<int64, int64> merges;
}

struct Q8 {
    shared<int8> q;
    shared<dec32> s;
}

struct LlmModel {
    Config cfg;
    Tokenizer tok;

    Q8 token_emb;
    shared<dec32> rms_att;
    shared<dec32> rms_ffn;
    Q8 wq;
    Q8 wk;
    Q8 wv;
    Q8 wo;
    Q8 w1;
    Q8 w2;
    Q8 w3;
    shared<dec32> rms_final;
    Q8 lm_head;
    shared<dec32> q_norm;
    shared<dec32> k_norm;
    shared<dec32> conv_w;
    Q8 conv_in;
    Q8 conv_out;

    array<dec32> rope_cos;
    array<dec32> rope_sin;

    int64 n_workers;
    string path;

    int64 gpu_mode;
    bool use_gpu;
    bool gpu_lm_ready;
    bool gpu_ready;
    array<Buffer> gpu_wqkv;
    array<Buffer> gpu_wo;
    array<Buffer> gpu_conv_in;
    array<Buffer> gpu_conv_out;
    array<Buffer> gpu_w1;
    array<Buffer> gpu_w2;
    array<Buffer> gpu_w3;
    array<Buffer> gpu_lm_head;
    array<Buffer> gpu_emb;
    array<Buffer> gpu_hyb;
    array<Buffer> gpu_ranges;
    array<Buffer> gpu_aux;
    array<Buffer> gpu_k_cache;
    array<Buffer> gpu_v_cache;
    array<Buffer> gpu_conv_s0;
    array<Buffer> gpu_conv_s1;
    array<array<dec64>> gpu_rms_params;
    array<array<dec64>> gpu_qkr_params;
    array<array<dec64>> gpu_cv_params;
    array<int64> gpu_graphs;
    array<Buffer> gpu_step;
    array<Buffer> gpu_pre;

    bool is_gguf;
    string gguf_path;
    int64 gguf_emb_off;
    int64 gguf_emb_type;
    bool gguf_emb_on_cpu;
    GgufTensor gguf_emb;
    GgufTensor gguf_lm_head;
    array<Buffer> gguf_rms_att;
    array<Buffer> gguf_rms_ffn;
    array<GgufTensor> gguf_wq;
    array<GgufTensor> gguf_wk;
    array<GgufTensor> gguf_wv;
    array<GgufTensor> gguf_wo;
    array<GgufTensor> gguf_w1;
    array<GgufTensor> gguf_w2;
    array<GgufTensor> gguf_w3;
}

struct Session {
    shared<dec32> x;
    shared<dec32> xb;
    shared<dec32> xb2;
    shared<dec32> hb;
    shared<dec32> hb2;
    shared<dec32> q;
    shared<dec32> k;
    shared<dec32> v;
    shared<dec32> bcx;
    shared<dec32> logits;

    shared<dec32> key_cache;
    shared<dec32> val_cache;
    array<dec32> conv_s0;
    array<dec32> conv_s1;

    int64 pos;
    array<int64> recent_tokens;
    Rng rng;
    shared<dec32> top;
    int64 gpu_k;
    int64 gpu_top_n;
    int64 prof_rec_ns;
    int64 prof_gpu_ns;
    int64 prof_read_ns;
    int64 prof_steps;
}

extern f _llm_threads(int64 n) -> int64 = "xi_llm_threads";
extern f _llm_matmul(shared<int8> q, int64 q_off, shared<dec32> s, int64 s_off, int64 rows, int64 cols,
                     shared<dec32> x, int64 x_off, int64 xs, int64 t,
                     shared<dec32> out, int64 out_off, int64 os, int64 add) -> void = "xi_llm_matmul";
extern f _llm_matmul3(shared<int8> q1, int64 q1_off, shared<dec32> s1, int64 s1_off, int64 rows1, shared<dec32> out1, int64 out1_off, int64 os1,
                      shared<int8> q2, int64 q2_off, shared<dec32> s2, int64 s2_off, int64 rows2, shared<dec32> out2, int64 out2_off, int64 os2,
                      shared<int8> q3, int64 q3_off, shared<dec32> s3, int64 s3_off, int64 rows3, shared<dec32> out3, int64 out3_off, int64 os3,
                      int64 cols, shared<dec32> x, int64 x_off, int64 xs, int64 t) -> void = "xi_llm_matmul3";
extern f _llm_swiglu(shared<int8> q1, int64 q1_off, shared<dec32> s1, int64 s1_off,
                     shared<int8> q3, int64 q3_off, shared<dec32> s3, int64 s3_off,
                     int64 rows, int64 cols, shared<dec32> x, int64 x_off, int64 xs, int64 t,
                     shared<dec32> out, int64 out_off, shared<dec32> tmp, int64 tmp_off, int64 os) -> void = "xi_llm_swiglu";
extern f _llm_dequant_row(shared<int8> q, int64 q_off, shared<dec32> s, int64 s_off, int64 cols, int64 row,
                          shared<dec32> out, int64 out_off) -> void = "xi_llm_dequant_row";
extern f _llm_attention(shared<dec32> q, int64 q_off, int64 qs, shared<dec32> kc, shared<dec32> vc, int64 cache_off,
                        shared<dec32> out, int64 out_off, int64 os,
                        int64 heads, int64 kv_heads, int64 head_size, int64 pos0, int64 t, dec64 scale) -> void = "xi_llm_attention";
extern f _llm_load_f32(string path, int64 off, shared<dec32> dst, int64 dst_off, int64 count) -> int64 = "xi_llm_load_f32";
extern f _llm_load_q8(string path, int64 off, shared<int8> q, int64 q_off, shared<dec32> s, int64 s_off, int64 count) -> int64 = "xi_llm_load_q8";
extern f _llm_close() -> void = "xi_llm_close";
extern f _llm_read_head(string path, int64 len) -> array<uint8> = "xi_llm_read_head";
extern f _gfx_q8i_rows(shared<int8> q1, int64 q1_off, shared<dec32> s1, int64 s1_off, int64 rows1,
                       shared<int8> q2, int64 q2_off, shared<dec32> s2, int64 s2_off, int64 rows2,
                       shared<int8> q3, int64 q3_off, shared<dec32> s3, int64 s3_off, int64 rows3,
                       int64 cols) -> array<int32> = "xi_gfx_buffer_q8i_rows";

const int64 PREFILL_BLOCK = 32;
const int64 GPU_TOPK_MAX = 128;
const int64 GPU_TOPK_CHUNK = 4096;
const int64 GPU_PREFILL = 64;

priv f q8_new(int64 n) {
    int64 groups = math::div(n, 64) as int64;
    if (groups < 1) { groups = 1; }
    shared<int8> q = thread::shared(groups * 64);
    shared<dec32> sc = thread::shared(groups);
    return Q8 { q: q, s: sc };
}

priv f q8_matmul(Q8 w, int64 w_off, int64 rows, int64 cols, shared<dec32> x, int64 x_off, int64 xs, int64 t,
                 shared<dec32> out, int64 out_off, int64 os, bool add) {
    int64 a = 0;
    if (add) { a = 1; }
    inference::_llm_matmul(w.q, w_off, w.s, math::div(w_off, 64) as int64, rows, cols, x, x_off, xs, t, out, out_off, os, a);
}

priv f q8_to_gpu(Q8 w, int64 w_off, int64 rows, int64 cols) {
    array<int32> ids = inference::_gfx_q8i_rows(w.q, w_off, w.s, math::div(w_off, 64) as int64, rows,
                                             w.q, 0, w.s, 0, 0, w.q, 0, w.s, 0, 0, cols);
    return [Buffer { id: ids[0] }, Buffer { id: ids[1] }];
}

priv f copy_shared(shared<dec32> dst, int64 d_off, shared<dec32> src, int64 s_off, int64 n) {
    int64 n8 = n - (n % 8);
    int64 i = 0;
    while (i < n8) {
        simd::store(dst, d_off + i, simd::load(src, s_off + i, 8));
        i = i + 8;
    }
    while (i < n) {
        dst[d_off + i] = src[s_off + i];
        i = i + 1;
    }
}

f list_models(string dir) {
    array<string> found = [];
    if (!os::is_dir(dir)) { return found; }
    array<string> files = res::or(os::read_dir_files(dir), []);
    for fname in files {
        string low = str::lower(fname);
        if (str::ends_with(low, ".ximodel") || str::ends_with(low, ".gguf")) {
            arr::push(found, os::path_join(dir, fname));
        }
    }
    arr::sort(found);
    return found;
}

priv f gguf_empty_tensor() {
    return GgufTensor { wq: Buffer { id: -1 }, ws: Buffer { id: -1 }, qtype: -1, rows: 0, cols: 0 };
}

priv f gguf_read_str(ref ByteReader r) {
    int64 n = r.u64le() as int64;
    if (n <= 0) { return ""; }
    return r.text(n as int);
}

priv f gguf_skip_val(ref ByteReader r, int64 vtype) {
    if (vtype == 0 || vtype == 1 || vtype == 7) { r.skip(1); return; }
    if (vtype == 2 || vtype == 3) { r.skip(2); return; }
    if (vtype == 4 || vtype == 5 || vtype == 6) { r.skip(4); return; }
    if (vtype == 10 || vtype == 11 || vtype == 12) { r.skip(8); return; }
    if (vtype == 8) {
        int64 n = r.u64le() as int64;
        if (n > 0) { r.skip(n as int); }
        return;
    }
    if (vtype == 9) {
        int64 etype = r.u32le() as int64;
        int64 cnt = r.u64le() as int64;
        if (etype == 0 || etype == 1 || etype == 7) { r.skip(cnt as int); return; }
        if (etype == 2 || etype == 3) { r.skip((cnt * 2) as int); return; }
        if (etype == 4 || etype == 5 || etype == 6) { r.skip((cnt * 4) as int); return; }
        if (etype == 10 || etype == 11 || etype == 12) { r.skip((cnt * 8) as int); return; }
        for (int64 i = 0; i < cnt; i = i + 1) {
            gguf_skip_val(r, etype);
        }
    }
}

priv f gguf_read_int(ref ByteReader r, int64 vtype) {
    if (vtype == 0) { return r.u8() as int64; }
    if (vtype == 1) { return r.i8() as int64; }
    if (vtype == 2) { return r.u16le() as int64; }
    if (vtype == 3) { return r.i16le() as int64; }
    if (vtype == 4) { return r.u32le() as int64; }
    if (vtype == 5) { return r.i32le() as int64; }
    if (vtype == 10) { return r.u64le() as int64; }
    if (vtype == 11) { return r.i64le() as int64; }
    if (vtype == 7) { return r.u8() as int64; }
    gguf_skip_val(r, vtype);
    return 0 as int64;
}

priv f gguf_read_float(ref ByteReader r, int64 vtype) {
    if (vtype == 6) { return r.f32le(); }
    if (vtype == 12) { return r.f64le(); }
    return gguf_read_int(r, vtype) as dec64;
}

priv f build_gpt2_u2b() {
    map<int64, int64> u2b = map::new();
    array<bool> direct = [];
    arr::fill(direct, false, 256);
    for (int64 b = 33; b <= 126; b = b + 1) { direct[b] = true; map::set(u2b, b, b); }
    for (int64 b = 161; b <= 172; b = b + 1) { direct[b] = true; map::set(u2b, b, b); }
    for (int64 b = 174; b <= 255; b = b + 1) { direct[b] = true; map::set(u2b, b, b); }
    int64 next_cp = 256;
    for (int64 b = 0; b < 256; b = b + 1) {
        if (!direct[b]) {
            map::set(u2b, next_cp, b);
            next_cp = next_cp + 1;
        }
    }
    return u2b;
}

priv f gpt2_decode_token(string raw, map<int64, int64> u2b) {
    array<uint8> bs = str::to_bytes(raw);
    int64 n = arr::len(bs) as int64;
    array<uint8> out = [];
    int64 i = 0;
    while (i < n) {
        int64 b0 = bs[i] as int64;
        int64 cp = b0;
        if (b0 < 128) {
            i = i + 1;
        } else if (b0 >= 192 && b0 < 224 && i + 1 < n) {
            int64 b1 = bs[i + 1] as int64;
            cp = (b0 - 192) * 64 + (b1 - 128);
            i = i + 2;
        } else {
            arr::push(out, bs[i]);
            i = i + 1;
            continue;
        }
        int64 mapped = map::get_or(u2b, cp, -1);
        if (mapped >= 0) {
            arr::push(out, mapped as uint8);
        } else {
            if (b0 < 128) {
                arr::push(out, b0 as uint8);
            } else {
                arr::push(out, bs[i - 2]);
                arr::push(out, bs[i - 1]);
            }
        }
    }
    return str::from_bytes(out);
}

priv f gguf_stream_tensor(string path, int64 abs_off, int64 rows, int64 cols, int64 qtype) {
    if (qtype == 0 || qtype == 1) {
        Buffer wb = gfx::buffer_gguf_f32(path, abs_off, rows * cols, qtype as int32);
        return GgufTensor { wq: wb, ws: Buffer { id: -1 }, qtype: 0, rows: rows, cols: cols };
    }
    array<Buffer> pair = gfx::buffer_gguf_quant(path, abs_off, rows, cols, qtype as int32);
    return GgufTensor { wq: pair[0], ws: pair[1], qtype: qtype, rows: rows, cols: cols };
}

f load_gguf(string path) {
    int64 hdr_limit = 16 * 1024 * 1024;
    array<uint8> hdr = gfx::read_file_slice(path, 0, hdr_limit);
    if (arr::len(hdr) < 24) {
        return res::err("Failed to read GGUF header from: " + path);
    }
    ByteReader r = bytes::reader(hdr);
    string magic = r.text(4);
    if (magic != "GGUF") {
        return res::err("Invalid GGUF magic header");
    }
    int64 ver = r.u32le() as int64;
    if (ver < 2 || ver > 3) {
        return res::err("Unsupported GGUF version: " + str::from_num(ver));
    }
    int64 n_tensors = r.u64le() as int64;
    int64 n_kv = r.u64le() as int64;

    string arch = "llama";
    string name = path;
    int64 dim = 0;
    int64 hidden_dim = 0;
    int64 n_layers = 0;
    int64 n_heads = 0;
    int64 n_kv_heads = 0;
    int64 head_size = 0;
    int64 max_seq_len = 2048;
    dec64 rope_theta = 10000.0;
    dec64 rms_eps = 0.00001;
    int64 alignment = 32;
    int64 bos_id = 1;
    int64 eos_id = 2;
    string tok_model = "gpt2";
    array<string> raw_tokens = [];
    array<string> raw_merges = [];

    for (int64 kvi = 0; kvi < n_kv; kvi = kvi + 1) {
        string key = gguf_read_str(r);
        int64 vtype = r.u32le() as int64;
        if (key == "general.architecture") {
            arch = gguf_read_str(r);
        } else if (key == "general.name") {
            name = gguf_read_str(r);
        } else if (key == "general.alignment") {
            alignment = gguf_read_int(r, vtype);
        } else if (str::ends_with(key, ".embedding_length")) {
            dim = gguf_read_int(r, vtype);
        } else if (str::ends_with(key, ".feed_forward_length")) {
            hidden_dim = gguf_read_int(r, vtype);
        } else if (str::ends_with(key, ".block_count")) {
            n_layers = gguf_read_int(r, vtype);
        } else if (str::ends_with(key, ".attention.head_count")) {
            n_heads = gguf_read_int(r, vtype);
        } else if (str::ends_with(key, ".attention.head_count_kv")) {
            n_kv_heads = gguf_read_int(r, vtype);
        } else if (str::ends_with(key, ".attention.key_length")) {
            head_size = gguf_read_int(r, vtype);
        } else if (str::ends_with(key, ".context_length")) {
            int64 ctx = gguf_read_int(r, vtype);
            if (ctx > 0 && ctx < max_seq_len) { max_seq_len = ctx; }
        } else if (str::ends_with(key, ".rope.freq_base")) {
            rope_theta = gguf_read_float(r, vtype);
        } else if (str::ends_with(key, ".attention.layer_norm_rms_epsilon")) {
            rms_eps = gguf_read_float(r, vtype);
        } else if (key == "tokenizer.ggml.model") {
            tok_model = gguf_read_str(r);
        } else if (key == "tokenizer.ggml.bos_token_id") {
            bos_id = gguf_read_int(r, vtype);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            eos_id = gguf_read_int(r, vtype);
        } else if (key == "tokenizer.ggml.tokens") {
            int64 etype = r.u32le() as int64;
            int64 cnt = r.u64le() as int64;
            for (int64 ti = 0; ti < cnt; ti = ti + 1) {
                arr::push(raw_tokens, gguf_read_str(r));
            }
        } else if (key == "tokenizer.ggml.merges") {
            int64 etype = r.u32le() as int64;
            int64 cnt = r.u64le() as int64;
            for (int64 mi = 0; mi < cnt; mi = mi + 1) {
                arr::push(raw_merges, gguf_read_str(r));
            }
        } else {
            gguf_skip_val(r, vtype);
        }
    }

    if (!r.ok()) {
        return res::err("Failed parsing GGUF metadata (header > 16MB?): " + r.err);
    }

    map<string, int64> t_off = map::new();
    map<string, int64> t_type = map::new();
    map<string, int64> t_d0 = map::new();
    map<string, int64> t_d1 = map::new();
    for (int64 ti = 0; ti < n_tensors; ti = ti + 1) {
        string tname = gguf_read_str(r);
        int64 nd = r.u32le() as int64;
        int64 d0 = 1;
        int64 d1 = 1;
        for (int64 di = 0; di < nd; di = di + 1) {
            int64 dval = r.u64le() as int64;
            if (di == 0) { d0 = dval; }
            if (di == 1) { d1 = dval; }
        }
        int64 gtype = r.u32le() as int64;
        int64 off = r.u64le() as int64;
        map::set(t_off, tname, off);
        map::set(t_type, tname, gtype);
        map::set(t_d0, tname, d0);
        map::set(t_d1, tname, d1);
    }
    if (!r.ok()) {
        return res::err("Failed parsing GGUF tensor table: " + r.err);
    }

    int64 hdr_end = r.pos as int64;
    int64 rem_al = hdr_end % alignment;
    int64 data_start = hdr_end;
    if (rem_al != 0) { data_start = hdr_end + (alignment - rem_al); }

    if (n_kv_heads <= 0) { n_kv_heads = n_heads; }
    if (head_size <= 0) { head_size = math::div(dim, n_heads) as int64; }
    if (n_layers >= 32 && dim >= 4096 && max_seq_len > 1024) {
        max_seq_len = 1024;
    }
    int64 q_dim = n_heads * head_size;
    int64 kv_dim = n_kv_heads * head_size;
    int64 kv_mul = math::div(n_heads, n_kv_heads) as int64;
    int64 vocab_size = arr::len(raw_tokens) as int64;

    map<int64, int64> u2b = build_gpt2_u2b();
    array<int64> byte_to_tid = [];
    arr::fill(byte_to_tid, 0 as int64, 256);
    array<string> vocab = [];
    map<string, int64> raw_to_tid = map::new();

    int64 im_start_id = -1;
    int64 im_end_id = -1;
    int64 sys_start_id = -1;
    int64 sys_end_id = -1;
    int64 inst_start_id = -1;
    int64 inst_end_id = -1;

    for (int64 tid = 0; tid < vocab_size; tid = tid + 1) {
        string raw = raw_tokens[tid];
        map::set(raw_to_tid, raw, tid);
        if (raw == "<|im_start|>") { im_start_id = tid; }
        else if (raw == "<|im_end|>") { im_end_id = tid; }
        else if (raw == "[SYSTEM_PROMPT]") { sys_start_id = tid; }
        else if (raw == "[/SYSTEM_PROMPT]") { sys_end_id = tid; }
        else if (raw == "[INST]") { inst_start_id = tid; }
        else if (raw == "[/INST]") { inst_end_id = tid; }

        string dec_tok = raw;
        if (tok_model == "gpt2") {
            dec_tok = gpt2_decode_token(raw, u2b);
            array<uint8> dbs = str::to_bytes(dec_tok);
            if (arr::len(dbs) == 1) {
                int64 bval = dbs[0] as int64;
                if (byte_to_tid[bval] == 0) {
                    byte_to_tid[bval] = tid;
                }
            }
        }
        arr::push(vocab, dec_tok);
    }

    map<int64, int64> merges = map::new();
    int64 n_merges = arr::len(raw_merges) as int64;
    for (int64 mi = 0; mi < n_merges; mi = mi + 1) {
        string ms = raw_merges[mi];
        int sp = str::find(ms, " ");
        if (sp > 0) {
            string sa = str::substr(ms, 0, sp);
            string sb = str::substr(ms, sp + 1, str::len(ms) - sp - 1);
            int64 aid = map::get_or(raw_to_tid, sa, -1);
            int64 bid = map::get_or(raw_to_tid, sb, -1);
            if (aid >= 0 && bid >= 0) {
                int64 oid = map::get_or(raw_to_tid, sa + sb, -1);
                if (oid >= 0) {
                    map::set(merges, aid * 1000000 + bid, mi * 1000000 + oid);
                }
            }
        }
    }
    Tokenizer tok = Tokenizer { byte_to_tid: byte_to_tid, vocab: vocab, merges: merges };

    int64 chat_format = 0;
    if (inst_start_id >= 0 && inst_end_id >= 0) {
        chat_format = 1;
    }
    int64 rope_type = 0;
    if (arch == "llama" || arch == "mistral") {
        rope_type = 1;
    }

    array<int64> layer_types = [];
    array<int64> attn_idx = [];
    array<int64> conv_idx = [];
    for (int64 l = 0; l < n_layers; l = l + 1) {
        arr::push(layer_types, 0 as int64);
        arr::push(attn_idx, l);
        arr::push(conv_idx, -1 as int64);
    }

    bool has_output = map::get_or(t_off, "output.weight", -1) >= 0;
    int64 tie_emb = 1;
    if (has_output) { tie_emb = 0; }

    Config cfg = Config {
        name: name,
        dim: dim,
        q_dim: q_dim,
        hidden_dim: hidden_dim,
        n_layers: n_layers,
        n_heads: n_heads,
        n_kv_heads: n_kv_heads,
        head_size: head_size,
        kv_dim: kv_dim,
        kv_mul: kv_mul,
        vocab_size: vocab_size,
        max_seq_len: max_seq_len,
        rope_theta: rope_theta,
        rms_eps: rms_eps,
        tie_embeddings: tie_emb,
        im_start_id: im_start_id,
        im_end_id: im_end_id,
        eos_id: eos_id,
        arch_type: 0,
        bos_id: bos_id,
        conv_kernel: 0,
        has_qk_norm: 0,
        rope_type: rope_type,
        chat_format: chat_format,
        sys_start_id: sys_start_id,
        sys_end_id: sys_end_id,
        inst_start_id: inst_start_id,
        inst_end_id: inst_end_id,
        layer_types: layer_types,
        attn_idx: attn_idx,
        conv_idx: conv_idx,
        n_attn: n_layers,
        n_conv: 0
    };

    int64 half = math::div(head_size, 2) as int64;
    array<dec32> rope_cos = [];
    array<dec32> rope_sin = [];
    arr::fill(rope_cos, 0.0 as dec32, (max_seq_len * half) as int);
    arr::fill(rope_sin, 0.0 as dec32, (max_seq_len * half) as int);
    array<dec64> inv_freq = [];
    for (int64 i = 0; i < half; i = i + 1) {
        dec64 exp_val = ((2 * i) as dec64) / (head_size as dec64);
        arr::push(inv_freq, 1.0 / math::pow(rope_theta, exp_val));
    }
    for (int64 p = 0; p < max_seq_len; p = p + 1) {
        int64 base = p * half;
        for (int64 i = 0; i < half; i = i + 1) {
            dec64 ang = (p as dec64) * inv_freq[i];
            rope_cos[base + i] = math::cos(ang) as dec32;
            rope_sin[base + i] = math::sin(ang) as dec32;
        }
    }

    io::wrtl << "Streaming GGUF tensors directly into Vulkan VRAM (" << str::from_num(n_layers) << "L, dim=" << str::from_num(dim) << ", q_dim=" << str::from_num(q_dim) << ", vocab=" << str::from_num(vocab_size) << ") ...";
    io::flush();

    int64 emb_abs_off = data_start + map::get_or(t_off, "token_embd.weight", 0);
    int64 emb_qtype = map::get_or(t_type, "token_embd.weight", 0);
    bool emb_on_cpu = has_output;
    GgufTensor g_emb = gguf_empty_tensor();
    if (!emb_on_cpu) {
        g_emb = gguf_stream_tensor(path, emb_abs_off, vocab_size, dim, emb_qtype);
    }
    GgufTensor g_lm = g_emb;
    if (has_output) {
        g_lm = gguf_stream_tensor(path, data_start + map::get_or(t_off, "output.weight", 0), vocab_size, dim, map::get_or(t_type, "output.weight", 0));
    }
    Buffer g_rms_fin = gfx::buffer_gguf_f32(path, data_start + map::get_or(t_off, "output_norm.weight", 0), dim, map::get_or(t_type, "output_norm.weight", 0) as int32);

    array<Buffer> gguf_rms_att = [];
    array<Buffer> gguf_rms_ffn = [];
    array<GgufTensor> gguf_wq = [];
    array<GgufTensor> gguf_wk = [];
    array<GgufTensor> gguf_wv = [];
    array<GgufTensor> gguf_wo = [];
    array<GgufTensor> gguf_w1 = [];
    array<GgufTensor> gguf_w2 = [];
    array<GgufTensor> gguf_w3 = [];
    array<Buffer> gpu_k_cache = [];
    array<Buffer> gpu_v_cache = [];

    for (int64 l = 0; l < n_layers; l = l + 1) {
        string pfx = "blk." + str::from_num(l) + ".";
        string k_ra = pfx + "attn_norm.weight";
        string k_rf = pfx + "ffn_norm.weight";
        string k_wq = pfx + "attn_q.weight";
        string k_wk = pfx + "attn_k.weight";
        string k_wv = pfx + "attn_v.weight";
        string k_wo = pfx + "attn_output.weight";
        string k_w1 = pfx + "ffn_gate.weight";
        string k_w2 = pfx + "ffn_down.weight";
        string k_w3 = pfx + "ffn_up.weight";

        arr::push(gguf_rms_att, gfx::buffer_gguf_f32(path, data_start + map::get_or(t_off, k_ra, 0), dim, map::get_or(t_type, k_ra, 0) as int32));
        arr::push(gguf_rms_ffn, gfx::buffer_gguf_f32(path, data_start + map::get_or(t_off, k_rf, 0), dim, map::get_or(t_type, k_rf, 0) as int32));
        arr::push(gguf_wq, gguf_stream_tensor(path, data_start + map::get_or(t_off, k_wq, 0), q_dim, dim, map::get_or(t_type, k_wq, 0)));
        arr::push(gguf_wk, gguf_stream_tensor(path, data_start + map::get_or(t_off, k_wk, 0), kv_dim, dim, map::get_or(t_type, k_wk, 0)));
        arr::push(gguf_wv, gguf_stream_tensor(path, data_start + map::get_or(t_off, k_wv, 0), kv_dim, dim, map::get_or(t_type, k_wv, 0)));
        arr::push(gguf_wo, gguf_stream_tensor(path, data_start + map::get_or(t_off, k_wo, 0), dim, q_dim, map::get_or(t_type, k_wo, 0)));
        arr::push(gguf_w1, gguf_stream_tensor(path, data_start + map::get_or(t_off, k_w1, 0), hidden_dim, dim, map::get_or(t_type, k_w1, 0)));
        arr::push(gguf_w2, gguf_stream_tensor(path, data_start + map::get_or(t_off, k_w2, 0), dim, hidden_dim, map::get_or(t_type, k_w2, 0)));
        arr::push(gguf_w3, gguf_stream_tensor(path, data_start + map::get_or(t_off, k_w3, 0), hidden_dim, dim, map::get_or(t_type, k_w3, 0)));
        arr::push(gpu_k_cache, gfx::zeros_dec32((max_seq_len * kv_dim) as int));
        arr::push(gpu_v_cache, gfx::zeros_dec32((max_seq_len * kv_dim) as int));
        if ((l + 1) % 8 == 0 || l + 1 == n_layers) {
            io::wrtl << "  streamed layer " << str::from_num(l + 1) << "/" << str::from_num(n_layers);
            io::flush();
        }
    }

    array<Buffer> gpu_ranges = [
        gfx::range(dim as int),
        gfx::range(q_dim as int),
        gfx::range(kv_dim as int),
        gfx::range(hidden_dim as int),
        gfx::range(vocab_size as int),
        gfx::range((n_heads * max_seq_len) as int)
    ];

    array<Buffer> gpu_aux = [
        g_rms_fin,
        gfx::buffer_dec32(rope_cos),
        gfx::buffer_dec32(rope_sin),
        gfx::zeros_dec32(dim as int),
        gfx::zeros_dec32(dim as int),
        gfx::zeros_dec32(dim as int),
        gfx::zeros_dec32(q_dim as int),
        gfx::zeros_dec32(q_dim as int),
        gfx::zeros_dec32(kv_dim as int),
        gfx::zeros_dec32(kv_dim as int),
        gfx::zeros_dec32(kv_dim as int),
        gfx::zeros_dec32(q_dim as int),
        gfx::zeros_dec32(hidden_dim as int),
        gfx::zeros_dec32(hidden_dim as int),
        gfx::zeros_dec32(hidden_dim as int),
        gfx::zeros_dec32(vocab_size as int),
        gfx::zeros_dec32((n_heads * max_seq_len) as int)
    ];

    array<array<dec64>> gpu_rms_params = [gpu_params4(dim as dec64, 0.0, rms_eps, 0.0)];

    shared<dec32> dummy_sh = thread::shared(1);
    Q8 dummy_q8 = q8_new(64);
    array<Buffer> eb1 = [];
    array<Buffer> eb2 = [];
    array<Buffer> eb3 = [];
    array<Buffer> eb4 = [];
    array<Buffer> eb5 = [];
    array<Buffer> eb6 = [];
    array<Buffer> eb7 = [];
    array<Buffer> eb8 = [];
    array<Buffer> eb9 = [];
    array<Buffer> eb10 = [];

    return res::ok(LlmModel {
        cfg: cfg,
        tok: tok,
        token_emb: dummy_q8,
        rms_att: dummy_sh,
        rms_ffn: dummy_sh,
        wq: dummy_q8,
        wk: dummy_q8,
        wv: dummy_q8,
        wo: dummy_q8,
        w1: dummy_q8,
        w2: dummy_q8,
        w3: dummy_q8,
        rms_final: dummy_sh,
        lm_head: dummy_q8,
        q_norm: dummy_sh,
        k_norm: dummy_sh,
        conv_w: dummy_sh,
        conv_in: dummy_q8,
        conv_out: dummy_q8,
        rope_cos: rope_cos,
        rope_sin: rope_sin,
        n_workers: 0,
        path: path,
        gpu_mode: 2,
        use_gpu: true,
        gpu_lm_ready: true,
        gpu_ready: true,
        gpu_wqkv: eb1,
        gpu_wo: eb2,
        gpu_conv_in: eb3,
        gpu_conv_out: eb4,
        gpu_w1: eb5,
        gpu_w2: eb6,
        gpu_w3: eb7,
        gpu_lm_head: eb8,
        gpu_emb: [],
        gpu_hyb: [],
        gpu_ranges: gpu_ranges,
        gpu_aux: gpu_aux,
        gpu_k_cache: gpu_k_cache,
        gpu_v_cache: gpu_v_cache,
        gpu_conv_s0: eb9,
        gpu_conv_s1: eb10,
        gpu_rms_params: gpu_rms_params,
        gpu_qkr_params: [],
        gpu_cv_params: [],
        gpu_graphs: [],
        gpu_step: [],
        gpu_pre: [],
        is_gguf: true,
        gguf_path: path,
        gguf_emb_off: emb_abs_off,
        gguf_emb_type: emb_qtype,
        gguf_emb_on_cpu: emb_on_cpu,
        gguf_emb: g_emb,
        gguf_lm_head: g_lm,
        gguf_rms_att: gguf_rms_att,
        gguf_rms_ffn: gguf_rms_ffn,
        gguf_wq: gguf_wq,
        gguf_wk: gguf_wk,
        gguf_wv: gguf_wv,
        gguf_wo: gguf_wo,
        gguf_w1: gguf_w1,
        gguf_w2: gguf_w2,
        gguf_w3: gguf_w3
    });
}

priv f load_q8(string path, int64 off, Q8 w, int64 w_off, int64 count) {
    return inference::_llm_load_q8(path, off, w.q, w_off, w.s, math::div(w_off, 64) as int64, count);
}

priv f cpu_threads() {
    int64 n = math::div(thread::cores() as int64, 2) as int64;
    if (n < 1) { n = 1; }
    return n;
}

f load(string path) {
    if (str::ends_with(str::lower(path), ".gguf")) {
        return load_gguf(path);
    }
    return load_ximodel(path, 4194304);
}

priv f load_ximodel(string path, int64 head) {
    array<uint8> data = inference::_llm_read_head(path, head);
    if (arr::len(data) == 0) {
        return res::err("Failed to read model file: " + path);
    }
    bool whole = (arr::len(data) as int64) < head;
    ByteReader r = bytes::reader(data);

    string magic = r.text(4);
    if (magic != "XILM") {
        return res::err("Invalid .ximodel magic header (expected XILM)");
    }
    int64 version = r.u32le() as int64;
    if (version != 1 && version != 2) {
        return res::err("Unsupported .ximodel version: " + str::from_num(version));
    }
    int64 quant_type = r.u32le() as int64;
    int64 group_size = r.u32le() as int64;
    int64 dim = r.u32le() as int64;
    int64 hidden_dim = r.u32le() as int64;
    int64 n_layers = r.u32le() as int64;
    int64 n_heads = r.u32le() as int64;
    int64 n_kv_heads = r.u32le() as int64;
    int64 vocab_size = r.u32le() as int64;
    int64 max_seq_len = r.u32le() as int64;
    dec64 rope_theta = r.f32le();
    dec64 rms_eps = r.f32le();
    int64 tie_embeddings = r.u32le() as int64;
    int64 im_start_id = r.u32le() as int64;
    int64 im_end_id = r.u32le() as int64;
    int64 eos_id = r.u32le() as int64;

    int64 arch_type = 0;
    int64 bos_id = -1;
    int64 conv_kernel = 0;
    int64 has_qk_norm = 0;
    array<int64> layer_types = [];
    if (version == 2) {
        arch_type = r.u32le() as int64;
        bos_id = r.u32le() as int64;
        conv_kernel = r.u32le() as int64;
        has_qk_norm = r.u32le() as int64;
        for (int64 l = 0; l < n_layers; l = l + 1) {
            arr::push(layer_types, r.u8() as int64);
        }
    } else {
        for (int64 l = 0; l < n_layers; l = l + 1) {
            arr::push(layer_types, 0 as int64);
        }
    }

    int64 name_len = r.u32le() as int64;
    string name = r.text(name_len as int);

    if (!r.ok()) {
        return res::err("Corrupt .ximodel header: " + r.err);
    }

    array<int64> attn_idx = [];
    array<int64> conv_idx = [];
    int64 n_attn = 0;
    int64 n_conv = 0;
    for (int64 l = 0; l < n_layers; l = l + 1) {
        if (layer_types[l] == 0) {
            arr::push(attn_idx, n_attn);
            arr::push(conv_idx, -1 as int64);
            n_attn = n_attn + 1;
        } else {
            arr::push(attn_idx, -1 as int64);
            arr::push(conv_idx, n_conv);
            n_conv = n_conv + 1;
        }
    }

    int64 head_size = math::div(dim, n_heads) as int64;
    int64 kv_dim = head_size * n_kv_heads;
    int64 kv_mul = math::div(n_heads, n_kv_heads) as int64;

    Config cfg = Config {
        name: name,
        dim: dim,
        q_dim: dim,
        hidden_dim: hidden_dim,
        n_layers: n_layers,
        n_heads: n_heads,
        n_kv_heads: n_kv_heads,
        head_size: head_size,
        kv_dim: kv_dim,
        kv_mul: kv_mul,
        vocab_size: vocab_size,
        max_seq_len: max_seq_len,
        rope_theta: rope_theta,
        rms_eps: rms_eps,
        tie_embeddings: tie_embeddings,
        im_start_id: im_start_id,
        im_end_id: im_end_id,
        eos_id: eos_id,
        arch_type: arch_type,
        bos_id: bos_id,
        conv_kernel: conv_kernel,
        has_qk_norm: has_qk_norm,
        rope_type: 0,
        chat_format: 0,
        sys_start_id: -1,
        sys_end_id: -1,
        inst_start_id: -1,
        inst_end_id: -1,
        layer_types: layer_types,
        attn_idx: attn_idx,
        conv_idx: conv_idx,
        n_attn: n_attn,
        n_conv: n_conv
    };

    array<int64> byte_to_tid = [];
    for (int64 i = 0; i < 256; i = i + 1) {
        arr::push(byte_to_tid, r.u32le() as int64);
    }
    array<string> vocab = [];
    for (int64 i = 0; i < vocab_size; i = i + 1) {
        int64 blen = r.u16le() as int64;
        arr::push(vocab, r.text(blen as int));
    }
    int64 n_merges = r.u32le() as int64;
    map<int64, int64> merges = map::new();
    for (int64 i = 0; i < n_merges; i = i + 1) {
        int64 a = r.u32le() as int64;
        int64 b = r.u32le() as int64;
        int64 merged = r.u32le() as int64;
        int64 key = a * 1000000 + b;
        int64 val = i * 1000000 + merged;
        merges[key] = val;
    }

    if (!r.ok()) {
        if (!whole) { return load_ximodel(path, head * 4); }
        return res::err("Corrupt tokenizer section: " + r.err);
    }
    if (group_size != 64 || dim % 64 != 0 || hidden_dim % 64 != 0 || kv_dim % 64 != 0) {
        return res::err("Unsupported .ximodel layout: Q8 groups of 64 and dimensions that are multiples of 64 are needed");
    }

    Tokenizer tok = Tokenizer {
        byte_to_tid: byte_to_tid,
        vocab: vocab,
        merges: merges
    };

    Q8 token_emb = q8_new(vocab_size * dim);
    shared<dec32> rms_att = thread::shared(n_layers * dim);
    shared<dec32> rms_ffn = thread::shared(n_layers * dim);
    int64 alloc_attn = n_attn;
    if (alloc_attn < 1) { alloc_attn = 1; }
    int64 alloc_conv = n_conv;
    if (alloc_conv < 1) { alloc_conv = 1; }
    Q8 wq = q8_new(alloc_attn * dim * dim);
    Q8 wk = q8_new(alloc_attn * kv_dim * dim);
    Q8 wv = q8_new(alloc_attn * kv_dim * dim);
    Q8 wo = q8_new(alloc_attn * dim * dim);
    shared<dec32> q_norm = thread::shared(alloc_attn * head_size);
    shared<dec32> k_norm = thread::shared(alloc_attn * head_size);
    int64 ck = conv_kernel;
    if (ck < 1) { ck = 3; }
    shared<dec32> conv_w = thread::shared(alloc_conv * dim * ck);
    Q8 conv_in = q8_new(alloc_conv * 3 * dim * dim);
    Q8 conv_out = q8_new(alloc_conv * dim * dim);
    Q8 w1 = q8_new(n_layers * hidden_dim * dim);
    Q8 w2 = q8_new(n_layers * dim * hidden_dim);
    Q8 w3 = q8_new(n_layers * hidden_dim * dim);
    shared<dec32> rms_final = thread::shared(dim);

    int64 pos = r.pos as int64;
    if (quant_type == 1) {
        pos = load_q8(path, pos, token_emb, 0, vocab_size * dim);
        for (int64 l = 0; l < n_layers; l = l + 1) {
            pos = inference::_llm_load_f32(path, pos, rms_att, l * dim, dim);
            pos = inference::_llm_load_f32(path, pos, rms_ffn, l * dim, dim);
            if (layer_types[l] == 0) {
                int64 ai = attn_idx[l];
                if (has_qk_norm == 1) {
                    pos = inference::_llm_load_f32(path, pos, q_norm, ai * head_size, head_size);
                    pos = inference::_llm_load_f32(path, pos, k_norm, ai * head_size, head_size);
                }
                pos = load_q8(path, pos, wq, ai * dim * dim, dim * dim);
                pos = load_q8(path, pos, wk, ai * kv_dim * dim, kv_dim * dim);
                pos = load_q8(path, pos, wv, ai * kv_dim * dim, kv_dim * dim);
                pos = load_q8(path, pos, wo, ai * dim * dim, dim * dim);
            } else {
                int64 ci = conv_idx[l];
                pos = inference::_llm_load_f32(path, pos, conv_w, ci * dim * conv_kernel, dim * conv_kernel);
                pos = load_q8(path, pos, conv_in, ci * 3 * dim * dim, 3 * dim * dim);
                pos = load_q8(path, pos, conv_out, ci * dim * dim, dim * dim);
            }
            pos = load_q8(path, pos, w1, l * hidden_dim * dim, hidden_dim * dim);
            pos = load_q8(path, pos, w2, l * dim * hidden_dim, dim * hidden_dim);
            pos = load_q8(path, pos, w3, l * hidden_dim * dim, hidden_dim * dim);
        }
        pos = inference::_llm_load_f32(path, pos, rms_final, 0, dim);
    } else {
        return res::err("Unsupported quant_type in .ximodel");
    }

    Q8 lm_head = token_emb;
    if (tie_embeddings == 0) {
        lm_head = q8_new(vocab_size * dim);
        pos = load_q8(path, pos, lm_head, 0, vocab_size * dim);
    }
    inference::_llm_close();

    int64 half = math::div(head_size, 2) as int64;
    array<dec32> rope_cos = [];
    array<dec32> rope_sin = [];
    arr::fill(rope_cos, 0.0 as dec32, (max_seq_len * half) as int);
    arr::fill(rope_sin, 0.0 as dec32, (max_seq_len * half) as int);

    array<dec64> freqs = [];
    for (int64 i = 0; i < half; i = i + 1) {
        dec64 exponent = (2.0 * (i as dec64)) / (head_size as dec64);
        arr::push(freqs, 1.0 / math::pow(rope_theta, exponent));
    }
    for (int64 p = 0; p < max_seq_len; p = p + 1) {
        int64 base = p * half;
        for (int64 i = 0; i < half; i = i + 1) {
            dec64 angle = (p as dec64) * freqs[i];
            rope_cos[base + i] = math::cos(angle) as dec32;
            rope_sin[base + i] = math::sin(angle) as dec32;
        }
    }

    int64 n_workers = inference::_llm_threads(cpu_threads()) - 1;

    array<Buffer> empty_bufs1 = [];
    array<Buffer> empty_bufs2 = [];
    array<Buffer> empty_bufs3 = [];
    array<Buffer> empty_bufs4 = [];
    array<Buffer> empty_bufs5 = [];
    array<Buffer> empty_bufs6 = [];
    array<Buffer> empty_bufs7 = [];
    array<Buffer> empty_bufs8 = [];
    array<Buffer> empty_bufs9 = [];
    array<Buffer> empty_bufs10 = [];
    array<Buffer> empty_bufs11 = [];
    array<Buffer> empty_bufs12 = [];
    array<Buffer> empty_bufs13 = [];
    array<Buffer> empty_bufs14 = [];
    array<array<dec64>> empty_rms_p = [];

    return res::ok(LlmModel {
        cfg: cfg,
        tok: tok,
        token_emb: token_emb,
        rms_att: rms_att,
        rms_ffn: rms_ffn,
        wq: wq,
        wk: wk,
        wv: wv,
        wo: wo,
        w1: w1,
        w2: w2,
        w3: w3,
        rms_final: rms_final,
        lm_head: lm_head,
        q_norm: q_norm,
        k_norm: k_norm,
        conv_w: conv_w,
        conv_in: conv_in,
        conv_out: conv_out,
        rope_cos: rope_cos,
        rope_sin: rope_sin,
        n_workers: n_workers,
        path: path,
        gpu_mode: 0,
        use_gpu: false,
        gpu_lm_ready: false,
        gpu_ready: false,
        gpu_wqkv: empty_bufs1,
        gpu_wo: empty_bufs2,
        gpu_conv_in: empty_bufs11,
        gpu_conv_out: empty_bufs12,
        gpu_w1: empty_bufs3,
        gpu_w2: empty_bufs4,
        gpu_w3: empty_bufs5,
        gpu_lm_head: empty_bufs6,
        gpu_emb: [],
        gpu_hyb: [],
        gpu_ranges: empty_bufs7,
        gpu_aux: empty_bufs8,
        gpu_k_cache: empty_bufs9,
        gpu_v_cache: empty_bufs10,
        gpu_conv_s0: empty_bufs13,
        gpu_conv_s1: empty_bufs14,
        gpu_rms_params: empty_rms_p,
        gpu_qkr_params: [],
        gpu_cv_params: [],
        gpu_graphs: [],
        gpu_step: [],
        gpu_pre: [],
        is_gguf: false,
        gguf_path: "",
        gguf_emb_off: 0,
        gguf_emb_type: 0,
        gguf_emb_on_cpu: false,
        gguf_emb: gguf_empty_tensor(),
        gguf_lm_head: gguf_empty_tensor(),
        gguf_rms_att: [],
        gguf_rms_ffn: [],
        gguf_wq: [],
        gguf_wk: [],
        gguf_wv: [],
        gguf_wo: [],
        gguf_w1: [],
        gguf_w2: [],
        gguf_w3: []
    });
}

priv f copy_shared_to_gpu(shared<dec32> src, int64 count) {
    return gfx::buffer_shared_dec32(src, 0, count);
}

priv f pack_qkv_q8_to_gpu(LlmModel m, int64 ai) {
    Config c = m.cfg;
    int64 dim = c.dim;
    int64 kv_dim = c.kv_dim;
    int64 qo = ai * dim * dim;
    int64 ko = ai * kv_dim * dim;
    array<int32> ids = inference::_gfx_q8i_rows(m.wq.q, qo, m.wq.s, math::div(qo, 64) as int64, dim,
                                             m.wk.q, ko, m.wk.s, math::div(ko, 64) as int64, kv_dim,
                                             m.wv.q, ko, m.wv.s, math::div(ko, 64) as int64, kv_dim, dim);
    return [Buffer { id: ids[0] }, Buffer { id: ids[1] }];
}

f gpu_available() {
    return gfx::available() && gfx::compute_on_gpu();
}

f gpu_device_name() {
    if (!gfx::available()) { return "None"; }
    return gfx::device_name() + " (" + gfx::device_kind() + ")";
}

f init_gpu_hybrid(LlmModel m) {
    if (!gpu_available()) {
        return res::err("Vulkan GPU compute not available: " + gfx::error());
    }
    Config c = m.cfg;
    if (!m.gpu_lm_ready) {
        array<Buffer> lm_pair = q8_to_gpu(m.lm_head, 0, c.vocab_size, c.dim);
        arr::push(m.gpu_lm_head, lm_pair[0]);
        arr::push(m.gpu_lm_head, lm_pair[1]);
        m.gpu_lm_ready = true;
    }
    if (arr::len(m.gpu_hyb) == 0) {
        arr::push(m.gpu_hyb, gfx::range(c.vocab_size as int));
        arr::push(m.gpu_hyb, gfx::zeros_dec32(c.vocab_size as int));
        arr::push(m.gpu_hyb, gfx::zeros_dec32(c.dim as int));
    }
    m.gpu_mode = 1;
    m.use_gpu = false;
    return res::ok(1);
}

f init_gpu_step(LlmModel m, int64 step) {
    if (m.gpu_ready) {
        m.gpu_mode = 2;
        m.use_gpu = true;
        return true;
    }
    Config c = m.cfg;
    int64 dim = c.dim;
    int64 hidden = c.hidden_dim;
    int64 qkv_rows = dim + 2 * c.kv_dim;
    int64 k_splits = 8;

    if (step < c.n_layers) {
        int64 l = step;
        if (c.layer_types[l] == 0) {
            int64 ai = c.attn_idx[l];
            array<Buffer> pqkv = pack_qkv_q8_to_gpu(m, ai);
            arr::push(m.gpu_wqkv, pqkv[0]); arr::push(m.gpu_wqkv, pqkv[1]);
            array<Buffer> pwo = q8_to_gpu(m.wo, ai * dim * dim, dim, dim);
            arr::push(m.gpu_wo, pwo[0]); arr::push(m.gpu_wo, pwo[1]);
            arr::push(m.gpu_k_cache, gfx::zeros_dec32((c.max_seq_len * c.kv_dim) as int));
            arr::push(m.gpu_v_cache, gfx::zeros_dec32((c.max_seq_len * c.kv_dim) as int));
        } else {
            int64 ci = c.conv_idx[l];
            array<Buffer> pcin = q8_to_gpu(m.conv_in, ci * 3 * dim * dim, 3 * dim, dim);
            arr::push(m.gpu_conv_in, pcin[0]); arr::push(m.gpu_conv_in, pcin[1]);
            array<Buffer> pcout = q8_to_gpu(m.conv_out, ci * dim * dim, dim, dim);
            arr::push(m.gpu_conv_out, pcout[0]); arr::push(m.gpu_conv_out, pcout[1]);
            arr::push(m.gpu_conv_s0, gfx::zeros_dec32(dim as int));
            arr::push(m.gpu_conv_s1, gfx::zeros_dec32(dim as int));
        }
        array<Buffer> pw1 = q8_to_gpu(m.w1, l * hidden * dim, hidden, dim);
        arr::push(m.gpu_w1, pw1[0]); arr::push(m.gpu_w1, pw1[1]);
        array<Buffer> pw2 = q8_to_gpu(m.w2, l * dim * hidden, dim, hidden);
        arr::push(m.gpu_w2, pw2[0]); arr::push(m.gpu_w2, pw2[1]);
        array<Buffer> pw3 = q8_to_gpu(m.w3, l * hidden * dim, hidden, dim);
        arr::push(m.gpu_w3, pw3[0]); arr::push(m.gpu_w3, pw3[1]);
        arr::push(m.gpu_rms_params, gpu_params4(dim as dec64, l as dec64, c.rms_eps, 0.0));
        return false;
    }

    if (!m.gpu_lm_ready) {
        array<Buffer> lm_pair = q8_to_gpu(m.lm_head, 0, c.vocab_size, dim);
        arr::push(m.gpu_lm_head, lm_pair[0]);
        arr::push(m.gpu_lm_head, lm_pair[1]);
        m.gpu_lm_ready = true;
    }
    if (arr::len(m.gpu_ranges) == 0) {
        arr::push(m.gpu_ranges, gfx::range(qkv_rows as int));
        arr::push(m.gpu_ranges, gfx::range(dim as int));
        arr::push(m.gpu_ranges, gfx::range(hidden as int));
        arr::push(m.gpu_ranges, gfx::range(c.vocab_size as int));
        arr::push(m.gpu_ranges, gfx::range((3 * dim) as int));
        arr::push(m.gpu_ranges, gfx::range((c.n_heads * c.max_seq_len) as int));
    }
    int64 alloc_attn = c.n_attn;
    if (alloc_attn < 1) { alloc_attn = 1; }
    int64 alloc_conv = c.n_conv;
    if (alloc_conv < 1) { alloc_conv = 1; }
    int64 ck = c.conv_kernel;
    if (ck < 1) { ck = 3; }

    arr::push(m.gpu_aux, gfx::zeros_dec32(1));
    for (int64 ai = 0; ai < c.n_attn; ai = ai + 1) {
        arr::push(m.gpu_qkr_params, gpu_params6(dim as dec64, c.kv_dim as dec64, c.head_size as dec64, 0.0, ai as dec64, c.rms_eps));
    }
    for (int64 ci = 0; ci < c.n_conv; ci = ci + 1) {
        arr::push(m.gpu_cv_params, gpu_params4(dim as dec64, ci as dec64, 0.0, 0.0));
    }
    if (c.tie_embeddings == 0 && arr::len(m.gpu_emb) == 0) {
        array<Buffer> pe = q8_to_gpu(m.token_emb, 0, c.vocab_size, dim);
        arr::push(m.gpu_emb, pe[0]);
        arr::push(m.gpu_emb, pe[1]);
    }
    arr::push(m.gpu_aux, copy_shared_to_gpu(m.rms_att, c.n_layers * dim));
    arr::push(m.gpu_aux, copy_shared_to_gpu(m.rms_ffn, c.n_layers * dim));
    arr::push(m.gpu_aux, copy_shared_to_gpu(m.rms_final, dim));
    arr::push(m.gpu_aux, gfx::buffer_dec32(m.rope_cos));
    arr::push(m.gpu_aux, gfx::buffer_dec32(m.rope_sin));
    arr::push(m.gpu_aux, gfx::zeros_dec32(dim as int));
    arr::push(m.gpu_aux, gfx::zeros_dec32(dim as int));
    arr::push(m.gpu_aux, gfx::zeros_dec32(dim as int));
    arr::push(m.gpu_aux, gfx::zeros_dec32(qkv_rows as int));
    arr::push(m.gpu_aux, gfx::zeros_dec32(hidden as int));
    arr::push(m.gpu_aux, gfx::zeros_dec32(c.vocab_size as int));
    arr::push(m.gpu_aux, gfx::zeros_dec32(qkv_rows as int));
    arr::push(m.gpu_aux, gfx::zeros_dec32((3 * dim) as int));
    arr::push(m.gpu_aux, copy_shared_to_gpu(m.q_norm, alloc_attn * c.head_size));
    arr::push(m.gpu_aux, copy_shared_to_gpu(m.k_norm, alloc_attn * c.head_size));
    arr::push(m.gpu_aux, copy_shared_to_gpu(m.conv_w, alloc_conv * dim * ck));
    arr::push(m.gpu_aux, gfx::zeros_dec32((c.n_heads * c.max_seq_len) as int));

    m.gpu_ready = true;
    m.gpu_mode = 2;
    m.use_gpu = true;
    return true;
}

f init_gpu(LlmModel m) {
    if (!gpu_available()) {
        return res::err("Vulkan GPU compute not available: " + gfx::error());
    }
    if (m.gpu_ready) {
        m.gpu_mode = 2;
        m.use_gpu = true;
        return res::ok(1);
    }
    for (int64 s = 0; s <= m.cfg.n_layers; s = s + 1) {
        bool _ = init_gpu_step(m, s);
    }
    return res::ok(1);
}

f set_gpu_mode(LlmModel m, int64 mode) {
    if (mode == 2) { return init_gpu(m); }
    if (mode == 1) { return init_gpu_hybrid(m); }
    m.gpu_mode = 0;
    m.use_gpu = false;
    return res::ok(0);
}

f set_gpu(LlmModel m, bool on) {
    if (on) {
        return init_gpu_hybrid(m);
    }
    m.gpu_mode = 0;
    m.use_gpu = false;
    return res::ok(0);
}

f free_gpu(LlmModel m) {
    if (!m.gpu_ready && !m.gpu_lm_ready) { return; }
    for g in m.gpu_graphs {
        if (g >= 0) { gfx::graph_free(g as int); }
    }
    arr::clear(m.gpu_graphs);
    for b in m.gpu_step { gfx::free(b); }
    arr::clear(m.gpu_step);
    for b in m.gpu_pre { gfx::free(b); }
    arr::clear(m.gpu_pre);
    for b in m.gpu_wqkv { gfx::free(b); }
    for b in m.gpu_wo { gfx::free(b); }
    for b in m.gpu_conv_in { gfx::free(b); }
    for b in m.gpu_conv_out { gfx::free(b); }
    for b in m.gpu_w1 { gfx::free(b); }
    for b in m.gpu_w2 { gfx::free(b); }
    for b in m.gpu_w3 { gfx::free(b); }
    for b in m.gpu_lm_head { gfx::free(b); }
    for b in m.gpu_emb { gfx::free(b); }
    for b in m.gpu_hyb { gfx::free(b); }
    for b in m.gpu_ranges { gfx::free(b); }
    for b in m.gpu_aux { gfx::free(b); }
    for b in m.gpu_k_cache { gfx::free(b); }
    for b in m.gpu_v_cache { gfx::free(b); }
    for b in m.gpu_conv_s0 { gfx::free(b); }
    for b in m.gpu_conv_s1 { gfx::free(b); }
    arr::clear(m.gpu_wqkv);
    arr::clear(m.gpu_wo);
    arr::clear(m.gpu_conv_in);
    arr::clear(m.gpu_conv_out);
    arr::clear(m.gpu_w1);
    arr::clear(m.gpu_w2);
    arr::clear(m.gpu_w3);
    arr::clear(m.gpu_lm_head);
    arr::clear(m.gpu_emb);
    arr::clear(m.gpu_hyb);
    arr::clear(m.gpu_ranges);
    arr::clear(m.gpu_aux);
    arr::clear(m.gpu_k_cache);
    arr::clear(m.gpu_v_cache);
    arr::clear(m.gpu_conv_s0);
    arr::clear(m.gpu_conv_s1);
    arr::clear(m.gpu_rms_params);
    arr::clear(m.gpu_qkr_params);
    arr::clear(m.gpu_cv_params);
    m.gpu_lm_ready = false;
    m.gpu_ready = false;
    m.gpu_mode = 0;
    m.use_gpu = false;
}

priv f shared_to_gpu_buf(shared<dec32> src, int64 n) {
    array<dec32> tmp = [];
    arr::fill(tmp, 0.0 as dec32, n as int);
    for (int64 i = 0; i < n; i = i + 1) { tmp[i] = src[i]; }
    return gfx::buffer_dec32(tmp);
}

priv f gpu_params(int64 rows, int64 cols) {
    return [rows as dec64, cols as dec64, 0.0, 0.0];
}

f new_session(LlmModel m, int seed) {
    Config c = m.cfg;
    int64 cache_n = 1;
    int64 conv_n = 0;
    if (!m.is_gguf) {
        int64 alloc_attn = c.n_attn;
        if (alloc_attn < 1) { alloc_attn = 1; }
        int64 alloc_conv = c.n_conv;
        if (alloc_conv < 1) { alloc_conv = 1; }
        cache_n = alloc_attn * c.max_seq_len * c.kv_dim;
        conv_n = alloc_conv * c.dim;
    }
    array<dec32> conv_s0 = [];
    array<dec32> conv_s1 = [];
    arr::fill(conv_s0, 0.0 as dec32, conv_n as int);
    arr::fill(conv_s1, 0.0 as dec32, conv_n as int);
    array<int64> recent = [];

    int64 pb = PREFILL_BLOCK;
    shared<dec32> x = thread::shared(pb * c.dim);
    shared<dec32> xb = thread::shared(pb * c.dim);
    shared<dec32> xb2 = thread::shared(c.dim);
    shared<dec32> hb = thread::shared(pb * c.hidden_dim);
    shared<dec32> hb2 = thread::shared(pb * c.hidden_dim);
    shared<dec32> q = thread::shared(pb * c.q_dim);
    shared<dec32> k = thread::shared(pb * c.kv_dim);
    shared<dec32> v = thread::shared(pb * c.kv_dim);
    shared<dec32> bcx = thread::shared(pb * 3 * c.dim);
    shared<dec32> logits = thread::shared(c.vocab_size);
    shared<dec32> top = thread::shared(2 * GPU_TOPK_MAX);
    shared<dec32> key_cache = thread::shared(cache_n);
    shared<dec32> val_cache = thread::shared(cache_n);
    return Session {
        x: x,
        xb: xb,
        xb2: xb2,
        hb: hb,
        hb2: hb2,
        q: q,
        k: k,
        v: v,
        bcx: bcx,
        logits: logits,
        key_cache: key_cache,
        val_cache: val_cache,
        conv_s0: conv_s0,
        conv_s1: conv_s1,
        pos: 0,
        recent_tokens: recent,
        rng: rand::new(seed),
        top: top,
        gpu_k: 0,
        gpu_top_n: 0,
        prof_rec_ns: 0,
        prof_gpu_ns: 0,
        prof_read_ns: 0,
        prof_steps: 0
    };
}

f reset_session(Session s) {
    s.pos = 0;
    arr::clear(s.recent_tokens);
    int64 cn = arr::len(s.conv_s0) as int64;
    for (int64 i = 0; i < cn; i = i + 1) {
        s.conv_s0[i] = 0.0 as dec32;
        s.conv_s1[i] = 0.0 as dec32;
    }
}

priv f is_ascii_letter(int64 c) {
    return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c >= 128;
}

priv f is_ascii_digit(int64 c) {
    return c >= 48 && c <= 57;
}

priv f pre_split(array<uint8> bs) {
    array<array<uint8>> chunks = [];
    int64 n = arr::len(bs) as int64;
    int64 i = 0;
    while (i < n) {
        array<uint8> chunk = [];
        int64 c = bs[i] as int64;
        if (c == 10 || c == 13) {
            arr::push(chunk, bs[i]);
            i = i + 1;
        } else if (c == 32) {
            arr::push(chunk, bs[i]);
            i = i + 1;
            if (i < n) {
                int64 next = bs[i] as int64;
                if (is_ascii_letter(next)) {
                    while (i < n && is_ascii_letter(bs[i] as int64)) {
                        arr::push(chunk, bs[i]);
                        i = i + 1;
                    }
                } else if (is_ascii_digit(next)) {
                    while (i < n && is_ascii_digit(bs[i] as int64)) {
                        arr::push(chunk, bs[i]);
                        i = i + 1;
                    }
                } else if (next == 32) {
                    while (i < n && (bs[i] as int64) == 32) {
                        arr::push(chunk, bs[i]);
                        i = i + 1;
                    }
                } else if (next != 10 && next != 13) {
                    arr::push(chunk, bs[i]);
                    i = i + 1;
                }
            }
        } else if (is_ascii_letter(c)) {
            while (i < n && is_ascii_letter(bs[i] as int64)) {
                arr::push(chunk, bs[i]);
                i = i + 1;
            }
        } else if (is_ascii_digit(c)) {
            while (i < n && is_ascii_digit(bs[i] as int64)) {
                arr::push(chunk, bs[i]);
                i = i + 1;
            }
        } else {
            arr::push(chunk, bs[i]);
            i = i + 1;
        }
        arr::push(chunks, chunk);
    }
    return chunks;
}

priv f encode_chunk(Tokenizer tok, array<uint8> chunk) {
    array<int64> ids = [];
    int64 n = arr::len(chunk) as int64;
    for (int64 i = 0; i < n; i = i + 1) {
        arr::push(ids, tok.byte_to_tid[chunk[i] as int64]);
    }
    while (arr::len(ids) >= 2) {
        int64 best_rank = 1000000000;
        int64 best_idx = -1;
        int64 best_out = -1;
        int64 len = arr::len(ids) as int64;
        for (int64 i = 0; i < len - 1; i = i + 1) {
            int64 key = ids[i] * 1000000 + ids[i + 1];
            int64 val = map::get_or(tok.merges, key, -1);
            if (val >= 0) {
                int64 rank = math::div(val, 1000000) as int64;
                if (rank < best_rank) {
                    best_rank = rank;
                    best_idx = i;
                    best_out = val - rank * 1000000;
                }
            }
        }
        if (best_idx < 0) { break; }
        ids[best_idx] = best_out;
        arr::remove(ids, (best_idx + 1) as int);
    }
    return ids;
}

f encode(LlmModel m, string text) {
    array<int64> out = [];
    if (str::len(text) == 0) { return out; }
    array<uint8> bs = str::to_bytes(text);
    array<array<uint8>> chunks = pre_split(bs);
    for ch in chunks {
        array<int64> piece = encode_chunk(m.tok, ch);
        for tid in piece {
            arr::push(out, tid);
        }
    }
    return out;
}

f decode_token(LlmModel m, int64 tid) {
    if (tid < 0 || tid >= m.cfg.vocab_size) { return ""; }
    return m.tok.vocab[tid];
}

f encode_system(LlmModel m, string system_prompt) {
    array<int64> toks = [];
    if (m.cfg.chat_format == 1) {
        if (m.cfg.sys_start_id >= 0 && m.cfg.sys_end_id >= 0) {
            arr::push(toks, m.cfg.sys_start_id);
            for t in encode(m, system_prompt) { arr::push(toks, t); }
            arr::push(toks, m.cfg.sys_end_id);
        }
        return toks;
    }
    arr::push(toks, m.cfg.im_start_id);
    for t in encode(m, "system\n" + system_prompt) { arr::push(toks, t); }
    arr::push(toks, m.cfg.im_end_id);
    for t in encode(m, "\n") { arr::push(toks, t); }
    return toks;
}

f encode_user_turn(LlmModel m, string user_text) {
    array<int64> toks = [];
    if (m.cfg.chat_format == 1) {
        arr::push(toks, m.cfg.inst_start_id);
        for t in encode(m, user_text) { arr::push(toks, t); }
        arr::push(toks, m.cfg.inst_end_id);
        return toks;
    }
    arr::push(toks, m.cfg.im_start_id);
    for t in encode(m, "user\n" + user_text) { arr::push(toks, t); }
    arr::push(toks, m.cfg.im_end_id);
    for t in encode(m, "\n") { arr::push(toks, t); }
    arr::push(toks, m.cfg.im_start_id);
    for t in encode(m, "assistant\n") { arr::push(toks, t); }
    return toks;
}

f encode_turn_end(LlmModel m) {
    array<int64> toks = [];
    if (m.cfg.chat_format == 1) {
        arr::push(toks, m.cfg.eos_id);
        return toks;
    }
    arr::push(toks, m.cfg.im_end_id);
    for t in encode(m, "\n") { arr::push(toks, t); }
    return toks;
}

priv f rmsnorm(shared<dec32> out, int64 o_off, shared<dec32> x, int64 x_off, shared<dec32> weight, int64 w_off, int64 n, dec64 eps) {
    vec<dec32, 8> acc = simd::splat(0.0 as dec32, 8);
    int64 n8 = n - (n % 8);
    int64 i = 0;
    while (i < n8) {
        vec<dec32, 8> v = simd::load(x, x_off + i, 8);
        acc = acc + v * v;
        i = i + 8;
    }
    dec64 ss = simd::sum(acc) as dec64;
    while (i < n) {
        dec64 v = x[x_off + i] as dec64;
        ss = ss + v * v;
        i = i + 1;
    }
    dec32 inv = (1.0 / math::sqrt(ss / (n as dec64) + eps)) as dec32;
    vec<dec32, 8> vinv = simd::splat(inv, 8);
    i = 0;
    while (i < n8) {
        vec<dec32, 8> xv = simd::load(x, x_off + i, 8);
        vec<dec32, 8> wv = simd::load(weight, w_off + i, 8);
        simd::store(out, o_off + i, xv * wv * vinv);
        i = i + 8;
    }
    while (i < n) {
        out[o_off + i] = x[x_off + i] * weight[w_off + i] * inv;
        i = i + 1;
    }
}

priv f head_norm(shared<dec32> v, int64 off, int64 heads, int64 head_size, shared<dec32> w, int64 w_off, dec64 eps) {
    for (int64 h = 0; h < heads; h = h + 1) {
        int64 hoff = off + h * head_size;
        dec64 ss = 0.0;
        for (int64 i = 0; i < head_size; i = i + 1) {
            dec64 val = v[hoff + i] as dec64;
            ss = ss + val * val;
        }
        dec32 inv = (1.0 / math::sqrt(ss / (head_size as dec64) + eps)) as dec32;
        for (int64 i = 0; i < head_size; i = i + 1) {
            v[hoff + i] = v[hoff + i] * w[w_off + i] * inv;
        }
    }
}

priv f apply_rope(shared<dec32> vec_buf, int64 off, int64 n_heads, int64 head_size, array<dec32> rope_cos, array<dec32> rope_sin, int64 pos) {
    int64 half = math::div(head_size, 2) as int64;
    int64 tbase = pos * half;
    for (int64 h = 0; h < n_heads; h = h + 1) {
        int64 hbase = off + h * head_size;
        for (int64 i = 0; i < half; i = i + 1) {
            dec32 c = rope_cos[tbase + i];
            dec32 s = rope_sin[tbase + i];
            dec32 x0 = vec_buf[hbase + i];
            dec32 x1 = vec_buf[hbase + i + half];
            vec_buf[hbase + i] = x0 * c - x1 * s;
            vec_buf[hbase + i + half] = x1 * c + x0 * s;
        }
    }
}

priv f gpu_params4(dec64 a, dec64 b, dec64 c, dec64 d) {
    return [a, b, c, d];
}

priv f gpu_params5(dec64 a, dec64 b, dec64 c, dec64 d, dec64 e) {
    return [a, b, c, d, e, 0.0, 0.0, 0.0];
}

priv f gpu_params6(dec64 a, dec64 b, dec64 c, dec64 d, dec64 e, dec64 fval) {
    return [a, b, c, d, e, fval, 0.0, 0.0];
}

priv f gpu_step_init(LlmModel m) {
    if (arr::len(m.gpu_step) > 0) { return; }
    Config c = m.cfg;
    int64 groups = math::div(c.vocab_size + GPU_TOPK_CHUNK - 1, GPU_TOPK_CHUNK) as int64;
    arr::push(m.gpu_step, gfx::buffer_host_int32(4));
    arr::push(m.gpu_step, gfx::range(c.kv_dim as int));
    arr::push(m.gpu_step, gfx::range(groups as int));
    arr::push(m.gpu_step, gfx::range(1));
    arr::push(m.gpu_step, gfx::zeros_dec32((groups * 2 * GPU_TOPK_MAX) as int));
    arr::push(m.gpu_step, gfx::buffer_host_dec32((2 * GPU_TOPK_MAX) as int));
    for (int64 k = 0; k < 4; k = k + 1) { arr::push(m.gpu_graphs, -1); }
}

priv f gpu_step_record(LlmModel m, int64 parity, bool compute_logits) {
    Config c = m.cfg;
    int64 dim = c.dim;
    int64 hidden_dim = c.hidden_dim;
    int64 kv_dim = c.kv_dim;
    int64 dim_blocks = math::div(dim, 64) as int64;
    int64 hid_blocks = math::div(hidden_dim, 64) as int64;
    int64 dim_words = math::div(dim, 4) as int64;
    int64 hid_words = math::div(hidden_dim, 4) as int64;

    Buffer r_qkv = m.gpu_ranges[0];
    Buffer r_dim = m.gpu_ranges[1];
    Buffer r_hid = m.gpu_ranges[2];
    Buffer r_voc = m.gpu_ranges[3];
    Buffer r_3dim = m.gpu_ranges[4];
    Buffer r_scores = m.gpu_ranges[5];

    Buffer g_rms_att = m.gpu_aux[1];
    Buffer g_rms_ffn = m.gpu_aux[2];
    Buffer g_rms_fin = m.gpu_aux[3];
    Buffer g_rcos = m.gpu_aux[4];
    Buffer g_rsin = m.gpu_aux[5];
    Buffer gx = m.gpu_aux[6];
    Buffer gx2 = m.gpu_aux[7];
    Buffer gxb = m.gpu_aux[8];
    Buffer gqkv_rot = m.gpu_aux[9];
    Buffer ghb = m.gpu_aux[10];
    Buffer glogits = m.gpu_aux[11];
    Buffer gqkv = m.gpu_aux[12];
    Buffer gbcx = m.gpu_aux[13];
    Buffer g_qnorm = m.gpu_aux[14];
    Buffer g_knorm = m.gpu_aux[15];
    Buffer g_conv_w = m.gpu_aux[16];
    Buffer gscores = m.gpu_aux[17];

    Buffer st = m.gpu_step[0];
    Buffer r_kv = m.gpu_step[1];
    Buffer r_groups = m.gpu_step[2];
    Buffer r_one = m.gpu_step[3];
    Buffer gcand = m.gpu_step[4];
    Buffer gtop = m.gpu_step[5];

    dec64 inv_sqrt_head = 1.0 / math::sqrt(c.head_size as dec64);
    array<dec64> p_dim_q8 = gpu_params(dim_words, dim_blocks);
    array<dec64> p_hid_q8 = gpu_params(hid_words, hid_blocks);
    array<dec64> p_rope = gpu_params4(dim as dec64, kv_dim as dec64, c.head_size as dec64, 0.0);
    array<dec64> p_att = gpu_params6(c.head_size as dec64, kv_dim as dec64, c.kv_mul as dec64, 0.0, inv_sqrt_head, c.max_seq_len as dec64);
    array<dec64> p_bx = gpu_params(dim, 0);
    array<dec64> p_kstore = gpu_params(kv_dim, dim);
    array<dec64> p_vstore = gpu_params(kv_dim, dim + kv_dim);

    Buffer emb_q = m.gpu_lm_head[0];
    Buffer emb_s = m.gpu_lm_head[1];
    if (c.tie_embeddings == 0) {
        emb_q = m.gpu_emb[0];
        emb_s = m.gpu_emb[1];
    }
    gfx::run_into_with(gpu_embed_q8, gx, r_dim, emb_q, emb_s, st, gpu_params4(0.0, dim_words as dec64, dim_blocks as dec64, 0.0));

    for (int64 l = 0; l < c.n_layers; l = l + 1) {
        int64 l2 = l * 2;
        array<dec64> prms = m.gpu_rms_params[l];
        gfx::run_groups_into_with(gpu_wg_rmsnorm, gxb, r_dim, gx, g_rms_att, prms);

        if (c.layer_types[l] == 0) {
            int64 ai = c.attn_idx[l];
            int64 ai2 = ai * 2;
            gfx::run_groups_into_with(gpu_wg_q8_matvec, gqkv, r_qkv, m.gpu_wqkv[ai2], m.gpu_wqkv[ai2 + 1], gxb, p_dim_q8);
            if (c.has_qk_norm == 1) {
                array<dec64> p_qkr = m.gpu_qkr_params[ai];
                gfx::run_into_with(gpu_qknorm_rope_qkv, gqkv_rot, r_qkv, gqkv, g_qnorm, g_knorm, g_rcos, g_rsin, st, p_qkr);
            } else {
                gfx::run_into_with(gpu_rope_qkv, gqkv_rot, r_qkv, gqkv, g_rcos, g_rsin, st, p_rope);
            }
            gfx::run_into_with(gpu_kv_store, m.gpu_k_cache[ai], r_kv, gqkv_rot, st, p_kstore);
            gfx::no_barrier();
            gfx::run_into_with(gpu_kv_store, m.gpu_v_cache[ai], r_kv, gqkv_rot, st, p_vstore);
            gfx::run_into_with(gpu_attn_scores_st, gscores, r_scores, gqkv_rot, m.gpu_k_cache[ai], st, p_att);
            gfx::run_groups_into_with(gpu_wg_attn_apply_st, gxb, r_dim, gscores, m.gpu_v_cache[ai], st, p_att);
            gfx::run_groups_into_with(gpu_wg_q8_matvec_add, gx2, r_dim, m.gpu_wo[ai2], m.gpu_wo[ai2 + 1], gxb, gx, p_dim_q8);
        } else {
            int64 ci = c.conv_idx[l];
            int64 ci2 = ci * 2;
            gfx::run_groups_into_with(gpu_wg_q8_matvec, gbcx, r_3dim, m.gpu_conv_in[ci2], m.gpu_conv_in[ci2 + 1], gxb, p_dim_q8);
            array<dec64> p_cv = m.gpu_cv_params[ci];
            if (parity == 0) {
                gfx::run_into_with(gpu_conv_step, gxb, r_dim, gbcx, g_conv_w, m.gpu_conv_s0[ci], m.gpu_conv_s1[ci], st, p_cv);
                gfx::run_into_with(gpu_conv_bx, m.gpu_conv_s0[ci], r_dim, gbcx, p_bx);
            } else {
                gfx::run_into_with(gpu_conv_step, gxb, r_dim, gbcx, g_conv_w, m.gpu_conv_s1[ci], m.gpu_conv_s0[ci], st, p_cv);
                gfx::run_into_with(gpu_conv_bx, m.gpu_conv_s1[ci], r_dim, gbcx, p_bx);
            }
            gfx::run_groups_into_with(gpu_wg_q8_matvec_add, gx2, r_dim, m.gpu_conv_out[ci2], m.gpu_conv_out[ci2 + 1], gxb, gx, p_dim_q8);
        }

        gfx::run_groups_into_with(gpu_wg_rmsnorm, gxb, r_dim, gx2, g_rms_ffn, prms);
        gfx::run_groups_into_with(gpu_wg_q8_swiglu, ghb, r_hid, m.gpu_w1[l2], m.gpu_w1[l2 + 1], m.gpu_w3[l2], m.gpu_w3[l2 + 1], gxb, p_dim_q8);
        gfx::run_groups_into_with(gpu_wg_q8_matvec_add, gx, r_dim, m.gpu_w2[l2], m.gpu_w2[l2 + 1], ghb, gx2, p_hid_q8);
    }

    if (compute_logits) {
        gfx::run_groups_into_with(gpu_wg_rmsnorm, gxb, r_dim, gx, g_rms_fin, m.gpu_rms_params[0]);
        gfx::run_groups_into_with(gpu_wg_q8_matvec, glogits, r_voc, m.gpu_lm_head[0], m.gpu_lm_head[1], gxb, p_dim_q8);
        gfx::run_groups_into_with(gpu_wg_topk1, gcand, r_groups, glogits, st, gpu_params(c.vocab_size, GPU_TOPK_CHUNK));
        gfx::run_groups_into_with(gpu_wg_topk2, gtop, r_one, gcand, st, gpu_params(math::div(c.vocab_size + GPU_TOPK_CHUNK - 1, GPU_TOPK_CHUNK) as int64, 0));
    }
}

priv f forward_gpu_batched(LlmModel m, Session s, int64 token, bool compute_logits) {
    Config c = m.cfg;
    int64 pos = s.pos;
    gpu_step_init(m);
    int64 kk = s.gpu_k;
    if (kk > GPU_TOPK_MAX) { kk = GPU_TOPK_MAX; }
    if (kk > c.vocab_size) { kk = c.vocab_size; }
    if (!compute_logits) { kk = 0; }
    array<int32> stv = [token as int32, pos as int32, kk as int32, 0 as int32];
    gfx::host_write_int32(m.gpu_step[0], stv);

    int64 parity = pos % 2;
    if (c.n_conv == 0) { parity = 0; }
    int64 slot = parity * 2;
    if (compute_logits) { slot = slot + 1; }

    int tp0 = time::mono_ns();
    int64 g = m.gpu_graphs[slot];
    if (g < 0 && !gpu_graphs_off()) {
        int gb = gfx::graph_begin();
        if (gb >= 0) {
            gpu_step_record(m, parity, compute_logits);
            g = gfx::graph_end() as int64;
            m.gpu_graphs[slot] = g;
        }
    }
    int tp1 = time::mono_ns();
    if (g >= 0) {
        gfx::graph_run(g as int);
    } else {
        gfx::begin_batch();
        gpu_step_record(m, parity, compute_logits);
        tp1 = time::mono_ns();
        gfx::end_batch();
    }
    int tp2 = time::mono_ns();
    s.pos = pos + 1;

    s.gpu_top_n = 0;
    if (compute_logits) {
        if (kk > 0) {
            gfx::host_read_shared_dec32(m.gpu_step[5], s.top);
            s.gpu_top_n = kk;
        } else {
            gfx::read_into_shared_dec32(m.gpu_aux[11], s.logits);
        }
    }
    int tp3 = time::mono_ns();
    s.prof_rec_ns = s.prof_rec_ns + ((tp1 - tp0) as int64);
    s.prof_gpu_ns = s.prof_gpu_ns + ((tp2 - tp1) as int64);
    s.prof_read_ns = s.prof_read_ns + ((tp3 - tp2) as int64);
    s.prof_steps = s.prof_steps + 1;
}

priv f gpu_prefill_init(LlmModel m) {
    if (arr::len(m.gpu_pre) > 0) { return; }
    Config c = m.cfg;
    int64 gp = GPU_PREFILL;
    int64 qkv_rows = c.dim + 2 * c.kv_dim;
    arr::push(m.gpu_pre, gfx::buffer_host_int32(gp as int));
    arr::push(m.gpu_pre, gfx::zeros_dec32((gp * c.dim) as int));
    arr::push(m.gpu_pre, gfx::zeros_dec32((gp * c.dim) as int));
    arr::push(m.gpu_pre, gfx::zeros_dec32((gp * c.dim) as int));
    arr::push(m.gpu_pre, gfx::zeros_dec32((gp * qkv_rows) as int));
    arr::push(m.gpu_pre, gfx::zeros_dec32((gp * qkv_rows) as int));
    arr::push(m.gpu_pre, gfx::zeros_dec32((gp * 3 * c.dim) as int));
    arr::push(m.gpu_pre, gfx::zeros_dec32((gp * c.hidden_dim) as int));
    arr::push(m.gpu_pre, gfx::range((gp * c.dim) as int));
    arr::push(m.gpu_pre, gfx::range((gp * qkv_rows) as int));
    arr::push(m.gpu_pre, gfx::range((gp * c.kv_dim) as int));
    arr::push(m.gpu_pre, gfx::range((qkv_rows * 8) as int));
    arr::push(m.gpu_pre, gfx::range((c.dim * 8) as int));
    arr::push(m.gpu_pre, gfx::range((c.hidden_dim * 8) as int));
    arr::push(m.gpu_pre, gfx::range((3 * c.dim * 8) as int));
    arr::push(m.gpu_pre, gfx::zeros_dec32((gp * c.n_heads * c.max_seq_len) as int));
    arr::push(m.gpu_pre, gfx::range((gp * c.n_heads * c.max_seq_len) as int));
    arr::push(m.gpu_pre, gfx::range(gp as int));
}

priv f forward_gpu_prefill(LlmModel m, Session s, array<int64> toks, int64 i0, int64 nt, bool compute_logits) {
    Config c = m.cfg;
    int64 dim = c.dim;
    int64 hidden = c.hidden_dim;
    int64 kv_dim = c.kv_dim;
    int64 qkv_rows = dim + 2 * kv_dim;
    int64 pos0 = s.pos;
    gpu_step_init(m);
    gpu_prefill_init(m);
    int64 dim_blocks = math::div(dim, 64) as int64;
    int64 hid_blocks = math::div(hidden, 64) as int64;
    int64 dim_words = math::div(dim, 4) as int64;
    int64 hid_words = math::div(hidden, 4) as int64;

    array<int32> tv = [];
    for (int64 k = 0; k < GPU_PREFILL; k = k + 1) {
        int32 tok = 0;
        if (k < nt) { tok = toks[i0 + k] as int32; }
        arr::push(tv, tok);
    }
    gfx::host_write_int32(m.gpu_pre[0], tv);
    int64 kk = s.gpu_k;
    if (kk > GPU_TOPK_MAX) { kk = GPU_TOPK_MAX; }
    if (kk > c.vocab_size) { kk = c.vocab_size; }
    if (!compute_logits) { kk = 0; }
    array<int32> stv = [0 as int32, (pos0 + nt - 1) as int32, kk as int32, 0 as int32];
    gfx::host_write_int32(m.gpu_step[0], stv);

    Buffer gxT = m.gpu_pre[1];
    Buffer gx2T = m.gpu_pre[2];
    Buffer gxbT = m.gpu_pre[3];
    Buffer gqkvT = m.gpu_pre[4];
    Buffer grotT = m.gpu_pre[5];
    Buffer gbcxT = m.gpu_pre[6];
    Buffer ghbT = m.gpu_pre[7];
    Buffer rT_dim = m.gpu_pre[8];
    Buffer rT_qkv = m.gpu_pre[9];
    Buffer rT_kv = m.gpu_pre[10];
    Buffer rM_qkv = m.gpu_pre[11];
    Buffer rM_dim = m.gpu_pre[12];
    Buffer rM_hid = m.gpu_pre[13];
    Buffer rM_3dim = m.gpu_pre[14];
    Buffer rG = m.gpu_pre[17];

    Buffer r_dim = m.gpu_ranges[1];
    Buffer r_voc = m.gpu_ranges[3];
    Buffer r_scores = m.gpu_ranges[5];
    Buffer g_rms_att = m.gpu_aux[1];
    Buffer g_rms_ffn = m.gpu_aux[2];
    Buffer g_rms_fin = m.gpu_aux[3];
    Buffer g_rcos = m.gpu_aux[4];
    Buffer g_rsin = m.gpu_aux[5];
    Buffer gxb = m.gpu_aux[8];
    Buffer glogits = m.gpu_aux[11];
    Buffer g_qnorm = m.gpu_aux[14];
    Buffer g_knorm = m.gpu_aux[15];
    Buffer g_conv_w = m.gpu_aux[16];
    Buffer gscores = m.gpu_aux[17];
    Buffer st = m.gpu_step[0];

    dec64 inv_sqrt_head = 1.0 / math::sqrt(c.head_size as dec64);
    dec64 ntd = nt as dec64;
    array<dec64> p_qkv = gpu_params4(dim_words as dec64, dim_blocks as dec64, qkv_rows as dec64, ntd);
    array<dec64> p_dim = gpu_params4(dim_words as dec64, dim_blocks as dec64, dim as dec64, ntd);
    array<dec64> p_3dim = gpu_params4(dim_words as dec64, dim_blocks as dec64, (3 * dim) as dec64, ntd);
    array<dec64> p_hid = gpu_params4(dim_words as dec64, dim_blocks as dec64, hidden as dec64, ntd);
    array<dec64> p_down = gpu_params4(hid_words as dec64, hid_blocks as dec64, dim as dec64, ntd);
    array<dec64> p_kst = [kv_dim as dec64, dim as dec64, pos0 as dec64, ntd, qkv_rows as dec64, 0.0, 0.0, 0.0];
    array<dec64> p_vst = [kv_dim as dec64, (dim + kv_dim) as dec64, pos0 as dec64, ntd, qkv_rows as dec64, 0.0, 0.0, 0.0];
    array<dec64> p_rope = [dim as dec64, kv_dim as dec64, c.head_size as dec64, pos0 as dec64, 0.0, 0.0, c.max_seq_len as dec64, 0.0];
    array<dec64> p_attT = [c.head_size as dec64, kv_dim as dec64, c.kv_mul as dec64, pos0 as dec64,
                           inv_sqrt_head, c.max_seq_len as dec64, qkv_rows as dec64, ntd,
                           c.n_heads as dec64, dim as dec64, 0.0, 0.0];

    Buffer emb_q = m.gpu_lm_head[0];
    Buffer emb_s = m.gpu_lm_head[1];
    if (c.tie_embeddings == 0) {
        emb_q = m.gpu_emb[0];
        emb_s = m.gpu_emb[1];
    }

    int tp0 = time::mono_ns();
    gfx::begin_batch();
    gfx::run_into_with(gpu_embed_q8_t, gxT, rT_dim, emb_q, emb_s, m.gpu_pre[0], gpu_params4(dim_words as dec64, dim_blocks as dec64, dim as dec64, 0.0));

    for (int64 l = 0; l < c.n_layers; l = l + 1) {
        int64 l2 = l * 2;
        array<dec64> p_rms = gpu_params5(dim as dec64, l as dec64, c.rms_eps, ntd, 0.0);
        gfx::run_groups_into_with(gpu_wg_rmsnorm_rows, gxbT, rG, gxT, g_rms_att, p_rms);

        if (c.layer_types[l] == 0) {
            int64 ai = c.attn_idx[l];
            int64 ai2 = ai * 2;
            gfx::run_groups_into_with(gpu_wg_q8_matmat, gqkvT, rM_qkv, m.gpu_wqkv[ai2], m.gpu_wqkv[ai2 + 1], gxbT, p_qkv);
            if (c.has_qk_norm == 1) {
                array<dec64> p_qkr = [dim as dec64, kv_dim as dec64, c.head_size as dec64, pos0 as dec64, ai as dec64, c.rms_eps, c.max_seq_len as dec64, 0.0];
                gfx::run_into_with(gpu_qknorm_rope_qkv_t, grotT, rT_qkv, gqkvT, g_qnorm, g_knorm, g_rcos, g_rsin, p_qkr);
            } else {
                gfx::run_into_with(gpu_rope_qkv_t, grotT, rT_qkv, gqkvT, g_rcos, g_rsin, p_rope);
            }
            gfx::run_into_with(gpu_kv_store_t, m.gpu_k_cache[ai], rT_kv, grotT, p_kst);
            gfx::no_barrier();
            gfx::run_into_with(gpu_kv_store_t, m.gpu_v_cache[ai], rT_kv, grotT, p_vst);
            gfx::run_into_with(gpu_attn_scores_t, m.gpu_pre[15], m.gpu_pre[16], grotT, m.gpu_k_cache[ai], p_attT);
            gfx::run_groups_into_with(gpu_wg_attn_apply_t, gxbT, rT_dim, m.gpu_pre[15], m.gpu_v_cache[ai], p_attT);
            gfx::run_groups_into_with(gpu_wg_q8_matmat_add, gx2T, rM_dim, m.gpu_wo[ai2], m.gpu_wo[ai2 + 1], gxbT, gxT, p_dim);
        } else {
            int64 ci = c.conv_idx[l];
            int64 ci2 = ci * 2;
            gfx::run_groups_into_with(gpu_wg_q8_matmat, gbcxT, rM_3dim, m.gpu_conv_in[ci2], m.gpu_conv_in[ci2 + 1], gxbT, p_3dim);
            array<dec64> p_cv = gpu_params4(dim as dec64, ci as dec64, pos0 as dec64, ntd);
            gfx::run_into_with(gpu_conv_step_t, gxbT, rT_dim, gbcxT, g_conv_w, m.gpu_conv_s0[ci], m.gpu_conv_s1[ci], p_cv);
            int64 last = nt - 1;
            Buffer s_last = m.gpu_conv_s0[ci];
            Buffer s_prev = m.gpu_conv_s1[ci];
            if ((pos0 + last) % 2 == 1) {
                s_last = m.gpu_conv_s1[ci];
                s_prev = m.gpu_conv_s0[ci];
            }
            gfx::run_into_with(gpu_conv_bx_row, s_last, r_dim, gbcxT, gpu_params(dim, last));
            if (nt >= 2) {
                gfx::no_barrier();
                gfx::run_into_with(gpu_conv_bx_row, s_prev, r_dim, gbcxT, gpu_params(dim, last - 1));
            }
            gfx::run_groups_into_with(gpu_wg_q8_matmat_add, gx2T, rM_dim, m.gpu_conv_out[ci2], m.gpu_conv_out[ci2 + 1], gxbT, gxT, p_dim);
        }

        gfx::run_groups_into_with(gpu_wg_rmsnorm_rows, gxbT, rG, gx2T, g_rms_ffn, p_rms);
        gfx::run_groups_into_with(gpu_wg_q8_swiglu_mm, ghbT, rM_hid, m.gpu_w1[l2], m.gpu_w1[l2 + 1], m.gpu_w3[l2], m.gpu_w3[l2 + 1], gxbT, p_hid);
        gfx::run_groups_into_with(gpu_wg_q8_matmat_add, gxT, rM_dim, m.gpu_w2[l2], m.gpu_w2[l2 + 1], ghbT, gx2T, p_down);
    }

    if (compute_logits) {
        Buffer r_groups = m.gpu_step[2];
        Buffer r_one = m.gpu_step[3];
        gfx::run_groups_into_with(gpu_wg_rmsnorm_rows, gxb, r_one, gxT, g_rms_fin, gpu_params5(dim as dec64, 0.0, c.rms_eps, 1.0, (nt - 1) as dec64));
        gfx::run_groups_into_with(gpu_wg_q8_matvec, glogits, r_voc, m.gpu_lm_head[0], m.gpu_lm_head[1], gxb, gpu_params(dim_words, dim_blocks));
        gfx::run_groups_into_with(gpu_wg_topk1, m.gpu_step[4], r_groups, glogits, st, gpu_params(c.vocab_size, GPU_TOPK_CHUNK));
        gfx::run_groups_into_with(gpu_wg_topk2, m.gpu_step[5], r_one, m.gpu_step[4], st, gpu_params(math::div(c.vocab_size + GPU_TOPK_CHUNK - 1, GPU_TOPK_CHUNK) as int64, 0));
    }
    gfx::end_batch();
    s.pos = pos0 + nt;
    s.gpu_top_n = 0;
    if (compute_logits) {
        if (kk > 0) {
            gfx::host_read_shared_dec32(m.gpu_step[5], s.top);
            s.gpu_top_n = kk;
        } else {
            gfx::read_into_shared_dec32(glogits, s.logits);
        }
    }
}

priv f gpu_graphs_off() {
    return os::getenv_or("XI_LLM_NO_GRAPH", "") == "1";
}

priv f gguf_embed(Buffer out, Buffer r_dim, GgufTensor t, int64 token, int64 dim) {
    if (t.qtype == 11) {
        gfx::run_into_with(gpu_embed_q3k, out, r_dim, t.wq, t.ws, gpu_params(token, math::div(dim, 256) as int64));
    } else if (t.qtype == 14) {
        gfx::run_into_with(gpu_embed_q6k, out, r_dim, t.wq, t.ws, gpu_params(token, math::div(dim, 256) as int64));
    } else if (t.qtype == 12) {
        gfx::run_into_with(gpu_embed_q4k, out, r_dim, t.wq, t.ws, gpu_params(token, math::div(dim, 256) as int64));
    } else if (t.qtype == 2) {
        gfx::run_into_with(gpu_embed_q4_0, out, r_dim, t.wq, t.ws, gpu_params(token, math::div(dim, 32) as int64));
    } else if (t.qtype == 8) {
        gfx::run_into_with(gpu_embed_q8_0, out, r_dim, t.wq, t.ws, gpu_params(token, math::div(dim, 32) as int64));
    } else {
        gfx::run_into_with(gpu_embed, out, r_dim, t.wq, gpu_params(token, dim));
    }
}

priv f gguf_matvec(Buffer out, Buffer r_rows, GgufTensor t, Buffer x, int64 cols) {
    if (t.qtype == 11) {
        gfx::run_groups_into_with(gpu_wg_q3k_matvec, out, r_rows, t.wq, t.ws, x, gpu_params(math::div(cols, 256) as int64, 0));
    } else if (t.qtype == 14) {
        gfx::run_groups_into_with(gpu_wg_q6k_matvec, out, r_rows, t.wq, t.ws, x, gpu_params(math::div(cols, 256) as int64, 0));
    } else if (t.qtype == 12) {
        gfx::run_groups_into_with(gpu_wg_q4k_matvec, out, r_rows, t.wq, t.ws, x, gpu_params(math::div(cols, 256) as int64, 0));
    } else if (t.qtype == 2) {
        gfx::run_groups_into_with(gpu_wg_q4_0_matvec, out, r_rows, t.wq, t.ws, x, gpu_params(math::div(cols, 32) as int64, 0));
    } else if (t.qtype == 8) {
        gfx::run_groups_into_with(gpu_wg_q8_0_matvec, out, r_rows, t.wq, t.ws, x, gpu_params(math::div(cols, 32) as int64, 0));
    }
}

priv f gguf_matvec_add(Buffer out, Buffer r_rows, GgufTensor t, Buffer x, Buffer res_buf, int64 cols) {
    if (t.qtype == 11) {
        gfx::run_groups_into_with(gpu_wg_q3k_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, gpu_params(math::div(cols, 256) as int64, 0));
    } else if (t.qtype == 14) {
        gfx::run_groups_into_with(gpu_wg_q6k_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, gpu_params(math::div(cols, 256) as int64, 0));
    } else if (t.qtype == 12) {
        gfx::run_groups_into_with(gpu_wg_q4k_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, gpu_params(math::div(cols, 256) as int64, 0));
    } else if (t.qtype == 2) {
        gfx::run_groups_into_with(gpu_wg_q4_0_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, gpu_params(math::div(cols, 32) as int64, 0));
    } else if (t.qtype == 8) {
        gfx::run_groups_into_with(gpu_wg_q8_0_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, gpu_params(math::div(cols, 32) as int64, 0));
    }
}

priv f gguf_matvec_p(Buffer out, Buffer r_rows, GgufTensor t, Buffer x, array<dec64> p256, array<dec64> p32) {
    if (t.qtype == 11) {
        gfx::run_groups_into_with(gpu_wg_q3k_matvec, out, r_rows, t.wq, t.ws, x, p256);
    } else if (t.qtype == 14) {
        gfx::run_groups_into_with(gpu_wg_q6k_matvec, out, r_rows, t.wq, t.ws, x, p256);
    } else if (t.qtype == 12) {
        gfx::run_groups_into_with(gpu_wg_q4k_matvec, out, r_rows, t.wq, t.ws, x, p256);
    } else if (t.qtype == 2) {
        gfx::run_groups_into_with(gpu_wg_q4_0_matvec, out, r_rows, t.wq, t.ws, x, p32);
    } else if (t.qtype == 8) {
        gfx::run_groups_into_with(gpu_wg_q8_0_matvec, out, r_rows, t.wq, t.ws, x, p32);
    }
}

priv f gguf_matvec_add_p(Buffer out, Buffer r_rows, GgufTensor t, Buffer x, Buffer res_buf, array<dec64> p256, array<dec64> p32) {
    if (t.qtype == 11) {
        gfx::run_groups_into_with(gpu_wg_q3k_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, p256);
    } else if (t.qtype == 14) {
        gfx::run_groups_into_with(gpu_wg_q6k_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, p256);
    } else if (t.qtype == 12) {
        gfx::run_groups_into_with(gpu_wg_q4k_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, p256);
    } else if (t.qtype == 2) {
        gfx::run_groups_into_with(gpu_wg_q4_0_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, p32);
    } else if (t.qtype == 8) {
        gfx::run_groups_into_with(gpu_wg_q8_0_matvec_add, out, r_rows, t.wq, t.ws, x, res_buf, p32);
    }
}

priv f forward_gguf_gpu(LlmModel m, Session s, int64 token, bool compute_logits) {
    Config c = m.cfg;
    int64 dim = c.dim;
    int64 q_dim = c.q_dim;
    int64 hidden_dim = c.hidden_dim;
    int64 kv_dim = c.kv_dim;
    int64 pos = s.pos;

    Buffer r_dim = m.gpu_ranges[0];
    Buffer r_qdim = m.gpu_ranges[1];
    Buffer r_kvdim = m.gpu_ranges[2];
    Buffer r_hid = m.gpu_ranges[3];
    Buffer r_voc = m.gpu_ranges[4];
    Buffer r_scores = m.gpu_ranges[5];

    Buffer g_rms_fin = m.gpu_aux[0];
    Buffer g_rcos = m.gpu_aux[1];
    Buffer g_rsin = m.gpu_aux[2];
    Buffer gx = m.gpu_aux[3];
    Buffer gx2 = m.gpu_aux[4];
    Buffer gxb = m.gpu_aux[5];
    Buffer gq = m.gpu_aux[6];
    Buffer gq_rot = m.gpu_aux[7];
    Buffer gk = m.gpu_aux[8];
    Buffer gk_rot = m.gpu_aux[9];
    Buffer gv = m.gpu_aux[10];
    Buffer gxb_q = m.gpu_aux[11];
    Buffer ghb = m.gpu_aux[12];
    Buffer ghb2 = m.gpu_aux[13];
    Buffer ghb3 = m.gpu_aux[14];
    Buffer glogits = m.gpu_aux[15];
    Buffer gscores = m.gpu_aux[16];

    dec64 inv_sqrt_head = 1.0 / math::sqrt(c.head_size as dec64);
    array<dec64> prms = m.gpu_rms_params[0];
    array<dec64> p_rope = gpu_params4(c.head_size as dec64, pos as dec64, c.rope_type as dec64, 0.0);
    array<dec64> p_att = gpu_params6(c.head_size as dec64, kv_dim as dec64, c.kv_mul as dec64, pos as dec64, inv_sqrt_head, c.max_seq_len as dec64);
    array<dec64> p_dim_256 = gpu_params(math::div(dim, 256) as int64, 0);
    array<dec64> p_dim_32 = gpu_params(math::div(dim, 32) as int64, 0);
    array<dec64> p_qdim_256 = gpu_params(math::div(q_dim, 256) as int64, 0);
    array<dec64> p_qdim_32 = gpu_params(math::div(q_dim, 32) as int64, 0);
    array<dec64> p_hid_256 = gpu_params(math::div(hidden_dim, 256) as int64, 0);
    array<dec64> p_hid_32 = gpu_params(math::div(hidden_dim, 32) as int64, 0);

    int tp0 = time::mono_ns();
    if (m.gguf_emb_on_cpu) {
        gfx::gguf_embed_row(m.gguf_path, m.gguf_emb_off, dim, m.gguf_emb_type as int32, token, gx);
    }
    gfx::begin_batch();

    if (!m.gguf_emb_on_cpu) {
        gguf_embed(gx, r_dim, m.gguf_emb, token, dim);
    }

    for (int64 l = 0; l < c.n_layers; l = l + 1) {
        gfx::run_groups_into_with(gpu_wg_rmsnorm, gxb, r_dim, gx, m.gguf_rms_att[l], prms);

        gguf_matvec_p(gq, r_qdim, m.gguf_wq[l], gxb, p_dim_256, p_dim_32);
        gfx::no_barrier();
        gguf_matvec_p(gk, r_kvdim, m.gguf_wk[l], gxb, p_dim_256, p_dim_32);
        gfx::no_barrier();
        gguf_matvec_p(gv, r_kvdim, m.gguf_wv[l], gxb, p_dim_256, p_dim_32);

        gfx::run_into_with(gpu_rope_vec, gq_rot, r_qdim, gq, g_rcos, g_rsin, p_rope);
        gfx::no_barrier();
        gfx::run_into_with(gpu_rope_vec, gk_rot, r_kvdim, gk, g_rcos, g_rsin, p_rope);

        gfx::copy_slice(m.gpu_k_cache[l], (pos * kv_dim) as int, gk_rot, 0, kv_dim as int);
        gfx::copy_slice(m.gpu_v_cache[l], (pos * kv_dim) as int, gv, 0, kv_dim as int);

        gfx::run_into_with(gpu_attn_scores, gscores, r_scores, gq_rot, m.gpu_k_cache[l], p_att);
        gfx::run_groups_into_with(gpu_wg_attn_apply, gxb_q, r_qdim, gscores, m.gpu_v_cache[l], p_att);
        gguf_matvec_add_p(gx2, r_dim, m.gguf_wo[l], gxb_q, gx, p_qdim_256, p_qdim_32);

        gfx::run_groups_into_with(gpu_wg_rmsnorm, gxb, r_dim, gx2, m.gguf_rms_ffn[l], prms);
        GgufTensor t1 = m.gguf_w1[l];
        GgufTensor t3 = m.gguf_w3[l];
        if (t1.qtype == 11 && t3.qtype == 11) {
            gfx::run_groups_into_with(gpu_wg_q3k_swiglu, ghb, r_hid, t1.wq, t1.ws, t3.wq, t3.ws, gxb, p_dim_256);
        } else {
            gguf_matvec_p(ghb2, r_hid, t1, gxb, p_dim_256, p_dim_32);
            gguf_matvec_p(ghb3, r_hid, t3, gxb, p_dim_256, p_dim_32);
            gfx::run_into(gpu_silu_mul, ghb, r_hid, ghb2, ghb3);
        }
        gguf_matvec_add_p(gx, r_dim, m.gguf_w2[l], ghb, gx2, p_hid_256, p_hid_32);
    }

    if (compute_logits) {
        gfx::run_groups_into_with(gpu_wg_rmsnorm, gxb, r_dim, gx, g_rms_fin, prms);
        gguf_matvec_p(glogits, r_voc, m.gguf_lm_head, gxb, p_dim_256, p_dim_32);
    }

    int tp1 = time::mono_ns();
    gfx::end_batch();
    int tp2 = time::mono_ns();
    s.pos = pos + 1;

    if (compute_logits) {
        gfx::read_into_shared_dec32(glogits, s.logits);
    }
    int tp3 = time::mono_ns();
    s.prof_rec_ns = s.prof_rec_ns + ((tp1 - tp0) as int64);
    s.prof_gpu_ns = s.prof_gpu_ns + ((tp2 - tp1) as int64);
    s.prof_read_ns = s.prof_read_ns + ((tp3 - tp2) as int64);
    s.prof_steps = s.prof_steps + 1;
}

f forward(LlmModel m, Session s, int64 token, bool compute_logits) {
    Config c = m.cfg;
    if (s.pos >= c.max_seq_len) {
        return;
    }
    s.gpu_top_n = 0;
    if (m.is_gguf) {
        forward_gguf_gpu(m, s, token, compute_logits);
        return;
    }
    if (m.gpu_mode == 2 && m.gpu_ready) {
        forward_gpu_batched(m, s, token, compute_logits);
        return;
    }
    forward_cpu(m, s, [token], 0, 1, compute_logits);
}

priv f forward_cpu(LlmModel m, Session s, array<int64> toks, int64 i0, int64 t, bool compute_logits) {
    Config c = m.cfg;
    s.gpu_top_n = 0;
    int64 dim = c.dim;
    int64 hidden = c.hidden_dim;
    int64 hs = c.head_size;
    int64 kv_dim = c.kv_dim;
    int64 pos = s.pos;
    int64 vocab = c.vocab_size;

    for (int64 k = 0; k < t; k = k + 1) {
        inference::_llm_dequant_row(m.token_emb.q, 0, m.token_emb.s, 0, dim, toks[i0 + k], s.x, k * dim);
    }
    dec64 scale = 1.0 / math::sqrt(hs as dec64);

    for (int64 l = 0; l < c.n_layers; l = l + 1) {
        for (int64 k = 0; k < t; k = k + 1) {
            rmsnorm(s.xb, k * dim, s.x, k * dim, m.rms_att, l * dim, dim, c.rms_eps);
        }

        if (c.layer_types[l] == 0) {
            int64 ai = c.attn_idx[l];
            int64 qo = ai * dim * dim;
            int64 ko = ai * kv_dim * dim;
            inference::_llm_matmul3(m.wq.q, qo, m.wq.s, math::div(qo, 64) as int64, dim, s.q, 0, dim,
                                 m.wk.q, ko, m.wk.s, math::div(ko, 64) as int64, kv_dim, s.k, 0, kv_dim,
                                 m.wv.q, ko, m.wv.s, math::div(ko, 64) as int64, kv_dim, s.v, 0, kv_dim,
                                 dim, s.xb, 0, dim, t);
            for (int64 k = 0; k < t; k = k + 1) {
                if (c.has_qk_norm == 1) {
                    head_norm(s.q, k * dim, c.n_heads, hs, m.q_norm, ai * hs, c.rms_eps);
                    head_norm(s.k, k * kv_dim, c.n_kv_heads, hs, m.k_norm, ai * hs, c.rms_eps);
                }
                apply_rope(s.q, k * dim, c.n_heads, hs, m.rope_cos, m.rope_sin, pos + k);
                apply_rope(s.k, k * kv_dim, c.n_kv_heads, hs, m.rope_cos, m.rope_sin, pos + k);
            }
            int64 loff = ai * c.max_seq_len * kv_dim;
            copy_shared(s.key_cache, loff + pos * kv_dim, s.k, 0, t * kv_dim);
            copy_shared(s.val_cache, loff + pos * kv_dim, s.v, 0, t * kv_dim);
            inference::_llm_attention(s.q, 0, dim, s.key_cache, s.val_cache, loff, s.xb, 0, dim,
                                   c.n_heads, c.n_kv_heads, hs, pos, t, scale);
            q8_matmul(m.wo, qo, dim, dim, s.xb, 0, dim, t, s.x, 0, dim, true);
        } else {
            int64 ci = c.conv_idx[l];
            q8_matmul(m.conv_in, ci * 3 * dim * dim, 3 * dim, dim, s.xb, 0, dim, t, s.bcx, 0, 3 * dim, false);
            int64 cbase = ci * dim;
            for (int64 k = 0; k < t; k = k + 1) {
                int64 p = pos + k;
                int64 bo = k * 3 * dim;
                int64 xo = k * dim;
                for (int64 i = 0; i < dim; i = i + 1) {
                    dec32 bx = s.bcx[bo + i] * s.bcx[bo + 2 * dim + i];
                    dec32 h0 = 0.0 as dec32;
                    dec32 h1 = 0.0 as dec32;
                    if (p >= 2) { h0 = s.conv_s0[cbase + i]; }
                    if (p >= 1) { h1 = s.conv_s1[cbase + i]; }
                    int64 wbase = (cbase + i) * 3;
                    dec32 cv = m.conv_w[wbase] * h0 + m.conv_w[wbase + 1] * h1 + m.conv_w[wbase + 2] * bx;
                    s.conv_s0[cbase + i] = h1;
                    s.conv_s1[cbase + i] = bx;
                    s.xb[xo + i] = s.bcx[bo + dim + i] * cv;
                }
            }
            q8_matmul(m.conv_out, ci * dim * dim, dim, dim, s.xb, 0, dim, t, s.x, 0, dim, true);
        }

        for (int64 k = 0; k < t; k = k + 1) {
            rmsnorm(s.xb, k * dim, s.x, k * dim, m.rms_ffn, l * dim, dim, c.rms_eps);
        }
        int64 wo1 = l * hidden * dim;
        inference::_llm_swiglu(m.w1.q, wo1, m.w1.s, math::div(wo1, 64) as int64,
                            m.w3.q, wo1, m.w3.s, math::div(wo1, 64) as int64,
                            hidden, dim, s.xb, 0, dim, t, s.hb, 0, s.hb2, 0, hidden);
        q8_matmul(m.w2, l * dim * hidden, dim, hidden, s.hb, 0, hidden, t, s.x, 0, dim, true);
    }

    s.pos = pos + t;

    if (compute_logits) {
        rmsnorm(s.xb, 0, s.x, (t - 1) * dim, m.rms_final, 0, dim, c.rms_eps);
        if (m.gpu_mode == 1 && m.gpu_lm_ready) {
            Buffer bx = m.gpu_hyb[2];
            gfx::free(bx);
            bx = gfx::buffer_shared_dec32(s.xb, 0, dim);
            m.gpu_hyb[2] = bx;
            gfx::run_groups_into_with(gpu_wg_q8_matvec, m.gpu_hyb[1], m.gpu_hyb[0], m.gpu_lm_head[0], m.gpu_lm_head[1], bx,
                                      gpu_params(math::div(dim, 4) as int64, math::div(dim, 64) as int64));
            gfx::read_into_shared_dec32(m.gpu_hyb[1], s.logits);
        } else {
            q8_matmul(m.lm_head, 0, vocab, dim, s.xb, 0, dim, 1, s.logits, 0, vocab, false);
        }
    }
}

f prefill(LlmModel m, Session s, array<int64> tokens) {
    array<int64> all = [];
    if (s.pos == 0 && m.cfg.bos_id >= 0) {
        arr::push(all, m.cfg.bos_id);
    }
    for t in tokens { arr::push(all, t); }
    int64 n = arr::len(all) as int64;
    prefill_part(m, s, all, 0, n, true);
}

f prefill_part(LlmModel m, Session s, array<int64> tokens, int64 start, int64 n, bool last_logits) {
    int64 i = start;
    int64 end = start + n;
    bool gpu = !m.is_gguf && m.gpu_mode == 2 && m.gpu_ready;
    bool cpu = !m.is_gguf && !gpu;
    bool gpu_block = gpu && os::getenv_or("XI_LLM_GPU_PREFILL", "") != "0";
    while (i < end) {
        int64 room = m.cfg.max_seq_len - s.pos;
        if (room <= 0) { return; }
        int64 t = 1;
        if (cpu || gpu_block) {
            int64 cap = PREFILL_BLOCK;
            if (gpu_block) { cap = GPU_PREFILL; }
            t = end - i;
            if (t > cap) { t = cap; }
            if (t > room) { t = room; }
        }
        bool logits = last_logits && (i + t == end);
        if (cpu) {
            forward_cpu(m, s, tokens, i, t, logits);
        } else if (gpu_block) {
            forward_gpu_prefill(m, s, tokens, i, t, logits);
        } else {
            forward(m, s, tokens[i], logits);
        }
        i = i + t;
    }
}

priv f sample_top(LlmModel m, Session s, dec64 temperature, int64 k, dec64 top_p, dec64 rep_penalty, int64 n) {
    int64 vocab = m.cfg.vocab_size;
    array<int64> ids = [];
    array<dec32> vals = [];
    for (int64 j = 0; j < n; j = j + 1) {
        int64 id = s.top[2 * j + 1] as int64;
        if (id >= 0 && id < vocab) {
            arr::push(ids, id);
            arr::push(vals, s.top[2 * j]);
        }
    }
    int64 cn = arr::len(ids) as int64;
    if (rep_penalty > 1.0) {
        int64 rn = arr::len(s.recent_tokens) as int64;
        int64 start = rn - 64;
        if (start < 0) { start = 0; }
        for (int64 i = start; i < rn; i = i + 1) {
            int64 tid = s.recent_tokens[i];
            for (int64 j = 0; j < cn; j = j + 1) {
                if (ids[j] == tid) {
                    dec32 v = vals[j];
                    if (v > 0.0 as dec32) {
                        vals[j] = ((v as dec64) / rep_penalty) as dec32;
                    } else {
                        vals[j] = ((v as dec64) * rep_penalty) as dec32;
                    }
                }
            }
        }
    }
    for (int64 a = 1; a < cn; a = a + 1) {
        int64 id = ids[a];
        dec32 v = vals[a];
        int64 b = a - 1;
        while (b >= 0 && ids[b] > id) {
            ids[b + 1] = ids[b];
            vals[b + 1] = vals[b];
            b = b - 1;
        }
        ids[b + 1] = id;
        vals[b + 1] = v;
    }

    if (temperature <= 0.0) {
        int64 best_id = ids[0];
        dec32 best_val = vals[0];
        for (int64 j = 1; j < cn; j = j + 1) {
            if (vals[j] > best_val) {
                best_val = vals[j];
                best_id = ids[j];
            }
        }
        arr::push(s.recent_tokens, best_id);
        return best_id;
    }

    if (k > cn) { k = cn; }
    array<int64> top_ids = [];
    array<dec32> top_vals = [];
    arr::fill(top_ids, 0 as int64, k as int);
    arr::fill(top_vals, -1000000000.0 as dec32, k as int);
    dec32 thresh = -1000000000.0 as dec32;
    for (int64 i = 0; i < cn; i = i + 1) {
        dec32 v = vals[i];
        if (v > thresh) {
            int64 j = k - 1;
            while (j > 0 && v > top_vals[j - 1]) {
                top_vals[j] = top_vals[j - 1];
                top_ids[j] = top_ids[j - 1];
                j = j - 1;
            }
            top_vals[j] = v;
            top_ids[j] = ids[i];
            thresh = top_vals[k - 1];
        }
    }
    return sample_pick(s, temperature, k, top_p, top_ids, top_vals);
}

f sample(LlmModel m, Session s, dec64 temperature, int64 top_k, dec64 top_p, dec64 rep_penalty) {
    int64 vocab = m.cfg.vocab_size;
    int64 k_eff = top_k;
    if (k_eff <= 0 || k_eff > 64) { k_eff = 40; }
    if (temperature <= 0.0) { k_eff = 1; }
    int64 rn0 = arr::len(s.recent_tokens) as int64;
    int64 pen_n = 0;
    if (rep_penalty > 1.0) {
        pen_n = rn0;
        if (pen_n > 64) { pen_n = 64; }
    }
    int64 need = k_eff + pen_n;
    int64 have = s.gpu_top_n;
    int64 next_pen = 0;
    if (rep_penalty > 1.0) {
        next_pen = rn0 + 1;
        if (next_pen > 64) { next_pen = 64; }
    }
    s.gpu_k = k_eff + next_pen;
    if (have > 0 && have >= need) {
        return sample_top(m, s, temperature, k_eff, top_p, rep_penalty, have);
    }

    if (rep_penalty > 1.0) {
        int64 rn = arr::len(s.recent_tokens) as int64;
        int64 start = rn - 64;
        if (start < 0) { start = 0; }
        for (int64 i = start; i < rn; i = i + 1) {
            int64 tid = s.recent_tokens[i];
            if (tid >= 0 && tid < vocab) {
                dec32 v = s.logits[tid];
                if (v > 0.0 as dec32) {
                    s.logits[tid] = ((v as dec64) / rep_penalty) as dec32;
                } else {
                    s.logits[tid] = ((v as dec64) * rep_penalty) as dec32;
                }
            }
        }
    }

    if (temperature <= 0.0) {
        int64 best_id = 0;
        dec32 best_val = s.logits[0];
        for (int64 i = 1; i < vocab; i = i + 1) {
            dec32 v = s.logits[i];
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        arr::push(s.recent_tokens, best_id);
        return best_id;
    }

    int64 k = top_k;
    if (k <= 0 || k > 64) { k = 40; }
    if (k > vocab) { k = vocab; }

    array<int64> top_ids = [];
    array<dec32> top_vals = [];
    arr::fill(top_ids, 0 as int64, k as int);
    arr::fill(top_vals, -1000000000.0 as dec32, k as int);

    dec32 thresh = -1000000000.0 as dec32;
    for (int64 i = 0; i < vocab; i = i + 1) {
        dec32 v = s.logits[i];
        if (v > thresh) {
            int64 j = k - 1;
            while (j > 0 && v > top_vals[j - 1]) {
                top_vals[j] = top_vals[j - 1];
                top_ids[j] = top_ids[j - 1];
                j = j - 1;
            }
            top_vals[j] = v;
            top_ids[j] = i;
            thresh = top_vals[k - 1];
        }
    }

    return sample_pick(s, temperature, k, top_p, top_ids, top_vals);
}

priv f sample_pick(Session s, dec64 temperature, int64 k, dec64 top_p, array<int64> top_ids, array<dec32> top_vals) {
    dec64 max_v = top_vals[0] as dec64;
    array<dec64> probs = [];
    dec64 sum_p = 0.0;
    for (int64 i = 0; i < k; i = i + 1) {
        dec64 p = math::exp(((top_vals[i] as dec64) - max_v) / temperature);
        arr::push(probs, p);
        sum_p = sum_p + p;
    }

    int64 cutoff = k;
    dec64 cum = 0.0;
    for (int64 i = 0; i < k; i = i + 1) {
        probs[i] = probs[i] / sum_p;
        cum = cum + probs[i];
        if (cum >= top_p) {
            cutoff = i + 1;
            break;
        }
    }

    Rng rng = s.rng;
    dec64 r = rng.unit() * cum;
    s.rng = rng;
    dec64 acc = 0.0;
    int64 chosen = top_ids[0];
    for (int64 i = 0; i < cutoff; i = i + 1) {
        acc = acc + probs[i];
        if (r <= acc) {
            chosen = top_ids[i];
            break;
        }
    }

    arr::push(s.recent_tokens, chosen);
    return chosen;
}

f is_stop_token(LlmModel m, int64 tid) {
    return tid == m.cfg.im_end_id || tid == m.cfg.eos_id;
}
