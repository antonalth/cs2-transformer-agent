"""Frozen DINOv3 ViT-S/16 on CUDA. BF16 projections, FP32 residual and layer scales."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .fast import Vision


@triton.jit
def _rotate(QKV, COS, SIN, N, TOKENS: tl.constexpr, BLOCK: tl.constexpr):
    # One row is one 64-channel head of either Q or K. Leave V untouched.
    rows = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    token = rows // 12
    offset = token[:, None]*1152 + (rows % 12)[:, None]*64 + tl.arange(0, 32)[None, :]
    valid = token[:, None] < N
    angle = (token % TOKENS)[:, None]*32 + tl.arange(0, 32)[None, :]
    a = tl.load(QKV + offset, valid, 0).to(tl.float32)
    b = tl.load(QKV + offset + 32, valid, 0).to(tl.float32)
    c = tl.load(COS + angle)
    s = tl.load(SIN + angle)
    tl.store(QKV + offset, a*c - b*s, valid)
    tl.store(QKV + offset + 32, b*c + a*s, valid)


class FrozenSmall(Vision):
    """Fixed-resolution inference only. Never modify the source encoder."""
    @torch.no_grad()
    def __init__(self, encoder, width=320, height=240):
        super().__init__(encoder)
        c = encoder.config
        # Both S and S+ share attention geometry. The original layer owns its MLP.
        if (c.hidden_size, c.num_attention_heads, c.num_register_tokens, c.patch_size) != (
                384, 6, 4, 16) or encoder.training:
            raise ValueError("expected DINOv3 ViT-S/16 or S+/16 in eval mode")
        self.hw = (height, width)
        dummy = self.mean.new_empty((1, 3, height, width))
        def table(x, value):
            return F.pad(x[:, :32], (0, 0, 5, 0), value=value).contiguous()
        cos, sin = encoder.rope_embeddings(dummy)
        self.cos, self.sin = table(cos, 1.), table(sin, 0.)
        self.projections = []
        for layer in encoder.layer:
            attn = layer.attention
            q, k, v = attn.q_proj, attn.k_proj, attn.v_proj
            self.projections.append((
                torch.cat([q.weight, k.weight, v.weight]).bfloat16(),
                torch.cat([q.bias, torch.zeros_like(q.bias), v.bias]).bfloat16()))

    @torch.no_grad()
    def __call__(self, rgb):
        if rgb.shape[1:3] != self.hw:
            raise ValueError("input resolution does not match the cached rotary table")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.encoder.embeddings(((rgb.float()/255-self.mean)/self.std).permute(0, 3, 1, 2))
            b, t, d = x.shape
            for layer, weights in zip(self.encoder.layer, self.projections, strict=True):
                qkv = F.linear(layer.norm1(x), *weights)
                _rotate[(triton.cdiv(b*t*12, 16),)](qkv, self.cos, self.sin, b*t, t, 16,
                                                     enable_fp_fusion=False)
                q, k, v = qkv.view(b, t, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind()
                a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
                x = x + layer.layer_scale1(layer.attention.o_proj(a))
                x = x + layer.layer_scale2(layer.mlp(layer.norm2(x)))
            return self.encoder.norm(x)[:, 5:]
