"""Stateless Core ML boundaries for the unmodified, single-object L0/EdgeTAM tracker.

Inputs to ImageFeatures are the reference loader's ImageNet-normalized 1024-square
frames (NOT the app's letterboxed 512-square images). Memory selection, temporal
positions, object-pointer history and reset remain host responsibilities.
"""

import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from final_eval import build
from l0_edgetam import HERE
from torch import nn


def load_reference():
    return build(
        "l0", str(Path(HERE) / "weights/stage_a_adapters.pt"), True, "cpu"
    ).eval()


class FixedResize(nn.Module):
    """Exact separable interpolation weights for a fixed spatial contract.

    Retains the reference's bicubic and antialiased bilinear interpolation,
    instead of substituting a different resize mode for export convenience.
    """

    def __init__(
        self, source_hw, target_hw, mode, align_corners=False, antialias=False
    ):
        super().__init__()

        def weights(n, m):
            basis = torch.eye(n)[None, None]
            return F.interpolate(
                basis,
                size=(n, m),
                mode=mode,
                align_corners=align_corners,
                antialias=antialias,
            )[0, 0]

        self.register_buffer("wy", weights(source_hw[0], target_hw[0]).T.contiguous())
        self.register_buffer("wx", weights(source_hw[1], target_hw[1]).contiguous())

    def forward(self, x):
        return torch.matmul(self.wy, torch.matmul(x, self.wx))


class ImageFeatures(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = copy.deepcopy(model.image_encoder)
        self.s0 = model.sam_mask_decoder.conv_s0
        self.s1 = model.sam_mask_decoder.conv_s1
        self.resize = FixedResize((1024, 1024), (512, 512), "bilinear", antialias=True)
        from efficientvit.models.nn.ops import UpSampleLayer

        shapes = {}
        hooks = []
        for name, layer in self.encoder.l0.named_modules():
            if isinstance(layer, UpSampleLayer) and layer.mode == "bicubic":

                def record(m, inputs, output, name=name):
                    shapes[name] = (
                        inputs[0].shape[-2:],
                        output.shape[-2:],
                        m.align_corners,
                    )

                hooks.append(layer.register_forward_hook(record))
        with torch.no_grad():
            self.encoder.l0_features(torch.zeros(1, 3, 1024, 1024))
        for hook in hooks:
            hook.remove()
        for name, (src, dst, align) in shapes.items():
            parent, _, key = name.rpartition(".")
            setattr(
                self.encoder.l0.get_submodule(parent),
                key,
                FixedResize(src, dst, "bicubic", align),
            )

    def forward(self, image):
        feats = self.encoder.l0.backbone(self.resize(image))
        emb = self.encoder.l0.norm(self.encoder.l0.neck(dict(feats))["sam_encoder"])
        f0 = self.encoder.a4(feats["stage0"])
        f1 = self.encoder.a8(feats["stage1"])
        f2 = self.encoder.a16(emb)
        return self.s0(f0), self.s1(f1), f2


class Decoder(nn.Module):
    def __init__(self, model, initial):
        super().__init__()
        self.model = model
        self.initial = initial

    def forward(self, pixel, high0, high1, coords=None):
        if self.initial:
            pixel = pixel + self.model.no_mem_embed.reshape(1, 256, 1, 1)
            points = {
                "point_coords": coords,
                "point_labels": torch.tensor(
                    [[2, 3]], dtype=torch.int32, device=pixel.device
                ),
            }
        else:
            points = None
        out = self.model._forward_sam_heads(
            pixel,
            point_inputs=points,
            high_res_features=[high0, high1],
            multimask_output=not self.initial,
        )
        # Keep scores for comparison; ptr is the selected token after no-object handling.
        return out[3], out[4], out[5], out[6]


class MemoryEncoder(nn.Module):
    def __init__(self, model, initial):
        super().__init__()
        self.model = model
        self.initial = initial

    def forward(self, pixel, mask, score):
        memory, pos = self.model._encode_new_memory(
            [pixel.flatten(2).permute(2, 0, 1)], [(64, 64)], mask, score, self.initial
        )
        return memory, pos[0]


def rotate(x, cos, sin):
    """Real-valued equivalent of view_as_complex(x) * (cos + 1j*sin)."""
    pair = x.reshape(*x.shape[:-1], -1, 2)
    real, imag = pair[..., 0], pair[..., 1]
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), -1).flatten(
        -2
    )


class RealAttention(nn.Module):
    def __init__(self, original, frequencies):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (
            original.q_proj,
            original.k_proj,
            original.v_proj,
            original.out_proj,
        )
        self.heads = original.num_heads
        self.register_buffer("cos", frequencies.real[None, None].clone())
        self.register_buffer("sin", frequencies.imag[None, None].clone())

    def forward(self, q, k, v, key_cos=None, key_sin=None):
        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)

        q, k, v = heads(self.q_proj(q)), heads(self.k_proj(k)), heads(self.v_proj(v))
        q = rotate(q, self.cos, self.sin)
        k = rotate(
            k,
            self.cos if key_cos is None else key_cos[:, None],
            self.sin if key_sin is None else key_sin[:, None],
        )
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).flatten(2))


class MemoryAttention(nn.Module):
    """Variable-length, already-packed memory. No zero-padding of attention tokens.

    Host supplies the reference's spatial/temporal memory positions and rotary
    coefficients: each spatial frame has 256 unrotated + 256 rotated tokens;
    pointer tokens are unrotated. This avoids tracing a fixed bank occupancy.
    """

    def __init__(self, model):
        super().__init__()
        self.original = model.memory_attention
        self.self_attns = nn.ModuleList()
        self.cross_attns = nn.ModuleList()

        for layer in self.original.layers:
            self.self_attns.append(
                RealAttention(
                    layer.self_attn, layer.self_attn.compute_cis(end_x=64, end_y=64)
                )
            )
            self.cross_attns.append(
                RealAttention(
                    layer.cross_attn_image, layer.cross_attn_image.freqs_cis_q
                )
            )
        pos = model.image_encoder.position_encoding(torch.zeros(1, 256, 64, 64))
        self.register_buffer("pos", pos.flatten(2).transpose(1, 2))

    def forward(self, pixel, memory, memory_pos, key_cos, key_sin):
        out = pixel.flatten(2).transpose(1, 2)
        if self.original.pos_enc_at_input:
            out = out + 0.1 * self.pos
        for i, layer in enumerate(self.original.layers):
            x = layer.norm1(out)
            q = x + self.pos if layer.pos_enc_at_attn else x
            out = out + self.self_attns[i](q, q, x)
            x = layer.norm2(out)
            q = x + self.pos if layer.pos_enc_at_cross_attn_queries else x
            k = memory + memory_pos if layer.pos_enc_at_cross_attn_keys else memory
            out = out + self.cross_attns[i](q, k, memory, key_cos, key_sin)
            x = layer.norm3(out)
            out = out + layer.linear2(layer.activation(layer.linear1(x)))
        return self.original.norm(out).transpose(1, 2).reshape(1, 256, 64, 64)


def rotary_keys(model, spatial_frames, pointer_tokens):
    frequencies = model.memory_attention.layers[0].cross_attn_image.freqs_cis_k
    ones = torch.ones_like(frequencies.real)
    zeros = torch.zeros_like(ones)
    cos = torch.cat([ones, frequencies.real], 0).repeat(spatial_frames, 1)
    sin = torch.cat([zeros, frequencies.imag], 0).repeat(spatial_frames, 1)
    return (
        torch.cat([cos, torch.ones(pointer_tokens, 128)], 0)[None],
        torch.cat([sin, torch.zeros(pointer_tokens, 128)], 0)[None],
    )
