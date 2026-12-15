import torch
import torch.nn as nn
import torch.nn.functional as F
import math
 

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_features, hidden_features, 1, 1, 0, bias=True),
            nn.GELU(),
            nn.BatchNorm1d(hidden_features, eps=1e-5),
        )
        self.proj = nn.Conv1d(hidden_features, hidden_features, 3, 1, 1, groups=hidden_features)
        self.proj_act = nn.GELU()
        self.proj_bn = nn.BatchNorm1d(hidden_features, eps=1e-5)
        self.conv2 = nn.Sequential(
            nn.Conv1d(hidden_features, out_features, 1, 1, 0, bias=True),
            nn.BatchNorm1d(out_features, eps=1e-5),
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, N, C = x.shape
        x = x.permute(0, 2, 1) 
        x = self.conv1(x)
        x = self.drop(x)
        x = self.proj(x) + x
        x = self.proj_act(x)
        x = self.proj_bn(x)
        x = self.conv2(x)
        x = x.permute(0, 2, 1)
        x = self.drop(x)
        return x
    

class TokenSelfAttention(nn.Module):
    """Token self-attention with learnable signed Relative Anatomical Position Bias."""
    def __init__(self, dim, num_tokens, num_heads=8, qkv_bias=False,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.num_tokens = int(num_tokens)
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

 
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(2 * self.num_tokens - 1, num_heads))
        coords = torch.arange(self.num_tokens)
        rel = coords[:, None] - coords[None, :] + self.num_tokens - 1
        self.register_buffer('relative_position_index', rel.long(), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        if T != self.num_tokens:
            raise RuntimeError(
                f"Relative-token attention expects T={self.num_tokens}, got T={T}.")
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale

        rel_bias = self.relative_position_bias_table[
            self.relative_position_index.reshape(-1)
        ].reshape(T, T, self.num_heads).permute(2, 0, 1)
        attn = attn + rel_bias.unsqueeze(0).to(attn.dtype)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj_drop(self.proj(out))



class AnatomicalTokenBranch(nn.Module):
    """Geometry-tokenized anatomical branch with original AFA readout."""
    def __init__(self, dim, num_tokens, num_heads=8, sigma_scale=1.25):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.sigma_scale = float(sigma_scale)
        self.register_buffer(
            'centers', torch.linspace(0.0, 1.0, steps=self.num_tokens),
            persistent=False)

        pos_hidden = max(16, dim // 8)
        self.coord_embed = nn.Sequential(
            nn.Linear(1, pos_hidden), nn.GELU(), nn.Linear(pos_hidden, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TokenSelfAttention(
            dim, num_tokens=self.num_tokens, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, max(dim // 2, 32)),
            nn.GELU(),
            nn.Linear(max(dim // 2, 32), dim),
        )

    def _soft_assignment(self, coord):
        centers = self.centers.to(dtype=coord.dtype, device=coord.device)
        bin_width = 1.0 / float(self.num_tokens - 1) if self.num_tokens > 1 else 1.0
        sigma = max(self.sigma_scale * bin_width, 1e-4)
        dist2 = (coord.unsqueeze(-1) - centers.view(1, 1, -1)) ** 2
        return torch.softmax(-dist2 / (2.0 * sigma * sigma), dim=-1)

    def encode_tokens(self, feat, coord):
        assign = self._soft_assignment(coord)
        denom = assign.sum(dim=1).unsqueeze(-1).clamp_min(1e-6)
        tokens = torch.bmm(assign.transpose(1, 2), feat) / denom
        pos = self.coord_embed(
            self.centers.to(dtype=feat.dtype, device=feat.device).view(1, -1, 1))
        tokens = tokens + pos
        tokens = tokens + self.attn(self.norm1(tokens))
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens, assign

    @staticmethod
    def retrieve_context(tokens, assign): 
        return torch.bmm(assign, tokens)

    def forward(self, feat, coord):
        tokens, assign = self.encode_tokens(feat, coord)
        return self.retrieve_context(tokens, assign)



class LightweightCrossAxisAttention(nn.Module):
    """Lightweight bidirectional Arch <-> Height token cross-attention."""
    def __init__(self, dim, num_heads=8, qk_ratio=4, residual_init=0.05):
        super().__init__()
        inner_dim = max(num_heads, dim // qk_ratio)
        inner_dim = int(math.ceil(inner_dim / num_heads) * num_heads)
        self.num_heads = num_heads
        self.inner_dim = inner_dim
        self.head_dim = inner_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.arch_norm = nn.LayerNorm(dim)
        self.height_norm = nn.LayerNorm(dim)
        
        self.q = nn.Linear(dim, inner_dim, bias=False)
        self.k = nn.Linear(dim, inner_dim, bias=False)
        self.v = nn.Linear(dim, inner_dim, bias=False)
        self.proj = nn.Linear(inner_dim, dim, bias=False)
        self.arch_scale = nn.Parameter(torch.tensor(float(residual_init)))
        self.height_scale = nn.Parameter(torch.tensor(float(residual_init)))

    def _cross_attend(self, query, source):
        B, Tq, _ = query.shape
        Tk = source.shape[1]
        q = self.q(query).reshape(B, Tq, self.num_heads, self.head_dim).permute(0,2,1,3)
        k = self.k(source).reshape(B, Tk, self.num_heads, self.head_dim).permute(0,2,1,3)
        v = self.v(source).reshape(B, Tk, self.num_heads, self.head_dim).permute(0,2,1,3)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (attn @ v).transpose(1,2).reshape(B, Tq, self.inner_dim)
        return self.proj(out)

    def forward(self, arch_tokens, height_tokens):
        arch_base, height_base = arch_tokens, height_tokens
        arch_n = self.arch_norm(arch_base)
        height_n = self.height_norm(height_base)
        arch_delta = self._cross_attend(arch_n, height_n)
        height_delta = self._cross_attend(height_n, arch_n)
        ga = torch.tanh(self.arch_scale).to(arch_tokens.dtype)
        gh = torch.tanh(self.height_scale).to(height_tokens.dtype)
        return arch_base + ga * arch_delta, height_base + gh * height_delta



class AnatomyFactorizedBlock(nn.Module):
    """Anatomy-Aware Factorized Attention for full-dentition point clouds."""
    def __init__(self, dim, num_heads=8, arch_tokens=24, height_tokens=8,
                 mlp_ratio=0.25, residual_init=0.10, use_xca=False,
                 cross_residual_init=0.05):
        super().__init__()
        self.dim = dim
        self.arch_tokens = int(arch_tokens)
        self.height_tokens = int(height_tokens)
        self.use_xca = bool(use_xca)

        self.norm = nn.LayerNorm(dim)
        self.arch_branch = AnatomicalTokenBranch(
            dim=dim, num_tokens=self.arch_tokens, num_heads=num_heads)
        self.height_branch = AnatomicalTokenBranch(
            dim=dim, num_tokens=self.height_tokens, num_heads=num_heads)

        if self.use_xca:
            self.cross_axis = LightweightCrossAxisAttention(
                dim=dim, num_heads=num_heads, qk_ratio=4,
                residual_init=cross_residual_init)

        gate_hidden = max(32, dim // 2)
        self.fusion_gate = nn.Sequential(
            nn.Linear(dim * 3, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 2),
        )
        self.context_scale = nn.Parameter(
            torch.tensor(float(residual_init), dtype=torch.float32))

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = max(32, int(dim * mlp_ratio))
        self.mlp = Mlp(
            in_features=dim, hidden_features=mlp_hidden_dim,
            out_features=dim, act_layer=nn.GELU, drop=0.0)

    @staticmethod
    def _canonicalize_axis(centered_xyz, axis):
        proj = torch.sum(centered_xyz * axis.unsqueeze(1), dim=-1)
        skew = torch.mean(proj ** 3, dim=1, keepdim=True)
        sign = torch.where(skew < 0, -torch.ones_like(skew), torch.ones_like(skew))
        return axis * sign

    @staticmethod
    def _normalize_01(coord):
        cmin = coord.amin(dim=1, keepdim=True)
        cmax = coord.amax(dim=1, keepdim=True)
        return (coord - cmin) / (cmax - cmin).clamp_min(1e-6)

    def _anatomical_coordinates(self, xyz):
        centered = xyz - xyz.mean(dim=1, keepdim=True)
        cov = torch.bmm(centered.transpose(1, 2), centered)
        cov = cov / max(xyz.shape[1] - 1, 1)
        _, eigvecs = torch.linalg.eigh(cov)
        e_major = self._canonicalize_axis(centered, eigvecs[:, :, 2])
        e_mid = self._canonicalize_axis(centered, eigvecs[:, :, 1])
        e_normal = torch.cross(e_major, e_mid, dim=-1)
        e_normal = F.normalize(e_normal, dim=-1, eps=1e-6)

        u = torch.sum(centered * e_major.unsqueeze(1), dim=-1)
        v = torch.sum(centered * e_mid.unsqueeze(1), dim=-1)
        h = torch.sum(centered * e_normal.unsqueeze(1), dim=-1)

        theta = torch.atan2(v, u)
        mean_sin = torch.mean(torch.sin(theta), dim=1, keepdim=True)
        mean_cos = torch.mean(torch.cos(theta), dim=1, keepdim=True)
        theta0 = torch.atan2(mean_sin, mean_cos)
        theta_rel = torch.atan2(torch.sin(theta - theta0), torch.cos(theta - theta0))
        return self._normalize_01(theta_rel), self._normalize_01(h)

    def forward(self, x_u, xyz_u):
        if x_u.ndim != 3 or xyz_u.ndim != 3:
            raise RuntimeError(
                f"AFA expects x_u [B,N,C] and xyz_u [B,N,3], got "
                f"{tuple(x_u.shape)} and {tuple(xyz_u.shape)}")
        if x_u.shape[:2] != xyz_u.shape[:2]:
            raise RuntimeError(
                f"AFA point-count mismatch: feature {tuple(x_u.shape)}, xyz {tuple(xyz_u.shape)}")

        feat = self.norm(x_u)
        arch_coord, height_coord = self._anatomical_coordinates(xyz_u)

        arch_tokens, arch_assign = self.arch_branch.encode_tokens(feat, arch_coord)
        height_tokens, height_assign = self.height_branch.encode_tokens(feat, height_coord)

        if self.use_xca:
            arch_tokens, height_tokens = self.cross_axis(arch_tokens, height_tokens)

        arch_context = self.arch_branch.retrieve_context(arch_tokens, arch_assign)
        height_context = self.height_branch.retrieve_context(height_tokens, height_assign)

        gate = self.fusion_gate(torch.cat([feat, arch_context, height_context], dim=-1))
        gate = torch.softmax(gate, dim=-1)
        fused_context = (
            gate[..., 0:1] * arch_context
            + gate[..., 1:2] * height_context
        )

        gamma = torch.tanh(self.context_scale).to(dtype=x_u.dtype)
        x_u = x_u + gamma * fused_context
        x_u = x_u + self.mlp(self.norm2(x_u))
        return x_u


class PosAnatomyFactorized(nn.Module):
    """Drop-in replacement for the original PosTransformer."""
    def __init__(self, channels, blocks=1, groups=1, res_expansion=1,
                 pos_anchor_points=500, bias=True, activation='relu'):
        super().__init__()
        self.encoder = AnatomyFactorizedBlock(
            dim=channels,
            num_heads=8,
            arch_tokens=24,
            height_tokens=8,
            mlp_ratio=0.25,
            residual_init=0.10,
            use_xca=True,
            cross_residual_init=0.05,
        )

    def forward(self, x_u, xyz_u):
        x_u = self.encoder(x_u.permute(0, 2, 1), xyz_u)
        return x_u.permute(0, 2, 1)