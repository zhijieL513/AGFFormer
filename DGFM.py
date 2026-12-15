import torch
import torch.nn as nn
import torch.nn.functional as F



class DGFM(nn.Module):
    """
    DGFM: Dynamic graph-frequency modulation 
    """

    def __init__(self, channels, k=16, residual_init=0.10):
        super().__init__()
        self.k = k
        self.channels = channels

        hidden = max(32, channels // 2)

        
        self.edge_mlp = nn.Sequential(
            nn.Linear(channels + 4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

        
        self.freq_gate = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Linear(channels, 1),
            nn.Sigmoid(),
        )

        
        self.detail_proj = nn.Sequential(
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

      
        self.detail_gate = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Linear(channels, 1),
            nn.Sigmoid(),
        )

        self.norm = nn.LayerNorm(channels)

        self.residual_scale = nn.Parameter(
            torch.tensor(float(residual_init), dtype=torch.float32)
        )

    def forward(
        self,
        anchor_xyz,
        neighbor_xyz,
        anchor_feature,
        neighbor_feature,
        return_aux=False,
    ):
        """
        Args:
            anchor_xyz:       [B,G,3]
            neighbor_xyz:     [B,G,K,3]
            anchor_feature:   [B,G,C]
            neighbor_feature: [B,G,K,C]
            return_aux:       return interpretable frequency maps for analysis

        Returns:
            enhanced_anchor: [B,G,C]
            aux (optional): graph weights, alpha, beta, frequency energies, etc.
        """
        B, G, K, C = neighbor_feature.shape

        if C != self.channels:
            raise RuntimeError(
                f"DGFM channel mismatch: module channels={self.channels}, "
                f"but neighbor feature has C={C}."
            )

        if anchor_feature.shape != (B, G, C):
            raise RuntimeError(
                "DGFM anchor feature shape mismatch: "
                f"expected {(B, G, C)}, got {tuple(anchor_feature.shape)}."
            )

        delta_xyz = neighbor_xyz - anchor_xyz.unsqueeze(2)        
        distance = torch.norm(delta_xyz, dim=-1, keepdim=True)    
        delta_feature = (
            neighbor_feature - anchor_feature.unsqueeze(2)
        )                                                         

        edge_descriptor = torch.cat(
            [delta_xyz, distance, delta_feature],
            dim=-1,
        )                                                         

        graph_logits = self.edge_mlp(edge_descriptor)             
        graph_weight = torch.softmax(graph_logits, dim=2)         

        low = torch.sum(
            graph_weight * neighbor_feature,
            dim=2,
        )                                                         

        high = anchor_feature - low                               


        alpha = self.freq_gate(
            torch.cat([low, high], dim=-1)
        )                                                         

        freq_feature = low + alpha * high                         


        detail_feature = self.detail_proj(high)                   

        beta = self.detail_gate(
            torch.cat([freq_feature, detail_feature], dim=-1)
        )                                                         

        refined_feature = (
            freq_feature + beta * detail_feature
        )                                                         

        refined_feature = self.norm(refined_feature)

        gamma = torch.tanh(self.residual_scale).to(anchor_feature.dtype)
        enhanced_anchor = anchor_feature + gamma * refined_feature

        if not return_aux:
            return enhanced_anchor


        aux = {
            "anchor_xyz": anchor_xyz,
            "graph_weight": graph_weight.squeeze(-1),
            "alpha": alpha.squeeze(-1),
            "beta": beta.squeeze(-1),
            "low_response": low,
            "high_response": high,
            "low_energy": torch.norm(low, p=2, dim=-1),
            "high_energy": torch.norm(high, p=2, dim=-1),
            "gamma": gamma.reshape(1),
        }
        return enhanced_anchor, aux

    def effective_gamma(self):
        return float(torch.tanh(self.residual_scale.detach()).cpu())