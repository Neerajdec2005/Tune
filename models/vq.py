
import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):

    def __init__(
        self,
        codebook_size: int = 512,
        code_dim: int = 256,
        commitment_cost: float = 0.25,
        decay: float = 0.99,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.K = codebook_size
        self.D = code_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.eps = eps

        embedding = torch.randn(self.K, self.D)
        self.register_buffer("embedding", embedding)
        self.register_buffer("cluster_size", torch.ones(self.K))
        self.register_buffer("embedding_avg", embedding.clone())

    def forward(self, z: torch.Tensor) -> dict:

        B, T, D = z.shape
        assert D == self.D, f"Expected dim {self.D}, got {D}"

        z_flat = z.reshape(-1, D)

        distances = (
            z_flat.pow(2).sum(1, keepdim=True)
            - 2 * z_flat @ self.embedding.t()
            + self.embedding.pow(2).sum(1)
        )

        indices_flat = distances.argmin(1)
        indices = indices_flat.view(B, T)

        one_hot = F.one_hot(indices_flat, self.K).float()

        if self.training:
            with torch.no_grad():
                cluster_sum = one_hot.sum(0)
                embed_sum   = one_hot.t() @ z_flat
                self.cluster_size.mul_(self.decay).add_(
                    cluster_sum, alpha=1 - self.decay
                )
                self.embedding_avg.mul_(self.decay).add_(
                    embed_sum, alpha=1 - self.decay
                )
                n = self.cluster_size.sum()
                cluster_size = (
                    (self.cluster_size + self.eps)
                    / (n + self.K * self.eps) * n
                )
                self.embedding.copy_(self.embedding_avg / cluster_size.unsqueeze(1))

        quantized_flat = self.embedding[indices_flat]
        quantized = quantized_flat.view(B, T, D)

        commitment_loss = F.mse_loss(z, quantized.detach())
        codebook_loss   = F.mse_loss(quantized, z.detach())
        vq_loss = codebook_loss + self.commitment_cost * commitment_loss

        quantized_st = z + (quantized - z).detach()

        avg_probs   = one_hot.mean(0)
        perplexity  = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        return {
            "quantized":  quantized_st,
            "indices":    indices,
            "vq_loss":    vq_loss,
            "perplexity": perplexity,
        }

    @torch.no_grad()
    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:

        return self.embedding[indices]
