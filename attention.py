import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q, K, V: shape (batch, num_heads, seq_len, d_k)
    mask: optional, shape (batch, 1, 1, seq_len) for padding or future masking
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)  # (batch, heads, seq_len, seq_len)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, V)  # (batch, heads, seq_len, d_k)
    return output, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear layers for Q, K, V
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        # Output linear layer
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, X, mask=None):
        batch_size, seq_len, _ = X.size()

        # 1. Linear projections
        Q = self.W_Q(X)  # (batch, seq_len, d_model)
        K = self.W_K(X)
        V = self.W_V(X)

        # 2. Split into heads
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1,2)  # (batch, heads, seq_len, d_k)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1,2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1,2)

        # 3. Scaled dot-product attention
        output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        # 4. Concatenate heads
        output = output.transpose(1,2).contiguous().view(batch_size, seq_len, self.d_model)  # (batch, seq_len, d_model)

        # 5. Final linear layer
        output = self.W_O(output)
        return output, attn_weights


batch_size, seq_len, d_model = 2, 5, 512
num_heads = 8

X = torch.randn(batch_size, seq_len, d_model)
# print(f"The input matrix: {X}") 
mha = MultiHeadAttention(d_model, num_heads)
output, attn_weights = mha(X)

print("Output shape:", output.shape)         # (batch, seq_len, d_model)
print("Attention weights shape:", attn_weights.shape)  # (batch, heads, seq_len, seq_len)

