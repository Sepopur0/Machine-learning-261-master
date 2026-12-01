"""Train-quantile piecewise linear numerical embeddings for an MLP."""
import numpy as np
import torch
from torch import nn
from tabdl.models import TorchTabModel
from tabdl.torch_models import MLP


class PiecewiseLinearEmbedding(nn.Module):
    def __init__(self, knots, d_embedding=8):
        super().__init__()
        knots = torch.as_tensor(knots, dtype=torch.float32)
        self.register_buffer('left', knots[:, :-1])
        self.register_buffer('width', (knots[:, 1:] - knots[:, :-1]).clamp_min(1e-6))
        self.weight = nn.Parameter(torch.empty(*self.left.shape, d_embedding))
        nn.init.normal_(self.weight, std=0.05)
        self.bias = nn.Parameter(torch.zeros(knots.shape[0], d_embedding))

    def forward(self, x):
        encoded = ((x.unsqueeze(-1) - self.left) / self.width).clamp(0, 1)
        return (torch.einsum('bfk,fkd->bfd', encoded, self.weight) + self.bias).flatten(1)


class EmbeddedMLP(nn.Module):
    def __init__(self, knots, cat_cards, out_dim, p):
        super().__init__()
        self.embedding = PiecewiseLinearEmbedding(knots, p.get('d_num_emb', 8))
        self.mlp = MLP(len(knots) * p.get('d_num_emb', 8), cat_cards, out_dim,
                       p['d_hidden'], p['n_layers'], p['dropout'], p['d_emb'])

    def forward(self, x_num, x_cat):
        return self.mlp(self.embedding(x_num), x_cat)


class NumericalMLPModel(TorchTabModel):
    def __init__(self, task, cat_cols, params=None, seed=0, device='cpu', n_classes=None):
        super().__init__('mlp', task, cat_cols, params, seed, device, n_classes)

    def fit(self, X_tr, y_tr, X_val, y_val):
        self._train_features = X_tr
        try:
            return super().fit(X_tr, y_tr, X_val, y_val)
        finally:
            del self._train_features

    def _build(self):
        nums, _ = self.prep.transform(self._train_features)
        if nums.shape[1] == 0:
            raise ValueError('Numerical embedding requires numerical features')
        knots = np.quantile(nums, np.linspace(0, 1, self.params.get('n_bins', 16) + 1), axis=0).T
        return EmbeddedMLP(knots, self.prep.cat_cardinalities, self._out_dim(), self.params)
