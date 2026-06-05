import torch
import torch.nn as nn
from torch.utils.data import Dataset

class TabularDataset(Dataset):
    def __init__(self, X_num, X_cat, y=None):
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.X_cat = torch.tensor(X_cat, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None
        
    def __len__(self):
        return len(self.X_cat)
        
    def __getitem__(self, idx):
        if self.y is not None:
            return self.X_num[idx], self.X_cat[idx], self.y[idx]
        return self.X_num[idx], self.X_cat[idx]

class TabularMLP(nn.Module):
    def __init__(self, embedding_sizes, num_numeric, dropout=0.3):
        """
        embedding_sizes: list of tuples (num_classes, emb_dim) for each categorical feature.
        num_numeric: number of numeric features.
        """
        super(TabularMLP, self).__init__()
        
        # Embedding layers
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_classes, emb_dim) for num_classes, emb_dim in embedding_sizes
        ])
        
        total_emb_dim = sum(emb_dim for _, emb_dim in embedding_sizes)
        in_dim = total_emb_dim + num_numeric
        
        # Dense layers block
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            
            nn.Linear(64, 1),
            nn.Sigmoid()  # Target travel demand is bounded in [0, 1]
        )
        
    def forward(self, X_num, X_cat):
        emb_outs = []
        for i, emb_layer in enumerate(self.embeddings):
            emb_outs.append(emb_layer(X_cat[:, i]))
            
        x_emb = torch.cat(emb_outs, dim=1)
        x = torch.cat([x_emb, X_num], dim=1)
        return self.mlp(x).squeeze()
