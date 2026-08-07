import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=4, dropout=0.2):
        super(GATEncoder, self).__init__()
        self.dropout = dropout
        self.heads = heads
        self.hidden_dim = hidden_dim

        self.gat1 = GATConv(in_channels=in_dim, out_channels=hidden_dim, heads=heads, dropout=dropout)
        if in_dim != hidden_dim*heads:
            self.res_proj1 = nn.Linear(in_dim, hidden_dim*heads)
        else:
            self.res_proj1 = nn.Identity()


    def forward(self, x, edge_index):
        x_res1 = self.res_proj1(x)
        x_gat1 = self.gat1(F.dropout(x, p=self.dropout, training=self.training), edge_index)
        x = F.elu(x_gat1 + x_res1)
        return x
