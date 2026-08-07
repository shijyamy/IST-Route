# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
from torch.utils.data import Dataset
from torch_geometric.data import Data
os.environ["CUDA_VISIBLE_DEVICES"] = '0,1,2,3,4,5,6,7'


class ISTRouteDataset(Dataset):
    def __init__(
            self,
            stage: str,
            params: dict,
    )->None:
        super().__init__()
        
        self.device = params['device']
        self.dataset_path = params['dataset_path']
        self.dataset = params['dataset']
        self.batch_size = params['batch_size']
        self.stage = stage
        self.load_data(self.stage, self.dataset)


    def __len__(self):
        return len(self.data['label_len'])


    def __getitem__(self, index):
        V = self.data['V'][index]
        V_reach_mask = self.data['V_reach_mask'][index]
        label = self.data['route_label'][index]
        label_len = self.data['label_len'][index]

        T, N, H = V.shape
        x = torch.from_numpy(V).float().reshape(T * N, H)  # [num_nodes, feat_dim]
        src_idx = self.src_list[index]  # [num_edges]
        dst_idx = self.dst_list[index]
        edge_index = torch.stack([src_idx, dst_idx], dim=0)  # [2, num_edges]
        data = Data(x=x, edge_index=edge_index)

        return {
            "graph": data,
            "V": V,
            "V_reach_mask": V_reach_mask,
            "label": label,
            "label_len": label_len
        }


    def load_data(self, stage, dataset):
        if stage == 'train':
            train_path = os.path.join(self.dataset_path, f"{dataset}/train.npy")
            self.data = np.load(train_path, allow_pickle=True).item() 
            train_edge_path = os.path.join(self.dataset_path, f'{dataset}/train_edge_index.pt')
            edge_index_data = torch.load(train_edge_path, weights_only=True)
            self.src_list = edge_index_data['src_list']
            self.dst_list = edge_index_data['dst_list']

        elif stage == 'val':
            val_path = os.path.join(self.dataset_path, f"{dataset}/val.npy")
            self.data = np.load(val_path, allow_pickle=True).item()
            val_edge_path = os.path.join(self.dataset_path, f'{dataset}/val_edge_index.pt')
            edge_index_data = torch.load(val_edge_path, weights_only=True)
            self.src_list = edge_index_data['src_list']
            self.dst_list = edge_index_data['dst_list']
        
        elif stage == 'test':
            path = os.path.join(self.dataset_path, f"{dataset}/test.npy")
            self.data = np.load(path, allow_pickle=True).item()
            test_edge_path = os.path.join(self.dataset_path, f'{dataset}/test_edge_index.pt')
            edge_index_data = torch.load(test_edge_path, weights_only=True)
            self.src_list = edge_index_data['src_list']
            self.dst_list = edge_index_data['dst_list']

