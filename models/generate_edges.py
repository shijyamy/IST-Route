import os
import torch
import numpy as np
from tqdm import tqdm


def build_edges(mask):
    
    if isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)

    T, N = mask.shape
    src_idx = []
    dst_idx = []

    for t_cur in range(T):
        valid_dst = torch.nonzero(mask[t_cur], as_tuple=False).squeeze(-1)
        if len(valid_dst) == 0:
            continue

        dst_global = t_cur * N + valid_dst
        grid_i, grid_j = torch.meshgrid(dst_global, dst_global, indexing="ij")
        mask_self = grid_i != grid_j
        src_idx.append(grid_i[mask_self])
        dst_idx.append(grid_j[mask_self])

        for t_hist in range(t_cur):
            valid_src = torch.nonzero(mask[t_hist], as_tuple=False).squeeze(-1)
            if len(valid_src) == 0:
                continue
            still_alive = mask[t_cur, valid_src]
            valid_src = valid_src[still_alive]

            if len(valid_src) == 0:
                continue

            src_global = t_hist * N + valid_src.view(-1, 1)  # [Ns, 1]
            dst_global = t_cur * N + valid_dst.view(1, -1)   # [1, Nd]
            src_comb = src_global.repeat(1, dst_global.size(1)).reshape(-1)
            dst_comb = dst_global.repeat(src_global.size(0), 1).reshape(-1)
            src_idx.append(src_comb)
            dst_idx.append(dst_comb)

    if src_idx:
        src_idx = torch.cat(src_idx, dim=0)
        dst_idx = torch.cat(dst_idx, dim=0)
    else:
        src_idx = torch.tensor([], dtype=torch.long)
        dst_idx = torch.tensor([], dtype=torch.long)

    return src_idx, dst_idx


if __name__ == "__main__":
    dataset_name = 'pickup_sh'
    dataset_path = ""
    train_path = os.path.join(dataset_path, f"{dataset_name}/val_reduced.npy")
    train_data = np.load(train_path, allow_pickle=True).item()
    V = train_data['V']
    src_list = []
    dst_list = []

    for i in tqdm(range(len(V)),  desc="Building edges"):
        v = V[i]  # [T, N, D]
        T, N, D = v.shape
        mask_index = v[:, :, 0] == 0
        valid_index = ~mask_index
        src_idx, dst_idx = build_edges(valid_index)
        src_list.append(src_idx)
        dst_list.append(dst_idx)

    save_dict = {
    'src_list': src_list,
    'dst_list': dst_list
    }
    torch.save(save_dict, f'{dataset_name}_val_edge_index.pt')
