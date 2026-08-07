# -*- coding: utf-8 -*-
import os
from datetime import datetime
import logging
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
os.environ['MKL_THREADING_LAYER']  = 'GNU'
os.environ["CUDA_VISIBLE_DEVICES"] = '0,1,2,3,4,5,6,7'
import torch
from pprint import pformat
from torch.utils.data import DataLoader
from models.Route import save2file
from models.Dataset import ISTRouteDataset
from torch_geometric.data import Batch


def custom_collate_fn(batch):
    graph_batch = [item['graph'] for item in batch]
    V_batch = [item['V'] for item in batch]
    V_reach_mask_batch = [item['V_reach_mask'] for item in batch]
    label_batch = [item['label'] for item in batch]
    label_len_batch = [item['label_len'] for item in batch]

    graph_batch = Batch.from_data_list(graph_batch)
    V_batch = torch.tensor(V_batch, dtype=torch.float32)
    V_reach_mask_batch = torch.tensor(V_reach_mask_batch, dtype=torch.bool)
    label_batch = torch.tensor(label_batch, dtype=torch.int64)
    label_len_batch = torch.tensor(label_len_batch, dtype=torch.float32)
    return [graph_batch, V_batch, V_reach_mask_batch, label_batch, label_len_batch]


def get_workspace():
    """
    get the workspace path
    :return:
    """
    cur_path = os.path.abspath(__file__)
    file = os.path.dirname(cur_path)
    file = os.path.dirname(file)
    return file
ws =  get_workspace()


def dir_check(path):
    """
    check weather the dir of the given path exists, if not, then create it
    """
    import os
    dir = path if os.path.isdir(path) else os.path.split(path)[0]
    if not os.path.exists(dir): os.makedirs(dir)
    return path


def get_nonzeros_nrl(pred_steps, label_steps, label_len, pred_len, pad_value):
    pred = []
    label = []
    label_len_list = []
    pred_len_list = []
    for i in range(pred_steps.size()[0]):
        if label_steps[i].min().item() != pad_value:
            label.append(label_steps[i].cpu().numpy().tolist())
            pred.append(pred_steps[i].cpu().numpy().tolist())
            label_len_list.append(label_len[i].cpu().numpy().tolist())
            pred_len_list.append(pred_len[i].cpu().numpy().tolist())
    return torch.LongTensor(pred), torch.LongTensor(label),\
           torch.LongTensor(label_len_list), torch.LongTensor(pred_len_list)


def dict_merge(dict_list = []):
    dict_ =  {}
    for dic in dict_list:
        assert isinstance(dic, dict), "object is not a dict!"
        dict_ = {**dict_, **dic}
    return dict_


def write_list_list(fp, list_, model="a", sep=","):
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    with open(fp, mode=model, encoding="utf-8") as f:
        for line in list_:
            a_line = sep.join(str(l) for l in line)
            f.write(f"{a_line}\n")


def save2file_meta(params, file_name, head):
    def timestamp2str(stamp):
        utc_t = int(stamp)
        utc_h = utc_t // 3600
        utc_m = (utc_t // 60) - utc_h * 60
        utc_s = utc_t % 60
        hour = (utc_h + 8) % 24
        t = f'{hour}:{utc_m}:{utc_s}'
        return t
    import csv, time, os
    dir_check(file_name)
    if not os.path.exists(file_name):
        f = open(file_name, "w", newline='\n')
        csv_file = csv.writer(f)
        csv_file.writerow(head)
        f.close()
    # write_to_hdfs(file_name, head)
    with open(file_name, "a", newline='\n') as file:  #   linux:\n    windows:\r\n    mac:\r
        csv_file = csv.writer(file)
        # params['log_time'] = str(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())) #
        params['log_time'] = timestamp2str(time.time())
        data = [params[k] for k in head]
        csv_file.writerow(data)
        # write_to_hdfs(file_name, data)


#----- Training Utils----------
def filter_data(data_dict={}, len_key = 'node_len',  min_len=0, max_len=20):
    '''
    filter data, For dataset
    '''
    new_dic = {}
    keep_idx = [idx for idx, l in enumerate(data_dict[len_key]) if l >= min_len and l <= max_len]
    for k, v in data_dict.items():
        new_dic[k] = [data for idx, data in enumerate(data_dict[k]) if idx in keep_idx]
    return new_dic


def to_device(batch, device):
    batch = [x.to(device) for x in batch]
    return batch
  

def run(params):
    cuda_id = params['cuda_id']
    device = torch.device(f"cuda:{cuda_id}" if torch.cuda.is_available() else 'cpu')
    params['device'] = device
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    params['log_time'] = timestamp
    log_path = f"logs/{params['dataset']}/ISTRoute_{timestamp}.log"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger()
    logger.info("Experiment Parameters:\n%s", pformat(params))


    from ISTRoute import ISTRoute
    model, model_save2file = ISTRoute(params).to(device), save2file

    if params['model_path'] != 'None':
        test_dataset = ISTRouteDataset(stage="test", params=params)
        test_dataloader = DataLoader(test_dataset, batch_size=params['batch_size'], shuffle=False, num_workers=8, pin_memory=True)
        model.test(test_dataloader, params, model_save2file)
        return

    target_train_dataset = ISTRouteDataset(stage="train", params=params)
    target_train_dataloader = DataLoader(target_train_dataset, batch_size=params['batch_size'], shuffle=False, num_workers=8, pin_memory=True, collate_fn=custom_collate_fn)
    target_val_dataset = ISTRouteDataset(stage="val", params=params)
    target_val_dataloader = DataLoader(target_val_dataset, batch_size=params['batch_size'], shuffle=False, num_workers=8, pin_memory=True, collate_fn=custom_collate_fn)
    test_dataset = ISTRouteDataset(stage="test", params=params)
    test_dataloader = DataLoader(test_dataset, batch_size=params['batch_size'], shuffle=False, num_workers=8, pin_memory=True, collate_fn=custom_collate_fn)
    model.finetuning(target_train_dataloader, target_val_dataloader, test_dataloader, params, model_save2file, logger)
