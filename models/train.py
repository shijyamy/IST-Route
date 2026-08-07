# -*- coding: utf-8 -*-
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '0,1,2,3,4,5,6,7'
import torch
import torch.nn.functional as F
from tqdm import tqdm
from utils.util import *


def test_model(model, test_dataloader, device, pad_value, params, save2file, mode):
    from utils.eval import Metric
    model.eval()

    evaluators = [Metric([1, 5]),  Metric([1, 11]), Metric([1, 15]), Metric([1, 25])]

    with torch.no_grad():
        for batch in tqdm(test_dataloader, disable=params['tqdm_disable']):
            batch = to_device(batch, device)
            graph, V, V_reach_mask, label, label_len = batch
            outputs, pointers, _ = model(V, V_reach_mask, graph, sample = False, type = 'mle')
            N = outputs.size()[-1]
            pred_steps, label_steps, labels_len, preds_len = get_nonzeros_nrl(pointers.reshape(-1, N),
                                                                              label.reshape(-1, N),
                                                                              label_len.reshape(-1), label_len.reshape(-1),
                                                                              pad_value)

            for e in evaluators:
                e.update(pred_steps, label_steps, labels_len, preds_len)

    if mode == 'val':
        return evaluators[-1]

    for e in evaluators:
        params_save = dict_merge([e.eta_to_dict(), params])
        params_save['eval_min'], params_save['eval_max'] = e.len_range
        save2file(params_save)
    return evaluators[-1]


def process_batch(batch, model, device, params):
    batch = to_device(batch, device)
    graph, V, V_reach_mask, label, label_len = batch
    pred_scores, pred_pointers, values = model(V, V_reach_mask, graph, sample=False, type='mle')
    unrolled = pred_scores.view(-1, pred_scores.size(-1))
    mle_loss = F.cross_entropy(unrolled, label.view(-1), ignore_index=params['pad_value'])
    loss = mle_loss
    return loss
