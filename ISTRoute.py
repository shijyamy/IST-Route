import os
import torch
from torch import nn
from torch import optim
import logging
import nni
from datetime import datetime
from copy import deepcopy
from tqdm import tqdm
from models.Route import RoutePredictionAgent
from models.train import process_batch, test_model


cur_path = os.path.abspath(__file__)
ws = os.path.dirname(cur_path)


def whether_stop(metric_lst = [], n=2, mode='maximize'):
    '''
    For fast parameter search, judge wether to stop the training process according to metric score
    n: Stop training for n consecutive times without rising
    mode: maximize / minimize
    '''
    if len(metric_lst) < 1:return False # at least have 2 results.
    if mode == 'minimize': metric_lst = [-x for x in metric_lst]
    max_v = max(metric_lst)
    max_idx = 0
    for idx,v in enumerate(metric_lst):
        if v == max_v:max_idx = idx
    return max_idx < len(metric_lst) - n


class EarlyStop():
    """
    For training process, early stop strategy
    """
    def __init__(self, mode='maximize', patience = 1):
        self.mode = mode
        self.patience =  patience
        self.metric_lst = []
        self.stop_flag = False
        self.best_epoch = -1 # the best epoch
        self.is_best_change = False # whether the best change compare to the last epoch

    def append(self, x):
        self.metric_lst.append(x)
        #update the stop flag
        self.stop_flag = whether_stop(self.metric_lst, self.patience, self.mode)
        #update the best epoch
        best_epoch = self.metric_lst.index(max(self.metric_lst)) if self.mode == 'maximize'  else self.metric_lst.index(min(self.metric_lst))
        if best_epoch != self.best_epoch:
            self.is_best_change = True
            self.best_epoch = best_epoch
        else:
            self.is_best_change = False
        return self.is_best_change

    def best_metric(self):
        if len(self.metric_lst) == 0:return -1
        else:
            return self.metric_lst[self.best_epoch]


class ISTRoute(nn.Module):
    
    def __init__(self, params):
        super(ISTRoute, self).__init__()
        self.lr = params['lr']
        self.target_epochs = params['target_epochs']
        self.patience = params['early_stop']
        self.dataset = params['dataset']
        self.device = params['device']
        self.model = RoutePredictionAgent(params)


    def finetuning(self, target_train_dataloader, target_val_dataloader, test_dataloader, params, save2file, logger: logging):
        before = next(self.model.parameters()).data.norm().item()
        print(f"Param norm {before:.7f}")

        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        model_name = f"{params['model']}_{timestamp}"
        model_path = ws + f'/checkpoints/{self.dataset}/{model_name}.pt'
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        finetuning_model = deepcopy(self.model)
        
        optimizer = optim.Adam(finetuning_model.parameters(), lr=self.lr, weight_decay=params["wd"])
        early_stop = EarlyStop(mode='maximize', patience=self.patience)

        for epoch in range(self.target_epochs):
            if early_stop.stop_flag: break
            postfix = {"epoch": epoch, "loss": 0.0, "current_loss": 0.0}
            with tqdm(target_train_dataloader, total=len(target_train_dataloader), postfix=postfix, disable=params['tqdm_disable']) as t:
                ave_loss = None
                finetuning_model.train()
                for i, batch in enumerate(t):
                    loss = process_batch(batch, finetuning_model, self.device, params)

                    if ave_loss is None:
                        ave_loss = loss.item()
                    else:
                        ave_loss = ave_loss * i / (i + 1) + loss.item() / (i + 1)
                    postfix["loss"] = ave_loss
                    postfix["current_loss"] = loss.item()
                    t.set_postfix(**postfix)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            
            val_result = test_model(finetuning_model, target_val_dataloader, self.device, params['pad_value'], params, save2file, 'val')
            logger.info("[Target Train] Validation result: %s | Best krc: %.3f | Best epoch: %d",
                val_result.to_str(), early_stop.best_metric(), early_stop.best_epoch)
            is_best_change = early_stop.append(val_result.to_dict()['krc'])

            if is_best_change:
                torch.save(finetuning_model.state_dict(), model_path) 
                logger.info("Model saved to: %s", model_path)
            nni.report_intermediate_result(val_result.to_dict()['krc'])

        try:
            logger.info("Loading best model from: %s", model_path)
            state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
            finetuning_model.load_state_dict(state_dict, strict=False)
            logger.info("Best model loaded successfully.")
        except Exception as e:
            logger.warning("Failed to load best model: %s", str(e))
        
        test_result = test_model(finetuning_model, test_dataloader, self.device, params['pad_value'], params, save2file, 'test')
        logger.info("-" * 60)
        logger.info("Final Evaluation on Test Set (Epoch %d)", early_stop.best_epoch)
        logger.info("%s Evaluation in test: %s", params["model"], test_result.to_str())
        nni.report_final_result(test_result.to_dict()['krc'])


    def test(self, test_dataloader, params, save2file):
        model_path = params['model_path']
        if model_path != None:
            try:
                print('loaded model path:', model_path)
                state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
                model = RoutePredictionAgent(params)
                model.load_state_dict(state_dict, strict=False)
                model.to(self.device)
                print('best model loaded !!!')
            except:
                print('load best model failed')
            test_result = test_model(model, test_dataloader, self.device, params['pad_value'], params, save2file, 'test')
            print('\n-------------------------------------------------------------')
            print(f'{params["model"]} Evaluation in test:', test_result.to_str())
            nni.report_final_result(test_result.to_dict()['krc'])
            