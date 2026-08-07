# -*- coding: utf-8 -*-
import yaml
import logging
from utils.util import dict_merge, run

if __name__ == "__main__":
    with open("config.yaml") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    data_args, task_args, model_args = config['data'], config['task'], config['model']
    params = dict_merge([data_args, task_args, model_args])
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    run(params)
