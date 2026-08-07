## Environment

- Python 3.10.15  

To install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset Preparation

We follow the data preprocessing procedure introduced in the paper:  
**LaDe: The First Comprehensive Last-mile Delivery Dataset from Industry**.  
Please process and organize the dataset as follows:

1. **Prepare raw data**  
   Follow the instructions provided in the LaDe paper and its official GitHub repository to process raw data into usable input features and route sequences.

2. **Generate processed files**  
   After preprocessing, you should obtain `.npy` files containing necessary information such as:
   - Task feature tensors (e.g., `V`)
   - Ground-truth routes, masks, etc.

3. **Organize directory structure**  
   Place the processed files under the `data/` folder, following this format:
```
   data/
   └── city_name/
       ├── train.npy
       ├── val.npy
       └── test.npy
```
Replace `city_name` with your target city names (e.g., `pickup_sh`, `pickup_hz`, etc.).

4. **Generate asynchronous graph edges**  
Run the following script to construct edges for each sample:
```bash
python models/generate_edges.py
```
This script will generate edge index files (e.g., `val_edge_index.pt`) and save them into the corresponding city folder:
```
data/
└── city_name/
    ├── train.npy
    ├── val.npy
    ├── test.npy
    ├── train_edge_index.pt
    ├── val_edge_index.pt
    └── test_edge_index.pt
```

## Training
To start training, simply run:
```
python run.py
```
Model checkpoints and logs will be saved to the logs/ and checkpoints/ folders by default.

All training and model hyperparameters are stored in the `config.yaml` file. To use a different configuration, simply modify config.yaml before running `python run.py`. The script will automatically load parameters from the file.