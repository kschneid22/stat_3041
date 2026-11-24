import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import datasets , transforms

import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, KFold

transform = transforms.ToTensor ()
train_data = datasets.MNIST (root = "data" , train = True , download = True ,
transform = transform)
test_data = datasets.MNIST (root = "data" , train = False , download = True ,
transform = transform)

model = nn.Sequential(nn.Flatten() , nn.Linear (28 * 28 , 64), nn.ReLU() ,
                         nn.Linear(64 , 64) , nn.ReLU (), nn.Linear(64,10))
loss_fn = nn.CrossEntropyLoss ()
opt = torch.optim.Adam(model.parameters(), lr=0.001)

## Part 3, Applying CNN
model = nn . Sequential (
    nn. onv2d (1 , 16 , kernel_size =3 , padding =1) , nn . ReLU () ,
    nn.Conv2d (16 , 16 , kernel_size =3 , padding =1) , nn . ReLU () ,
    nn.MaxPool2d (2) ,
    nn.Conv2d (16 , 32 , kernel_size =3 , padding =1) , nn . ReLU () ,
    nn.Conv2d (32 , 32 , kernel_size =3 , padding =1) , nn . ReLU () ,
    nn.MaxPool2d (2) ,
    nn.Flatten () ,
    nn.Linear (32 * 7 * 7 , 128) , nn . ReLU () ,
    nn.Linear (128 , 10)
    )