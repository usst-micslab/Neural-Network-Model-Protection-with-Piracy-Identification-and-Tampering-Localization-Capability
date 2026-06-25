import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import os
import math
import time
import argparse
import model_1
from torch.nn import functional as F
from functools import partial
from torch import Tensor
from torchvision import models
import matplotlib.mlab as mlab
import matplotlib.pyplot as plt
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    with torch.no_grad():
        test_model = torch.load('F:/ModelDataset/part_model_hash/original/CIFAR10/mobileV2_CIFAR10_2_15_390_.pkl').to(device)
        extreme = model_1.Extreme()
        parameter_matrix_c, parameter_matrix_l = model_1.param_reshape_2(test_model.state_dict(), base_size=128)
        param_data = torch.cat([parameter_matrix_c, parameter_matrix_l], dim=1)
        data_before = torch.flatten(param_data).cpu().detach().numpy()
        param_data = extreme(param_data)
        data_after = torch.flatten(param_data).cpu().detach().numpy()
        plt.figure()
        plt.hist(data_before, bins=256, range=(-10, 10), )
        plt.yticks(fontproperties='Times New Roman', size=15)  # 设置大小及加粗
        plt.xticks(fontproperties='Times New Roman', size=15)
        plt.savefig('F:/MyProject/Part_model_hash/test_result/result_1/mobileV2_CIFAR10_2_15_390_before.png')
        plt.figure()
        plt.hist(data_after, bins=256, range=(-10, 10))
        plt.yticks(fontproperties='Times New Roman', size=15)  # 设置大小及加粗
        plt.xticks(fontproperties='Times New Roman', size=15)
        plt.savefig('F:/MyProject/Part_model_hash/test_result/result_1/mobileV2_CIFAR10_2_15_390_after.png')
        plt.show()














