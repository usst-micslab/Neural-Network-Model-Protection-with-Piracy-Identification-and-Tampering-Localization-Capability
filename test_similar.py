import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from tensorflow.python.keras.combinations import times

import model
import model_1
import numpy as np
import argparse
import os
import csv
import math
import time
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
# device = 'cpu'


def write_losses_test(file_name, losses):
    # for loss in losses:
    with open(file_name, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        row_to_write = ['{:.5f}'.format(loss) for loss in losses]
        writer.writerow(row_to_write)


def l1_prune(param, rate, device):
    l1_prune_ = prune.L1Unstructured(rate)
    default_mask = torch.ones(param.shape).to(device)
    mask = l1_prune_.compute_mask(param, default_mask).to(device)
    param = param*mask
    return param


def random_prune(param, rate, device):
    random_prune_ = prune.RandomUnstructured(rate)
    default_mask = torch.ones(param.shape).to(device)
    mask = random_prune_.compute_mask(param, default_mask).to(device)
    param = param*mask
    return param


def model_prune(model_, rate, mode, device):
    param = model_.state_dict()
    if mode == 0:
        for j in range(len(list(param))):
            if 'BN' not in str(list(param)[j]) and 'down' not in str(list(param)[j]):
                if len(param[str(list(param)[j])].shape) >= 2:
                    param[str(list(param)[j])] = l1_prune(param[str(list(param)[j])].float(), rate, device)
    else:
        for j in range(len(list(param))):
            if 'BN' not in str(list(param)[j]) and 'down' not in str(list(param)[j]):
                if len(param[str(list(param)[j])].shape) >= 2:
                    param[str(list(param)[j])] = random_prune(param[str(list(param)[j])].float(), rate, device)
    model_.load_state_dict(param)
    return model_


def number_divided(number):
    if number == 0:
        return [1, 1, 0]
    elif number == 1:
        return [1, 1, 0]
    elif number == 2:
        return [1, 2, 0]
    elif number == 3:
        return [1, 3, 0]
    elif number == 4:
        return [2, 2, 0]
    else:
        flag = 0
        i = int(math.sqrt(number))
        j = int(number/i)
        while i*j != number:
            while i*j != number:
                i -= 1
                j = int(number/i)
            if i == 1:
                number += 1
                i = int(math.sqrt(number))
                j = int(number/i)
                flag = 1
        return [i, j, flag]


def part_hash(hash_model_, param, divided_number, mode):
    # if len(param.shape) == 2:
    #     param = param.unsqueeze(0).unsqueeze(0)
    # param = hash_model_.extreme(param)
    param = torch.flatten(param).unsqueeze(0)
    size_ = math.ceil(math.sqrt(param.shape[1]))
    param = torch.cat([param, torch.ones(size=(1, size_**2 - param.shape[1])).to(device)], dim=1)
    param = torch.reshape(input=param, shape=(size_, size_))
    shape_1 = int(param.shape[0]/divided_number[0])
    shape_2 = int(param.shape[1]/divided_number[1])
    param = torch.cat([param,
                       torch.ones(size=((shape_1+1) * divided_number[0] - param.shape[0], param.shape[1])).to(device)],
                      dim=0)
    param = torch.cat([param,
                       torch.ones(size=(param.shape[0], (shape_2+1) * divided_number[1] - param.shape[1])).to(device)],
                      dim=1)
    param = torch.reshape(input=param, shape=(divided_number[0]*divided_number[1], 1,  shape_1+1, shape_2+1))
    if divided_number[2] == 0:
        hash_part_ = torch.flatten(hash_model_(param, mode)).unsqueeze(0)
    else:
        hash_part_1 = torch.flatten(hash_model_(param[:param.shape[0]-2], mode)).unsqueeze(0)
        temp_ = torch.cat([param[param.shape[0]-2:param.shape[0]-1], param[param.shape[0]-1:param.shape[0]]], dim=3)
        hash_part_2 = torch.flatten(hash_model_(temp_, mode)).unsqueeze(0)
        hash_part_ = torch.cat([hash_part_1, hash_part_2], dim=1)

    return hash_part_


def hash_create(hash_model_, model):
    param = model.state_dict()
    param_shape = []
    layer = []
    count = []
    for j in range(len(list(param))):
        len_ = len(param[str(list(param)[j])].shape)
        if len_ == 2 and param[str(list(param)[j])].shape[0] > 32 and param[str(list(param)[j])].shape[1] > 32:
            layer.append(j)
            param_temp = torch.flatten(param[str(list(param)[j])]).unsqueeze(0).shape[1]
            param_shape.append(param_temp)
            count.append(1)
        if len_ == 4 and param[str(list(param)[j])].shape[0] > 32 and param[str(list(param)[j])].shape[1] > 32:
            layer.append(j)
            param_temp = torch.flatten(param[str(list(param)[j])]).unsqueeze(0).shape[1]
            param_shape.append(param_temp)
            count.append(2)
    param_shape = torch.Tensor(param_shape)
    param_rate = param_shape / torch.sum(param_shape)
    param_blocks = torch.floor((450-param_rate.shape[0]) * param_rate) + 1
    res_number = 450-torch.sum(param_blocks)
    arg_ = torch.argsort(param_rate)
    param_blocks[arg_[:int(res_number.item())]] += 1
    for i in range(param_blocks.shape[0]):
        part_temp = number_divided(param_blocks[i].item())
        part_hash_temp = part_hash(hash_model_, param[str(list(param)[layer[i]])], part_temp, count[i])
        if i == 0:
            part_hash_all = part_hash_temp
        else:
            part_hash_all = torch.cat([part_hash_all, part_hash_temp], dim=1)
    return part_hash_all


def tamper_part_hash(hash_model_, param, divided_number, mode, tamper_block):
    shape_a = param.shape
    # if len(param.shape) == 2:
    #     param = param.unsqueeze(0).unsqueeze(0)
    # param = hash_model_.extreme(param)
    param = torch.flatten(param).unsqueeze(0)
    len_ = param.shape[1]
    size_ = math.ceil(math.sqrt(param.shape[1]))
    param = torch.cat([param, torch.ones(size=(1, size_**2 - param.shape[1])).to(device)], dim=1)
    param = torch.reshape(input=param, shape=(size_, size_))
    shape_1 = int(param.shape[0]/divided_number[0])
    shape_2 = int(param.shape[1]/divided_number[1])
    param = torch.cat([param,
                       torch.ones(size=((shape_1+1) * divided_number[0] - param.shape[0], param.shape[1])).to(device)],
                      dim=0)
    param = torch.cat([param,
                       torch.ones(size=(param.shape[0], (shape_2+1) * divided_number[1] - param.shape[1])).to(device)],
                      dim=1)
    shape_b = param.shape
    param = torch.reshape(input=param, shape=(divided_number[0]*divided_number[1], 1,  shape_1+1, shape_2+1))
    param[tamper_block] = param[tamper_block] + torch.Tensor(np.random.normal(loc=0, scale=1,
                                                                              size=(param[tamper_block].shape[0],
                                                                                    param[tamper_block].shape[1],
                                                                                    param[tamper_block].shape[2]))).to(device)

    param_temp = torch.flatten(torch.reshape(input=param, shape=shape_b)[:size_, :size_])[:len_]
    param_temp = torch.reshape(input=param_temp, shape=shape_a)

    if divided_number[2] == 0:
        hash_part_ = torch.flatten(hash_model_(param, mode)).unsqueeze(0)
    else:
        hash_part_1 = torch.flatten(hash_model_(param[:param.shape[0]-2], mode)).unsqueeze(0)
        temp_ = torch.cat([param[param.shape[0]-2:param.shape[0]-1], param[param.shape[0]-1:param.shape[0]]], dim=3)
        hash_part_2 = torch.flatten(hash_model_(temp_, mode)).unsqueeze(0)
        hash_part_ = torch.cat([hash_part_1, hash_part_2], dim=1)

    return hash_part_, param_temp


def tamper_part_hash_2(hash_model_, param, divided_number, block_number, real_block_number, mode, tamper_block):
    shape_a = param.shape
    # if len(param.shape) == 2:
    #     param = param.unsqueeze(0).unsqueeze(0)
    # param = hash_model_.extreme(param)
    param = torch.flatten(param).unsqueeze(0)  #
    len_ = param.shape[1]  #
    size_ = math.ceil(math.sqrt(param.shape[1]))  #
    param = torch.cat([param, torch.ones(size=(1, size_**2 - param.shape[1])).to(device)], dim=1)  #
    param = torch.reshape(input=param, shape=(size_, size_))  #
    # if len(param.shape) == 4:
    #     param = torch.reshape(param, shape=(shape_a[0]*shape_a[2], shape_a[1]*shape_a[3]))
    shape_1 = int(param.shape[0]/divided_number[0])
    shape_2 = int(param.shape[1]/divided_number[1])
    param = torch.cat([param,
                       torch.ones(size=((shape_1+1) * divided_number[0] - param.shape[0], param.shape[1])).to(device)],
                      dim=0)
    param = torch.cat([param,
                       torch.ones(size=(param.shape[0], (shape_2+1) * divided_number[1] - param.shape[1])).to(device)],
                      dim=1)
    shape_b = param.shape
    param = torch.reshape(input=param, shape=(divided_number[0]*divided_number[1], 1,  shape_1+1, shape_2+1))
    for i_ in range(tamper_block.shape[0]):
        if (block_number + real_block_number) > tamper_block[i_].item() >= block_number:
            number_temp = int(tamper_block[i_].item()-block_number)
            param[number_temp] = param[number_temp] + torch.Tensor(np.random.normal(loc=0, scale=0.20,
                                                                   size=(param[number_temp].shape[0],
                                                                         param[number_temp].shape[1],
                                                                         param[number_temp].shape[2]))).to(device)
    param_temp = torch.flatten(torch.reshape(input=param, shape=shape_b)[:size_, :size_])[:len_]
    param_temp = torch.reshape(input=param_temp, shape=shape_a)
    # param_temp = torch.reshape(input=param, shape=shape_b)
    # if len(shape_a) == 4:
    #     param_temp = torch.reshape(input=param_temp[:shape_a[0]*shape_a[2], :shape_a[1]*shape_a[3]], shape=shape_a)
    # else:
    #     param_temp = torch.reshape(input=param_temp[:shape_a[0], :shape_a[1]], shape=shape_a)

    if divided_number[2] == 0:
        hash_part_ = torch.flatten(hash_model_(param, mode)).unsqueeze(0)
    else:
        hash_part_1 = torch.flatten(hash_model_(param[:param.shape[0]-2], mode)).unsqueeze(0)
        temp_ = torch.cat([param[param.shape[0]-2:param.shape[0]-1], param[param.shape[0]-1:param.shape[0]]], dim=3)
        hash_part_2 = torch.flatten(hash_model_(temp_, mode)).unsqueeze(0)
        hash_part_ = torch.cat([hash_part_1, hash_part_2], dim=1)

    return hash_part_, param_temp


def tamper_hash_create(hash_model_, model, rate):
    param = model.state_dict()
    param_shape = []
    layer = []
    count = []
    for j in range(len(list(param))):
        len_ = len(param[str(list(param)[j])].shape)
        if len_ == 2 and param[str(list(param)[j])].shape[0] > 32 and param[str(list(param)[j])].shape[1] > 32:
            layer.append(j)
            param_temp = torch.flatten(param[str(list(param)[j])]).unsqueeze(0).shape[1]
            param_shape.append(param_temp)
            count.append(1)
        if len_ == 4 and param[str(list(param)[j])].shape[0] > 32 and param[str(list(param)[j])].shape[1] > 32:
            layer.append(j)
            param_temp = torch.flatten(param[str(list(param)[j])]).unsqueeze(0).shape[1]
            param_shape.append(param_temp)
            count.append(2)
    param_shape = torch.Tensor(param_shape)
    param_rate = param_shape / torch.sum(param_shape)
    param_blocks = torch.floor((450-param_rate.shape[0]) * param_rate) + 1
    res_number = 450-torch.sum(param_blocks)
    arg_ = torch.argsort(param_rate)
    param_blocks[arg_[:int(res_number.item())]] += 1
    tamper_blocks = np.arange(stop=450, start=0, step=1)
    arg__ = np.argsort(np.random.normal(size=450))
    tamper_blocks = torch.Tensor(tamper_blocks[arg__[:int(rate*450)]]).to(device)
    block_number = 0
    for k in range(param_blocks.shape[0]):
        part_temp = number_divided(param_blocks[k].item())
        part_hash_temp, param_temp_ = tamper_part_hash_2(hash_model_, param[str(list(param)[layer[k]])], part_temp, block_number,
                                                         param_blocks[k].item(), count[k], tamper_blocks)
        param[str(list(param)[layer[k]])] = param_temp_
        if k == 0:
            part_hash_all = part_hash_temp
        else:
            part_hash_all = torch.cat([part_hash_all, part_hash_temp], dim=1)
        block_number += param_blocks[k].item()
    # tamper_layer_ = np.arange(stop=param_blocks.shape[0], start=0, step=1)
    # arg__ = np.argsort(np.random.normal(size=param_blocks.shape[0]))
    # tamper_layer_ = tamper_layer_[arg__[:int(rate*param_blocks.shape[0])]]
    # tamper_block = []
    # for k in range(len(tamper_layer_)):
    #     tamper_block.append(np.random.randint(low=0, high=param_blocks[tamper_layer_[k]], size=1).item())
    # tamper_block_all = []
    # for z in range(len(tamper_block)):
    #     tamper_block_all.append(torch.sum(input=param_blocks[:tamper_layer_[z]], dim=0) + tamper_block[z])
    # j = 0
    # for i in range(param_blocks.shape[0]):
    #     part_temp = number_divided(param_blocks[i].item())
    #     if i == tamper_layer_[j].item():
    #         part_hash_temp, param_temp_ = tamper_part_hash(hash_model_, param[str(list(param)[layer[i]])],
    #                                                        part_temp, count[i], tamper_block[j])
    #         param[str(list(param)[layer[i]])] = param_temp_
    #         j += 1
    #     else:
    #         part_hash_temp = part_hash(hash_model_, param[str(list(param)[layer[i]])], part_temp, count[i])
    #         if i == 0:
    #             part_hash_all = part_hash_temp
    #         else:
    #             part_hash_all = torch.cat([part_hash_all, part_hash_temp], dim=1)
    # model.load_state_dict(param)
    return part_hash_all, tamper_blocks, param


def tamper_layer_check(code_1, code_2):
    tamper_block = (code_1 - code_2).squeeze(0)
    arg_1 = torch.where(tamper_block != 0)
    return arg_1[0]


def accuracy_rate(code_1, code_2):
    print('tamper block is: ', list(code_1.cpu().detach().numpy()))
    print('check block is: ', list(code_1.cpu().detach().numpy()))
    count_ = 0
    for i in range(len(code_1)):
        if code_1[i] in code_2:
            count_ += 1
    rate = count_/len(code_1)

    # if code_1.shape[0] == code_2.shape[0]:
    #     temp = code_1 - code_2
    #     number = torch.where(temp != 0)
    #     rate = 1 - number[0].shape[0] / code_1.shape[0]
    # elif code_1.shape[0] > code_2.shape[0]:
    #     temp = code_1[:code_2.shape[0]] - code_2
    #     number = torch.where(temp != 0)
    #     rate = 1 - number[0].shape[0] / code_1.shape[0]
    # elif code_1.shape[0] < code_2.shape[0]:
    #     temp = code_1 - code_2[:code_1.shape[0]]
    #     number = torch.where(temp != 0)
    #     rate = 1 - number[0].shape[0] / code_1.shape[0]
    return rate


# def tamper_model_create(model, rate):
#     param = model.state_dict()
#     for j in range(len(list(param))):
#         len_ = len(param[str(list(param)[j])].shape)
#         if len_ == 2:
#             param[str(list(param)[j])] += torch.Tensor(np.random.normal(loc=0, scale=rate,
#                                                                         size=param[str(list(param)[j])].shape))
#         if len_ == 4:
#             param[str(list(param)[j])] += torch.Tensor(np.random.normal(loc=0, scale=rate,
#                                                                         size=param[str(list(param)[j])].shape))
#     return param

def tamper_model_create(model, rate):
    param = model.state_dict()
    numbers = 0
    for j in range(len(list(param))):
        len_ = len(param[str(list(param)[j])].shape)
        if len_ == 2:
            numbers += 1
        if len_ == 4:
            numbers += 1
    layers = np.random.randint(low=1, high=int(numbers*0.5), size=1)
    for j in range(len(list(param))):
        len_ = len(param[str(list(param)[j])].shape)
        if len_ == 2:
            param[str(list(param)[j])] += torch.Tensor(np.random.normal(loc=0, scale=rate,
                                                                        size=param[str(list(param)[j])].shape)).to(param[str(list(param)[j])].device)
            layers -= 1
        if len_ == 4:
            param[str(list(param)[j])] += torch.Tensor(np.random.normal(loc=0, scale=rate,
                                                                        size=param[str(list(param)[j])].shape)).to(param[str(list(param)[j])].device)
            layers -= 1
        if layers == 0:
            break
    return param


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # parser.add_argument('--save_path', type=str, default='F:/MyProject/Part_model_hash/test_result/result_1/')
    parser.add_argument('--save_path', type=str, default='D:/MyProject/ModelHash2_2_0/save_model/')
    # parser.add_argument('--save_path', type=str, default='F:/MyData/PhDpaper/model_hash/project/model_hash_6/results/')
    parser.add_argument('--train_path_o', type=str, default='F:/BackupCopy/Dataset/ModelDataset/part_model_hash/original/')
    parser.add_argument('--train_path_f', type=str, default='F:/BackupCopy/Dataset/ModelDataset/part_model_hash/fine_tuning/')
    args = parser.parse_args()

    save_path = args.save_path
    train_path_o = args.train_path_o
    train_path_f = args.train_path_f
    list_data = ['CIFAR10/', 'FashionMNIST/', 'MNIST/']
    # list_data = ['CIFAR10/', 'FashionMNIST/']
    test_net = torch.load('D:/MyProject/PartModelHash/models/hash_model_new_2.pkl').to(device)
    # test_net = torch.load('F:/MyProject/Part_model_hash/models/hash_model_test_for_2_0.pkl').to(device)
    # test_net = torch.load('F:/MyProject/Part_model_hash/models/hash_model_single_new_2.pkl').to(device)
    # test_net = torch.load('F:/MyProject/Part_model_hash/models/hash_model_new_40_1.pkl').to(device)
    mode = 0

    mse_loss = nn.MSELoss()
    # kinds_list = [1, 4, 10]
    hash_distance_all = []
    count = 0
    # ---------------- compared with model hash 2.0 -------------------------
    # # ---------- test -----------
    # arch = 'ResNet34'
    # save_path = 'F:/MyProject/model_hash2_2_0/save_model/'
    # with torch.no_grad():
    #     while count < 10:
    #         model_path_ori = 'F:/MyData/PhDpaper/model_hash/project/pruner/SFW-Once-for-All-Pruning-main/saved_models/' + arch + '/model_' + arch + '_ori_' + str(
    #             count) + '.pkl'
    #         model_path_prune = 'F:/MyData/PhDpaper/model_hash/project/pruner/SFW-Once-for-All-Pruning-main/saved_models/' + arch + '/model_' + arch + '_pruned_' + str(
    #             count) + '_0.5.pkl'
    #         try:
    #             original_model = torch.load(model_path_ori).to(device)
    #             fine_tuning_model = torch.load(model_path_prune).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             hash_fine = test_net(fine_tuning_model, mode=mode)
    #         except:
    #             continue
    #         hash_distance = mse_loss(hash_ori, hash_fine)
    #         if 'nan' in str(hash_distance.item()):
    #             continue
    #         print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #         hash_distance_all.append(hash_distance.item())
    #         print(count, ' hash distance is: {:.4f}'.format(hash_distance.item()))
    #         count += 1
    #     write_losses_test(save_path + 'part_model_hash_and_SFW_pruned.csv', hash_distance_all)
    # exit()
    # hash_distance_all = []
    # count = 0
    # # ---------- fine-tuning -----------
    # with torch.no_grad():
    #     base_size = 50
    #     while count < 1000:
    #         k_1 = np.random.randint(low=0, high=3, size=1).item()
    #         k_2 = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).item()
    #         # k_2 = np.random.choice([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).item()
    #         # k_3 = np.random.randint(low=int(base_size*0.75), high=base_size, size=1).item()
    #         k_3 = int(np.random.choice([11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39], 1).item())
    #         original_directory_list = os.listdir(train_path_o + list_data[k_1])
    #         fine_tuning_directory_list = os.listdir(train_path_f + list_data[k_1])
    #         try:
    #             original_model = torch.load(train_path_o + list_data[k_1] + original_directory_list[k_2]).to(device)
    #             fine_tuning_model = torch.load(train_path_f + list_data[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3]).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             hash_fine = test_net(fine_tuning_model, mode=mode)
    #         except:
    #             continue
    #         hash_distance = mse_loss(hash_ori, hash_fine)
    #         if 'nan' in str(hash_distance.item()):
    #             continue
    #         print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #         hash_distance_all.append(hash_distance.item())
    #         print('model ori is: ', original_directory_list[k_2])
    #         print('mdoel sim is: ', fine_tuning_directory_list[k_2 * base_size + k_3])
    #         print('hash distance is: {:.4f}'.format(hash_distance.item()))
    #         count += 1
    #     write_losses_test(save_path + 'part_model_hash_fine_tuning_1.csv', hash_distance_all)
    # # exit()
    # hash_distance_all = []
    # count = 0
    # ------------ pruning --------------
    # l1_rate_list_MNIST = [0.9, 0.3, 0.4, 0.6, 0.3, 0.1, 0.2, 0.7, 0.3, 0.4, 0.4, 0.5, 0.4, 0.9, 0.9, 0.9, 0.9]
    # l1_rate_list_FashionMNIST = [0.9, 0.4, 0.3, 0.6, 0.4, 0.2, 0.2, 0.7, 0.4, 0.5, 0.3, 0.6, 0.3, 0.9, 0.9, 0.9, 0.8]
    # l1_rate_list_CIFAR10 = [0.8, 0.3, 0.3, 0.5, 0.3, 0.2, 0.3, 0.7, 0.7, 0.5, 0.6, 0.7, 0.1, 0.8, 0.8, 0.8, 0.8]
    # random_rate_list_MNIST = [0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.3, 0.2, 0.2]
    # random_rate_list_FashionMNIST = [0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.3, 0.2,
    #                                  0.2]
    # random_rate_list_CIFAR10 = [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2]
    # l1_prune_list = [l1_rate_list_CIFAR10, l1_rate_list_FashionMNIST, l1_rate_list_MNIST]
    # random_prune_list = [random_rate_list_CIFAR10, random_rate_list_FashionMNIST, random_rate_list_MNIST]
    # count_tamp_l1 = 0
    # for i in range(len(l1_prune_list)):
    #     for j in range(len(l1_prune_list[i])):
    #         count_tamp_l1 += l1_prune_list[i][j]
    # count_tamp_l1 /= 51
    # count_tamp_random = 0
    # for i in range(len(random_prune_list)):
    #     for j in range(len(random_prune_list[i])):
    #         count_tamp_random += random_prune_list[i][j]
    # count_tamp_random /= 51
    # mode_p = 0
    # original_directory_list_TIMM = os.listdir('F:/ModelDataset/part_model_hash/TIMM/')
    # base_size = 50
    # steps = 1000
    # with torch.no_grad():
    #     while count < steps:
    #         flag_mode = np.random.choice([0, 1], size=1) * 0
    #         if flag_mode.item() == 0:
    #             k_1 = np.random.randint(low=0, high=3, size=1).item()
    #             k_2 = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).item()
    #             k_3 = np.random.randint(low=int(base_size*0.75), high=base_size, size=1).item()
    #             original_directory_list = os.listdir(train_path_f + list_data[k_1])
    #             model_path = train_path_f + list_data[k_1] + original_directory_list[k_2*base_size+k_3]
    #             original_model = torch.load(model_path).to('cpu')
    #             hash_ori = test_net(original_model, mode=mode)
    #             # print(hash_ori)
    #             pruning_model = model_prune(original_model, rate=np.random.rand()*l1_prune_list[k_1][k_2],
    #                                         mode=mode_p, device='cpu')
    #             hash_pruning = test_net(pruning_model, mode=mode)
    #             # print(hash_pruning)
    #             hash_distance = mse_loss(hash_ori, hash_pruning)
    #             if 'nan' in str(hash_distance.item()):
    #                 continue
    #             hash_distance_all.append(hash_distance.item())
    #             print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #             print('model ori is: ', model_path)
    #             print('pruning rate is {:.4f}'.format(l1_prune_list[k_1][k_2]))
    #             print('hash distance is: {:.4f}'.format(hash_distance.item()))
    #             count += 1
    #         else:
    #             model_path = 'F:/ModelDataset/part_model_hash/TIMM/' + \
    #                          original_directory_list_TIMM[np.random.randint(low=0, high=416, size=1).item()]
    #             original_model = torch.load(model_path).to('cpu')
    #             hash_ori = test_net(original_model, mode=mode)
    #             # print(hash_ori)
    #             pruning_model = model_prune(original_model, rate=np.random.rand()*count_tamp_l1,
    #                                         mode=mode_p, device='cpu')
    #             hash_pruning = test_net(pruning_model, mode=mode)
    #             # print(hash_pruning)
    #             hash_distance = mse_loss(hash_ori, hash_pruning)
    #             if 'nan' in str(hash_distance.item()):
    #                 continue
    #             hash_distance_all.append(hash_distance.item())
    #             print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #             print('model ori is: ', model_path)
    #             print('pruning rate is {:.4f}'.format(count_tamp_l1))
    #             print('hash distance is: {:.4f}'.format(hash_distance.item()))
    #             count += 1
    #     write_losses_test(save_path + 'part_model_hash_l1_pruning_2.csv', hash_distance_all)
    #
    # mode_p = 1
    # count = 0
    # hash_distance_all = []
    # with torch.no_grad():
    #     while count < steps:
    #         flag_mode = np.random.choice([0, 1], size=1) * 0
    #         if flag_mode.item() == 0:
    #             k_1 = np.random.randint(low=0, high=3, size=1).item()
    #             k_2 = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).item()
    #             # k_2 = np.random.choice([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).item()
    #             k_3 = np.random.randint(low=int(base_size*0.75), high=base_size, size=1).item()
    #             original_directory_list = os.listdir(train_path_f + list_data[k_1])
    #             model_path = train_path_f + list_data[k_1] + original_directory_list[k_2*base_size+k_3]
    #             original_model = torch.load(model_path).to('cpu')
    #             hash_ori = test_net(original_model, mode=mode)
    #             pruning_model = model_prune(original_model, rate=np.random.rand()*random_prune_list[k_1][k_2],
    #                                         mode=mode_p, device='cpu')
    #             hash_pruning = test_net(pruning_model, mode=mode)
    #             hash_distance = mse_loss(hash_ori, hash_pruning)
    #             if 'nan' in str(hash_distance.item()):
    #                 continue
    #             hash_distance_all.append(hash_distance.item())
    #             print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #             print('model ori is: ', model_path)
    #             print('pruning rate is {:.4f}'.format(random_prune_list[k_1][k_2]))
    #             print('hash distance is: {:.4f}'.format(hash_distance.item()))
    #             count += 1
    #         else:
    #             model_path = 'F:/ModelDataset/part_model_hash/TIMM/' + \
    #                          original_directory_list_TIMM[np.random.randint(low=0, high=416, size=1).item()]
    #             original_model = torch.load(model_path).to('cpu')
    #             hash_ori = test_net(original_model, mode=mode)
    #             pruning_model = model_prune(original_model, rate=np.random.rand()*count_tamp_random,
    #                                         mode=mode_p, device='cpu')
    #             hash_pruning = test_net(pruning_model, mode=mode)
    #             hash_distance = mse_loss(hash_ori, hash_pruning)
    #             if 'nan' in str(hash_distance.item()):
    #                 continue
    #             hash_distance_all.append(hash_distance.item())
    #             print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #             print('model ori is: ', model_path)
    #             print('pruning rate is {:.4f}'.format(count_tamp_random))
    #             print('hash distance is: {:.4f}'.format(hash_distance.item()))
    #             count += 1
    #     write_losses_test(save_path + 'part_model_hash_random_pruning_2.csv', hash_distance_all)
    # # exit()
    # hash_distance_all = []
    # count = 0
    # ------------- slight tampering ---------------
    rate_all_MNIST = [0.012, 0.006, 0.006, 0.006, 0.008, 0.006, 0.004, 0.008, 0.006, 0.01, 0.008, 0.008, 0.014, 0.032,
                      0.028, 0.028, 0.026]
    rate_all_FashionMNIST = [0.012, 0.008, 0.006, 0.004, 0.012, 00.006, 0.008, 0.008, 0.006, 0.006, 0.006, 0.006, 0.014,
                             0.03, 0.032, 0.028, 0.026]
    rate_all_CIFAR10 = [0.01, 0.008, 0.006, 0.006, 0.01, 0.008, 0.012, 0.008, 0.008, 0.008, 0.008, 0.01, 0.002, 0.026,
                        0.026, 0.026, 0.024]
    rate_all = [rate_all_MNIST, rate_all_FashionMNIST, rate_all_CIFAR10]
    original_directory_list_TIMM = os.listdir('F:/BackupCopy/Dataset/ModelDataset/part_model_hash/TIMM/')
    base_size = 50
    count_tamper = 0
    for i in range(len(rate_all)):
        for j in range(len(rate_all[i])):
            count_tamper += rate_all[i][j]
    # count_tamper /= 15
    count_tamper = 0.1
    steps = 20
    t = 0
    countX = 0
    with torch.no_grad():
        while count < steps:
            flag_mode = np.random.choice([0, 1], size=1) * 0
            if flag_mode.item() == 0:
                k_1 = np.random.randint(low=0, high=3, size=1).item()
                k_2 = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).item()
                k_3 = np.random.randint(low=int(base_size*0.75), high=base_size, size=1).item()
                original_directory_list = os.listdir(train_path_f + list_data[k_1])
                model_path = train_path_f + list_data[k_1] + original_directory_list[k_2*base_size+k_3]
                original_model = torch.load(model_path).to('cpu')
                s = time.time()
                hash_ori = test_net(original_model, mode=mode)
                e = time.time()
                # tamp_param = tamper_model_create(original_model, rate=np.random.rand()*rate_all[k_1][k_2])
                # tamp_param = tamper_model_create(original_model, rate=count_tamper)
                tamp_model = torch.load(model_path).to('cpu')
                # tamp_model.load_state_dict(tamp_param)
                hash_tamp = test_net(tamp_model, mode=mode)
                hash_distance = mse_loss(hash_ori, hash_tamp)
                if 'nan' in str(hash_distance.item()):
                    print('error')
                    continue
                t += e-s
                countX += 1
                hash_distance_all.append(hash_distance.item())
                print('-' * 15, ' ', count + 1, ' ', '-' * 15)
                print('model ori is: ', model_path)
                print('tampering rate is {:.2f}'.format(rate_all[k_1][k_2]))
                print('hash distance is: {:.2f}'.format(hash_distance.item()))
                count += 1
            else:
                model_path = 'F:/BackupCopy/Dataset/ModelDataset/part_model_hash/TIMM/' + \
                             original_directory_list_TIMM[np.random.randint(low=0, high=416, size=1).item()]
                original_model = torch.load(model_path).to('cpu')
                hash_ori = test_net(original_model, mode=mode)
                # tamp_param = tamper_model_create(original_model, rate=np.random.rand()*count_tamper)
                # tamp_param = tamper_model_create(original_model, rate=count_tamper)
                tamp_model = torch.load(model_path).to('cpu')
                # tamp_model.load_state_dict(tamp_param)
                hash_tamp = test_net(tamp_model, mode=mode)
                hash_distance = mse_loss(hash_ori, hash_tamp)
                if 'nan' in str(hash_distance.item()):
                    print('error')
                    continue
                hash_distance_all.append(hash_distance.item())
                print('-' * 15, ' ', count + 1, ' ', '-' * 15)
                print('model ori is: ', model_path)
                print('tampering rate is {:.2f}'.format(count_tamper))
                print('hash distance is: {:.2f}'.format(hash_distance.item()))
                count += 1
        e = time.time()
        t = e - s
        print('Ave: ', t / countX)
        # write_losses_test(save_path + 'part_model_hash_tampering_2.csv', hash_distance_all)
    exit()
    # -------------- watermarking ----------------
    # -----------------------------------------------------------------------
    # # ------------- 40 fine tuning -------------------
    # for i in range(len(list_data)):
    #     original_path = train_path_o + list_data[i]
    #     original_directory_list = os.listdir(original_path)
    #     fine_tuning_path = train_path_f + list_data[i]
    #     fine_tuning_directory_list = os.listdir(fine_tuning_path)
    #     for j in range(len(kinds_list)):
    #         j_ = kinds_list[j]
    #         original_model = torch.load(original_path + original_directory_list[j_]).to(device)
    #         hash_ori = test_net(original_model, mode=mode)
    #         for k in range(50):
    #             fine_tuning_model = torch.load(fine_tuning_path + fine_tuning_directory_list[j_*50+k]).to(device)
    #             hash_fine = test_net(fine_tuning_model, mode=mode)
    #             hash_distance = mse_loss(hash_ori, hash_fine)
    #             if 'nan' in str(hash_distance.item()):
    #                 continue
    #             print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #             hash_distance_all.append(hash_distance.item())
    #             print('model ori is: ', original_directory_list[j_])
    #             print('mdoel sim is: ', fine_tuning_directory_list[j_*50+k])
    #             print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #             count += 1
    # write_losses_test(save_path + '40_fine_tuning_1.csv', hash_distance_all)
    # # exit()
    # # ------------- 40 pruning -------------------
    # mode_p = 0
    # with torch.no_grad():
    #     steps = 100
    #     for i in range(len(list_data)):
    #         original_path = train_path_o + list_data[i]
    #         original_directory_list = os.listdir(original_path)
    #         original_directory_list_TIMM = os.listdir('F:/ModelDataset/TIMM/')
    #         for j in range(3):
    #             original_model = torch.load(original_path + original_directory_list[j]).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             for k in range(9):
    #                 pruning_model = model_prune(original_model, rate=(k+1)/10, mode=mode_p, device=device).to(device)
    #                 hash_pruning = test_net(pruning_model, mode=mode)
    #                 hash_distance = mse_loss(hash_ori, hash_pruning)
    #                 if 'nan' in str(hash_distance.item()):
    #                     continue
    #                 hash_distance_all.append(hash_distance.item())
    #                 print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                 print('model ori is: ', original_directory_list[j])
    #                 print('pruning rate is {:.2f}'.format(k/10))
    #                 print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                 count += 1
    #         for step in range(steps):
    #             j = np.random.randint(low=0, high=416, size=1).item()
    #             original_model = torch.load('F:/ModelDataset/TIMM/' + original_directory_list_TIMM[j]).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             for k in range(9):
    #                 pruning_model = model_prune(original_model, rate=(k + 1) / 10, mode=mode_p, device=device)
    #                 hash_pruning = test_net(pruning_model, mode=mode)
    #                 hash_distance = mse_loss(hash_ori, hash_pruning)
    #                 if 'nan' in str(hash_distance.item()):
    #                     continue
    #                 hash_distance_all.append(hash_distance.item())
    #                 print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                 print('model ori is: ', original_directory_list_TIMM[j - 3])
    #                 print('pruning rate is {:.2f}'.format(k / 10))
    #                 print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                 count += 1
    #             write_losses_test(save_path + '40_l1_pruning_1.csv', hash_distance_all)
    #
    # mode_p = 1
    # with torch.no_grad():
    #     steps = 100
    #     for i in range(len(list_data)):
    #         original_path = train_path_o + list_data[i]
    #         original_directory_list = os.listdir(original_path)
    #         original_directory_list_TIMM = os.listdir('F:/ModelDataset/TIMM/')
    #         for j in range(3):
    #             original_model = torch.load(original_path + original_directory_list[j]).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             for k in range(9):
    #                 pruning_model = model_prune(original_model, rate=(k+1)/10, mode=mode_p, device=device).to(device)
    #                 hash_pruning = test_net(pruning_model, mode=mode)
    #                 hash_distance = mse_loss(hash_ori, hash_pruning)
    #                 if 'nan' in str(hash_distance.item()):
    #                     continue
    #                 hash_distance_all.append(hash_distance.item())
    #                 print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                 print('model ori is: ', original_directory_list[j])
    #                 print('pruning rate is {:.2f}'.format(k/10))
    #                 print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                 count += 1
    #         for step in range(steps):
    #             j = np.random.randint(low=0, high=416, size=1).item()
    #             original_model = torch.load('F:/ModelDataset/TIMM/' + original_directory_list_TIMM[j]).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             for k in range(9):
    #                 pruning_model = model_prune(original_model, rate=(k + 1) / 10, mode=mode_p, device=device)
    #                 hash_pruning = test_net(pruning_model, mode=mode)
    #                 hash_distance = mse_loss(hash_ori, hash_pruning)
    #                 if 'nan' in str(hash_distance.item()):
    #                     continue
    #                 hash_distance_all.append(hash_distance.item())
    #                 print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                 print('model ori is: ', original_directory_list_TIMM[j - 3])
    #                 print('pruning rate is {:.2f}'.format(k / 10))
    #                 print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                 count += 1
    #             write_losses_test(save_path + '40_random_pruning_1.csv', hash_distance_all)
    # # exit()
    #
    # # ------------- 60 fine tuning -------------------
    # test_net = torch.load('F:/MyProject/Part_model_hash/models/hash_model_new_60_1.pkl').to(device)
    # for i in range(len(list_data)):
    #     original_path = train_path_o + list_data[i]
    #     original_directory_list = os.listdir(original_path)
    #     fine_tuning_path = train_path_f + list_data[i]
    #     fine_tuning_directory_list = os.listdir(fine_tuning_path)
    #     for j in range(len(kinds_list)):
    #         j_ = kinds_list[j]
    #         original_model = torch.load(original_path + original_directory_list[j_]).to(device)
    #         hash_ori = test_net(original_model, mode=mode)
    #         for k in range(50):
    #             fine_tuning_model = torch.load(fine_tuning_path + fine_tuning_directory_list[j_ * 50 + k]).to(device)
    #             hash_fine = test_net(fine_tuning_model, mode=mode)
    #             hash_distance = mse_loss(hash_ori, hash_fine)
    #             if 'nan' in str(hash_distance.item()):
    #                 continue
    #             print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #             hash_distance_all.append(hash_distance.item())
    #             print('model ori is: ', original_directory_list[j_])
    #             print('mdoel sim is: ', fine_tuning_directory_list[j_ * 50 + k])
    #             print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #             count += 1
    # write_losses_test(save_path + '60_fine_tuning_1.csv', hash_distance_all)
    # # exit()
    # # ------------- 60 pruning -------------------
    # mode_p = 0
    # with torch.no_grad():
    #     steps = 100
    #     for i in range(len(list_data)):
    #         original_path = train_path_o + list_data[i]
    #         original_directory_list = os.listdir(original_path)
    #         original_directory_list_TIMM = os.listdir('F:/ModelDataset/TIMM/')
    #         for j in range(3):
    #             original_model = torch.load(original_path + original_directory_list[j]).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             for k in range(9):
    #                 pruning_model = model_prune(original_model, rate=(k + 1) / 10, mode=mode_p, device=device).to(
    #                     device)
    #                 hash_pruning = test_net(pruning_model, mode=mode)
    #                 hash_distance = mse_loss(hash_ori, hash_pruning)
    #                 if 'nan' in str(hash_distance.item()):
    #                     continue
    #                 hash_distance_all.append(hash_distance.item())
    #                 print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                 print('model ori is: ', original_directory_list[j])
    #                 print('pruning rate is {:.2f}'.format(k / 10))
    #                 print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                 count += 1
    #         for step in range(steps):
    #             j = np.random.randint(low=0, high=416, size=1).item()
    #             original_model = torch.load('F:/ModelDataset/TIMM/' + original_directory_list_TIMM[j]).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             for k in range(9):
    #                 pruning_model = model_prune(original_model, rate=(k + 1) / 10, mode=mode_p, device=device)
    #                 hash_pruning = test_net(pruning_model, mode=mode)
    #                 hash_distance = mse_loss(hash_ori, hash_pruning)
    #                 if 'nan' in str(hash_distance.item()):
    #                     continue
    #                 hash_distance_all.append(hash_distance.item())
    #                 print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                 print('model ori is: ', original_directory_list_TIMM[j - 3])
    #                 print('pruning rate is {:.2f}'.format(k / 10))
    #                 print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                 count += 1
    #             write_losses_test(save_path + '60_l1_pruning_1.csv', hash_distance_all)
    #
    # mode_p = 1
    # with torch.no_grad():
    #     steps = 100
    #     for i in range(len(list_data)):
    #         original_path = train_path_o + list_data[i]
    #         original_directory_list = os.listdir(original_path)
    #         original_directory_list_TIMM = os.listdir('F:/ModelDataset/TIMM/')
    #         for j in range(3):
    #             original_model = torch.load(original_path + original_directory_list[j]).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             for k in range(9):
    #                 pruning_model = model_prune(original_model, rate=(k + 1) / 10, mode=mode_p, device=device).to(
    #                     device)
    #                 hash_pruning = test_net(pruning_model, mode=mode)
    #                 hash_distance = mse_loss(hash_ori, hash_pruning)
    #                 if 'nan' in str(hash_distance.item()):
    #                     continue
    #                 hash_distance_all.append(hash_distance.item())
    #                 print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                 print('model ori is: ', original_directory_list[j])
    #                 print('pruning rate is {:.2f}'.format(k / 10))
    #                 print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                 count += 1
    #         for step in range(steps):
    #             j = np.random.randint(low=0, high=416, size=1).item()
    #             original_model = torch.load('F:/ModelDataset/TIMM/' + original_directory_list_TIMM[j]).to(device)
    #             hash_ori = test_net(original_model, mode=mode)
    #             for k in range(9):
    #                 pruning_model = model_prune(original_model, rate=(k + 1) / 10, mode=mode_p, device=device)
    #                 hash_pruning = test_net(pruning_model, mode=mode)
    #                 hash_distance = mse_loss(hash_ori, hash_pruning)
    #                 if 'nan' in str(hash_distance.item()):
    #                     continue
    #                 hash_distance_all.append(hash_distance.item())
    #                 print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                 print('model ori is: ', original_directory_list_TIMM[j - 3])
    #                 print('pruning rate is {:.2f}'.format(k / 10))
    #                 print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                 count += 1
    #             write_losses_test(save_path + '60_random_pruning_1.csv', hash_distance_all)
    # exit()
    # ------------- tampering -------------------
    # rate_all = [1, 5, 10, 20, 30, 50]
    # with torch.no_grad():
    #     for rate_ in range(6):
    #         rate = rate_all[rate_]
    #         accuracy_rate_all = []
    #         hash_distance_all = []
    #         steps = 30
    #         for i in range(len(list_data)):
    #             original_path = train_path_o + list_data[i]
    #             original_directory_list = os.listdir(original_path)
    #             original_directory_list_TIMM = os.listdir('F:/ModelDataset/TIMM/')
    #             for j in range(3):
    #                 j_ = kinds_list[j]
    #                 model_path = original_path + original_directory_list[j_]
    #                 file_state = os.stat(model_path)
    #                 size_ = file_state.st_size/(1024*1024)
    #                 if size_ > 256:
    #                     continue
    #                 original_model = torch.load(model_path).to(device)
    #                 hash_1_ori = test_net(original_model, mode=mode)
    #                 hash_2_ori = hash_create(test_net, original_model)
    #                 for k in range(8):
    #                     print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                     print('model ori is: ', model_path)
    #                     hash_2_tamp, tamper_block_, tamp_param = tamper_hash_create(test_net, torch.load(model_path).to(device), rate=(rate)/100)
    #                     tamp_model = torch.load(model_path).to(device)
    #                     tamp_model.load_state_dict(tamp_param)
    #                     tamp_param = torch.zeros(size=(1, 1)).to(device)
    #                     hash_1_tamp = test_net(tamp_model, mode=mode)
    #                     hash_distance = mse_loss(hash_1_ori, hash_1_tamp)
    #                     if 'nan' in str(hash_distance.item()):
    #                         continue
    #                     check_tamper_block = tamper_layer_check(hash_2_ori, hash_2_tamp)
    #                     tamper_block_, _ = torch.sort(tamper_block_)
    #                     print(tamper_block_.shape)
    #                     print(check_tamper_block.shape)
    #                     accuracy_rate_temp = accuracy_rate(tamper_block_, check_tamper_block)
    #                     accuracy_rate_all.append(accuracy_rate_temp)
    #                     hash_distance_all.append(hash_distance.item())
    #                     print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                     # print('tamper block is: ', tamper_block_)
    #                     # print('check block is: ', check_tamper_block.float())
    #                     print('accuracy rate is: ', accuracy_rate_temp)
    #                     count += 1
    #             for step in range(steps):
    #                 flag = np.random.randint(low=0, high=416, size=1).item()
    #                 model_path = 'F:/ModelDataset/TIMM/' + original_directory_list_TIMM[flag]
    #                 file_state = os.stat(model_path)
    #                 size_ = file_state.st_size/(1024*1024)
    #                 if size_ > 256:
    #                     continue
    #                 original_model = torch.load(model_path).to(device)
    #                 hash_1_ori = test_net(original_model, mode=mode)
    #                 hash_2_ori = hash_create(test_net, original_model)
    #                 for k in range(8):
    #                     print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #                     print('model ori is: ', model_path)
    #                     if model_path == 'F:/ModelDataset/TIMM/haloregnetz_bpkl' or model_path == 'F:/ModelDataset/TIMM/ese_vovnet19b_dwpkl' or model_path == 'F:/ModelDataset/TIMM/dpn92pkl':
    #                         continue
    #                     hash_2_tamp, tamper_block_, tamp_param = tamper_hash_create(test_net, torch.load(model_path).to(device), rate=(rate)/100)
    #                     tamp_model = torch.load(model_path).to(device)
    #                     tamp_model.load_state_dict(tamp_param)
    #                     tamp_param = torch.zeros(size=(1, 1)).to(device)
    #                     hash_1_tamp = test_net(tamp_model, mode=mode)
    #                     hash_distance = mse_loss(hash_1_ori, hash_1_tamp)
    #                     if 'nan' in str(hash_distance.item()):
    #                         continue
    #                     check_tamper_block = tamper_layer_check(hash_2_ori, hash_2_tamp)
    #                     tamper_block_, _ = torch.sort(tamper_block_)
    #                     print(tamper_block_.shape)
    #                     print(check_tamper_block.shape)
    #                     accuracy_rate_temp = accuracy_rate(tamper_block_, check_tamper_block)
    #                     accuracy_rate_all.append(accuracy_rate_temp)
    #                     hash_distance_all.append(hash_distance.item())
    #                     # print('model ori is: ', model_path)
    #                     print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #                     # print('tamper block is: ', tamper_block_)
    #                     # print('check block is: ', check_tamper_block.float())
    #                     print('accuracy rate is: ', accuracy_rate_temp)
    #                     count += 1
    #
    #             # for j in range(3+416):
    #             #     if j < 3:
    #             #         j_ = kinds_list[j]
    #             #         model_path = original_path + original_directory_list[j_]
    #             #     else:
    #             #         model_path = 'F:/ModelDataset/TIMM/' + original_directory_list_TIMM[j-3]
    #             #     original_model = torch.load(model_path).to(device)
    #             #     hash_1_ori = test_net(original_model, mode=mode)
    #             #     hash_2_ori = hash_create(test_net, original_model)
    #             #     for k in range(10):
    #             #         hash_2_tamp, tamper_block_, tamp_model = tamper_hash_create(test_net, torch.load(model_path).to(device), rate=rate/100)
    #             #         hash_1_tamp = test_net(tamp_model, mode=mode)
    #             #         hash_distance = mse_loss(hash_1_ori, hash_1_tamp)
    #             #         if 'nan' in str(hash_distance.item()):
    #             #             continue
    #             #         print('-' * 15, ' ', count + 1, ' ', '-' * 15)
    #             #         check_tamper_block = tamper_layer_check(hash_2_ori, hash_2_tamp)
    #             #         tamper_block_, _ = torch.sort(tamper_block_)
    #             #         print(tamper_block_.shape)
    #             #         print(check_tamper_block.shape)
    #             #         accuracy_rate_temp = accuracy_rate(tamper_block_, check_tamper_block)
    #             #         accuracy_rate_all.append(accuracy_rate_temp)
    #             #         hash_distance_all.append(hash_distance.item())
    #             #         print('model ori is: ', original_directory_list[j])
    #             #         print('hash distance is: {:.2f}'.format(hash_distance.item()))
    #             #         print('tamper block is: ', tamper_block_)
    #             #         print('check block is: ', check_tamper_block.float())
    #             #         print('accuracy rate is: ', accuracy_rate_temp)
    #             #         count += 1
    #         # write_losses_test(save_path + 'tamper_hash_distance_1_00_1.csv', hash_distance_all)
    #         # write_losses_test(save_path + 'tamper_hash_accuracy_rate_1_00_1.csv', accuracy_rate_all)
    # exit()





