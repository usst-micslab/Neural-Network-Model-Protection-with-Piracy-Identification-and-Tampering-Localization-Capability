import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import os
import math
import time
import argparse
import model_1
import csv
from torch.nn import functional as F
from functools import partial
from torch import Tensor
from torchvision import models
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def write_losses_test(file_name, losses):
    # for loss in losses:
    with open(file_name, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        row_to_write = ['{:.5f}'.format(loss) for loss in losses]
        writer.writerow(row_to_write)


def normalize(code):
    code = (code-torch.min(code))/(torch.max(code)-torch.min(code))
    return code


def tamper_parameters(model, tamper_rate):
    with torch.no_grad():
        param = model.state_dict()
        for j in range(len(list(param))):
            len_ = len(param[str(list(param)[j])].shape)
            if len_ == 4 or len_ == 3 or len_ == 2:
                shape = param[str(list(param)[j])].shape
                param_view = torch.flatten(param[str(list(param)[j])]).unsqueeze(0).to(device)
                ones = torch.ones(size=(1, int(param_view.shape[1]*tamper_rate)))
                zeros = torch.zeros(size=(1, param_view.shape[1]-ones.shape[1]))
                scale = np.clip(np.random.rand(1), a_min=0.1, a_max=1).item()
                arg = torch.argsort(torch.Tensor(np.random.normal(loc=0, scale=scale, size=(1, param_view.shape[1]))))
                mask = torch.cat([ones, zeros], dim=1)[:, arg].to(device)
                param_view = param_view * (1-mask) + mask * torch.Tensor(np.random.normal(loc=0,
                                                                                          scale=0.1,
                                                                                          size=(1, param_view.shape[1]))).to(device)
                param[str(list(param)[j])] = torch.reshape(param_view, shape)
        model.load_state_dict(param)
    return model


def tamper_parameters_2(param, tamper_rate):
    shape = param.shape
    param_view = torch.flatten(param).unsqueeze(0).to(device)
    ones = torch.ones(size=(1, int(param_view.shape[1]*tamper_rate)))
    zeros = torch.zeros(size=(1, param_view.shape[1]-ones.shape[1]))
    scale = np.clip(np.random.rand(1), a_min=0.1, a_max=1).item()
    arg = torch.argsort(torch.Tensor(np.random.normal(loc=0, scale=scale, size=(1, param_view.shape[1]))))
    mask = torch.cat([ones, zeros], dim=1)[:, arg].to(device)
    param_view = param_view * (1-mask) + mask * torch.Tensor(np.random.normal(loc=0,
                                                                              scale=0.1,
                                                                              size=(1, param_view.shape[1]))).to(device)
    param = torch.reshape(param_view, shape)
    return param


def l1_prune(param, rate, device):
    flag = np.random.choice([0, 1], size=1)
    if flag == 1:
        prune_method = prune.L1Unstructured(rate)
    else:
        prune_method = prune.RandomStructured(rate)
    default_mask = torch.ones(param.shape).to(device)
    mask = prune_method.compute_mask(param, default_mask).to(device)
    param *= mask
    return param


def prune_parameters(model, rate, device):
    param = model.state_dict()
    for j in range(len(list(param))):
        len_ = len(param[str(list(param)[j])].shape)
        if len_ == 4 or len_ == 3 or len_ == 2:
            param_temp = l1_prune(param[str(list(param)[j])], rate=rate, device=device)
            param[str(list(param)[j])] = param_temp
    model.load_state_dict(param)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str, default='F:/MyProject/Part_model_hash/models/')
    parser.add_argument('--train_path_o', type=str, default='F:/ModelDataset/part_model_hash/original/')
    parser.add_argument('--train_path_f', type=str, default='F:/ModelDataset/part_model_hash/fine_tuning/')
    args = parser.parse_args()

    # ---------------------- train dual model -------------------
    train_path_o = args.train_path_o
    train_path_f = args.train_path_f
    save_path = args.save_path
    save_path_f = 'F:/MyProject/Part_model_hash/test_result/result_1/'
    all_kinds = 9  # 75% original and fine-tuning models
    base_size = 50
    epochs = 2
    hash_model = model_1.PartModel().to(device)
    # hash_model = torch.load(save_path + 'hash_model_new_3.pkl').to(device)
    mse_loss = nn.MSELoss().to(device)
    optim = torch.optim.Adamax([{'params': hash_model.parameters(), 'lr': 0.00001},
                                # {'params': check_model.parameters(), 'lr': 0.0001}
                                ])
    steps = 1000
    list_ = ['CIFAR10/', 'FashionMNIST/', 'MNIST/']
    loss_all_record = []
    for epoch in range(epochs):
        since = time.time()
        loss_dif_all = 0
        loss_sim_all = 0
        for step in range(steps):
            print('-'*10, step+1, '-'*10)
            path_all = []
            k_1 = np.random.randint(low=0, high=3, size=1).item()
            # k_2 = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
            # k_2_ = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
            k_2 = np.random.choice([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).item()
            k_2_ = np.random.choice([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).item()
            while k_2_ == k_2:
                k_2_ = np.random.choice([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]).item()
            k_3 = np.random.randint(low=0, high=int(base_size*0.75), size=1).item()
            k_3_ = np.random.randint(low=0, high=int(base_size*0.75), size=1).item()
            original_directory_list = os.listdir(train_path_o + list_[k_1])
            fine_tuning_directory_list = os.listdir(train_path_f + list_[k_1])
            original_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2]).to('cpu')
            fine_tuning_model = torch.load(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3]).to('cpu')
            different_model = torch.load(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2_ * base_size + k_3_]).to('cpu')
            path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2])
            path_all.append(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3])
            path_all.append(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2_ * base_size + k_3_])

            original_hash = hash_model(original_model, mode=0)
            fine_tuning_hash = hash_model(fine_tuning_model, mode=0)
            different_hash = hash_model(different_model, mode=0)
            loss_sim = torch.sigmoid(mse_loss(original_hash, fine_tuning_hash))
            loss_dif = torch.sigmoid(mse_loss(original_hash, different_hash))
            loss = (loss_sim - loss_dif)
            if 'nan' in str(loss.item()):
                continue
            loss.backward()
            optim.step()
            loss_sim_all += loss_sim.item()
            loss_dif_all += loss_dif.item()
            loss_all_record.append(loss.item())
            print('loss sim: {:.4f}'.format(loss_sim.item()))
            print('loss dif: {:.4f}'.format(loss_dif.item()))
            if step % 10 == 0 and step != 0:
                print('-'*30)
                print('proto model is: ', path_all[0])
                print('sim model is: ', path_all[1])
                print('dif model is: ', path_all[2])
                print('{}/{} --{} step'.format(epoch, epochs, step))
                print('loss sim is: {:.4f}'.format(loss_sim_all/(step+1)))
                print('loss dif is: {:.4f}'.format(loss_dif_all/(step+1)))
                print('loss is: {:.4f}'.format(loss.item()))
                # torch.save(hash_model, save_path + 'hash_model_new_temp_1.pkl')
                torch.save(hash_model, save_path + 'hash_model_test_for_2_0.pkl')
            # torch.save(tamp_dec_model, save_path + 'tamp_dec_model_1.pkl')
            # exit()
            # torch.cuda.empty_cache()
        write_losses_test(save_path_f + 'loss_all.csv', loss_all_record)
    exit()
    # ---------------------- train dual model 30 -------------------
    # train_path_o = args.train_path_o
    # train_path_f = args.train_path_f
    # save_path = args.save_path
    # all_kinds = 9  # 75% original and fine-tuning models
    # base_size = 50
    # epochs = 5
    # hash_model = model_1.PartModel30().to(device)
    # # hash_model = torch.load(save_path + 'hash_model_new_3.pkl').to(device)
    # mse_loss = nn.MSELoss().to(device)
    # optim = torch.optim.Adamax([{'params': hash_model.parameters(), 'lr': 0.00001},
    #                             # {'params': check_model.parameters(), 'lr': 0.0001}
    #                             ])
    # steps = 1000
    # list_ = ['CIFAR10/', 'CIFAR100/', 'FashionMNIST/', 'MNIST/']
    #
    # for epoch in range(epochs):
    #     since = time.time()
    #     loss_dif_all = 0
    #     loss_sim_all = 0
    #     for step in range(steps):
    #         print('-'*10, step+1, '-'*10)
    #         path_all = []
    #         k_1 = np.random.randint(low=0, high=4, size=1).item()
    #         k_2 = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
    #         k_2_ = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
    #         while k_2_ == k_2:
    #             k_2_ = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
    #         k_3 = np.random.randint(low=0, high=base_size, size=1).item()
    #         original_directory_list = os.listdir(train_path_o + list_[k_1])
    #         fine_tuning_directory_list = os.listdir(train_path_f + list_[k_1])
    #         original_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2])
    #         fine_tuning_model = torch.load(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3])
    #         different_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2_])
    #         path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2])
    #         path_all.append(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3])
    #         path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2_])
    #
    #         original_hash = hash_model(original_model, mode=0)
    #         fine_tuning_hash = hash_model(fine_tuning_model, mode=0)
    #         different_hash = hash_model(different_model, mode=0)
    #         loss_sim = torch.sigmoid(mse_loss(original_hash, fine_tuning_hash))
    #         loss_dif = torch.sigmoid(mse_loss(original_hash, different_hash))
    #         loss = (loss_sim - loss_dif)
    #         if 'nan' in str(loss.item()):
    #             continue
    #         loss.backward()
    #         optim.step()
    #         loss_sim_all += loss_sim.item()
    #         loss_dif_all += loss_dif.item()
    #         print('loss sim: {:.4f}'.format(loss_sim.item()))
    #         print('loss dif: {:.4f}'.format(loss_dif.item()))
    #         if step % 10 == 0 and step != 0:
    #             print('-'*30)
    #             print('proto model is: ', path_all[0])
    #             print('sim model is: ', path_all[1])
    #             print('dif model is: ', path_all[2])
    #             print('{}/{} --{} step'.format(epoch, epochs, step))
    #             print('loss sim is: {:.4f}'.format(loss_sim_all/(step+1)))
    #             print('loss dif is: {:.4f}'.format(loss_dif_all/(step+1)))
    #             print('loss is: {:.4f}'.format(loss.item()))
    #             torch.save(hash_model, save_path + 'hash_model_new_30_1.pkl')
    #         # torch.save(tamp_dec_model, save_path + 'tamp_dec_model_1.pkl')
    #         # exit()
    #         # torch.cuda.empty_cache()

    # # ---------------------- train dual model 40 -------------------
    # train_path_o = args.train_path_o
    # train_path_f = args.train_path_f
    # save_path = args.save_path
    # all_kinds = 9  # 75% original and fine-tuning models
    # base_size = 50
    # epochs = 5
    # hash_model = model_1.PartModel40().to(device)
    # # hash_model = torch.load(save_path + 'hash_model_new_3.pkl').to(device)
    # mse_loss = nn.MSELoss().to(device)
    # optim = torch.optim.Adamax([{'params': hash_model.parameters(), 'lr': 0.00001},
    #                             # {'params': check_model.parameters(), 'lr': 0.0001}
    #                             ])
    # steps = 1000
    # list_ = ['CIFAR10/', 'CIFAR100/', 'FashionMNIST/', 'MNIST/']
    #
    # for epoch in range(epochs):
    #     since = time.time()
    #     loss_dif_all = 0
    #     loss_sim_all = 0
    #     for step in range(steps):
    #         print('-'*10, step+1, '-'*10)
    #         path_all = []
    #         k_1 = np.random.randint(low=0, high=4, size=1).item()
    #         k_2 = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
    #         k_2_ = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
    #         while k_2_ == k_2:
    #             k_2_ = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
    #         k_3 = np.random.randint(low=0, high=base_size, size=1).item()
    #         original_directory_list = os.listdir(train_path_o + list_[k_1])
    #         fine_tuning_directory_list = os.listdir(train_path_f + list_[k_1])
    #         original_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2])
    #         fine_tuning_model = torch.load(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3])
    #         different_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2_])
    #         path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2])
    #         path_all.append(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3])
    #         path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2_])
    #
    #         original_hash = hash_model(original_model, mode=0)
    #         fine_tuning_hash = hash_model(fine_tuning_model, mode=0)
    #         different_hash = hash_model(different_model, mode=0)
    #         loss_sim = torch.sigmoid(mse_loss(original_hash, fine_tuning_hash))
    #         loss_dif = torch.sigmoid(mse_loss(original_hash, different_hash))
    #         loss = (loss_sim - loss_dif)
    #         if 'nan' in str(loss.item()):
    #             continue
    #         loss.backward()
    #         optim.step()
    #         loss_sim_all += loss_sim.item()
    #         loss_dif_all += loss_dif.item()
    #         print('loss sim: {:.4f}'.format(loss_sim.item()))
    #         print('loss dif: {:.4f}'.format(loss_dif.item()))
    #         if step % 10 == 0 and step != 0:
    #             print('-'*30)
    #             print('proto model is: ', path_all[0])
    #             print('sim model is: ', path_all[1])
    #             print('dif model is: ', path_all[2])
    #             print('{}/{} --{} step'.format(epoch, epochs, step))
    #             print('loss sim is: {:.4f}'.format(loss_sim_all/(step+1)))
    #             print('loss dif is: {:.4f}'.format(loss_dif_all/(step+1)))
    #             print('loss is: {:.4f}'.format(loss.item()))
    #             torch.save(hash_model, save_path + 'hash_model_new_40_1.pkl')
    #         # torch.save(tamp_dec_model, save_path + 'tamp_dec_model_1.pkl')
    #         # exit()
    #         # torch.cuda.empty_cache()
    #
    # # ---------------------- train dual model 60 -------------------
    # train_path_o = args.train_path_o
    # train_path_f = args.train_path_f
    # save_path = args.save_path
    # all_kinds = 9  # 75% original and fine-tuning models
    # base_size = 50
    # epochs = 5
    # hash_model = model_1.PartModel60().to(device)
    # # hash_model = torch.load(save_path + 'hash_model_new_3.pkl').to(device)
    # mse_loss = nn.MSELoss().to(device)
    # optim = torch.optim.Adamax([{'params': hash_model.parameters(), 'lr': 0.00001},
    #                             # {'params': check_model.parameters(), 'lr': 0.0001}
    #                             ])
    # steps = 1000
    # list_ = ['CIFAR10/', 'CIFAR100/', 'FashionMNIST/', 'MNIST/']
    #
    # for epoch in range(epochs):
    #     since = time.time()
    #     loss_dif_all = 0
    #     loss_sim_all = 0
    #     for step in range(steps):
    #         print('-'*10, step+1, '-'*10)
    #         path_all = []
    #         k_1 = np.random.randint(low=0, high=4, size=1).item()
    #         k_2 = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
    #         k_2_ = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
    #         while k_2_ == k_2:
    #             k_2_ = np.random.choice([0, 2, 3, 5, 6, 7, 8, 9, 11]).item()
    #         k_3 = np.random.randint(low=0, high=base_size, size=1).item()
    #         original_directory_list = os.listdir(train_path_o + list_[k_1])
    #         fine_tuning_directory_list = os.listdir(train_path_f + list_[k_1])
    #         original_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2])
    #         fine_tuning_model = torch.load(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3])
    #         different_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2_])
    #         path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2])
    #         path_all.append(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3])
    #         path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2_])
    #
    #         original_hash = hash_model(original_model, mode=0)
    #         fine_tuning_hash = hash_model(fine_tuning_model, mode=0)
    #         different_hash = hash_model(different_model, mode=0)
    #         loss_sim = torch.sigmoid(mse_loss(original_hash, fine_tuning_hash))
    #         loss_dif = torch.sigmoid(mse_loss(original_hash, different_hash))
    #         loss = (loss_sim - loss_dif)
    #         if 'nan' in str(loss.item()):
    #             continue
    #         loss.backward()
    #         optim.step()
    #         loss_sim_all += loss_sim.item()
    #         loss_dif_all += loss_dif.item()
    #         print('loss sim: {:.4f}'.format(loss_sim.item()))
    #         print('loss dif: {:.4f}'.format(loss_dif.item()))
    #         if step % 10 == 0 and step != 0:
    #             print('-'*30)
    #             print('proto model is: ', path_all[0])
    #             print('sim model is: ', path_all[1])
    #             print('dif model is: ', path_all[2])
    #             print('{}/{} --{} step'.format(epoch, epochs, step))
    #             print('loss sim is: {:.4f}'.format(loss_sim_all/(step+1)))
    #             print('loss dif is: {:.4f}'.format(loss_dif_all/(step+1)))
    #             print('loss is: {:.4f}'.format(loss.item()))
    #             torch.save(hash_model, save_path + 'hash_model_new_60_1.pkl')
    #         # torch.save(tamp_dec_model, save_path + 'tamp_dec_model_1.pkl')
    #         # exit()
    #         # torch.cuda.empty_cache()
    # exit()
    # ---------------------- train single model 1-------------------
    train_path_o = args.train_path_o
    train_path_f = args.train_path_f
    save_path = args.save_path
    all_kinds = 12
    base_size = 50
    epochs = 5
    hash_model = model_1.PartModelSingle1().to(device)
    # hash_model = torch.load(save_path + 'hash_model_2.pkl').to(device)
    mse_loss = nn.MSELoss().to(device)
    optim = torch.optim.Adamax([{'params': hash_model.parameters(), 'lr': 0.00001},
                                # {'params': check_model.parameters(), 'lr': 0.0001}
                                ])
    steps = 1000
    list_ = ['CIFAR10/', 'CIFAR100/', 'FashionMNIST/', 'MNIST/']

    for epoch in range(epochs):
        since = time.time()
        loss_dif_all = 0
        loss_sim_all = 0
        for step in range(steps):
            print('-'*10, step+1, '-'*10)
            path_all = []
            k_1 = np.random.randint(low=0, high=4, size=1).item()
            k_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            k_2_ = np.random.randint(low=0, high=all_kinds, size=1).item()
            while k_2_ == k_2:
                k_2_ = np.random.randint(low=0, high=all_kinds, size=1).item()
            k_3 = np.random.randint(low=0, high=base_size, size=1).item()
            original_directory_list = os.listdir(train_path_o + list_[k_1])
            fine_tuning_directory_list = os.listdir(train_path_f + list_[k_1])
            original_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2]).to(device)
            fine_tuning_model = torch.load(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3]).to(device)
            different_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2_]).to(device)
            path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2])
            path_all.append(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3])
            path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2_])

            original_hash = hash_model(original_model, mode=0)
            fine_tuning_hash = hash_model(fine_tuning_model, mode=0)
            different_hash = hash_model(different_model, mode=0)
            loss_sim = torch.sigmoid(mse_loss(original_hash, fine_tuning_hash))
            loss_dif = torch.sigmoid(mse_loss(original_hash, different_hash))
            loss = (loss_sim - loss_dif)
            if 'nan' in str(loss.item()):
                continue
            loss.backward()
            optim.step()
            loss_sim_all += loss_sim.item()
            loss_dif_all += loss_dif.item()
            print('loss sim: {:.4f}'.format(loss_sim.item()))
            print('loss dif: {:.4f}'.format(loss_dif.item()))
            if step % 10 == 0 and step != 0:
                print('-'*30)
                print('proto model is: ', path_all[0])
                print('sim model is: ', path_all[1])
                print('dif model is: ', path_all[2])
                print('{}/{} --{} step'.format(epoch, epochs, step))
                print('loss sim is: {:.4f}'.format(loss_sim_all/(step+1)))
                print('loss dif is: {:.4f}'.format(loss_dif_all/(step+1)))
                print('loss is: {:.4f}'.format(loss.item()))
                torch.save(hash_model, save_path + 'hash_model_single_new_1.pkl')
            # torch.save(tamp_dec_model, save_path + 'tamp_dec_model_1.pkl')
            # exit()
            # torch.cuda.empty_cache()

    # ---------------------- train single model 1-------------------
    train_path_o = args.train_path_o
    train_path_f = args.train_path_f
    save_path = args.save_path
    all_kinds = 12
    base_size = 50
    epochs = 5
    hash_model = model_1.PartModelSingle2().to(device)
    # hash_model = torch.load(save_path + 'hash_model_2.pkl').to(device)
    mse_loss = nn.MSELoss().to(device)
    optim = torch.optim.Adamax([{'params': hash_model.parameters(), 'lr': 0.00001},
                                # {'params': check_model.parameters(), 'lr': 0.0001}
                                ])
    steps = 1000
    list_ = ['CIFAR10/', 'CIFAR100/', 'FashionMNIST/', 'MNIST/']

    for epoch in range(epochs):
        since = time.time()
        loss_dif_all = 0
        loss_sim_all = 0
        for step in range(steps):
            print('-'*10, step+1, '-'*10)
            path_all = []
            k_1 = np.random.randint(low=0, high=4, size=1).item()
            k_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            k_2_ = np.random.randint(low=0, high=all_kinds, size=1).item()
            while k_2_ == k_2:
                k_2_ = np.random.randint(low=0, high=all_kinds, size=1).item()
            k_3 = np.random.randint(low=0, high=base_size, size=1).item()
            original_directory_list = os.listdir(train_path_o + list_[k_1])
            fine_tuning_directory_list = os.listdir(train_path_f + list_[k_1])
            original_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2]).to(device)
            fine_tuning_model = torch.load(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3]).to(device)
            different_model = torch.load(train_path_o + list_[k_1] + original_directory_list[k_2_]).to(device)
            path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2])
            path_all.append(train_path_f + list_[k_1] + fine_tuning_directory_list[k_2 * base_size + k_3])
            path_all.append(train_path_o + list_[k_1] + original_directory_list[k_2_])

            original_hash = hash_model(original_model, mode=0)
            fine_tuning_hash = hash_model(fine_tuning_model, mode=0)
            different_hash = hash_model(different_model, mode=0)
            loss_sim = torch.sigmoid(mse_loss(original_hash, fine_tuning_hash))
            loss_dif = torch.sigmoid(mse_loss(original_hash, different_hash))
            loss = (loss_sim - loss_dif)
            if 'nan' in str(loss.item()):
                continue
            loss.backward()
            optim.step()
            loss_sim_all += loss_sim.item()
            loss_dif_all += loss_dif.item()
            print('loss sim: {:.4f}'.format(loss_sim.item()))
            print('loss dif: {:.4f}'.format(loss_dif.item()))
            if step % 10 == 0 and step != 0:
                print('-'*30)
                print('proto model is: ', path_all[0])
                print('sim model is: ', path_all[1])
                print('dif model is: ', path_all[2])
                print('{}/{} --{} step'.format(epoch, epochs, step))
                print('loss sim is: {:.4f}'.format(loss_sim_all/(step+1)))
                print('loss dif is: {:.4f}'.format(loss_dif_all/(step+1)))
                print('loss is: {:.4f}'.format(loss.item()))
                torch.save(hash_model, save_path + 'hash_model_single_new_2.pkl')
            # torch.save(tamp_dec_model, save_path + 'tamp_dec_model_1.pkl')
            # exit()
            # torch.cuda.empty_cache()






