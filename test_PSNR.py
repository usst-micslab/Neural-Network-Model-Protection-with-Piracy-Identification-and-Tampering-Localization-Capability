import torch
import torch.nn as nn
import model
import model_1
import numpy as np
import argparse
import os
import csv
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str, default='F:/MyProject/Part_model_hash/test_result/PSNR_loss.csv')
    parser.add_argument('--train_path', type=str, default='F:/ModelDataset/')
    args = parser.parse_args()

    train_path = args.train_path
    save_path = args.save_path
    test_net = torch.load(save_path + 'hash_model_1.pkl')

    all_kinds = 12
    base_size = 110
    test_number = 1000
    PSNR_loss_all = []
    for i in range(test_number):
        k_1 = np.random.randint(low=1, high=3, size=1).item()
        k_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
        directory_list = os.listdir(train_path)
        directory_list = list(map(lambda x: os.path.join(train_path, x), directory_list))
        train_list = os.listdir(directory_list[k_1])
        train_list = list(map(lambda x: os.path.join(directory_list[k_1], x), train_list))
        param_path_ori = train_list[np.random.randint(low=k_2 * base_size, high=(k_2 + 1) * base_size)]
        model_param = torch.load(param_path_ori)
        out_1, _, param_ori = test_net(model_param)

        j_1 = np.random.randint(low=0, high=4, size=1).item()
        j_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
        directory_list = os.listdir(train_path)
        directory_list = list(map(lambda x: os.path.join(train_path, x), directory_list))
        train_list = os.listdir(directory_list[j_1])
        train_list = list(map(lambda x: os.path.join(directory_list[j_1], x), train_list))
        param_path_sim = train_list[np.random.randint(low=j_2 * base_size, high=(j_2 + 1) * base_size)]
        model_param = torch.load(param_path_sim)
        out_1_tamp, _, param_2 = test_net(model_param)

        mse_loss = nn.MSELoss()
        ori_psnr = model_1.cal_psnr(normalize(param_ori), normalize(param_2), max_=1)
        tamper_psnr = model_1.cal_psnr(normalize(out_1), normalize(out_1_tamp), max_=1) / 2
        PSNR_loss = mse_loss(ori_psnr, tamper_psnr)
        PSNR_loss_all.append(PSNR_loss.item())

        print('model ori is: ', param_path_ori)
        print('model sim is: ', param_path_sim)
        print('PSNR of param is: {:.4f}'.format(ori_psnr.item()))
        print('PSNR of hash code is: {:.4f}'.format(tamper_psnr.item()))
        print('PSNR loss is: {:.4f}'.format(PSNR_loss.item()))
    write_losses_test(save_path, PSNR_loss_all)