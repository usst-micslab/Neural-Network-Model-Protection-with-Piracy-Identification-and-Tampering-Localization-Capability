import torch
import torch.nn as nn
import model
import model_1
import numpy as np
import argparse
import os
import csv
import utils
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")


def write_losses_test(file_name, losses):
    # for loss in losses:
    with open(file_name, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        row_to_write = ['{:.5f}'.format(loss) for loss in losses]
        writer.writerow(row_to_write)


if __name__ == "__main__":
    # ---------------------------- test model new Discrimination case 1---------------------------
    mse_loss = torch.nn.MSELoss()
    save_path = 'F:/MyProject/model_hash2_2_0/save_model/'
    train_path_list_0 = ['F:/ModelDataset/part_model_hash/fine_tuning/CIFAR10/',
                         'F:/ModelDataset/part_model_hash/selu/fine_tuning/CIFAR10/']
    train_path_list_1 = ['F:/ModelDataset/part_model_hash/fine_tuning/FashionMNIST/',
                         'F:/ModelDataset/part_model_hash/selu/fine_tuning/FashionMNIST/']
    train_path_list_2 = ['F:/ModelDataset/part_model_hash/fine_tuning/MNIST/',
                         'F:/ModelDataset/part_model_hash/selu/fine_tuning/MNIST/']
    train_path_list_3 = 'F:/ModelDataset/part_model_hash/TIMM/'
    train_path = [train_path_list_0, train_path_list_1, train_path_list_2, train_path_list_3]
    base_size = 128
    batch_size = 50
    steps = 3000
    all_kinds = 17

    training_rate = 0.75
    # test_net = HashModel2().to(device)
    hash_model = torch.load('F:/MyProject/Part_model_hash/models/hash_model_new_3.pkl').to(device)
    # test_net.load_state_dict(tamp_model.state_dict())
    hash_distance_all = []
    count = 0
    generator = torch.Generator()
    seed_ = np.random.randint(low=1, high=100000, size=1)
    mode = 0
    with torch.no_grad():
        for step in range(steps):
            seed = np.random.randint(low=1, high=10000)
            temp_1 = np.random.choice([0, 1, 2], size=1).item()
            temp_2 = np.random.choice([0, 1, 2], size=1).item()
            while temp_2 == temp_1:
                temp_2 = np.random.choice([0, 1, 2], size=1).item()
            file_1 = train_path[temp_1]
            file_2 = train_path[temp_2]
            str_all = []
            hash_code_all = []
            # ---------------------- file_1 ----------------------
            flag_tamp = 0
            train_list_temp_1 = os.listdir(file_1[flag_tamp])
            trainset_temp_1 = list(map(lambda x: os.path.join(file_1[flag_tamp], x), train_list_temp_1))
            train_list_temp_2 = os.listdir(file_2[flag_tamp])
            trainset_temp_2 = list(map(lambda x: os.path.join(file_2[flag_tamp], x), train_list_temp_2))
            temp_3_a = np.random.randint(low=0, high=all_kinds, size=1).item()
            temp_3_b = np.random.randint(low=0, high=all_kinds, size=1).item()
            while temp_3_a == temp_3_b:
                temp_3_b = np.random.randint(low=0, high=all_kinds, size=1).item()
            temp_3_1 = int(np.random.choice([11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39], 1).item())
            temp_3_2 = int(np.random.choice([11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39], 1).item())
            model_path_1 = str(trainset_temp_1[temp_3_a * batch_size + temp_3_1])
            flag_1 = np.random.choice([0, 1], size=1).item()
            if flag_1 == 1:
                train_list_temp_1 = os.listdir(train_path[3])
                trainset_temp_1 = list(map(lambda x: os.path.join(train_path[3], x), train_list_temp_1))
                model_path_1_temp = str(trainset_temp_1[np.random.randint(low=0, high=len(trainset_temp_1),
                                                                          size=1).item()])
            if flag_1 == 1:
                try:
                    train_model_1 = torch.load(model_path_1_temp).to(device)
                    hash_code_1 = hash_model(train_model_1, mode=mode)
                    model_path_1 = model_path_1_temp
                except:
                    train_model_1 = torch.load(model_path_1).to(device)
                    hash_code_1 = hash_model(train_model_1, mode=mode)
            else:
                train_model_1 = torch.load(model_path_1).to(device)
                hash_code_1 = hash_model(train_model_1, mode=mode)

            model_path_2 = str(trainset_temp_2[temp_3_b * batch_size + temp_3_2])
            flag_2 = np.random.choice([0, 1], size=1).item()
            if flag_2 == 1:
                train_list_temp_2 = os.listdir(train_path[3])
                trainset_temp_2 = list(map(lambda x: os.path.join(train_path[3], x), train_list_temp_2))
                model_path_2_temp = str(trainset_temp_2[np.random.randint(low=0, high=len(trainset_temp_2),
                                                                          size=1).item()])
            if flag_2 == 1:
                try:
                    train_model_2 = torch.load(model_path_2_temp).to(device)
                    hash_code_2 = hash_model(train_model_2, mode=mode)
                    model_path_2 = model_path_2_temp
                except:
                    train_model_2 = torch.load(model_path_2).to(device)
                    hash_code_2 = hash_model(train_model_2, mode=mode)
            else:
                train_model_2 = torch.load(model_path_2).to(device)
                hash_code_2 = hash_model(train_model_2, mode=mode)
            distance = mse_loss(hash_code_1, hash_code_2)
            print('-'*30)
            print('step: {:.0f}/{:.0f}'.format(count, steps))
            print('model 1: ', model_path_1)
            print('model 2: ', model_path_2)
            print("mse 1: {:.4f} ".format(distance.item()))
            if 'nan' in str(distance.item()):
                step = step - 1
                continue
            hash_distance_all.append(distance)
            # utils.write_losses_test('./results/s_50_dif_1.csv', hash_distance_all)
            count += 1
        # torch.save(hash_model, 'F:/MyData/PhDpaper/model_hash/project/model_hash_5/new_model_1/treble_1.pkl')
        utils.write_losses_test(save_path + 'part_model_hash_dif.csv', hash_distance_all)
    exit()
    # --------------------- test model hash 2.0 ---------------------
    # ---------------------------- test model new Discrimination case 1---------------------------
    mse_loss = torch.nn.MSELoss()
    # save_path = 'F:/MyProject/model_hash2_2_0/save_model/'
    save_path = 'F:/MyData/PhDpaper/model_hash/project/model_hash_6/results/'
    train_path_list_0 = ['F:/ModelDataset/part_model_hash/fine_tuning/CIFAR10/',
                         'F:/ModelDataset/part_model_hash/selu/fine_tuning/CIFAR10/']
    train_path_list_1 = ['F:/ModelDataset/part_model_hash/fine_tuning/FashionMNIST/',
                         'F:/ModelDataset/part_model_hash/selu/fine_tuning/FashionMNIST/']
    train_path_list_2 = ['F:/ModelDataset/part_model_hash/fine_tuning/MNIST/',
                         'F:/ModelDataset/part_model_hash/selu/fine_tuning/MNIST/']
    train_path_list_3 = ['F:/ModelDataset/part_model_hash/fine_tuning/CIFAR100/',
                         'F:/ModelDataset/part_model_hash/fine_tuning/CIFAR100/']
    train_path = [train_path_list_0, train_path_list_1, train_path_list_2, train_path_list_3]
    base_size = 128
    batch_size = 50
    steps = 500
    all_kinds = 17

    training_rate = 0.75
    # hash_model = HashModel2().to(device)
    # hash_model = torch.load(save_path + '60_hash_model_2.pkl').to(device)
    hash_model = torch.load('F:/MyProject/Part_model_hash/models/hash_model_new_3.pkl').to(device)
    # hash_model = torch.load('F:/MyProject/Part_model_hash/models/hash_model_test_for_2_0.pkl').to(device)
    # hash_model.load_state_dict(tamp_model.state_dict())
    hash_distance_all = []
    count = 0
    mode = 0
    with torch.no_grad():
        for step in range(steps):
            temp_1 = np.random.choice([0, 1, 2], size=1).item()
            temp_2 = np.random.choice([0, 1, 2], size=1).item()
            while temp_2 == temp_1:
                temp_2 = np.random.choice([0, 1, 2], size=1).item()
            file_1 = train_path[temp_1]
            file_2 = train_path[temp_2]
            str_all = []
            hash_code_all = []
            mode = 0
            # ---------------------- file_1 ----------------------
            flag_tamp = 0
            train_list_temp_1 = os.listdir(file_1[flag_tamp])
            trainset_temp_1 = list(map(lambda x: os.path.join(file_1[flag_tamp], x), train_list_temp_1))
            train_list_temp_2 = os.listdir(file_2[flag_tamp])
            trainset_temp_2 = list(map(lambda x: os.path.join(file_2[flag_tamp], x), train_list_temp_2))
            temp_3_1 = np.random.randint(low=0, high=all_kinds, size=1).item()
            temp_3_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            while temp_3_1 == temp_3_2:
                temp_3_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            for i in range(2):
                if i == 0:
                    str_all.append(str(trainset_temp_1[np.random.randint(low=temp_3_1*batch_size+int(batch_size*training_rate),
                                                                         high=temp_3_1*batch_size+int(batch_size*1), size=1).item()]))
                else:
                    str_all.append(str(trainset_temp_2[np.random.randint(low=temp_3_2*batch_size+int(batch_size*training_rate),
                                                                         high=temp_3_2*batch_size+int(batch_size*1), size=1).item()]))

                train_model = torch.load(str_all[i]).to('cpu')
                # ---------- 50 model --------
                hash_code = hash_model(train_model, mode=mode)
                # ---------- double model --------
                # hash_code, c_feature, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)], rate_1)
                # ---------- single 1 -------------
                # hash_code, c_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                # ---------- single 2 -------------
                # hash_code, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                hash_code_all.append(hash_code)
            # ---------------------- file_2 ----------------------
            flag_tamp = 0
            train_list_temp_1 = os.listdir(file_1[flag_tamp])
            trainset_temp_1 = list(map(lambda x: os.path.join(file_1[flag_tamp], x), train_list_temp_1))
            train_list_temp_2 = os.listdir(file_2[flag_tamp])
            trainset_temp_2 = list(map(lambda x: os.path.join(file_2[flag_tamp], x), train_list_temp_2))
            temp_4_1 = np.random.randint(low=0, high=all_kinds, size=1).item()
            temp_4_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            while temp_4_1 == temp_4_2:
                temp_4_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            for i in range(2):
                if i == 0:
                    str_all.append(str(trainset_temp_1[np.random.randint(low=temp_4_1*batch_size+int(batch_size*training_rate),
                                                                         high=temp_4_1*batch_size+int(batch_size*1), size=1).item()]))
                else:
                    str_all.append(str(trainset_temp_2[np.random.randint(low=temp_4_2*batch_size+int(batch_size*training_rate),
                                                                         high=temp_4_2*batch_size+int(batch_size*1), size=1).item()]))

                train_model = torch.load(str_all[i+2]).to('cpu')
                # ---------- double CE model --------
                hash_code = hash_model(train_model, mode=mode)
                # ---------- double model --------
                # hash_code, c_feature, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)], rate_1)
                # ---------- single 1 -------------
                # hash_code, c_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                # ---------- single 2 -------------
                # hash_code, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                hash_code_all.append(hash_code)
            # ---------------------- loss calculation ----------------------
            distance_dif_1 = mse_loss(hash_code_all[0], hash_code_all[1])
            distance_dif_2 = mse_loss(hash_code_all[2], hash_code_all[3])
            if 'nan' in str(distance_dif_1.item()) or 'nan' in str(distance_dif_2.item()):
                step = step - 1
                continue
            hash_distance_all.append(distance_dif_1)
            hash_distance_all.append(distance_dif_2)
            print('-'*30)
            print('step: {:.0f}/{:.0f}'.format(count, steps))
            print('model 1: ', str_all[0])
            print('model 2: ', str_all[1])
            print('model 3: ', str_all[2])
            print('model 4: ', str_all[3])
            print("mse 1: {:.2f}; mse 2: {:.2f}".format(distance_dif_1.item(), distance_dif_2.item()))
            count += 1
    # torch.save(hash_model, 'F:/MyData/PhDpaper/model_hash/project/model_hash_5/new_model_1/treble_1.pkl')
    utils.write_losses_test(save_path + 'part_model_hash_dif_str_dif_set.csv', hash_distance_all)
    # exit()
    hash_distance_all = []
    count = 0
    # ----------------------------------------------------------------
    with torch.no_grad():
        for step in range(steps):
            temp_1 = np.random.choice([0, 1, 2], size=1).item()
            temp_2 = np.random.choice([0, 1, 2], size=1).item()
            while temp_2 == temp_1:
                temp_2 = np.random.choice([0, 1, 2], size=1).item()
            file_1 = train_path[temp_1]
            file_2 = train_path[temp_2]
            str_all = []
            hash_code_all = []
            mode = 0
            # ---------------------- file_1 ----------------------
            flag_tamp = 0
            train_list_temp_1 = os.listdir(file_1[flag_tamp])
            trainset_temp_1 = list(map(lambda x: os.path.join(file_1[flag_tamp], x), train_list_temp_1))
            train_list_temp_2 = os.listdir(file_1[flag_tamp])
            trainset_temp_2 = list(map(lambda x: os.path.join(file_1[flag_tamp], x), train_list_temp_2))
            temp_3_1 = np.random.randint(low=0, high=all_kinds, size=1).item()
            temp_3_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            while temp_3_1 == temp_3_2:
                temp_3_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            for i in range(2):
                if i == 0:
                    str_all.append(str(trainset_temp_1[np.random.randint(low=temp_3_1*batch_size+int(batch_size*training_rate),
                                                                         high=temp_3_1*batch_size+int(batch_size*1), size=1).item()]))
                else:
                    str_all.append(str(trainset_temp_2[np.random.randint(low=temp_3_2*batch_size+int(batch_size*training_rate),
                                                                         high=temp_3_2*batch_size+int(batch_size*1), size=1).item()]))

                train_model = torch.load(str_all[i]).to('cpu')
                # ---------- 50 model --------
                hash_code = hash_model(train_model, mode=mode)
                # ---------- double model --------
                # hash_code, c_feature, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)], rate_1)
                # ---------- single 1 -------------
                # hash_code, c_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                # ---------- single 2 -------------
                # hash_code, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                hash_code_all.append(hash_code)
            # ---------------------- file_2 ----------------------
            flag_tamp = 0
            train_list_temp_1 = os.listdir(file_2[flag_tamp])
            trainset_temp_1 = list(map(lambda x: os.path.join(file_2[flag_tamp], x), train_list_temp_1))
            train_list_temp_2 = os.listdir(file_2[flag_tamp])
            trainset_temp_2 = list(map(lambda x: os.path.join(file_2[flag_tamp], x), train_list_temp_2))
            temp_4_1 = np.random.randint(low=0, high=all_kinds, size=1).item()
            temp_4_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            while temp_4_1 == temp_4_2:
                temp_4_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            for i in range(2):
                if i == 0:
                    str_all.append(str(trainset_temp_1[np.random.randint(low=temp_4_1*batch_size+int(batch_size*training_rate),
                                                                         high=temp_4_1*batch_size+int(batch_size*1), size=1).item()]))
                else:
                    str_all.append(str(trainset_temp_2[np.random.randint(low=temp_4_2*batch_size+int(batch_size*training_rate),
                                                                         high=temp_4_2*batch_size+int(batch_size*1), size=1).item()]))

                train_model = torch.load(str_all[i+2]).to('cpu')
                # ---------- double CE model --------
                hash_code = hash_model(train_model, mode=mode)
                # ---------- double model --------
                # hash_code, c_feature, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)], rate_1)
                # ---------- single 1 -------------
                # hash_code, c_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                # ---------- single 2 -------------
                # hash_code, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                hash_code_all.append(hash_code)
            # ---------------------- loss calculation ----------------------
            distance_dif_1 = mse_loss(hash_code_all[0], hash_code_all[1])
            distance_dif_2 = mse_loss(hash_code_all[2], hash_code_all[3])
            if 'nan' in str(distance_dif_1.item()) or 'nan' in str(distance_dif_2.item()):
                step = step - 1
                continue
            hash_distance_all.append(distance_dif_1)
            hash_distance_all.append(distance_dif_2)
            print('-'*30)
            print('step: {:.0f}/{:.0f}'.format(count, steps))
            print('model 1: ', str_all[0])
            print('model 2: ', str_all[1])
            print('model 3: ', str_all[2])
            print('model 4: ', str_all[3])
            print("mse 1: {:.2f}; mse 2: {:.2f}".format(distance_dif_1.item(), distance_dif_2.item()))
            count += 1
    # torch.save(hash_model, 'F:/MyData/PhDpaper/model_hash/project/model_hash_5/new_model_1/treble_1.pkl')
    utils.write_losses_test(save_path + 'part_model_hash_dif_str_same_set.csv', hash_distance_all)
    # exit()
    hash_distance_all = []
    count = 0
    # ----------------------------------------------------------------
    with torch.no_grad():
        for step in range(steps):
            temp_1 = np.random.choice([0, 1, 2], size=1).item()
            temp_2 = np.random.choice([0, 1, 2], size=1).item()
            while temp_2 == temp_1:
                temp_2 = np.random.choice([0, 1, 2], size=1).item()
            file_1 = train_path[temp_1]
            file_2 = train_path[temp_2]
            str_all = []
            hash_code_all = []
            mode = 0
            # ---------------------- file_1 ----------------------
            flag_tamp = 0
            train_list_temp_1 = os.listdir(file_1[flag_tamp])
            trainset_temp_1 = list(map(lambda x: os.path.join(file_1[flag_tamp], x), train_list_temp_1))
            train_list_temp_2 = os.listdir(file_2[flag_tamp])
            trainset_temp_2 = list(map(lambda x: os.path.join(file_2[flag_tamp], x), train_list_temp_2))
            temp_3_1 = np.random.randint(low=0, high=all_kinds, size=1).item()
            temp_3_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            while temp_3_1 == temp_3_2:
                temp_3_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            for i in range(2):
                if i == 0:
                    str_all.append(str(
                        trainset_temp_1[np.random.randint(low=temp_3_1 * batch_size + int(batch_size * training_rate),
                                                          high=temp_3_1 * batch_size + int(batch_size * 1),
                                                          size=1).item()]))
                else:
                    str_all.append(str(
                        trainset_temp_2[np.random.randint(low=temp_3_1 * batch_size + int(batch_size * training_rate),
                                                          high=temp_3_1 * batch_size + int(batch_size * 1),
                                                          size=1).item()]))

                train_model = torch.load(str_all[i]).to('cpu')
                # ---------- 50 model --------
                hash_code = hash_model(train_model, mode=mode)
                # ---------- double model --------
                # hash_code, c_feature, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)], rate_1)
                # ---------- single 1 -------------
                # hash_code, c_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                # ---------- single 2 -------------
                # hash_code, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                hash_code_all.append(hash_code)
            # ---------------------- file_2 ----------------------
            flag_tamp = 0
            train_list_temp_1 = os.listdir(file_1[flag_tamp])
            trainset_temp_1 = list(map(lambda x: os.path.join(file_1[flag_tamp], x), train_list_temp_1))
            train_list_temp_2 = os.listdir(file_2[flag_tamp])
            trainset_temp_2 = list(map(lambda x: os.path.join(file_2[flag_tamp], x), train_list_temp_2))
            temp_4_1 = np.random.randint(low=0, high=all_kinds, size=1).item()
            temp_4_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            while temp_4_1 == temp_4_2:
                temp_4_2 = np.random.randint(low=0, high=all_kinds, size=1).item()
            for i in range(2):
                if i == 0:
                    str_all.append(str(
                        trainset_temp_1[np.random.randint(low=temp_4_1 * batch_size + int(batch_size * training_rate),
                                                          high=temp_4_1 * batch_size + int(batch_size * 1),
                                                          size=1).item()]))
                else:
                    str_all.append(str(
                        trainset_temp_2[np.random.randint(low=temp_4_1 * batch_size + int(batch_size * training_rate),
                                                          high=temp_4_1 * batch_size + int(batch_size * 1),
                                                          size=1).item()]))

                train_model = torch.load(str_all[i + 2]).to('cpu')
                # ---------- double CE model --------
                hash_code = hash_model(train_model, mode=mode)
                # ---------- double model --------
                # hash_code, c_feature, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)], rate_1)
                # ---------- single 1 -------------
                # hash_code, c_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                # ---------- single 2 -------------
                # hash_code, l_feature = \
                #     hash_model([train_model[0].to(device), train_model[1].to(device),
                #                 train_model[2].to(device), train_model[3].to(device)])
                hash_code_all.append(hash_code)
            # ---------------------- loss calculation ----------------------
            distance_dif_1 = mse_loss(hash_code_all[0], hash_code_all[1])
            distance_dif_2 = mse_loss(hash_code_all[2], hash_code_all[3])
            if 'nan' in str(distance_dif_1.item()) or 'nan' in str(distance_dif_2.item()):
                step = step - 1
                continue
            hash_distance_all.append(distance_dif_1)
            hash_distance_all.append(distance_dif_2)
            print('-' * 30)
            print('step: {:.0f}/{:.0f}'.format(count, steps))
            print('model 1: ', str_all[0])
            print('model 2: ', str_all[1])
            print('model 3: ', str_all[2])
            print('model 4: ', str_all[3])
            print("mse 1: {:.2f}; mse 2: {:.2f}".format(distance_dif_1.item(), distance_dif_2.item()))
            count += 1
        # torch.save(hash_model, 'F:/MyData/PhDpaper/model_hash/project/model_hash_5/new_model_1/treble_1.pkl')
    utils.write_losses_test(save_path + 'part_model_hash_sim_str_dif_set.csv', hash_distance_all)
    exit()
    # ------------------------------------------------------

    # parser = argparse.ArgumentParser()
    # parser.add_argument('--save_path', type=str, default='F:/MyProject/Part_model_hash/test_result/result_1/')
    # parser.add_argument('--train_path_o', type=str, default='F:/ModelDataset/part_model_hash/different_model/')
    # args = parser.parse_args()
    #
    # save_path = args.save_path
    # train_path_o = args.train_path_o
    # test_net = torch.load('F:/MyProject/Part_model_hash/models/hash_model_new_2.pkl').to(device)
    # # test_net = torch.load('F:/MyProject/Part_model_hash/models/hash_model_single_new_2.pkl').to(device)
    # # test_net = torch.load('F:/MyProject/Part_model_hash/models/hash_model_new_60_1.pkl').to(device)
    #
    # mse_loss = nn.MSELoss()
    # hash_sequence_all = []
    # hash_distance_all = []
    # original_directory_list = os.listdir(train_path_o)
    # # ------------- different -------------------
    # # for i in range(len(original_directory_list)):
    # for i in range(400):
    #     if i == 344 or i == 388 or i == 402 or i == 354:
    #         continue
    #     original_model = torch.load(train_path_o + original_directory_list[i]).to(device)
    #     hash_sequence_temp = test_net(original_model, mode=0)
    #     print(hash_sequence_temp)
    #     hash_sequence_all.append(hash_sequence_temp.cpu())
    #     print(i, ' is ok!')
    # for j in range(2000):
    #     k_1 = np.random.randint(low=0, high=397, size=1).item()
    #     k_2 = np.random.randint(low=0, high=397, size=1).item()
    #     while k_2 == k_1:
    #         k_2 = np.random.randint(low=0, high=397, size=1).item()
    #     # original_model = torch.load(train_path_o + original_directory_list[k_1]).to(device)
    #     # different_model = torch.load(train_path_o + original_directory_list[k_2]).to(device)
    #     # hash_ori = test_net(original_model, mode=0)
    #     # hash_dif = test_net(different_model, mode=0)
    #     # hash_distance = mse_loss(hash_ori, hash_dif)
    #     hash_distance = mse_loss(hash_sequence_all[k_1], hash_sequence_all[k_2])
    #     if 'nan' in str(hash_distance.item()):
    #         continue
    #     hash_distance_all.append(hash_distance.item())
    #     print('-' * 15, ' ', j + 1, ' ', '-' * 15)
    #     print('model ori is: ', original_directory_list[k_1])
    #     print('model dif is: ', original_directory_list[k_2])
    #     print('hash distance is: {:.2f}'.format(hash_distance.item()))
    # write_losses_test(save_path + '60_different_1.csv', hash_distance_all)
    # exit()










