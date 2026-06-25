import sklearn.decomposition
import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.utils.prune as prune
from sklearn.decomposition import PCA
import os
import model
import trainset
import matplotlib.pyplot as plt
import csv
import sklearn.svm as SVM
from sklearn.svm import SVR
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Flatten(nn.Module):
    def __init__(self):
        super(Flatten, self).__init__()

    def forward(self, input):
        size = 1
        for i in range(len(input.shape)):
            size *= input.shape[i]
        return input.view(size)


def display_shape(model, base_size):
    flatten = Flatten()
    i = 0
    j = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'weight' in name:
                param_view = flatten(param)
                if len(param.shape) == 4:
                    if i == 0:
                        param_conv_all = param_view
                    else:
                        param_conv_all = torch.cat([param_conv_all, param_view], dim=0)
                    i += 1
                elif len(param.shape) == 2:
                    if j == 0:
                        param_lin_all = param_view
                    else:
                        param_lin_all = torch.cat([param_lin_all, param_view], dim=0)
                    j += 1

    little_c = param_conv_all[base_size**2 * int(param_conv_all.shape[0] / base_size**2):-1]
    param_c = param_conv_all[:base_size**2 * int(param_conv_all.shape[0] / base_size**2)]

    little_l = param_lin_all[base_size**2 * int(param_lin_all.shape[0] / base_size**2):-1]
    param_l = param_lin_all[:base_size**2 * int(param_lin_all.shape[0] / base_size**2)]
    param_c = torch.reshape(param_c,
                            (int(param_c.shape[0] / base_size**2),
                             int(math.sqrt(base_size**2)),
                             int(math.sqrt(base_size**2)))).unsqueeze(0)
    param_l = torch.reshape(param_l,
                            (int(param_l.shape[0] / base_size**2),
                             int(math.sqrt(base_size**2)),
                             int(math.sqrt(base_size**2)))).unsqueeze(0)
    return param_c, param_l


def display_shape_x(param, base_size):
    flatten = Flatten()
    for j in range(len(list(param))):
        if j == 0:
            param_view = flatten(param[str(list(param)[j])])
            param_all = param_view
        else:
            param_view = flatten(param[str(list(param)[j])])
            param_all = torch.cat([param_all, param_view], dim=0)
    little = param_all[base_size**2 * int(param_all.shape[0] / base_size**2):-1]
    param_2 = param_all[:base_size**2 * int(param_all.shape[0] / base_size**2)]
    param_map = torch.reshape(param_2,
                              (int(param_2.shape[0] / base_size**2),
                               int(math.sqrt(base_size**2)),
                               int(math.sqrt(base_size**2)))).unsqueeze(0)
    return param_map, little


def mask_create(param, rate):
    L1_prune = prune.L1Unstructured(rate)
    default_mask = torch.ones(size=param.shape)
    mask_l = L1_prune.compute_mask(param, default_mask)
    # for j in range(len(list(param))):
    #     default_mask = torch.ones(size=param[str(list(param)[j])].shape)
    #     param_1 = param[str(list(param)[j])].to(device)
    #     mask = L1_prune.compute_mask(param_1, default_mask=default_mask).to(device)
    #     if j == 0:
    #         mask_all_L1 = mask
    #     else:
    #         mask_all_L1 = torch.cat([mask_all_L1, mask], dim=1)
    #
    # Ra_prune = prune.RandomUnstructured(rate)
    # for j in range(len(list(param))):
    #     default_mask = torch.ones(size=param[str(list(param)[j])].shape)
    #     param_1 = param[str(list(param)[j])].to(device)
    #     mask = Ra_prune.compute_mask(param_1, default_mask=default_mask).to(device)
    #     if j == 0:
    #         mask_all_Ra = mask
    #     else:
    #         mask_all_Ra = torch.cat([mask_all_Ra, mask], dim=1)
    # mask_all = torch.cat([mask_all_L1, mask_all_Ra], dim=0)
    return mask_l


def mean_create(param, device):
    device = 'cpu'
    flatten = Flatten()
    param = flatten(param)
    param_sort, _ = torch.sort(param)
    param_sort = param_sort.unsqueeze(0).unsqueeze(0)
    param_grad = torch.conv1d(input=param_sort, weight=torch.Tensor([-1, 1]).unsqueeze(0).unsqueeze(0).to(device), bias=None)
    _, arg_sort = torch.sort(param_grad)
    arg_sort, _ = torch.sort(arg_sort[0, 0, arg_sort.shape[2]-51:arg_sort.shape[2]])
    mean_hash_code = []
    for i in range(50):
        mean_hash_code.append(torch.mean(param_sort[0, 0, arg_sort[i]:arg_sort[i+1]]))
    return torch.Tensor(mean_hash_code)


def binary2decade(param):
    decade_map = 0
    for i in range(8):
        rate = (i+1)*0.12
        mask_all = mask_create(param, rate)
        # print(mask_all[0, 0, 0, :50])
        # exit()
        if i == 0:
            decade_map = mask_all*(2**i)
        else:
            decade_map += mask_all*(2**i)
    return decade_map


def clip_image(image):
    image = (image - torch.min(image)) / (torch.max(image) - torch.min(image))
    image *= 10
    return image


def feature_map_sum(model, data, device):
    j = 0
    for i in range(len(list(model))):
        if len(model[str(list(model)[i])].shape) == 4:
            conv = model[str(list(model)[i])].to(device)
            # print(conv.shape)
            data = torch.conv2d(input=data, weight=conv, padding=int((conv.shape[2]-1)/2))
            for k in range(data.shape[1]):
                if k == 0:
                    out = data[0, i].unsqueeze(0).clone()
                else:
                    out += data[0, i].unsqueeze(0).clone()
            if j == 0:
                out_all = out
            else:
                out_all = torch.cat([out_all, out-out_all[j-1]], dim=0)
            j += 1
    # print('out shape: ', out_all.shape)
    # exit()
    return out_all


def clip_image_n(image):
    image = (image - np.min(image)) / (np.max(image) - np.min(image))
    return image


def write_losses_test(file_name, losses):
    # for loss in losses:
    with open(file_name, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        row_to_write = ['{:.5f}'.format(loss) for loss in losses]
        writer.writerow(row_to_write)


def read_file(file_name):
    file_data = []
    with open(file_name, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            file_data.append(row)
    return file_data


def flatten_param(param, device):
    flatten = Flatten().to(device)
    j = 0
    # k = 0
    # conv_all = None
    # linear_all = None
    for i in range(len(list(param))):
        # print(len(param[str(list(param)[i])].shape))
        if len(param[str(list(param)[i])].shape) == 4:
            if j == 0:
                conv_view = flatten(param[str(list(param)[j])])
                conv_all = conv_view
            else:
                conv_view = flatten(param[str(list(param)[j])])
                conv_all = torch.cat([conv_all, conv_view], dim=0)
            j += 1
        # elif len(param[str(list(param)[i])].shape) == 2:
        #     if k == 0:
        #         linear_view = flatten(param[str(list(param)[j])])
        #         linear_all = linear_view
        #     else:
        #         linear_view = flatten(param[str(list(param)[j])])
        #         linear_all = torch.cat([linear_all, linear_view], dim=0)
        #     k += 1
    return conv_all


if __name__ == '__main__':
    # label_txt_all = []
    # for i in range(100):
    #     label_txt_all.append([i, i, i,
    #                           i, i, i])
    # np.savetxt('I:/model_hash_3/txt_data/model_label_test_1.txt', label_txt_all, fmt='%.0f')
    # txt = np.loadtxt('I:/model_hash_3/txt_data/model_label_test_1.txt')
    # print(txt)
    # exit()
    # --------------------------------------------------------------
    # code_all = np.loadtxt('I:/model_hash_3/txt_data/model_code_data_1.txt')
    # print(code_all.shape)
    # exit()
    # -----------------------SVM Test---------------------
    lr = LogisticRegression()
    # svm = SVM.SVC(kernel='rbf')
    models_path = 'I:/model_hash_3/txt_train_3/'
    train_list_proto = os.listdir(models_path)
    trainset_proto = list(map(lambda x: os.path.join(models_path, x), train_list_proto))
    for i in range(len(trainset_proto)-1):
        for j in range(len(trainset_proto)-i-1):
            a = j + i + 1
            data_1 = np.loadtxt(str(trainset_proto[i])).astype(np.float)
            data_2 = np.loadtxt(str(trainset_proto[a])).astype(np.float)
            train_data = []
            base_unit = 13
            for k in range(int(len(data_1)/base_unit)):
                train_data.append(data_1[k * base_unit:k * base_unit + 5])
            for k in range(int(len(data_2) / base_unit)):
                train_data.append(data_2[k * base_unit:k * base_unit + 5])
            train_data = np.array(train_data)
            train_data = train_data.reshape((train_data.shape[0] * train_data.shape[1], train_data.shape[2]))
            n = 2
            train_label = np.zeros(shape=(int(train_data.shape[0]), 1))
            for k in range(n):
                train_label[k * int(train_label.shape[0] / n):(k + 1) * int(train_label.shape[0] / n)] = \
                    train_label[k * int(train_label.shape[0] / n):(k + 1) * int(train_label.shape[0] / n)] + k
            # svm.fit(np.concatenate([train_data[:250], train_data[300:550]], axis=0),
            #         np.concatenate([train_label[:250], train_label[300:550]], axis=0))
            # svm_predict = svm.predict(np.concatenate([train_data[250:300], train_data[550:600]], axis=0))
            lr.fit(np.concatenate([train_data[:250], train_data[300:550]], axis=0),
                   np.concatenate([train_label[:250], train_label[300:550]], axis=0))
            lr_predict = lr.predict(np.concatenate([train_data[250:300], train_data[550:600]], axis=0))

            # sq_error = mean_squared_error(svm_predict,
            #                               np.concatenate([train_label[250:300], train_label[550:600]], axis=0))
            # ab_error = mean_absolute_error(svm_predict,
            #                                np.concatenate([train_label[250:300], train_label[550:600]], axis=0))
            sq_error = mean_squared_error(lr_predict,
                                          np.concatenate([train_label[250:300], train_label[550:600]], axis=0))
            ab_error = mean_absolute_error(lr_predict,
                                           np.concatenate([train_label[250:300], train_label[550:600]], axis=0))
            print(lr_predict)
            print('sq_error: ', sq_error, '\n', 'ab_error: ', ab_error)
    exit()
    # -----------------------SVM classifier-------------------------
    data_1 = np.loadtxt('I:/model_hash_3/txt_data/model_code_test_8_32_.txt').astype(np.float)
    # label_data_1 = np.loadtxt('I:/model_hash_3/txt_data/model_label_test_1.txt').astype(np.float)
    # label_data_1 = np.reshape(label_data_1, label_data_1.shape[0]*label_data_1.shape[1])

    data_2 = np.loadtxt('I:/model_hash_3/txt_data/model_code_test_6_32_.txt').astype(np.float)
    # label_data_2 = np.loadtxt('I:/model_hash_3/txt_data/model_label_test_1.txt').astype(np.float)
    # label_data_1 = np.reshape(label_data_1, label_data_1.shape[0]*label_data_1.shape[1])

    # data_3 = np.loadtxt('I:/model_hash_3/txt_data/model_code_test_4.txt').astype(np.float)
    # # label_data_2 = np.loadtxt('I:/model_hash_3/txt_data/model_label_test_1.txt').astype(np.float)
    # # label_data_1 = np.reshape(label_data_1, label_data_1.shape[0]*label_data_1.shape[1])
    #
    # data_4 = np.loadtxt('I:/model_hash_3/txt_data/model_code_test_6.txt').astype(np.float)
    # # label_data_2 = np.loadtxt('I:/model_hash_3/txt_data/model_label_test_1.txt').astype(np.float)
    # # label_data_1 = np.reshape(label_data_1, label_data_1.shape[0]*label_data_1.shape[1])

    train_data = []
    # train_label = []
    test_data = []
    # test_label = []
    base_unit = 13
    for i in range(int(len(data_1)/base_unit)):
        train_data.append(data_1[i*base_unit:i*base_unit+5])
        # train_label.append(label_data_1[i*6:i*6+5])
    for i in range(int(len(data_1)/base_unit)):
        test_data.append(data_1[i*base_unit])
        # test_label.append(label_data_1[i*6])

    for i in range(int(len(data_2)/base_unit)):
        train_data.append(data_2[i*base_unit:i*base_unit+5])
        # train_label.append(label_data_1[i*6:i*6+5])
    for i in range(int(len(data_2)/base_unit)):
        test_data.append(data_2[i*base_unit])
        # test_label.append(label_data_1[i*6])

    # for i in range(int(len(data_3)/base_unit)):
    #     train_data.append(data_3[i*base_unit:i*base_unit+5])
    #     # train_label.append(label_data_1[i*6:i*6+5])
    # for i in range(int(len(data_3)/base_unit)):
    #     test_data.append(data_3[i*base_unit])
    #     # test_label.append(label_data_1[i*6])
    #
    # for i in range(int(len(data_4)/base_unit)):
    #     train_data.append(data_4[i*base_unit:i*base_unit+5])
    #     # train_label.append(label_data_1[i*6:i*6+5])
    # for i in range(int(len(data_4)/base_unit)):
    #     test_data.append(data_4[i*base_unit])
    #     # test_label.append(label_data_1[i*6])

    train_data = np.array(train_data)
    train_data = train_data.reshape((train_data.shape[0]*train_data.shape[1], train_data.shape[2]))
    # train_label = np.array(train_label)
    # train_label = train_label.reshape((train_label.shape[0]*train_label.shape[1]))
    n = 2
    train_label = np.zeros(shape=(int(train_data.shape[0]), 1))
    for i in range(n):
        train_label[i*int(train_label.shape[0]/n):(i+1)*int(train_label.shape[0]/n)] = \
            train_label[i*int(train_label.shape[0]/n):(i+1)*int(train_label.shape[0]/n)] + i

    test_data = np.array(test_data)
    # test_label = np.array(test_label)
    # test_label = test_label.reshape((test_label.shape[0]))
    n = 2
    test_label = np.zeros(shape=(int(test_data.shape[0]), 1))
    for i in range(n):
        test_label[i*int(test_label.shape[0]/n):(i+1)*int(test_label.shape[0]/n)] = \
            test_label[i*int(test_label.shape[0]/n):(i+1)*int(test_label.shape[0]/n)] + i

    print(train_data.shape, ', ', train_label.shape)
    print(test_data.shape, ', ', test_label.shape)
    # print(train_data[0], ', ', train_data[int(train_data.shape[0]/2)])
    # print(train_label)
    # print(test_label)
    # exit()
    # print(train_label)
    # print(test_label)
    # print(label_data)
    # exit()
    # linear_svr = SVR(kernel='linear')
    # linear_svr.fit(train_data, train_label)
    # linear_predict = linear_svr.predict(test_data)

    # train_data[600:850], train_data[900:1150]
    # train_data[850:900], train_data[1150:1200]
    svm = SVM.SVC(kernel='rbf')
    for i in range(n):
        svm.fit(np.concatenate([train_data[:250], train_data[300:550]], axis=0),
                np.concatenate([train_label[:250], train_label[300:550]], axis=0))
    # svm_predict = svm.predict(test_data)
    svm_predict = svm.predict(np.concatenate([train_data[250:300], train_data[550:600]], axis=0))
    #
    # sq_error = mean_squared_error(linear_predict, test_label)
    # ab_error = mean_absolute_error(linear_predict, test_label)
    # print(np.array(linear_predict).astype(np.int))
    # sq_error = mean_squared_error(svm_predict, test_label)
    # ab_error = mean_absolute_error(svm_predict, test_label)
    sq_error = mean_squared_error(svm_predict, np.concatenate([train_label[250:300], train_label[550:600]], axis=0))
    ab_error = mean_absolute_error(svm_predict, np.concatenate([train_label[250:300], train_label[550:600]], axis=0))
    print(svm_predict)
    print('sq_error: ', sq_error, '\n', 'ab_error: ', ab_error)
    exit()
    # --------------------txt data create and save------------------
    # # train_list_proto = os.listdir('E:/models/model_data_x/')
    # # trainset_proto = list(map(lambda x: os.path.join('E:/models/model_data_x/', x), train_list_proto))
    # # trainset_len_proto = len(trainset_proto)
    # # conv_mean_code_all = []
    # # linear_mean_code_all = []
    # # conv_param = flatten_param(torch.load('E:/models/model_data_x/vgg16_1.pkl'), device).to(device)
    # # conv_mean_code = mean_create(conv_param, device).cpu().detach().numpy()
    # # conv_mean_code_all.append(conv_mean_code)
    # # conv_param = flatten_param(torch.load('E:/models/model_data_x/vgg11_1.pkl'), device).to(device)
    # # conv_mean_code = mean_create(conv_param, device).cpu().detach().numpy()
    # # conv_mean_code_all.append(conv_mean_code)
    # # conv_mean_code_all = np.array(conv_mean_code_all)
    # # print(conv_mean_code_all.shape)
    # # exit()
    # device = 'cuda'
    # mse_loss = nn.MSELoss()
    # train_list_proto = os.listdir('I:/model_hash_3/models_test/')
    # trainset_proto = list(map(lambda x: os.path.join('I:/model_hash_3/models_test/', x), train_list_proto))
    # for i in range(len(trainset_proto)):
    #     print(trainset_proto[i])
    # exit()
    # txt_data_all = []
    # for i in range(len(trainset_proto)):
    #     # for i in range(0):
    #     param_1, _ = display_shape_x(torch.load(str(trainset_proto[i])).state_dict(), base_size=252)
    #     feature_code = model.feature_code_create(param_1.to(device), device)
    #     print('feature code shape: ', feature_code.shape)
    #     pca = PCA(n_components=2)
    #     newX = pca.fit_transform(feature_code.cpu().detach().numpy())
    #     PCA_score = pca.explained_variance_ratio_
    #     print('PCA score: ', PCA_score)
    #     if PCA_score[0] > PCA_score[1]:
    #         txt_data = newX[:, 0]
    #         # txt_data_all.append(txt_data)
    #     else:
    #         txt_data = newX[:, 1]
    #         # txt_data_all.append(txt_data)
    #     print(str(trainset_proto[i]), ' is ok!')
    #     np.savetxt('I:/model_hash_3/txt_data/model_code_data_2.txt', txt_data)
    # # conv_mean_code_all = np.loadtxt('D:/ML_Project/test/model_hash_3/txt_data/model_code_data_1.txt')
    # # print(conv_mean_code_all.shape)
    # ----------------------------------
    # path = 'D:/ML_Data/data/data_little/'
    # test_model = torch.load('E:/models/model_data_x/vgg11_1.pkl')
    # out_layer = nn.Linear(in_features=1000, out_features=10)
    # test_model = torch.load('E:/models/old/model_data/vgg11.pkl')
    # data = torch.Tensor(trainset.trainset_all(path, size=128, number=1)).to(device)
    # out_feature = test_model(data)
    # out = out_layer(out_feature)
    # print('model content: ', test_model)
    # print('model out shape: ', out)
    # # exit()
    # out = feature_map_sum(test_model.state_dict(), data, device)
    # print('out shape: ', out.shape)
    # plt.figure(1)
    # for i in range(out.shape[0]):
    #     plt.subplot(2, int(out.shape[0]/2), i+1)
    #     plt.imshow(clip_image_n(out[i].cpu().detach().numpy()))
    #     plt.title('out image: ' + str(i+1))
    # test_model = torch.load('E:/models/old/model_data/vgg16.pkl')
    # out = feature_map_sum(test_model.state_dict(), data, device)
    # print('out shape: ', out.shape)
    # plt.figure(2)
    # for i in range(out.shape[0]):
    #     plt.subplot(2, 7, i+1)
    #     plt.imshow(clip_image_n(out[i].cpu().detach().numpy()))
    #     plt.title('out image: ' + str(i+1))
    # plt.show()
    # exit()
    # print(list(test_model))
    # test_conv_0 = test_model[str(list(test_model)[0])].to(device)
    # print('len: ', len(test_model[str(list(test_model)[10])].shape))
    # exit()
    # print('test convolution 0 shape: ', test_conv_0.shape)
    # data = torch.Tensor(trainset.trainset_all(path, size=128, number=1)).to(device)
    # print('test data shape: ', data.shape)
    # out = torch.conv2d(input=data, weight=test_conv_0)
    # print('test out data shape: ', out.shape)
    # plt.figure(1)
    # for i in range(3):
    #     plt.subplot(1, 3, i+1)
    #     plt.imshow(np.transpose(data[0, i].cpu().detach().numpy(), (1, 0)))
    #     plt.title('original image channel ' + str(i+1))
    # plt.figure(2)
    # for i in range(64):
    #     plt.subplot(8, 8, i+1)
    #     plt.imshow(np.transpose(out[0, i].cpu().detach().numpy(), (1, 0)))
    #     plt.title('after convolution image channel ' + str(i+1))
    #     if i == 0:
    #         map_sum = np.transpose(out[0, i].cpu().detach().numpy(), (1, 0))
    #     else:
    #         map_sum += np.transpose(out[0, i].cpu().detach().numpy(), (1, 0))
    # print('map sum 0 shape: ', map_sum.shape)
    # plt.figure(3)
    # plt.imshow(clip_image_n(map_sum))
    # plt.title('sum map 0')
    #
    # test_conv_1 = test_model[str(list(test_model)[2])].to(device)
    # print('test convolution 1 shape: ', test_conv_1.shape)
    # # data_1 = data[0, 0].unsqueeze(0).repeat(64, 1, 1).unsqueeze(0)
    # # print(data_1.shape)
    # out_1 = torch.conv2d(input=out, weight=test_conv_1)
    # # plt.figure(4)
    # # plt.imshow(np.transpose(data[0, 0].cpu().detach().numpy(), (1, 0)))
    # plt.figure(4)
    # for i in range(192):
    #     if i == 0:
    #         map_sum_1 = np.transpose(out_1[0, i].cpu().detach().numpy(), (1, 0))
    #     else:
    #         map_sum_1 += np.transpose(out_1[0, i].cpu().detach().numpy(), (1, 0))
    # print('map sum 1 shape: ', map_sum_1.shape)
    # plt.imshow(clip_image_n(map_sum_1))
    # plt.title('sum map 1')
    # plt.show()
    # exit()

    # ---------------------------------------------
    # param_c, param_l = display_shape(test_model, base_size=256)
    # # print(param_c.shape, ', ', param_l.shape)
    # # exit()
    # param_c = binary2decade(param_c.to(device))
    # # print(param_c[0, 0, 0, :50])
    # # exit()
    # # map_c = np.transpose(param_c[0, 3:6].cpu().detach().numpy(), (1, 2, 0))
    # # param_l = binary2decade(param_l.to(device))
    # # map_l = np.transpose(param_l[0, 3:6].cpu().detach().numpy(), (1, 2, 0))
    # # print(map_c.shape, ', ', map_l.shape)
    # plt.figure(1)
    # # plt.subplot(251)
    # img_1 = np.transpose(param_c[0, 0:3].cpu().detach().numpy(), (1, 2, 0))[:, :, 0].astype(np.float)
    # print(img_1.shape)
    # img_1_dct = cv2.dct(img_1)
    # img_1_dct_log = np.log(abs(img_1_dct))
    # print(img_1_dct_log[:10, :10])
    # img_1_idct = cv2.idct(img_1_dct)
    # plt.subplot(131)
    # plt.imshow(img_1)
    # plt.title('original map')
    # plt.subplot(132)
    # plt.imshow(img_1_dct_log)
    # plt.title('dct map')
    # plt.subplot(133)
    # plt.imshow(img_1_idct)
    # plt.title('idct map')
    #
    # plt.figure(2)
    # img_2 = np.transpose(param_c[0, 3:6].cpu().detach().numpy(), (1, 2, 0))[:, :, 0].astype(np.float)
    # print(img_2.shape)
    # img_2_dct = cv2.dct(img_2)
    # img_2_dct_log = np.log(abs(img_2_dct))
    # print(img_2_dct_log[:10, :10])
    # img_2_idct = cv2.idct(img_2_dct)
    # plt.subplot(131)
    # plt.imshow(img_2)
    # plt.title('original map')
    # plt.subplot(132)
    # plt.imshow(img_2_dct_log)
    # plt.title('dct map')
    # plt.subplot(133)
    # plt.imshow(img_2_idct)
    # plt.title('idct map')
    # plt.show()
    # exit()
    # plt.subplot(256)
    # plt.imshow(np.transpose(param_l[0, 0:3].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(252)
    # plt.imshow(np.transpose(param_c[0, 3:6].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(257)
    # plt.imshow(np.transpose(param_l[0, 3:6].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(253)
    # plt.imshow(np.transpose(param_c[0, 6:9].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(258)
    # plt.imshow(np.transpose(param_l[0, 6:9].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(254)
    # plt.imshow(np.transpose(param_c[0, 9:12].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(259)
    # plt.imshow(np.transpose(param_l[0, 9:12].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(2, 5, 5)
    # plt.imshow(np.transpose(param_c[0, 12:15].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(2, 5, 10)
    # plt.imshow(np.transpose(param_l[0, 12:15].cpu().detach().numpy(), (1, 2, 0))/255)

    # -------------------------------------------
    # test_model = torch.load('D:/ML_Data/data/model_data/densenet121.pkl').to(device)
    # param_c, param_l = display_shape(test_model, base_size=256)
    # print(param_c.shape, ', ', param_l.shape)
    # # exit()
    # param_c = binary2decade(param_c.to(device))
    # print(param_c[0, 0, 0, :50])
    # # exit()
    # map_c = np.transpose(param_c[0, 3:6].cpu().detach().numpy(), (1, 2, 0))
    # param_l = binary2decade(param_l.to(device))
    # map_l = np.transpose(param_l[0, 3:6].cpu().detach().numpy(), (1, 2, 0))
    # print(map_c.shape, ', ', map_l.shape)
    # plt.figure(2)
    # plt.subplot(251)
    # plt.imshow(np.transpose(param_c[0, 0:3].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(256)
    # plt.imshow(np.transpose(param_l[0, 0:3].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(252)
    # plt.imshow(np.transpose(param_c[0, 3:6].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(257)
    # plt.imshow(np.transpose(param_l[0, 3:6].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(253)
    # plt.imshow(np.transpose(param_c[0, 6:9].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(258)
    # plt.imshow(np.transpose(param_l[0, 6:9].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(254)
    # plt.imshow(np.transpose(param_c[0, 9:12].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(259)
    # plt.imshow(np.transpose(param_l[0, 9:12].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(2, 5, 5)
    # plt.imshow(np.transpose(param_c[0, 12:15].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.subplot(2, 5, 10)
    # plt.imshow(np.transpose(param_l[0, 12:15].cpu().detach().numpy(), (1, 2, 0))/255)
    # plt.show()
    # exit()
    # -----------------------------------------------
    pass



