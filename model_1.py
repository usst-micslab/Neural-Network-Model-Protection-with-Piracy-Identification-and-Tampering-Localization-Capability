import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch import nn, einsum
import torch.optim as optim
import math
import model
import numpy as np
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torchvision import models
from math import pi
from model import VggTrain
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
device = "cuda:1"


class Dense(nn.Module):
    def __init__(self, in_features, out_features, activation='gelu', kernel_initializer='he_normal'):
        super(Dense, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        self.kernel_initializer = kernel_initializer

        self.linear = nn.Linear(in_features, out_features)
        # initialization
        if kernel_initializer == 'he_normal':
            nn.init.kaiming_normal_(self.linear.weight)
        if self.activation == 'gelu':
            self.act = nn.GELU()
        elif self.activation == 'selu':
            self.act = nn.SELU()
        elif self.activation == 'relu':
            self.act = nn.ReLU()

    def forward(self, inputs_l):
        outputs = self.linear(inputs_l)
        if self.activation is not None:
            outputs = self.act(outputs)
        else:
            raise NotImplementedError

        return outputs


class Conv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, activation='gelu', bn='BN', strides=1, padding=1, dilation=1, init='no'):
        super(Conv2D, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.activation = activation
        self.bn = bn
        self.strides = strides
        self.padding = padding

        # self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, strides, int((kernel_size-1)/2), dilation=dilation)
        self.conv = nn.Conv2d(in_channels, out_channels, self.kernel_size, self.strides, self.padding, dilation=dilation)
        self.BN = nn.BatchNorm2d(out_channels)
        # default: using he_normal as the kernel initializer
        if init == 'yes':
            # nn.init.kaiming_normal_(self.conv.weight)
            self.conv.weight.data = torch.FloatTensor(np.random.normal(loc=0, scale=1, size=self.conv.weight.shape)).to(device)
        else:
            nn.init.kaiming_normal_(self.conv.weight)

        if self.activation == 'gelu':
            self.act = nn.GELU()
        elif self.activation == 'selu':
            self.act = nn.SELU()
        elif self.activation == 'relu':
            self.act = nn.ReLU()
        elif self.activation == 'sigmoid':
            self.act = nn.Sigmoid()

    def forward(self, inputs_c):
        outputs = self.conv(inputs_c)
        if self.bn == 'BN':
            outputs = self.BN(outputs)
        if self.activation is not None:
            outputs = self.act(outputs)
        else:
            raise NotImplementedError
        return outputs


class Conv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, activation='gelu', bn='BN', strides=1, padding=1, dilation=1):
        super(Conv1D, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.activation = activation
        self.bn = bn
        self.strides = strides
        self.padding = padding

        # self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, strides, int((kernel_size-1)/2), dilation=dilation)
        self.conv = nn.Conv1d(in_channels, out_channels, self.kernel_size, self.strides, self.padding, dilation=dilation, bias=None)
        self.BN = nn.BatchNorm1d(out_channels)
        # default: using he_normal as the kernel initializer
        # nn.init.kaiming_normal_(self.conv.weight)

        if self.activation == 'gelu':
            self.act = nn.GELU()
        elif self.activation == 'selu':
            self.act = nn.SELU()
        elif self.activation == 'relu':
            self.act = nn.ReLU()

    def forward(self, inputs):
        outputs = self.conv(inputs)
        if self.bn == 'BN':
            outputs = self.BN(outputs)
        if self.activation is not None:
            outputs = self.act(outputs)
        else:
            raise NotImplementedError
        return outputs


class Con2DDense(nn.Module):
    def __init__(self, in_channels, out_channels, numbers, activation='relu', bn='BN', stride=1):
        super(Con2DDense, self).__init__()
        self.numbers = numbers
        layers = []
        for i in range(self.numbers):
            layers.append(Conv2D(in_channels=in_channels,
                                 out_channels=out_channels,
                                 kernel_size=3,
                                 activation=activation,
                                 bn=bn,
                                 strides=stride,
                                 padding=i+1,
                                 dilation=i+1))
        self.layer = nn.Sequential(*layers)

    def forward(self, inputs_cc):
        for i in range(self.numbers):
            if i == 0:
                out = create_new_fast_conv_1(layer_old=self.layer[i], in_put=inputs_cc)
            else:
                out = torch.cat([out, create_new_fast_conv_1(layer_old=self.layer[i], in_put=inputs_cc)], dim=1)
        return out


class Flatten(nn.Module):
    def __init__(self):
        super(Flatten, self).__init__()

    def forward(self, in_put):
        return in_put.view(in_put.size(0), -1)


class Extreme(nn.Module):
    def __init__(self):
        super(Extreme, self).__init__()
        self.max_pool2d = nn.MaxPool2d(kernel_size=(4, 4), stride=(4, 4), padding=0)
        self.up_sample_9 = nn.UpsamplingNearest2d(scale_factor=(4, 4))

    def forward(self, param_matrix):
        if param_matrix.shape[2] % 4 != 0:
            param_matrix = torch.cat([param_matrix, torch.ones(size=(param_matrix.shape[0],
                                                                     param_matrix.shape[1],
                                                                     (int(param_matrix.shape[2]/4+1)*4-param_matrix.shape[2]),
                                                                     param_matrix.shape[3])).to(device)], dim=2)
        if param_matrix.shape[3] % 4 != 0:
            param_matrix = torch.cat([param_matrix, torch.ones(size=(param_matrix.shape[0],
                                                                     param_matrix.shape[1],
                                                                     param_matrix.shape[2],
                                                                     (int(param_matrix.shape[3]/4+1)*4-param_matrix.shape[3]))).to(device)], dim=3)
        if param_matrix.shape[2] < 32 or param_matrix.shape[3] < 32:
            x = ((param_matrix - torch.min(param_matrix))/(torch.max(param_matrix) - torch.min(param_matrix)))*9 + 1
            x = torch.log10(input=x)*10
            return x
        # abs_param_matrix = torch.abs(param_matrix)
        max_matrix = self.max_pool2d(param_matrix)
        max_matrix = self.up_sample_9(max_matrix)
        min_matrix = -self.max_pool2d(-param_matrix)
        min_matrix = self.up_sample_9(min_matrix)
        # exit()
        x = (param_matrix-min_matrix)/(max_matrix-min_matrix+1e-2)*9 + 1
        x = (torch.log10(input=x)*10)[:, :200]
        # probability = torch.sigmoid((abs_param_matrix - torch.min(abs_param_matrix)) / (torch.max(abs_param_matrix) - torch.min(abs_param_matrix)))
        # x = torch.exp(x)*torch.sign(param_matrix)
        # x = torch.sign(x)*torch.abs(x)**0.6
        # x = (x-torch.min(x))/(torch.max(x)-torch.min(x))
        # print('x: ', x[:, :1, :10, :10])
        # probability = torch.sigmoid((abs_param_matrix-min_param_matrix)/(max_param_matrix-min_param_matrix))
        # x = x * probability

        return x.to(device)


class Part1(nn.Module):
    def __init__(self):
        super(Part1, self).__init__()
        self.hidden1_1 = nn.Sequential(nn.MaxPool2d((2, 2)),
                                       Conv2D(in_channels=32, out_channels=32, kernel_size=3, strides=1, bn=None),
                                       Conv2D(in_channels=32, out_channels=32, kernel_size=3, strides=1, bn=None),
                                       Conv2D(in_channels=32, out_channels=32, kernel_size=3, strides=1, bn=None),
                                       Conv2D(in_channels=32, out_channels=32, kernel_size=3, strides=1, bn=None),
                                       Conv2D(in_channels=32, out_channels=32, kernel_size=3, strides=1, bn=None),
                                       Conv2D(in_channels=32, out_channels=32, kernel_size=3, strides=1, bn=None),
                                       Conv2D(in_channels=32, out_channels=32, kernel_size=3, strides=1, bn=None))
        self.hidden1_ = nn.Sequential(
                                      nn.AdaptiveMaxPool2d((16, 16)),
                                      Flatten())
        self.hidden1 = nn.Sequential(
                                     Dense(in_features=16 * 16 * 32, out_features=2048),
                                     Dense(in_features=2048, out_features=50)
                                     )

    def forward(self, x_p1):
        x_p1 = self.hidden1_1(x_p1)
        # print(x.shape)
        x_p1 = self.hidden1_(x_p1).unsqueeze(1)
        out = self.hidden1(x_p1)
        return out


class Part2(nn.Module):
    def __init__(self):
        super(Part2, self).__init__()
        self.hidden1_1 = nn.Sequential(nn.MaxPool2d((2, 2)),
                                       Conv2D(in_channels=32, out_channels=32, kernel_size=3, strides=1, bn=None),
                                       Conv2D(in_channels=32, out_channels=32, kernel_size=3, strides=1, bn=None),
                                       # nn.AvgPool2d((2, 2)),
                                       Con2DDense(in_channels=32, out_channels=32, numbers=4, stride=1, bn=None),
                                       Con2DDense(in_channels=32 * 4, out_channels=32, numbers=4, stride=1, bn=None),
                                       Con2DDense(in_channels=32 * 4, out_channels=32, numbers=4, stride=1, bn=None),
                                       Con2DDense(in_channels=32 * 4, out_channels=32, numbers=4, stride=1, bn=None),
                                       Conv2D(in_channels=32 * 4, out_channels=32, kernel_size=3, strides=1, bn=None))
        self.hidden1_ = nn.Sequential(
                                      nn.AdaptiveMaxPool2d((16, 16)),
                                      Flatten())
        self.hidden1 = nn.Sequential(
                                     Dense(in_features=16 * 16 * 32, out_features=2048),
                                     Dense(in_features=2048, out_features=50)
                                     )

    def forward(self, x_p1):
        x_p1 = self.hidden1_1(x_p1)
        # print(x.shape)
        x_p1 = self.hidden1_(x_p1).unsqueeze(1)
        out = self.hidden1(x_p1)
        return out


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.hidden3_1 = Conv1D(in_channels=1, out_channels=50, kernel_size=50, strides=50, padding=0, bn=None)
        # self.hidden3_2 = Dense(in_features=200, out_features=50)
        self.hidden3 = nn.Sequential(
                                     Dense(in_features=200, out_features=128),
                                     Dense(in_features=128, out_features=128),
                                     Dense(in_features=128, out_features=100)
                                     )

    def forward(self, x_o):
        x_o = self.hidden3_1(x_o)
        x_o = torch.sum(x_o, dim=1).unsqueeze(0)
        out = self.hidden3(x_o)
        return out, x_o


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.hidden_1 = nn.Sequential(
                                      Dense(in_features=100, out_features=128),
                                      Dense(in_features=128, out_features=128),
                                      Dense(in_features=128, out_features=200),
                                     )

    def forward(self, x_1):
        decode_1 = self.hidden_1(x_1)
        return decode_1


class PartModel(nn.Module):
    def __init__(self):
        super(PartModel, self).__init__()
        self.extreme = Extreme()
        self.preprocess_1 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)
        self.preprocess_2 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)

        self.part1 = Part1()
        self.part2 = Part2()
        self.dense = nn.Sequential(Dense(in_features=100, out_features=50))

    def forward(self, model_param, mode):
        if mode == 0:
            parameter_matrix_c, parameter_matrix_l = param_reshape_2(model_param.state_dict(), base_size=128)
            # parameter_matrix_c, parameter_matrix_l = param_reshape_2(model_param, base_size=128)
            param_c_ = self.extreme(parameter_matrix_c)
            param_l_ = self.extreme(parameter_matrix_l)
            param_c_ = torch.where(torch.isnan(param_c_), torch.full_like(param_c_, 0), param_c_)
            param_l_ = torch.where(torch.isnan(param_l_), torch.full_like(param_l_, 0), param_l_)
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param_c_)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param_l_)
            out_1 = self.part1(param_all_pro_c)
            out_2 = self.part2(param_all_pro_l)
            x_ = torch.cat([out_1*0.5, out_2*0.5], dim=2)
            out = normalize_1(self.dense(x_))*10
        # ----------- using for tampering --------------
        elif mode == 1:
            param_c_ = self.extreme(model_param)
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param_c_)
            out_1 = normalize_2(self.part1(param_all_pro_c))
            out = torch.sum(out_1, dim=2)
            # x_ = torch.sum(normalize_2(self.dense(out_1)), dim=2)
            # out = normalize_1(self.dense(x_))*10
        else:
            param_l_ = self.extreme(model_param)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param_l_)
            out_2 = normalize_2(self.part2(param_all_pro_l))
            out = torch.sum(out_2, dim=2)
            # x_ = torch.sum(normalize_2(self.dense(out_2)), dim=2)
            # out = normalize_1(self.dense(x_))*10
        return out


class PartModelSingle1(nn.Module):
    def __init__(self):
        super(PartModelSingle1, self).__init__()
        self.extreme = Extreme()
        self.preprocess_1 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)

        self.part1 = Part1()

    def forward(self, model_param, mode):
        parameter_matrix_c, parameter_matrix_l = param_reshape_2(model_param.state_dict(), base_size=128)
        param_c_ = self.extreme(parameter_matrix_c)
        param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param_c_)
        out_1 = self.part1(param_all_pro_c)
        out = normalize_1(out_1)*10
        return out


class PartModelSingle2(nn.Module):
    def __init__(self):
        super(PartModelSingle2, self).__init__()
        self.extreme = Extreme()
        self.preprocess_2 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)

        self.part2 = Part2()

    def forward(self, model_param, mode):
        parameter_matrix_c, parameter_matrix_l = param_reshape_2(model_param.state_dict(), base_size=128)
        param_l_ = self.extreme(parameter_matrix_l)
        param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param_l_)
        out_2 = self.part2(param_all_pro_l)
        out = normalize_1(out_2)*10
        return out


class PartModel30(nn.Module):
    def __init__(self):
        super(PartModel30, self).__init__()
        self.extreme = Extreme()
        self.preprocess_1 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)
        self.preprocess_2 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)

        self.part1 = Part1()
        self.part2 = Part2()
        self.dense = nn.Sequential(Dense(in_features=100, out_features=30))

    def forward(self, model_param, mode):
        if mode == 0:
            parameter_matrix_c, parameter_matrix_l = param_reshape_2(model_param.state_dict(), base_size=128)
            param_c_ = self.extreme(parameter_matrix_c)
            param_l_ = self.extreme(parameter_matrix_l)
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param_c_)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param_l_)
            out_1 = self.part1(param_all_pro_c)
            out_2 = self.part2(param_all_pro_l)
            x_ = torch.cat([out_1*0.5, out_2*0.5], dim=2)
            out = normalize_1(self.dense(x_))*10
        # ----------- using for tampering --------------
        elif mode == 1:
            param_c_ = self.extreme(model_param)
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param_c_)
            out_1 = normalize_2(self.part1(param_all_pro_c))
            out = torch.sum(out_1, dim=2)
            # x_ = torch.sum(normalize_2(self.dense(out_1)), dim=2)
            # out = normalize_1(self.dense(x_))*10
        else:
            param_l_ = self.extreme(model_param)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param_l_)
            out_2 = normalize_2(self.part2(param_all_pro_l))
            out = torch.sum(out_2, dim=2)
            # x_ = torch.sum(normalize_2(self.dense(out_2)), dim=2)
            # out = normalize_1(self.dense(x_))*10
        return out


class PartModel40(nn.Module):
    def __init__(self):
        super(PartModel40, self).__init__()
        self.extreme = Extreme()
        self.preprocess_1 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)
        self.preprocess_2 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)

        self.part1 = Part1()
        self.part2 = Part2()
        self.dense = nn.Sequential(Dense(in_features=100, out_features=40))

    def forward(self, model_param, mode):
        if mode == 0:
            parameter_matrix_c, parameter_matrix_l = param_reshape_2(model_param.state_dict(), base_size=128)
            param_c_ = self.extreme(parameter_matrix_c)
            param_l_ = self.extreme(parameter_matrix_l)
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param_c_)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param_l_)
            out_1 = self.part1(param_all_pro_c)
            out_2 = self.part2(param_all_pro_l)
            x_ = torch.cat([out_1*0.5, out_2*0.5], dim=2)
            out = normalize_1(self.dense(x_))*10
        # ----------- using for tampering --------------
        elif mode == 1:
            param_c_ = self.extreme(model_param)
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param_c_)
            out_1 = normalize_2(self.part1(param_all_pro_c))
            out = torch.sum(out_1, dim=2)
            # x_ = torch.sum(normalize_2(self.dense(out_1)), dim=2)
            # out = normalize_1(self.dense(x_))*10
        else:
            param_l_ = self.extreme(model_param)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param_l_)
            out_2 = normalize_2(self.part2(param_all_pro_l))
            out = torch.sum(out_2, dim=2)
            # x_ = torch.sum(normalize_2(self.dense(out_2)), dim=2)
            # out = normalize_1(self.dense(x_))*10
        return out


class PartModel60(nn.Module):
    def __init__(self):
        super(PartModel60, self).__init__()
        self.extreme = Extreme()
        self.preprocess_1 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)
        self.preprocess_2 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)

        self.part1 = Part1()
        self.part2 = Part2()
        self.dense = nn.Sequential(Dense(in_features=100, out_features=60))

    def forward(self, model_param, mode):
        if mode == 0:
            parameter_matrix_c, parameter_matrix_l = param_reshape_2(model_param.state_dict(), base_size=128)
            param_c_ = self.extreme(parameter_matrix_c)
            param_l_ = self.extreme(parameter_matrix_l)
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param_c_)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param_l_)
            out_1 = self.part1(param_all_pro_c)
            out_2 = self.part2(param_all_pro_l)
            x_ = torch.cat([out_1*0.5, out_2*0.5], dim=2)
            out = normalize_1(self.dense(x_))*10
        # ----------- using for tampering --------------
        elif mode == 1:
            param_c_ = self.extreme(model_param)
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param_c_)
            out_1 = normalize_2(self.part1(param_all_pro_c))
            out = torch.sum(out_1, dim=2)
            # x_ = torch.sum(normalize_2(self.dense(out_1)), dim=2)
            # out = normalize_1(self.dense(x_))*10
        else:
            param_l_ = self.extreme(model_param)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param_l_)
            out_2 = normalize_2(self.part2(param_all_pro_l))
            out = torch.sum(out_2, dim=2)
            # x_ = torch.sum(normalize_2(self.dense(out_2)), dim=2)
            # out = normalize_1(self.dense(x_))*10
        return out

class PartModel2(nn.Module):
    def __init__(self):
        super(PartModel2, self).__init__()
        self.extreme = Extreme()
        self.preprocess_1 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)
        self.preprocess_2 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)

        self.part1 = Part1()
        self.part2 = Part2()
        self.dense = nn.Sequential(Dense(in_features=100, out_features=50))

    def forward(self, param, mode):
        # param_ = self.extreme(param)
        if mode == 0:
            # ------------ conv_param ---------------
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2,
                                                     in_put=torch.ones(size=param.shape).to(device))
            out_1 = self.part1(param_all_pro_c)
            out_2 = self.part2(param_all_pro_l)
            x_ = torch.cat([out_1, out_2], dim=2)
            out = torch.sum(normalize_2(self.dense(x_)), dim=2)
        else:
            # ------------ linear_param ---------------
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1,
                                                     in_put=torch.ones(size=param.shape).to(device))
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param)
            out_1 = self.part1(param_all_pro_c)
            out_2 = self.part2(param_all_pro_l)
            x_ = torch.cat([out_1, out_2], dim=2)
            out = torch.sum(normalize_2(self.dense(x_)), dim=2)
        return out


class PartModel3(nn.Module):
    def __init__(self):
        super(PartModel3, self).__init__()
        self.extreme = Extreme()
        self.preprocess_1 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)
        self.preprocess_2 = Conv2D(in_channels=200, out_channels=32, kernel_size=3, strides=1, padding=1)

        self.part1 = Part1()
        self.part2 = Part2()
        self.dense = nn.Sequential(Dense(in_features=100, out_features=50))

    def forward(self, param, mode):
        # param_ = self.extreme(param)
        if mode == 0:
            # ------------ conv_param ---------------
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1, in_put=param)
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2,
                                                     in_put=torch.ones(size=param.shape).to(device))
            out_1 = self.part1(param_all_pro_c)
            out_2 = self.part2(param_all_pro_l)
            x_ = torch.cat([out_1, out_2], dim=2)
            out = torch.sum(normalize_2(self.dense(x_)), dim=2)
        else:
            # ------------ linear_param ---------------
            param_all_pro_c = create_new_fast_conv_1(layer_old=self.preprocess_1,
                                                     in_put=torch.ones(size=param.shape).to(device))
            param_all_pro_l = create_new_fast_conv_1(layer_old=self.preprocess_2, in_put=param)
            out_1 = self.part1(param_all_pro_c)
            out_2 = self.part2(param_all_pro_l)
            x_ = torch.cat([out_1, out_2], dim=2)
            out = torch.sum(normalize_2(self.dense(x_)), dim=2)
        return out


class EDModel(nn.Module):
    def __init__(self):
        super(EDModel, self).__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, inputs_1, inputs_2):
        code_1, x_o_1 = self.encoder(inputs_1)
        code_2, x_o_2 = self.encoder(inputs_2)
        decode_1 = self.decoder(code_1)
        decode_2 = self.decoder(code_2)
        check_code = torch.sigmoid(torch.abs(decode_1-decode_2)*10-5)

        return code_1, code_2, check_code, x_o_1, x_o_2, decode_1, decode_2


# class TamperRate(nn.Module):
#     def __init__(self):
#         super(TamperRate, self).__init__()
#         self.hidden = nn.Sequential(Dense(in_features=50, out_features=512),
#                                     Dense(in_features=512, out_features=1))
#
#     def forward(self, code_1):
#         # out = torch.sigmoid(self.hidden(torch.cat([code_1, code_2], dim=1))*4)
#         out = torch.sigmoid(self.hidden(code_1)*4-1.5)
#
#         return out


def param_reshape_2(param, base_size):
    c = 0
    d = 0
    ad_conv = nn.AdaptiveAvgPool1d(output_size=base_size*base_size).to(device)
    for j in range(len(list(param))):
        if 'BN' not in str(list(param)[j]) and 'down' not in str(list(param)[j]):
            if len(param[str(list(param)[j])].shape) == 4 or len(param[str(list(param)[j])].shape) == 3:
                param_view = l1_prune(param[str(list(param)[j])].float().to(device), 0.8, device)
                param_view = ad_conv(param_view)
                param_c = torch.reshape(param_view, shape=(1, 1, base_size, base_size))
                if c == 0:
                    param_c_map = param_c
                else:
                    param_c_map = torch.cat([param_c_map, param_c], dim=1)
                c += 1
            if len(param[str(list(param)[j])].shape) == 2:
                param_view = l1_prune(param[str(list(param)[j])].float().to(device), 0.8, device)
                param_view = ad_conv(param_view)
                param_l = torch.reshape(param_view, shape=(1, 1, base_size, base_size))
                if d == 0:
                    param_d_map = param_l
                else:
                    param_d_map = torch.cat([param_d_map, param_l], dim=1)
                d += 1
    if c != 0 and d != 0:
        # param_map = torch.cat([param_c_map.to(device), param_d_map.to(device)], dim=1)
        pass
    elif c != 0 and d == 0:
        # param_map = param_c_map.to(device)
        param_d_map = torch.zeros((1, 1, base_size, base_size)).to(device)
    elif d != 0 and c == 0:
        # param_map = param_d_map.to(device)
        param_c_map = torch.zeros((1, 1, base_size, base_size)).to(device)
    # # return param_c_map, param_d_map, param_map
    return param_c_map.to(device), param_d_map.to(device)


def tamper_parameters_2(param_all, tamper_layer, tamper_rate):
    shape = param_all[0, tamper_layer].shape
    shape_view = torch.flatten(param_all[0, tamper_layer]).unsqueeze(0).shape
    ones = torch.ones(size=(1, int(shape_view[1]*tamper_rate))).to(device)
    zeros = torch.zeros(size=(1, shape_view[1]-ones.shape[1])).to(device)
    scale = np.clip(np.random.rand(1), a_min=0.5, a_max=1).item()
    arg = torch.argsort(torch.Tensor(np.random.normal(loc=0, scale=scale, size=(1, shape_view[1]))))
    mask = torch.cat([ones, zeros], dim=1)[:, arg].to(device)
    mask = torch.reshape(mask, shape=shape)
    noise = mask * torch.Tensor(np.random.normal(loc=0, scale=1, size=(shape[0], shape[1]))).to(device)
    noise_all = torch.zeros(size=param_all.shape).to(device)
    noise_all[0, tamper_layer] = noise
    param_all = param_all + noise_all
    return param_all


def normalize_1(code):
    code = (code-torch.min(code))/(torch.max(code)-torch.min(code))
    return code


def normalize_2(code):
    max_, _ = torch.max(code, dim=2)
    min_, _ = torch.min(code, dim=2)
    code = (code-min_.unsqueeze(1))/(max_.unsqueeze(1)-min_.unsqueeze(1))
    return code


def cal_psnr(param_1, param_2, max_):
    mse = torch.mean(torch.abs(param_1 - param_2) ** 2)
    # print('mse is: ', mse.item())
    psnr = 10 * torch.log10(max_**2 / mse)
    return psnr


def create_new_fast_linear(layer_old, in_put, length_1, length_2):
    # with torch.no_grad():
    param_l = torch.ones(size=(1, 1))
    param_b = torch.ones(size=(1, 1))
    for name, param in layer_old.named_parameters():
        if 'linear.weight' in name:
            param_l = param
        elif 'linear.bias' in name:
            param_b = param
    layer_l_viewed = param_l[:length_2, :length_1]
    layer_b_viewed = param_b[:length_2].unsqueeze(1)
    for i in range(in_put.shape[0]):
        out_put = (layer_l_viewed.mm(torch.transpose(in_put[i].unsqueeze(0), 1, 0)) + layer_b_viewed)
        if i == 0:
            out_all = torch.transpose(out_put, dim0=1, dim1=0)
        else:
            out_all = torch.cat([out_all, torch.transpose(out_put, dim0=1, dim1=0)], dim=0)
    return out_all


def create_new_fast_conv_1(layer_old, in_put):
    for name, param in layer_old.named_parameters():
        if str(name) == 'conv.weight':
            conv_weight = param[:, 0:in_put.shape[1], :, :]
        elif str(name) == 'conv.bias':
            conv_bias = param
    out_put = nn.functional.conv2d(in_put, conv_weight, bias=conv_bias, padding=1)
    return out_put


def create_new_fast_conv_2(layer_old, in_put, message_length):
    for name, param in layer_old.named_parameters():
        if str(name) == 'conv.weight':
            conv_weight_mes = param[:message_length, :, :, :]
        elif str(name) == 'conv.bias':
            conv_bias = param[:message_length]
    out_put = nn.functional.conv2d(in_put, conv_weight_mes, bias=conv_bias, padding=1)
    return out_put


def create_new_fast_conv_3(layer_old, in_put):
    for name, param in layer_old.named_parameters():
        if str(name) == 'conv.weight':
            conv_weight_mes = param[:in_put.shape[1], :in_put.shape[1], :, :]
        elif str(name) == 'conv.bias':
            conv_bias = param[:in_put.shape[1]]
    out_put = nn.functional.conv2d(in_put, conv_weight_mes, bias=conv_bias, padding=1)
    return out_put


def structure_matrix(model):
    conv = []
    dense = []
    act = []
    bn = []
    param = model.state_dict()
    for j in range(len(list(param))):
        if 'batches' in str(list(param)[j]):
            conv.append(0)
            dense.append(0)
            act.append(0)
            bn.append(1)
        elif len(param[str(list(param)[j])].shape) == 4 or len(param[str(list(param)[j])].shape) == 3:
            conv.append(1)
            dense.append(0)
            act.append(0)
            bn.append(0)
        elif len(param[str(list(param)[j])].shape) == 2:
            conv.append(0)
            dense.append(1)
            act.append(0)
            bn.append(0)

    st_matrix = torch.cat([torch.Tensor(conv).unsqueeze(0), torch.Tensor(dense).unsqueeze(0),
                           torch.Tensor(bn).unsqueeze(0)], dim=0)
    return st_matrix


def l1_prune(param, rate, device):
    l1_prune_ = prune.L1Unstructured(rate)
    default_mask = torch.ones_like(param).to(device)
    mask = l1_prune_.compute_mask(param, default_mask)
    mask = torch.flatten(mask)
    param = torch.flatten(param).unsqueeze(0)
    arg = torch.where(mask == 1)
    param = torch.index_select(param, 1, arg[0])
    return param


def l1_prune_2(param, rate):
    l1_prune_ = prune.L1Unstructured(rate)
    default_mask = torch.ones(param.shape).to(device)
    mask = l1_prune_.compute_mask(param, default_mask).to(device)
    mask = torch.flatten(mask)
    param = torch.flatten(param).unsqueeze(0)
    arg = torch.where(mask == 1)
    param = torch.index_select(param, 1, arg[0])
    param = nn.AdaptiveAvgPool1d(output_size=(int(math.sqrt(param.shape[1]))**2))(param)
    param = torch.reshape(param, shape=(int(math.sqrt(param.shape[1])), int(math.sqrt(param.shape[1])))).unsqueeze(0).unsqueeze(0)
    param = nn.AdaptiveMaxPool2d(output_size=(128, 128))(param)
    return param


def l1_prune_mask(param, rate, device):
    l1_prune_ = prune.L1Unstructured(rate)
    default_mask = torch.ones(param.shape).to(device)
    mask = l1_prune_.compute_mask(param, default_mask).to(device)
    return mask


def param_reshape(param, base_size):
    c = 0
    d = 0
    flag = 0
    for j in range(len(list(param))):
        if 'BN' not in str(list(param)[j]) and 'down' not in str(list(param)[j]):
            if len(param[str(list(param)[j])].shape) == 4 or len(param[str(list(param)[j])].shape) == 3:
                # print(str(list(param)[j]))
                # temp = l1_prune_2(param[str(list(param)[j])], rate=0.5)
                # if flag == 0:
                #     param_all = temp
                # else:
                #     param_all = torch.cat([param_all, temp], dim=1)
                # flag += 1
                param_view = l1_prune(param[str(list(param)[j])].to(device), 0.8, device)
                if c == 0:
                    param_c_all = param_view
                else:
                    param_c_all = torch.cat([param_c_all, param_view], dim=1)
                c += 1
            if len(param[str(list(param)[j])].shape) == 2:
                # print(str(list(param)[j]))
                # temp = l1_prune_2(param[str(list(param)[j])], rate=0.5)
                # if flag == 0:
                #     param_all = temp
                # else:
                #     param_all = torch.cat([param_all, temp], dim=1)
                # flag += 1
                param_view = l1_prune(param[str(list(param)[j])].to(device), 0.8, device)
                if d == 0:
                    param_d_all = param_view
                else:
                    param_d_all = torch.cat([param_d_all, param_view], dim=1)
                d += 1
    if c != 0:
        if int(param_c_all.shape[1] / base_size**2) == 0:
            param_1 = nn.AdaptiveAvgPool1d(output_size=(base_size**2))(param_c_all)
        else:
            param_1 = nn.AdaptiveAvgPool1d(output_size=(base_size**2 * int(param_c_all.shape[1] / base_size**2)))(param_c_all)
        param_c_map = torch.reshape(param_1, (1, int(param_1.shape[1] / base_size**2), base_size, base_size))
    if d != 0:
        if int(param_d_all.shape[1] / base_size**2) == 0:
            param_2 = nn.AdaptiveAvgPool1d(output_size=(base_size**2))(param_d_all)
        else:
            param_2 = nn.AdaptiveAvgPool1d(output_size=(base_size**2 * int(param_d_all.shape[1] / base_size**2)))(param_d_all)
        param_d_map = torch.reshape(param_2, (1, int(param_2.shape[1] / base_size**2), base_size, base_size))
    # print(param_c_map.shape, ', ', param_d_map.shape)
    if c != 0 and d != 0:
        # param_map = torch.cat([param_c_map.to(device), param_d_map.to(device)], dim=1)
        pass
    elif c != 0 and d == 0:
        # param_map = param_c_map.to(device)
        param_d_map = torch.zeros((1, 1, 512, 512)).to(device)
    elif d != 0 and c == 0:
        # param_map = param_d_map.to(device)
        param_c_map = torch.zeros((1, 1, 512, 512)).to(device)
    # # return param_c_map, param_d_map, param_map
    # return param_c_map, param_d_map, param_all
    param_all = torch.cat([param_c_map, param_d_map], dim=1)
    return param_all


def sigmoid_step(loss, steps, alpha, beta, point):
    # print('step: ', steps)
    for i in range(steps):
        a = i + 1
        if a == 1:
            y = alpha*torch.sigmoid(loss-(a*beta+1)*point)
        else:
            y = y + torch.sigmoid(loss-a*point)
    return y


if __name__ == "__main__":
    test_param = torch.Tensor(np.random.normal(loc=0, scale=1, size=(1, 12, 10, 10))).to(device)
    x = torch.softmax(test_param, dim=3)
    print(x[0, 0, 0, :10])
    # training_net = PartModel(param_size=512,
    #                          patch_size=64,
    #                          dim=1024,
    #                          depth=6,
    #                          heads=16,
    #                          mlp_dim=2048,
    #                          dropout=0.1,
    #                          emb_dropout=0.1).to(device)
    # test_model = models.resnet18(pretrained=True)
    # print(training_net)
    # out_1, out_2 = training_net(test_model)
    # print(out_1.shape, ', ', out_2.shape)
    # print('out_1', out_1)
    # print('out_2', out_2)
    # print(test_model)
    # st_matrix = structure_matrix(test_model)
    # print(st_matrix)






















