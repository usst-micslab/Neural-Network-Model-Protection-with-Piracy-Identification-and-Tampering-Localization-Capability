import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import copy
import time
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
# import utils
import os
import math
# import K_Means
# import K_Means_Pytorch
# import trainset
from sklearn.decomposition import PCA
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.cluster import KMeans
from torch.optim import Adam
import torch.utils.data as Data
from torchvision import transforms, models
from torchvision.datasets import FashionMNIST
from torch.nn import functional as F
from functools import partial
from torch import Tensor
from torchvision import models
from torchvision._internally_replaced_utils import load_state_dict_from_url
from typing import Type, Any, Callable, Union, List, Optional, Dict, cast, Sequence
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
# device = 'cpu'
model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
    'resnext50_32x4d': 'https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth',
    'resnext101_32x8d': 'https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth',
    'wide_resnet50_2': 'https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth',
    'wide_resnet101_2': 'https://download.pytorch.org/models/wide_resnet101_2-32ee1156.pth',
}
model_urls_vgg = {
    'vgg11': 'https://download.pytorch.org/models/vgg11-bbd30ac9.pth',
    'vgg13': 'https://download.pytorch.org/models/vgg13-c768596a.pth',
    'vgg16': 'https://download.pytorch.org/models/vgg16-397923af.pth',
    'vgg19': 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth',
    'vgg11_bn': 'https://download.pytorch.org/models/vgg11_bn-6002323d.pth',
    'vgg13_bn': 'https://download.pytorch.org/models/vgg13_bn-abd245e5.pth',
    'vgg16_bn': 'https://download.pytorch.org/models/vgg16_bn-6c64b313.pth',
    'vgg19_bn': 'https://download.pytorch.org/models/vgg19_bn-c79401a0.pth',
}
model_urls_shuffle = {
    'shufflenetv2_x0.5': 'https://download.pytorch.org/models/shufflenetv2_x0.5-f707e7126e.pth',
    'shufflenetv2_x1.0': 'https://download.pytorch.org/models/shufflenetv2_x1-5666bf0f80.pth',
    'shufflenetv2_x1.5': None,
    'shufflenetv2_x2.0': None,
}
model_urls_mobilev2 = {
    'mobilenet_v2': 'https://download.pytorch.org/models/mobilenet_v2-b0353104.pth',
}
model_urls_mobilev3 = {
    "mobilenet_v3_large": "https://download.pytorch.org/models/mobilenet_v3_large-8738ca79.pth",
    "mobilenet_v3_small": "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth",
}


#  ---------------------------     ResNet     --------------------------
def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        # self.relu = nn.ReLU(inplace=True)
        self.selu = nn.SELU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.selu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.selu(out)

        return out


class NoBNBasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(NoBNBasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        # self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        # self.selu = nn.SELU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        # self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        # out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        # out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition"https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        # self.relu = nn.ReLU(inplace=True)
        self.selu = nn.SELU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.selu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.selu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.selu(out)

        return out


class NoBNBottleneck(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition"https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(NoBNBottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        # self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        # self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        # self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        # self.selu = nn.SELU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        # out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        # out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        # out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(
        self,
        block: Type[Union[BasicBlock, Bottleneck]],
        layers: List[int],
        num_classes: int = 1000,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Optional[List[bool]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = norm_layer(self.inplanes)
        # self.relu = nn.ReLU(inplace=True)
        self.selu = nn.SELU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]

    def _make_layer(self, block: Type[Union[BasicBlock, Bottleneck]], planes: int, blocks: int,
                    stride: int = 1, dilate: bool = False) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def _forward_impl(self, x: Tensor) -> Tensor:
        # See note [TorchScript super()]
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.selu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


class NoBNResNet(nn.Module):

    def __init__(
        self,
        block: Type[Union[NoBNBasicBlock, NoBNBottleneck]],
        layers: List[int],
        num_classes: int = 1000,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Optional[List[bool]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(NoBNResNet, self).__init__()
        # if norm_layer is None:
        #     norm_layer = nn.BatchNorm2d
        # self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        # self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        # self.selu = nn.SELU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]

    def _make_layer(self, block: Type[Union[NoBNBasicBlock, NoBNBottleneck]], planes: int, blocks: int,
                    stride: int = 1, dilate: bool = False) -> nn.Sequential:
        # norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                # norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation))

        return nn.Sequential(*layers)

    def _forward_impl(self, x: Tensor) -> Tensor:
        # See note [TorchScript super()]
        x = self.conv1(x)
        # x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


def _resnet(
    arch: str,
    block: Type[Union[BasicBlock, Bottleneck]],
    layers: List[int],
    pretrained: bool,
    progress: bool,
    **kwargs: Any
) -> ResNet:
    model = ResNet(block, layers, **kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls[arch],
                                              progress=progress)
        model.load_state_dict(state_dict)
    return model


def no_bn_resnet(
    arch: str,
    block: Type[Union[NoBNBasicBlock, NoBNBottleneck]],
    layers: List[int],
    pretrained: bool,
    progress: bool,
    **kwargs: Any
) -> NoBNResNet:
    model = NoBNResNet(block, layers, **kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls[arch],
                                              progress=progress)
        model.load_state_dict(state_dict)
    return model


def resnet18(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNet:
    r"""ResNet-18 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet18', BasicBlock, [2, 2, 2, 2], pretrained, progress,
                   **kwargs)


def resnet34(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNet:
    r"""ResNet-34 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet34', BasicBlock, [3, 4, 6, 3], pretrained, progress,
                   **kwargs)


def resnet50(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNet:
    r"""ResNet-50 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet50', Bottleneck, [3, 4, 6, 3], pretrained, progress,
                   **kwargs)


def resnet101(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNet:
    r"""ResNet-101 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet101', Bottleneck, [3, 4, 23, 3], pretrained, progress,
                   **kwargs)


def resnet152(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNet:
    r"""ResNet-152 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet152', Bottleneck, [3, 8, 36, 3], pretrained, progress,
                   **kwargs)


def no_bn_resnet18(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> NoBNResNet:
    r"""ResNet-18 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return no_bn_resnet('resnet18', NoBNBasicBlock, [2, 2, 2, 2], pretrained, progress,
                        **kwargs)


def no_bn_resnet34(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> NoBNResNet:
    r"""ResNet-34 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return no_bn_resnet('resnet34', NoBNBasicBlock, [3, 4, 6, 3], pretrained, progress,
                        **kwargs)


def no_bn_resnet50(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> NoBNResNet:
    r"""ResNet-50 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return no_bn_resnet('resnet50', NoBNBasicBlock, [3, 4, 6, 3], pretrained, progress,
                        **kwargs)


def no_bn_resnet101(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> NoBNResNet:
    r"""ResNet-101 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return no_bn_resnet('resnet101', NoBNBasicBlock, [3, 4, 23, 3], pretrained, progress,
                        **kwargs)


def no_bn_resnet152(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> NoBNResNet:
    r"""ResNet-152 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return no_bn_resnet('resnet152', NoBNBasicBlock, [3, 8, 36, 3], pretrained, progress,
                        **kwargs)


#  ---------------------------     VGGNet     --------------------------
class VGG(nn.Module):

    def __init__(
        self,
        features: nn.Module,
        num_classes: int = 1000,
        init_weights: bool = True
    ) -> None:
        super(VGG, self).__init__()
        self.features = features
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            # nn.ReLU(True),
            nn.SELU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            # nn.ReLU(True),
            nn.SELU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
        if init_weights:
            self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


def make_layers(cfg: List[Union[str, int]], batch_norm: bool = False) -> nn.Sequential:
    layers: List[nn.Module] = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            v = cast(int, v)
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                # layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                layers += [conv2d, nn.BatchNorm2d(v), nn.SELU(inplace=True)]
            else:
                # layers += [conv2d, nn.ReLU(inplace=True)]
                layers += [conv2d, nn.SELU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)


cfgs: Dict[str, List[Union[str, int]]] = {
    'A': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'B': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'E': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}


def _vgg(arch: str, cfg: str, batch_norm: bool, pretrained: bool, progress: bool, **kwargs: Any) -> VGG:
    if pretrained:
        kwargs['init_weights'] = False
    model = VGG(make_layers(cfgs[cfg], batch_norm=batch_norm), **kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls_vgg[arch],
                                              progress=progress)
        model.load_state_dict(state_dict)
    return model


def vgg11(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> VGG:
    r"""VGG 11-layer model (configuration "A") from
    `"Very Deep Convolutional Networks For Large-Scale Image Recognition" <https://arxiv.org/pdf/1409.1556.pdf>`._

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _vgg('vgg11', 'A', False, pretrained, progress, **kwargs)


def vgg11_bn(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> VGG:
    r"""VGG 11-layer model (configuration "A") with batch normalization
    `"Very Deep Convolutional Networks For Large-Scale Image Recognition" <https://arxiv.org/pdf/1409.1556.pdf>`._

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _vgg('vgg11_bn', 'A', True, pretrained, progress, **kwargs)


def vgg13(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> VGG:
    r"""VGG 13-layer model (configuration "B")
    `"Very Deep Convolutional Networks For Large-Scale Image Recognition" <https://arxiv.org/pdf/1409.1556.pdf>`._

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _vgg('vgg13', 'B', False, pretrained, progress, **kwargs)


def vgg13_bn(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> VGG:
    r"""VGG 13-layer model (configuration "B") with batch normalization
    `"Very Deep Convolutional Networks For Large-Scale Image Recognition" <https://arxiv.org/pdf/1409.1556.pdf>`._

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _vgg('vgg13_bn', 'B', True, pretrained, progress, **kwargs)


def vgg16(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> VGG:
    r"""VGG 16-layer model (configuration "D")
    `"Very Deep Convolutional Networks For Large-Scale Image Recognition" <https://arxiv.org/pdf/1409.1556.pdf>`._

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _vgg('vgg16', 'D', False, pretrained, progress, **kwargs)


def vgg16_bn(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> VGG:
    r"""VGG 16-layer model (configuration "D") with batch normalization
    `"Very Deep Convolutional Networks For Large-Scale Image Recognition" <https://arxiv.org/pdf/1409.1556.pdf>`._

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _vgg('vgg16_bn', 'D', True, pretrained, progress, **kwargs)


def vgg19(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> VGG:
    r"""VGG 19-layer model (configuration "E")
    `"Very Deep Convolutional Networks For Large-Scale Image Recognition" <https://arxiv.org/pdf/1409.1556.pdf>`._

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _vgg('vgg19', 'E', False, pretrained, progress, **kwargs)


def vgg19_bn(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> VGG:
    r"""VGG 19-layer model (configuration 'E') with batch normalization
    `"Very Deep Convolutional Networks For Large-Scale Image Recognition" <https://arxiv.org/pdf/1409.1556.pdf>`._

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _vgg('vgg19_bn', 'E', True, pretrained, progress, **kwargs)


# -------------------------------shuffle net--------------------------------------
def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    batchsize, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups

    # reshape
    x = x.view(batchsize, groups,
               channels_per_group, height, width)

    x = torch.transpose(x, 1, 2).contiguous()

    # flatten
    x = x.view(batchsize, -1, height, width)

    return x


class InvertedResidual(nn.Module):
    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int
    ) -> None:
        super(InvertedResidual, self).__init__()

        if not (1 <= stride <= 3):
            raise ValueError('illegal stride value')
        self.stride = stride

        branch_features = oup // 2
        assert (self.stride != 1) or (inp == branch_features << 1)

        if self.stride > 1:
            self.branch1 = nn.Sequential(
                self.depthwise_conv(inp, inp, kernel_size=3, stride=self.stride, padding=1),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.SELU(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential()

        self.branch2 = nn.Sequential(
            nn.Conv2d(inp if (self.stride > 1) else branch_features,
                      branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(branch_features),
            nn.SELU(inplace=True),
            self.depthwise_conv(branch_features, branch_features, kernel_size=3, stride=self.stride, padding=1),
            nn.BatchNorm2d(branch_features),
            nn.Conv2d(branch_features, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(branch_features),
            nn.SELU(inplace=True),
        )

    @staticmethod
    def depthwise_conv(
        i: int,
        o: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = False
    ) -> nn.Conv2d:
        return nn.Conv2d(i, o, kernel_size, stride, padding, bias=bias, groups=i)

    def forward(self, x: Tensor) -> Tensor:
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)

        out = channel_shuffle(out, 2)

        return out


class ShuffleNetV2(nn.Module):
    def __init__(
        self,
        stages_repeats: List[int],
        stages_out_channels: List[int],
        num_classes: int = 1000,
        inverted_residual: Callable[..., nn.Module] = InvertedResidual
    ) -> None:
        super(ShuffleNetV2, self).__init__()

        if len(stages_repeats) != 3:
            raise ValueError('expected stages_repeats as list of 3 positive ints')
        if len(stages_out_channels) != 5:
            raise ValueError('expected stages_out_channels as list of 5 positive ints')
        self._stage_out_channels = stages_out_channels

        input_channels = 3
        output_channels = self._stage_out_channels[0]
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.SELU(inplace=True),
        )
        input_channels = output_channels

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Static annotations for mypy
        self.stage2: nn.Sequential
        self.stage3: nn.Sequential
        self.stage4: nn.Sequential
        stage_names = ['stage{}'.format(i) for i in [2, 3, 4]]
        for name, repeats, output_channels in zip(
                stage_names, stages_repeats, self._stage_out_channels[1:]):
            seq = [inverted_residual(input_channels, output_channels, 2)]
            for i in range(repeats - 1):
                seq.append(inverted_residual(output_channels, output_channels, 1))
            setattr(self, name, nn.Sequential(*seq))
            input_channels = output_channels

        output_channels = self._stage_out_channels[-1]
        self.conv5 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.SELU(inplace=True),
        )

        self.fc = nn.Linear(output_channels, num_classes)

    def _forward_impl(self, x: Tensor) -> Tensor:
        # See note [TorchScript super()]
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = x.mean([2, 3])  # globalpool
        x = self.fc(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


# -----------------no bn------------
def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    batchsize, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups

    # reshape
    x = x.view(batchsize, groups,
               channels_per_group, height, width)

    x = torch.transpose(x, 1, 2).contiguous()

    # flatten
    x = x.view(batchsize, -1, height, width)

    return x


class No_BN_InvertedResidual(nn.Module):
    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int
    ) -> None:
        super(No_BN_InvertedResidual, self).__init__()

        if not (1 <= stride <= 3):
            raise ValueError('illegal stride value')
        self.stride = stride

        branch_features = oup // 2
        assert (self.stride != 1) or (inp == branch_features << 1)

        if self.stride > 1:
            self.branch1 = nn.Sequential(
                self.depthwise_conv(inp, inp, kernel_size=3, stride=self.stride, padding=1),
                # nn.BatchNorm2d(inp),
                nn.Conv2d(inp, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                # nn.BatchNorm2d(branch_features),
                nn.ReLU6(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential()

        self.branch2 = nn.Sequential(
            nn.Conv2d(inp if (self.stride > 1) else branch_features,
                      branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            # nn.BatchNorm2d(branch_features),
            nn.ReLU6(inplace=True),
            self.depthwise_conv(branch_features, branch_features, kernel_size=3, stride=self.stride, padding=1),
            # nn.BatchNorm2d(branch_features),
            nn.Conv2d(branch_features, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            # nn.BatchNorm2d(branch_features),
            nn.ReLU6(inplace=True),
        )

    @staticmethod
    def depthwise_conv(
        i: int,
        o: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = False
    ) -> nn.Conv2d:
        return nn.Conv2d(i, o, kernel_size, stride, padding, bias=bias, groups=i)

    def forward(self, x: Tensor) -> Tensor:
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)

        out = channel_shuffle(out, 2)

        return out


class No_BN_ShuffleNetV2(nn.Module):
    def __init__(
        self,
        stages_repeats: List[int],
        stages_out_channels: List[int],
        num_classes: int = 1000,
        inverted_residual: Callable[..., nn.Module] = No_BN_InvertedResidual
    ) -> None:
        super(No_BN_ShuffleNetV2, self).__init__()

        if len(stages_repeats) != 3:
            raise ValueError('expected stages_repeats as list of 3 positive ints')
        if len(stages_out_channels) != 5:
            raise ValueError('expected stages_out_channels as list of 5 positive ints')
        self._stage_out_channels = stages_out_channels

        input_channels = 3
        output_channels = self._stage_out_channels[0]
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, 2, 1, bias=False),
            # nn.BatchNorm2d(output_channels),
            nn.ReLU6(inplace=True),
        )
        input_channels = output_channels

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Static annotations for mypy
        self.stage2: nn.Sequential
        self.stage3: nn.Sequential
        self.stage4: nn.Sequential
        stage_names = ['stage{}'.format(i) for i in [2, 3, 4]]
        for name, repeats, output_channels in zip(
            stage_names, stages_repeats, self._stage_out_channels[1:]):
            seq = [inverted_residual(input_channels, output_channels, 2)]
            for i in range(repeats - 1):
                seq.append(inverted_residual(output_channels, output_channels, 1))
            setattr(self, name, nn.Sequential(*seq))
            input_channels = output_channels

        output_channels = self._stage_out_channels[-1]
        self.conv5 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 1, 1, 0, bias=False),
            # nn.BatchNorm2d(output_channels),
            nn.ReLU6(inplace=True),
        )

        self.fc = nn.Linear(output_channels, num_classes)

    def _forward_impl(self, x: Tensor) -> Tensor:
        # See note [TorchScript super()]
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = x.mean([2, 3])  # globalpool
        x = self.fc(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


def _shufflenetv2(arch: str, pretrained: bool, progress: bool, *args: Any, **kwargs: Any) -> ShuffleNetV2:
    model = ShuffleNetV2(*args, **kwargs)

    if pretrained:
        model_url = model_urls_shuffle[arch]
        if model_url is None:
            raise NotImplementedError('pretrained {} is not supported as of now'.format(arch))
        else:
            state_dict = load_state_dict_from_url(model_url, progress=progress)
            model.load_state_dict(state_dict)

    return model


def shufflenet_v2_x0_5(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ShuffleNetV2:
    """
    Constructs a ShuffleNetV2 with 0.5x output channels, as described in
    `"ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design"
    <https://arxiv.org/abs/1807.11164>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _shufflenetv2('shufflenetv2_x0.5', pretrained, progress,
                         [4, 8, 4], [24, 48, 96, 192, 1024], **kwargs)


def shufflenet_v2_x1_0(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ShuffleNetV2:
    """
    Constructs a ShuffleNetV2 with 1.0x output channels, as described in
    `"ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design"
    <https://arxiv.org/abs/1807.11164>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _shufflenetv2('shufflenetv2_x1.0', pretrained, progress,
                         [4, 8, 4], [24, 116, 232, 464, 1024], **kwargs)


def no_bn_shufflenetv2(arch: str, pretrained: bool, progress: bool, *args: Any, **kwargs: Any) -> No_BN_ShuffleNetV2:
    model = No_BN_ShuffleNetV2(*args, **kwargs)

    if pretrained:
        model_url = model_urls_shuffle[arch]
        if model_url is None:
            raise NotImplementedError('pretrained {} is not supported as of now'.format(arch))
        else:
            state_dict = load_state_dict_from_url(model_url, progress=progress)
            model.load_state_dict(state_dict)

    return model


def no_bn_shufflenet_v2_x0_5(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> no_bn_shufflenetv2:
    """
    Constructs a ShuffleNetV2 with 0.5x output channels, as described in
    `"ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design"
    <https://arxiv.org/abs/1807.11164>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return no_bn_shufflenetv2('shufflenetv2_x0.5', pretrained, progress,
                              [4, 8, 4], [24, 48, 96, 192, 1024], **kwargs)


def no_bn_shufflenet_v2_x1_0(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> no_bn_shufflenetv2:
    """
    Constructs a ShuffleNetV2 with 1.0x output channels, as described in
    `"ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design"
    <https://arxiv.org/abs/1807.11164>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return no_bn_shufflenetv2('shufflenetv2_x1.0', pretrained, progress,
                              [4, 8, 4], [24, 116, 232, 464, 1024], **kwargs)


# ------------------------------mobile netv2------------------------------
def _make_divisible(v: float, divisor: int, min_value: Optional[int] = None) -> int:
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    It can be seen here:
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNActivation(nn.Sequential):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        activation_layer: Optional[Callable[..., nn.Module]] = None,
        dilation: int = 1,
    ) -> None:
        padding = (kernel_size - 1) // 2 * dilation
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if activation_layer is None:
            activation_layer = nn.SELU
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation=dilation, groups=groups,
                      bias=False),
            norm_layer(out_planes),
            activation_layer(inplace=True)
        )
        self.out_channels = out_planes


# necessary for backwards compatibility
ConvBNReLU = ConvBNActivation


class InvertedResidual_v2(nn.Module):
    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: int,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(InvertedResidual_v2, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers: List[nn.Module] = []
        if expand_ratio != 1:
            # pw
            layers.append(ConvBNReLU(inp, hidden_dim, kernel_size=1, norm_layer=norm_layer))
        layers.extend([
            # dw
            ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim, norm_layer=norm_layer),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            norm_layer(oup),
        ])
        self.conv = nn.Sequential(*layers)
        self.out_channels = oup
        self._is_cn = stride > 1

    def forward(self, x: Tensor) -> Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(
        self,
        num_classes: int = 1000,
        width_mult: float = 1.0,
        inverted_residual_setting: Optional[List[List[int]]] = None,
        round_nearest: int = 8,
        block: Optional[Callable[..., nn.Module]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        """
        MobileNet V2 main class

        Args:
            num_classes (int): Number of classes
            width_mult (float): Width multiplier - adjusts number of channels in each layer by this amount
            inverted_residual_setting: Network structure
            round_nearest (int): Round the number of channels in each layer to be a multiple of this number
            Set to 1 to turn off rounding
            block: Module specifying inverted residual building block for mobilenet
            norm_layer: Module specifying the normalization layer to use

        """
        super(MobileNetV2, self).__init__()

        if block is None:
            block = InvertedResidual_v2

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        input_channel = 32
        last_channel = 1280

        if inverted_residual_setting is None:
            inverted_residual_setting = [
                # t, c, n, s
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 160, 3, 2],
                [6, 320, 1, 1],
            ]

        # only check the first element, assuming user knows t,c,n,s are required
        if len(inverted_residual_setting) == 0 or len(inverted_residual_setting[0]) != 4:
            raise ValueError("inverted_residual_setting should be non-empty "
                             "or a 4-element list, got {}".format(inverted_residual_setting))

        # building first layer
        input_channel = _make_divisible(input_channel * width_mult, round_nearest)
        self.last_channel = _make_divisible(last_channel * max(1.0, width_mult), round_nearest)
        features: List[nn.Module] = [ConvBNReLU(3, input_channel, stride=2, norm_layer=norm_layer)]
        # building inverted residual blocks
        for t, c, n, s in inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, round_nearest)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(block(input_channel, output_channel, stride, expand_ratio=t, norm_layer=norm_layer))
                input_channel = output_channel
        # building last several layers
        features.append(ConvBNReLU(input_channel, self.last_channel, kernel_size=1, norm_layer=norm_layer))
        # make it nn.Sequential
        self.features = nn.Sequential(*features)

        # building classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.last_channel, num_classes),
        )

        # weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def _forward_impl(self, x: Tensor) -> Tensor:
        # This exists since TorchScript doesn't support inheritance, so the superclass method
        # (this one) needs to have a name other than `forward` that can be accessed in a subclass
        x = self.features(x)
        # Cannot use "squeeze" as batch-size can be 1 => must use reshape with x.shape[0]
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1)).reshape(x.shape[0], -1)
        x = self.classifier(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


# ---------no bn--------------------
class No_BN_ConvBNActivation(nn.Sequential):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        activation_layer: Optional[Callable[..., nn.Module]] = None,
        dilation: int = 1,
    ) -> None:
        padding = (kernel_size - 1) // 2 * dilation
        # if norm_layer is None:
        #     norm_layer = nn.BatchNorm2d
        if activation_layer is None:
            activation_layer = nn.ReLU6
        super(ConvReLU, self).__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation=dilation, groups=groups,
                      bias=False),
            # norm_layer(out_planes),
            activation_layer(inplace=True)
        )
        self.out_channels = out_planes


# necessary for backwards compatibility
ConvReLU = No_BN_ConvBNActivation


class No_BN_InvertedResidual_v2(nn.Module):
    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: int,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(No_BN_InvertedResidual_v2, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        # if norm_layer is None:
        #     norm_layer = nn.BatchNorm2d

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers: List[nn.Module] = []
        if expand_ratio != 1:
            # pw
            layers.append(ConvReLU(inp, hidden_dim, kernel_size=1, norm_layer=norm_layer))
        layers.extend([
            # dw
            ConvReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim, norm_layer=norm_layer),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            # norm_layer(oup),
        ])
        self.conv = nn.Sequential(*layers)
        self.out_channels = oup
        self._is_cn = stride > 1

    def forward(self, x: Tensor) -> Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class No_BN_MobileNetV2(nn.Module):
    def __init__(
        self,
        num_classes: int = 1000,
        width_mult: float = 1.0,
        inverted_residual_setting: Optional[List[List[int]]] = None,
        round_nearest: int = 8,
        block: Optional[Callable[..., nn.Module]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        """
        MobileNet V2 main class

        Args:
            num_classes (int): Number of classes
            width_mult (float): Width multiplier - adjusts number of channels in each layer by this amount
            inverted_residual_setting: Network structure
            round_nearest (int): Round the number of channels in each layer to be a multiple of this number
            Set to 1 to turn off rounding
            block: Module specifying inverted residual building block for mobilenet
            norm_layer: Module specifying the normalization layer to use

        """
        super(No_BN_MobileNetV2, self).__init__()

        if block is None:
            block = No_BN_InvertedResidual_v2

        # if norm_layer is None:
        #     norm_layer = nn.BatchNorm2d

        input_channel = 32
        last_channel = 1280

        if inverted_residual_setting is None:
            inverted_residual_setting = [
                # t, c, n, s
                [1, 16, 1, 1],
                [6, 24, 2, 2],
                [6, 32, 3, 2],
                [6, 64, 4, 2],
                [6, 96, 3, 1],
                [6, 160, 3, 2],
                [6, 320, 1, 1],
            ]

        # only check the first element, assuming user knows t,c,n,s are required
        if len(inverted_residual_setting) == 0 or len(inverted_residual_setting[0]) != 4:
            raise ValueError("inverted_residual_setting should be non-empty "
                             "or a 4-element list, got {}".format(inverted_residual_setting))

        # building first layer
        input_channel = _make_divisible(input_channel * width_mult, round_nearest)
        self.last_channel = _make_divisible(last_channel * max(1.0, width_mult), round_nearest)
        features: List[nn.Module] = [ConvReLU(3, input_channel, stride=2, norm_layer=norm_layer)]
        # building inverted residual blocks
        for t, c, n, s in inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, round_nearest)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(block(input_channel, output_channel, stride, expand_ratio=t, norm_layer=norm_layer))
                input_channel = output_channel
        # building last several layers
        features.append(ConvReLU(input_channel, self.last_channel, kernel_size=1, norm_layer=norm_layer))
        # make it nn.Sequential
        self.features = nn.Sequential(*features)

        # building classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.last_channel, num_classes),
        )

        # weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            # elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            #     nn.init.ones_(m.weight)
            #     nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def _forward_impl(self, x: Tensor) -> Tensor:
        # This exists since TorchScript doesn't support inheritance, so the superclass method
        # (this one) needs to have a name other than `forward` that can be accessed in a subclass
        x = self.features(x)
        # Cannot use "squeeze" as batch-size can be 1 => must use reshape with x.shape[0]
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1)).reshape(x.shape[0], -1)
        x = self.classifier(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


def mobilenet_v2(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> MobileNetV2:
    """
    Constructs a MobileNetV2 architecture from
    `"MobileNetV2: Inverted Residuals and Linear Bottlenecks" <https://arxiv.org/abs/1801.04381>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    model = MobileNetV2(**kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls_mobilev2['mobilenet_v2'],
                                              progress=progress)
        model.load_state_dict(state_dict)
    return model


def no_bn_mobilenet_v2(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> MobileNetV2:
    """
    Constructs a MobileNetV2 architecture from
    `"MobileNetV2: Inverted Residuals and Linear Bottlenecks" <https://arxiv.org/abs/1801.04381>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    model = No_BN_MobileNetV2(**kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls_mobilev2['mobilenet_v2'],
                                              progress=progress)
        model.load_state_dict(state_dict)
    return model


# -------------------------------mobile net v3 small, large---------------------
class SqueezeExcitation(nn.Module):

    def __init__(self, input_channels: int, squeeze_factor: int = 4):
        super().__init__()
        squeeze_channels = _make_divisible(input_channels // squeeze_factor, 8)
        self.fc1 = nn.Conv2d(input_channels, squeeze_channels, 1)
        self.relu = nn.SELU(inplace=True)
        self.fc2 = nn.Conv2d(squeeze_channels, input_channels, 1)

    def _scale(self, input: Tensor, inplace: bool) -> Tensor:
        scale = F.adaptive_avg_pool2d(input, 1)
        scale = self.fc1(scale)
        scale = self.relu(scale)
        scale = self.fc2(scale)
        return F.hardsigmoid(scale, inplace=inplace)

    def forward(self, input: Tensor) -> Tensor:
        scale = self._scale(input, True)
        return scale * input


class InvertedResidualConfig:

    def __init__(self, input_channels: int, kernel: int, expanded_channels: int, out_channels: int, use_se: bool,
                 activation: str, stride: int, dilation: int, width_mult: float):
        self.input_channels = self.adjust_channels(input_channels, width_mult)
        self.kernel = kernel
        self.expanded_channels = self.adjust_channels(expanded_channels, width_mult)
        self.out_channels = self.adjust_channels(out_channels, width_mult)
        self.use_se = use_se
        self.use_hs = activation == "HS"
        self.stride = stride
        self.dilation = dilation

    @staticmethod
    def adjust_channels(channels: int, width_mult: float):
        return _make_divisible(channels * width_mult, 8)


class InvertedResidual_v3(nn.Module):

    def __init__(self, cnf: InvertedResidualConfig, norm_layer: Callable[..., nn.Module],
                 se_layer: Callable[..., nn.Module] = SqueezeExcitation):
        super().__init__()
        if not (1 <= cnf.stride <= 2):
            raise ValueError('illegal stride value')

        self.use_res_connect = cnf.stride == 1 and cnf.input_channels == cnf.out_channels

        layers: List[nn.Module] = []
        activation_layer = nn.Hardswish if cnf.use_hs else nn.SELU

        # expand
        if cnf.expanded_channels != cnf.input_channels:
            layers.append(ConvBNActivation(cnf.input_channels, cnf.expanded_channels, kernel_size=1,
                                           norm_layer=norm_layer, activation_layer=activation_layer))

        # depthwise
        stride = 1 if cnf.dilation > 1 else cnf.stride
        layers.append(ConvBNActivation(cnf.expanded_channels, cnf.expanded_channels, kernel_size=cnf.kernel,
                                       stride=stride, dilation=cnf.dilation, groups=cnf.expanded_channels,
                                       norm_layer=norm_layer, activation_layer=activation_layer))
        if cnf.use_se:
            layers.append(se_layer(cnf.expanded_channels))

        # project
        layers.append(ConvBNActivation(cnf.expanded_channels, cnf.out_channels, kernel_size=1, norm_layer=norm_layer,
                                       activation_layer=nn.Identity))

        self.block = nn.Sequential(*layers)
        self.out_channels = cnf.out_channels
        self._is_cn = cnf.stride > 1

    def forward(self, input: Tensor) -> Tensor:
        result = self.block(input)
        if self.use_res_connect:
            result += input
        return result


class MobileNetV3(nn.Module):

    def __init__(
            self,
            inverted_residual_setting: List[InvertedResidualConfig],
            last_channel: int,
            num_classes: int = 1000,
            block: Optional[Callable[..., nn.Module]] = None,
            norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        """
        MobileNet V3 main class

        Args:
            inverted_residual_setting (List[InvertedResidualConfig]): Network structure
            last_channel (int): The number of channels on the penultimate layer
            num_classes (int): Number of classes
            block (Optional[Callable[..., nn.Module]]): Module specifying inverted residual building block for mobilenet
            norm_layer (Optional[Callable[..., nn.Module]]): Module specifying the normalization layer to use
        """
        super().__init__()

        if not inverted_residual_setting:
            raise ValueError("The inverted_residual_setting should not be empty")
        elif not (isinstance(inverted_residual_setting, Sequence) and
                  all([isinstance(s, InvertedResidualConfig) for s in inverted_residual_setting])):
            raise TypeError("The inverted_residual_setting should be List[InvertedResidualConfig]")

        if block is None:
            block = InvertedResidual_v3

        if norm_layer is None:
            norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)

        layers: List[nn.Module] = []

        # building first layer
        firstconv_output_channels = inverted_residual_setting[0].input_channels
        layers.append(ConvBNActivation(3, firstconv_output_channels, kernel_size=3, stride=2, norm_layer=norm_layer,
                                       activation_layer=nn.Hardswish))

        # building inverted residual blocks
        for cnf in inverted_residual_setting:
            layers.append(block(cnf, norm_layer))

        # building last several layers
        lastconv_input_channels = inverted_residual_setting[-1].out_channels
        lastconv_output_channels = 6 * lastconv_input_channels
        layers.append(ConvBNActivation(lastconv_input_channels, lastconv_output_channels, kernel_size=1,
                                       norm_layer=norm_layer, activation_layer=nn.Hardswish))

        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(lastconv_output_channels, last_channel),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(last_channel, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def _forward_impl(self, x: Tensor) -> Tensor:
        x = self.features(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        x = self.classifier(x)

        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


def _mobilenet_v3_conf(arch: str, params: Dict[str, Any]):
    # non-public config parameters
    reduce_divider = 2 if params.pop('_reduced_tail', False) else 1
    dilation = 2 if params.pop('_dilated', False) else 1
    width_mult = params.pop('_width_mult', 1.0)

    bneck_conf = partial(InvertedResidualConfig, width_mult=width_mult)
    adjust_channels = partial(InvertedResidualConfig.adjust_channels, width_mult=width_mult)

    if arch == "mobilenet_v3_large":
        inverted_residual_setting = [
            bneck_conf(16, 3, 16, 16, False, "RE", 1, 1),
            bneck_conf(16, 3, 64, 24, False, "RE", 2, 1),  # C1
            bneck_conf(24, 3, 72, 24, False, "RE", 1, 1),
            bneck_conf(24, 5, 72, 40, True, "RE", 2, 1),  # C2
            bneck_conf(40, 5, 120, 40, True, "RE", 1, 1),
            bneck_conf(40, 5, 120, 40, True, "RE", 1, 1),
            bneck_conf(40, 3, 240, 80, False, "HS", 2, 1),  # C3
            bneck_conf(80, 3, 200, 80, False, "HS", 1, 1),
            bneck_conf(80, 3, 184, 80, False, "HS", 1, 1),
            bneck_conf(80, 3, 184, 80, False, "HS", 1, 1),
            bneck_conf(80, 3, 480, 112, True, "HS", 1, 1),
            bneck_conf(112, 3, 672, 112, True, "HS", 1, 1),
            bneck_conf(112, 5, 672, 160 // reduce_divider, True, "HS", 2, dilation),  # C4
            bneck_conf(160 // reduce_divider, 5, 960 // reduce_divider, 160 // reduce_divider, True, "HS", 1, dilation),
            bneck_conf(160 // reduce_divider, 5, 960 // reduce_divider, 160 // reduce_divider, True, "HS", 1, dilation),
        ]
        last_channel = adjust_channels(1280 // reduce_divider)  # C5
    elif arch == "mobilenet_v3_small":
        inverted_residual_setting = [
            bneck_conf(16, 3, 16, 16, True, "RE", 2, 1),  # C1
            bneck_conf(16, 3, 72, 24, False, "RE", 2, 1),  # C2
            bneck_conf(24, 3, 88, 24, False, "RE", 1, 1),
            bneck_conf(24, 5, 96, 40, True, "HS", 2, 1),  # C3
            bneck_conf(40, 5, 240, 40, True, "HS", 1, 1),
            bneck_conf(40, 5, 240, 40, True, "HS", 1, 1),
            bneck_conf(40, 5, 120, 48, True, "HS", 1, 1),
            bneck_conf(48, 5, 144, 48, True, "HS", 1, 1),
            bneck_conf(48, 5, 288, 96 // reduce_divider, True, "HS", 2, dilation),  # C4
            bneck_conf(96 // reduce_divider, 5, 576 // reduce_divider, 96 // reduce_divider, True, "HS", 1, dilation),
            bneck_conf(96 // reduce_divider, 5, 576 // reduce_divider, 96 // reduce_divider, True, "HS", 1, dilation),
        ]
        last_channel = adjust_channels(1024 // reduce_divider)  # C5
    else:
        raise ValueError("Unsupported model type {}".format(arch))

    return inverted_residual_setting, last_channel


def _mobilenet_v3_model(
    arch: str,
    inverted_residual_setting: List[InvertedResidualConfig],
    last_channel: int,
    pretrained: bool,
    progress: bool,
    **kwargs: Any
):
    model = MobileNetV3(inverted_residual_setting, last_channel, **kwargs)
    if pretrained:
        if model_urls_mobilev3.get(arch, None) is None:
            raise ValueError("No checkpoint is available for model type {}".format(arch))
        state_dict = load_state_dict_from_url(model_urls_mobilev3[arch], progress=progress)
        model.load_state_dict(state_dict)
    return model


def mobilenet_v3_large(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> MobileNetV3:
    """
    Constructs a large MobileNetV3 architecture from
    `"Searching for MobileNetV3" <https://arxiv.org/abs/1905.02244>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    arch = "mobilenet_v3_large"
    inverted_residual_setting, last_channel = _mobilenet_v3_conf(arch, kwargs)
    return _mobilenet_v3_model(arch, inverted_residual_setting, last_channel, pretrained, progress, **kwargs)


def mobilenet_v3_small(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> MobileNetV3:
    """
    Constructs a small MobileNetV3 architecture from
    `"Searching for MobileNetV3" <https://arxiv.org/abs/1905.02244>`_.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    arch = "mobilenet_v3_small"
    inverted_residual_setting, last_channel = _mobilenet_v3_conf(arch, kwargs)
    return _mobilenet_v3_model(arch, inverted_residual_setting, last_channel, pretrained, progress, **kwargs)

# ----------------------------- param change -------------------------------------


def l1_prune(param, rate, device):
    l1_prune_ = prune.L1Unstructured(rate)
    default_mask = torch.ones(param.shape).to(device)
    mask = l1_prune_.compute_mask(param, default_mask).to(device)
    mask = torch.flatten(mask)
    param = torch.flatten(param).unsqueeze(0)
    arg = torch.where(mask == 1)
    param = torch.index_select(param, 1, arg[0])
    return param


def display_shape_x(param, base_size):
    c = 0
    d = 0
    for j in range(len(list(param))):
        if len(param[str(list(param)[j])].shape) == 4 or len(param[str(list(param)[j])].shape) == 3:
            param_view = clip_image_x(l1_prune(param[str(list(param)[j])].to(device), 0.8, device))
            if c == 0:
                param_c_all = param_view
            else:
                param_c_all = torch.cat([param_c_all, param_view], dim=1)
            c += 1
        if len(param[str(list(param)[j])].shape) == 2:
            param_view = clip_image_x(l1_prune(param[str(list(param)[j])].to(device), 0.8, device))
            if d == 0:
                param_d_all = param_view
            else:
                param_d_all = torch.cat([param_d_all, param_view], dim=1)
            d += 1
    little_c = param_c_all[0, base_size**2 * int(param_c_all.shape[1] / base_size**2):-1].unsqueeze(0)
    # param_2 = param_c_all[:base_size**2 * int(param_c_all.shape[0] / base_size**2)]
    little_l = param_d_all[0, base_size**2 * int(param_d_all.shape[1] / base_size**2):-1].unsqueeze(0)
    # param_3 = param_d_all[:base_size**2 * int(param_d_all.shape[0] / base_size**2)]
    if c != 0:
        if int(param_c_all.shape[1] / base_size**2) == 0:
            zeros = torch.zeros(size=(1, base_size * base_size)).to(device)
            zeros[:, :param_c_all.shape[1]] = param_c_all[0]
            param_2 = zeros
        else:
            param_2 = param_c_all[:, :base_size**2 * int(param_c_all.shape[1] / base_size**2)]
        param_c_map = torch.reshape(param_2,
                                    (1,
                                     int(param_2.shape[1] / base_size**2),
                                     int(math.sqrt(base_size**2)),
                                     int(math.sqrt(base_size**2))))
    if d != 0:
        if int(param_d_all.shape[1] / base_size**2) == 0:
            zeros = torch.zeros(size=(1, base_size * base_size)).to(device)
            zeros[:, :param_d_all.shape[1]] = param_d_all[0]
            param_3 = zeros
        else:
            param_3 = param_d_all[:, :base_size**2 * int(param_d_all.shape[1] / base_size**2)]
        param_d_map = torch.reshape(param_3,
                                    (1,
                                     int(param_3.shape[1] / base_size**2),
                                     int(math.sqrt(base_size**2)),
                                     int(math.sqrt(base_size**2))))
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
    # return param_c_map, param_d_map, param_map
    return param_c_map, param_d_map, little_c, little_l
# --------------------------------------------------------------------------------


def display_shape_for_NLP(param, base_size):
    c = 0
    d = 0
    for j in range(len(list(param))):
        if len(param[str(list(param)[j])].shape) == 2:
            param_view = clip_image_x(l1_prune(param[str(list(param)[j])].to(device), 0.8, device))
            if d == 0:
                param_d_all = param_view
            else:
                param_d_all = torch.cat([param_d_all, param_view], dim=1)
            d += 1
    little_l = param_d_all[0, base_size**2 * int(param_d_all.shape[1] / base_size**2):-1].unsqueeze(0)
    # param_3 = param_d_all[:base_size**2 * int(param_d_all.shape[0] / base_size**2)]
    if d != 0:
        if int(param_d_all.shape[1] / base_size**2) == 0:
            zeros = torch.zeros(size=(1, base_size * base_size)).to(device)
            zeros[:, :param_d_all.shape[1]] = param_d_all[0]
            param_3 = zeros
        else:
            param_3 = param_d_all[:, :base_size**2 * int(param_d_all.shape[1] / base_size**2)]
        param_d_map = torch.reshape(param_3,
                                    (1,
                                     int(param_3.shape[1] / base_size**2),
                                     int(math.sqrt(base_size**2)),
                                     int(math.sqrt(base_size**2))))
    # print(param_c_map.shape, ', ', param_d_map.shape)
    elif d != 0 and c == 0:
        # param_map = param_d_map.to(device)
        param_c_map = torch.zeros((1, 1, 512, 512)).to(device)
    # return param_c_map, param_d_map, param_map
    return param_d_map, little_l
# --------------------------------------------------------------------------------


class Dense(nn.Module):
    def __init__(self, in_features, out_features, activation='relu', kernel_initializer='he_normal'):
        super(Dense, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        self.kernel_initializer = kernel_initializer

        self.linear = nn.Linear(in_features, out_features)
        # initialization
        if kernel_initializer == 'he_normal':
            nn.init.kaiming_normal_(self.linear.weight)
        else:
            raise NotImplementedError

    def forward(self, inputs):
        outputs = self.linear(inputs)
        if self.activation is not None:
            if self.activation == 'relu':
                outputs = nn.SELU(inplace=True)(outputs)
                # outputs = nn.Sigmoid()(outputs)
        return outputs


class Conv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, activation='relu', strides=1):
        super(Conv2D, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.activation = activation
        self.strides = strides

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, strides, int((kernel_size-1)/2))
        # default: using he_normal as the kernel initializer
        nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, inputs):
        outputs = self.conv(inputs)
        if self.activation is not None:
            if self.activation == 'relu':
                outputs = nn.ReLU(inplace=True)(outputs)
            else:
                raise NotImplementedError
        return outputs


class ConvReMP(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)):
        super(ConvReMP, self).__init__()
        self.conv_re_mp = nn.Sequential(nn.Conv2d(in_channels,
                                                  out_channels,
                                                  kernel_size=kernel_size, stride=stride, padding=padding),
                                        nn.ReLU(inplace=True))

    def forward(self, in_put):
        out = self.conv_re_mp(in_put)
        return out


class LinearTest(nn.Module):
    def __init__(self):
        super(LinearTest, self).__init__()
        self.linear_in = nn.Linear(in_features=1, out_features=5)
        self.activation_in = nn.ReLU()
        self.linear_1 = nn.Linear(in_features=5, out_features=5)
        self.activation_1 = nn.ReLU()
        self.linear_2 = nn.Linear(in_features=5, out_features=5)
        self.activation_2 = nn.ReLU()
        self.linear_out = nn.Linear(in_features=5, out_features=1)

    def forward(self, in_put):
        x = self.linear_in(in_put)
        x = self.activation_in(x)
        x = self.linear_1(x)
        x = self.activation_1(x)
        x = self.linear_2(x)
        x = self.activation_2(x)
        x = self.linear_out(x)


class MyConvNet(nn.Module):
    def __init__(self):
        super(MyConvNet, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
                                   nn.ReLU(),
                                   nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv2 = nn.Sequential(nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=0),
                                   nn.ReLU(),
                                   nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv3 = nn.Sequential(nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
                                   nn.ReLU())
        self.classifier = nn.Sequential(nn.Linear(64*6*6, 256),
                                        nn.ReLU(),
                                        nn.Linear(256, 128),
                                        nn.ReLU(),
                                        nn.Linear(128, 10))

    def forward(self, in_put):
        x = self.conv1(in_put)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        out_put = self.classifier(x)
        return out_put


class MyEmbedNet(nn.Module):
    def __init__(self):
        super(MyEmbedNet, self).__init__()
        self.conv1 = Conv2D(in_channels=1, out_channels=8, kernel_size=3)
        self.conv2 = Conv2D(in_channels=8, out_channels=64, kernel_size=3)
        self.conv3 = Conv2D(in_channels=64, out_channels=128, kernel_size=3)
        self.conv4 = Conv2D(in_channels=128, out_channels=64, kernel_size=3)
        self.conv5 = Conv2D(in_channels=64, out_channels=8, kernel_size=3)
        self.conv6 = Conv2D(in_channels=8, out_channels=1, kernel_size=3)

    def forward(self, in_put):
        x = self.conv1(in_put)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x)
        return x


class Net_1(nn.Module):
    def __init__(self, blocks, dense):
        super(Net_1, self).__init__()
        self.conv1 = ConvReMP(3, dense)
        layer = []
        for i in range(1, blocks):
            layer.append(nn.Sequential(ConvReMP(i*dense, (i+1)*dense)))
        self.hidden_layer = nn.Sequential(*layer)
        self.avg_pool = nn.AdaptiveAvgPool2d(output_size=(7, 7))
        self.flatten = nn.Flatten()
        self.linear1 = Dense(in_features=blocks*dense*49, out_features=512)
        self.linear2 = Dense(in_features=512, out_features=10)

    def forward(self, in_put):
        x = self.conv1(in_put)
        x = self.hidden_layer(x)
        x = self.avg_pool(x)
        x = self.flatten(x)
        x = self.linear1(x)
        out_put = self.linear2(x)

        return out_put


class Net_2(nn.Module):
    def __init__(self, blocks, dense):
        super(Net_2, self).__init__()
        self.conv1 = ConvReMP(3, dense)
        layer = []
        for i in range(1, blocks):
            layer.append(nn.Sequential(ConvReMP(dense, dense)))
        self.hidden_layer = nn.Sequential(*layer)
        self.avg_pool = nn.AdaptiveAvgPool2d(output_size=(7, 7))
        self.flatten = nn.Flatten()
        self.linear1 = Dense(in_features=dense*49, out_features=512)
        self.linear2 = Dense(in_features=512, out_features=10)

    def forward(self, in_put):
        x = self.conv1(in_put)
        x = self.hidden_layer(x)
        x = self.avg_pool(x)
        x = self.flatten(x)
        x = self.linear1(x)
        out_put = self.linear2(x)

        return out_put


class HashCreate(nn.Module):
    def __init__(self):
        super(HashCreate, self).__init__()
        self.linear1 = Dense(in_features=252, out_features=1024)
        self.linear2 = Dense(in_features=1024, out_features=2048)
        self.linear3 = Dense(in_features=2048, out_features=512)
        self.linear4 = Dense(in_features=512, out_features=50)

    def forward(self, in_put):
        x = self.linear1(in_put)
        x = self.linear2(x)
        x = self.linear3(x)
        x = self.linear4(x)
        return x


class Flatten(nn.Module):
    def __init__(self):
        super(Flatten, self).__init__()

    def forward(self, input):
        size = 1
        for i in range(len(input.shape)):
            size *= input.shape[i]
        return input.view(size)


class VggTrain(nn.Module):
    def __init__(self, number, operation):
        super(VggTrain, self).__init__()
        # self.pre_conv = Conv2D(in_channels=1, out_channels=3, kernel_size=3, strides=1)
        # self.classifier_ = Dense(in_features=1000, out_features=10)
        if operation == 'relu':
            if number == 11:
                self.vgg = models.vgg11(pretrained=True)
            elif number == 13:
                self.vgg = models.vgg13(pretrained=True)
            elif number == 16:
                self.vgg = models.vgg16(pretrained=True)
            elif number == 19:
                self.vgg = models.vgg19(pretrained=True)
        elif operation == 'selu':
            if number == 11:
                self.vgg = vgg11(pretrained=True)
            elif number == 13:
                self.vgg = vgg13(pretrained=True)
            elif number == 16:
                self.vgg = vgg16(pretrained=True)
            elif number == 19:
                self.vgg = vgg19(pretrained=True)
        elif operation == 'BN':
            if number == 11:
                self.vgg = models.vgg11_bn(pretrained=True)
            elif number == 13:
                self.vgg = models.vgg13_bn(pretrained=True)
            elif number == 16:
                self.vgg = models.vgg16_bn(pretrained=True)
            elif number == 19:
                self.vgg = models.vgg19_bn(pretrained=True)
        elif operation == 'add_connect':
            if number == 11:
                self.vgg = models.vgg11(pretrained=True)
            elif number == 13:
                self.vgg = models.vgg13(pretrained=True)
            elif number == 16:
                self.vgg = models.vgg16(pretrained=True)
            elif number == 19:
                self.vgg = models.vgg19(pretrained=True)
            self.classifier_ = nn.Sequential(Dense(in_features=1000, out_features=1024),
                                             Dense(in_features=1024, out_features=512),
                                             Dense(in_features=512, out_features=10))

    def forward(self, in_put):
        # up_sample = nn.UpsamplingBilinear2d((32, 32))
        up_sample = nn.UpsamplingBilinear2d((228, 228))
        in_put = up_sample(in_put)
        # in_put = self.pre_conv(in_put)
        out_put = self.vgg(in_put)
        # out_put = self.classifier_(out_put)
        return out_put


class ResnetTrain(nn.Module):
    def __init__(self, number, operation):
        super(ResnetTrain, self).__init__()
        # self.pre_conv = Conv2D(in_channels=1, out_channels=3, kernel_size=3, strides=1)
        # self.classifier_ = Dense(in_features=1000, out_features=10)
        if operation == 'relu':
            if number == 18:
                self.resnet = models.resnet18(pretrained=True)
            elif number == 34:
                self.resnet = models.resnet34(pretrained=True)
            elif number == 50:
                self.resnet = models.resnet50(pretrained=True)
            elif number == 101:
                self.resnet = models.resnet101(pretrained=True)
            elif number == 152:
                self.resnet = models.resnet152(pretrained=True)
        elif operation == 'selu':
            if number == 18:
                self.resnet = resnet18(pretrained=True)
            elif number == 34:
                self.resnet = resnet34(pretrained=True)
            elif number == 50:
                self.resnet = resnet50(pretrained=True)
            elif number == 101:
                self.resnet = resnet101(pretrained=True)
            elif number == 152:
                self.resnet = resnet152(pretrained=True)
        elif operation == 'No_BN':
            if number == 18:
                self.resnet = no_bn_resnet18(pretrained=False)
            elif number == 34:
                self.resnet = no_bn_resnet34(pretrained=False)
            elif number == 50:
                self.resnet = no_bn_resnet50(pretrained=False)
            elif number == 101:
                self.resnet = no_bn_resnet101(pretrained=False)
            elif number == 152:
                self.resnet = no_bn_resnet152(pretrained=False)
        elif operation == 'add_connect':
            if number == 18:
                self.resnet = models.resnet18(pretrained=True)
            elif number == 34:
                self.resnet = models.resnet34(pretrained=True)
            elif number == 50:
                self.resnet = models.resnet50(pretrained=True)
            elif number == 101:
                self.resnet = models.resnet101(pretrained=True)
            elif number == 152:
                self.resnet = models.resnet152(pretrained=True)
            self.classifier_ = nn.Sequential(Dense(in_features=1000, out_features=1024),
                                             Dense(in_features=1024, out_features=512),
                                             Dense(in_features=512, out_features=10))

    def forward(self, in_put):
        # up_sample = nn.UpsamplingBilinear2d((32, 32))
        up_sample = nn.UpsamplingBilinear2d((228, 228))
        in_put = up_sample(in_put)
        # in_put = self.pre_conv(in_put)
        out_put = self.resnet(in_put)
        # out_put = self.classifier_(out_put)
        return out_put


class InceptionTrain(nn.Module):
    def __init__(self):
        super(InceptionTrain, self).__init__()
        self.inception = models.inception_v3()
        self.classifier_ = Dense(in_features=1000, out_features=10)

    def forward(self, in_put):
        up_sample = nn.UpsamplingBilinear2d((299, 299))
        in_put = up_sample(in_put)
        x = self.inception(in_put)
        out_put = self.classifier_(x[0])
        return out_put


class MobileTrain(nn.Module):
    def __init__(self, number, operation):
        super(MobileTrain, self).__init__()
        # self.pre_conv = Conv2D(in_channels=1, out_channels=3, kernel_size=3, strides=1)
        # self.classifier_ = Dense(in_features=1000, out_features=10)
        if operation == 'relu':
            if number == 2:
                self.mobile_net = models.mobilenet_v2(pretrained=True)
            elif number == 3:
                self.mobile_net = models.mobilenet_v3_small(pretrained=True)
            elif number == 4:
                self.mobile_net = models.mobilenet_v3_large(pretrained=True)
        elif operation == 'no_bn':
            if number == 2:
                self.mobile_net = no_bn_mobilenet_v2(pretrained=False)
        elif operation == 'selu':
            if number == 2:
                self.mobile_net = mobilenet_v2(pretrained=True)
            elif number == 3:
                self.mobile_net = mobilenet_v3_small(pretrained=True)
            elif number == 4:
                self.mobile_net = mobilenet_v3_large(pretrained=True)
        elif operation == 'add_connect':
            if number == 2:
                self.mobile_net = models.mobilenet_v2(pretrained=True)
            elif number == 3:
                self.mobile_net = models.mobilenet_v3_small(pretrained=True)
            elif number == 4:
                self.mobile_net = models.mobilenet_v3_large(pretrained=True)
            self.classifier_ = nn.Sequential(Dense(in_features=1000, out_features=1024),
                                             Dense(in_features=1024, out_features=512),
                                             Dense(in_features=512, out_features=10))

    def forward(self, in_put):
        # up_sample = nn.UpsamplingBilinear2d((32, 32))
        up_sample = nn.UpsamplingBilinear2d((224, 224))
        in_put = up_sample(in_put)
        # in_put = self.pre_conv(in_put)
        out_put = self.mobile_net(in_put)
        # out_put = self.classifier_(out_put)
        return out_put


class ShuffleTrain(nn.Module):
    def __init__(self, number, operation):
        super(ShuffleTrain, self).__init__()
        self.pre_conv = Conv2D(in_channels=1, out_channels=3, kernel_size=3, strides=1)
        self.classifier_ = Dense(in_features=1000, out_features=10)
        if operation == 'relu':
            if number == 1:
                self.shuffle_net = models.shufflenet_v2_x0_5(pretrained=True)
            elif number == 2:
                self.shuffle_net = models.shufflenet_v2_x1_0(pretrained=True)
            elif number == 3:
                self.shuffle_net = models.shufflenet_v2_x1_5(pretrained=True)
            elif number == 4:
                self.shuffle_net = models.shufflenet_v2_x2_0(pretrained=True)
        elif operation == 'selu':
            if number == 1:
                self.shuffle_net = shufflenet_v2_x0_5(pretrained=True)
            elif number == 2:
                self.shuffle_net = shufflenet_v2_x1_0(pretrained=True)
        elif operation == 'no_bn':
            if number == 1:
                self.shuffle_net = no_bn_shufflenet_v2_x0_5(pretrained=False)
            elif number == 2:
                self.shuffle_net = no_bn_shufflenet_v2_x1_0(pretrained=False)
        elif operation == 'add_connect':
            if number == 1:
                self.shuffle_net = models.shufflenet_v2_x0_5(pretrained=True)
            elif number == 2:
                self.shuffle_net = models.shufflenet_v2_x1_0(pretrained=True)
            elif number == 3:
                self.shuffle_net = models.shufflenet_v2_x1_5(pretrained=True)
            elif number == 4:
                self.shuffle_net = models.shufflenet_v2_x2_0(pretrained=True)
            self.classifier_ = nn.Sequential(Dense(in_features=1000, out_features=128),
                                             Dense(in_features=128, out_features=64),
                                             Dense(in_features=64, out_features=10))

    def forward(self, in_put):
        up_sample = nn.UpsamplingBilinear2d((32, 32))
        in_put = up_sample(in_put)
        in_put = self.pre_conv(in_put)
        out_put = self.shuffle_net(in_put)
        # out_put = self.classifier_(out_put)
        return out_put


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

    def forward(self, inputs):
        for i in range(self.numbers):
            if i == 0:
                out = create_new_fast_conv_1(layer_old=self.layer[i], in_put=inputs)
            else:
                out = torch.cat([out, create_new_fast_conv_1(layer_old=self.layer[i], in_put=inputs)], dim=1)
        return out


class LinearEncoderNew(nn.Module):
    def __init__(self):
        super(LinearEncoderNew, self).__init__()
        self.linear_1 = Dense(in_features=60000, out_features=2048)
        self.part_1 = nn.Sequential(Dense(in_features=2048, out_features=2048),
                                    Dense(in_features=2048, out_features=2048),
                                    Dense(in_features=2048, out_features=2048))
        self.part_2 = nn.Sequential(Dense(in_features=2048, out_features=1024),
                                    Dense(in_features=1024, out_features=512),
                                    Dense(in_features=512, out_features=50))

    def forward(self, in_put):
        x = create_new_fast_linear(self.linear_1, in_put, in_put.shape[1], 2048)
        part_1_out = self.part_1(x)
        part_2_out = self.dense_3(x)
        return part_1_out, part_2_out


class LinearDecoderNew(nn.Module):
    def __init__(self):
        super(LinearDecoderNew, self).__init__()
        self.decoder = nn.Sequential(Dense(in_features=2048, out_features=2048),
                                     Dense(in_features=2048, out_features=2048),
                                     Dense(in_features=4096, out_features=4096),
                                     Dense(in_features=4096, out_features=4096))
        self.dense_6 = Dense(in_features=4096, out_features=60000)

    def forward(self, in_put, shape):
        x = self.decoder(in_put)
        x = create_new_fast_linear(layer_old=self.dense_6, in_put=x, length_1=x.shape[1], length_2=shape)
        return x


class CompressLinearNew(nn.Module):
    def __init__(self):
        super(CompressLinearNew, self).__init__()
        self.encoder = LinearEncoderNew()
        self.decoder = LinearDecoderNew()

    def forward(self, code, mode):
        if mode == 0:
            out_put_1 = self.encoder.part_1(code)
            recover = self.decoder(out_put_1, code.shape[1])
            out_put_2 = self.encoder(recover)
            hash_code = torch.ones((1, 50)).to(device)
        else:
            out_put_1 = self.encoder.part_1(code)
            hash_code = self.encoder.part_2(out_put_1)
            recover = self.decoder(out_put_1, code.shape[1])
            out_put_2 = self.encoder(recover)
        return out_put_1, out_put_2, hash_code


class ConvEncoderNew(nn.Module):
    def __init__(self):
        super(ConvEncoderNew, self).__init__()
        self.conv_1 = Con2DDense(in_channels=400, out_channels=128, numbers=4, stride=1)
        self.conv_2 = Con2DDense(in_channels=128*4, out_channels=64, numbers=4, stride=1)
        self.conv_3 = Con2DDense(in_channels=64*4, out_channels=64, numbers=2, stride=1)
        self.max_pool = nn.MaxPool2d((4, 4))
        self.conv_4 = Conv2D(in_channels=64*2, out_channels=128)

    def forward(self, in_put):
        x = self.conv_1(in_put)
        x = self.conv_2(x)
        x = self.conv_3(x)
        x = self.max_pool(x)
        x = self.conv_4(x)
        return x


class ConvDecoderNew(nn.Module):
    def __init__(self):
        super(ConvDecoderNew, self).__init__()
        self.conv_1 = Con2DDense(in_channels=128, out_channels=64, numbers=4, stride=1)
        self.Up_sample_1 = nn.UpsamplingBilinear2d(scale_factor=(2, 2))
        self.conv_2 = Con2DDense(in_channels=64*4, out_channels=128, numbers=4, stride=1)
        self.Up_sample_2 = nn.UpsamplingBilinear2d(scale_factor=(2, 2))
        self.conv_3 = Con2DDense(in_channels=128*4, out_channels=128, numbers=2, stride=1)
        self.conv_4 = Conv2D(in_channels=128*2, out_channels=200)

    def forward(self, in_put, shape):
        x = self.conv_1(in_put)
        x = self.Up_sample_1(x)
        x = self.conv_2(x)
        x = self.Up_sample_2(x)
        x = self.conv_3(x)
        x = create_new_fast_conv_2(layer_old=self.conv_4, in_put=x, message_length=shape)
        return x


class CompressModel(nn.Module):
    def __init__(self):
        super(CompressModel, self).__init__()
        self.encoder = ConvEncoderNew()
        self.decoder = ConvDecoderNew()

    def forward(self, in_put):
        compressed = self.encoder(in_put)
        out_data = self.decoder(compressed, in_put.shape[0])
        return out_data


class HashModel(nn.Module):
    def __init__(self):
        super(HashModel, self).__init__()
        self.conv_encoder = ConvEncoderNew()
        self.linear_encoder = LinearEncoderNew()
        self.conv_1 = Conv2D(in_channels=800, out_channels=256)
        self.conv_2 = Conv2D(in_channels=256, out_channels=128)
        self.conv_3 = Conv2D(in_channels=128, out_channels=128)
        self.max_pool = nn.MaxPool2d((2, 2))
        self.conv_4 = Conv2D(in_channels=128, out_channels=128)
        self.conv_5 = Conv2D(in_channels=128, out_channels=64)
        self.conv_6 = Conv2D(in_channels=64, out_channels=64)
        self.ada_pool = nn.AdaptiveAvgPool2d((7, 7))
        self.linear_1 = Dense(in_features=49*64, out_features=50)

    def forward(self, c_param, l_param):
        c_x = self.conv_encoder(c_param)
        l_x = self.linear_encoder(l_param)
        x = torch.cat([c_x, l_x], dim=1)
        x = create_new_fast_conv_1(self.conv_1, in_put=x)
        x = self.conv_2(x)
        x = self.conv_3(x)
        x = self.max_pool(x)
        x = self.conv_4(x)
        x = self.conv_5(x)
        x = self.conv_6(x)
        x = self.ada_pool(x)
        x = torch.flatten(x)
        x = self.linear_1(x)
        return x


# def flowers_trainset_create(path, rate):
#     numbers = len(os.listdir(path + 'daisy/'))
#     daisy = torch.Tensor(trainset.trainset_all(path=path + 'daisy/', size=128, number=numbers))
#     label_daisy = torch.ones(size=(1, numbers))
#     train_daisy = daisy[:int(numbers*rate)]
#     train_label_daisy = label_daisy[:, :int(numbers*rate)]
#     test_daisy = daisy[int(numbers*rate):numbers]
#     test_label_daisy = label_daisy[:, int(numbers*rate):numbers]
#
#     numbers = len(os.listdir(path + 'dandelion/'))
#     dandelion = torch.Tensor(trainset.trainset_all(path=path + 'dandelion/', size=128, number=numbers))
#     label_dandelion = torch.ones(size=(1, numbers))+1
#     train_dandelion = dandelion[:int(numbers*rate)]
#     train_label_dandelion = label_dandelion[:, :int(numbers*rate)]
#     test_dandelion = dandelion[int(numbers*rate):numbers]
#     test_label_dandelion = label_dandelion[:, int(numbers*rate):numbers]
#
#     numbers = len(os.listdir(path + 'roses/'))
#     roses = torch.Tensor(trainset.trainset_all(path=path + 'roses/', size=128, number=numbers))
#     label_roses = torch.ones(size=(1, numbers))+2
#     train_roses = roses[:int(numbers*rate)]
#     train_label_roses = label_roses[:, :int(numbers*rate)]
#     test_roses = roses[int(numbers*rate):numbers]
#     test_label_roses = label_roses[:, int(numbers*rate):numbers]
#
#     numbers = len(os.listdir(path + 'sunflowers/'))
#     sunflowers = torch.Tensor(trainset.trainset_all(path=path + 'sunflowers/', size=128, number=numbers))
#     label_sunflowers = torch.ones(size=(1, numbers))+3
#     train_sunflowers = sunflowers[:int(numbers*rate)]
#     train_label_sunflowers = label_sunflowers[:, :int(numbers*rate)]
#     test_sunflowers = sunflowers[int(numbers*rate):numbers]
#     test_label_sunflowers = label_sunflowers[:, int(numbers*rate):numbers]
#
#     numbers = len(os.listdir(path + 'tulips/'))
#     tulips = torch.Tensor(trainset.trainset_all(path=path + 'tulips/', size=128, number=numbers))
#     label_tulips = torch.ones(size=(1, numbers))+4
#     train_tulips = tulips[:int(numbers*rate)]
#     train_label_tulips = label_tulips[:, :int(numbers*rate)]
#     test_tulips = tulips[int(numbers*rate):numbers]
#     test_label_tulips = label_tulips[:, int(numbers*rate):numbers]
#
#     train_data = torch.cat([train_daisy, train_dandelion, train_roses, train_sunflowers, train_tulips], dim=0)
#     train_label = torch.cat([train_label_daisy, train_label_dandelion, train_label_roses,
#                        train_label_sunflowers, train_label_tulips], dim=1)
#     train_data_all = [train_data, train_label.squeeze(0)]
#
#     test_data = torch.cat([test_daisy, test_dandelion, test_roses, test_sunflowers, test_tulips], dim=0)
#     test_label = torch.cat([test_label_daisy, test_label_dandelion, test_label_roses,
#                        test_label_sunflowers, test_label_tulips], dim=1)
#     test_data_all = [test_data, test_label.squeeze(0)]
#     return train_data_all, test_data_all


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
        out_put = (layer_l_viewed.mm(torch.transpose(in_put[i, :].squeeze(0), 1, 0)) + layer_b_viewed)
        if i == 0:
            out_all = out_put.unsqueeze(0)
        else:
            out_all = torch.cat([out_all, out_put.unsqueeze(0)], dim=0)
    return torch.transpose(out_all, 2, 1).squeeze(1)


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


# def train_model(model, train_data_loader, train_rate, criterion, optimizer, num_epochs=25):
#     batch_num = len(train_data_loader)
#     train_batch_num = round(batch_num*train_rate)
#     best_model_wts = copy.deepcopy(model.state_dict())
#     best_acc = 0.0
#     train_loss_all = []
#     train_acc_all = []
#     val_loss_all = []
#     val_acc_all = []
#     since = time.time()
#     for epoch in range(num_epochs):
#         print('_'*10)
#         print('Epoch {}/{}'.format(epoch, num_epochs))
#         train_loss = 0.0
#         train_acc = 0.0
#         train_num = 0
#         val_loss = 0.0
#         val_acc = 0.0
#         val_num = 0
#         for step, (b_x, b_y) in enumerate(train_data_loader):
#             b_x = b_x.to(device)
#             b_y = b_y.to(device)
#             if step < train_batch_num:
#                 model.train()
#                 out_put = model(b_x)
#                 pre_lab = torch.argmax(out_put, 1)
#                 loss = criterion(out_put, b_y)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#                 train_loss += loss.item() * b_x.size(0)
#                 train_acc += torch.sum(pre_lab == b_y.data)
#                 train_num += b_x.size(0)
#             else:
#                 model.eval()
#                 out_put = model(b_x)
#                 pre_lab = torch.argmax(out_put, 1)
#                 loss = criterion(out_put, b_y)
#                 val_loss += loss.item() * b_x.size(0)
#                 val_acc += torch.sum(pre_lab == b_y.data)
#                 val_num += b_x.size(0)
#         train_loss_all.append(train_loss / train_num)
#         train_acc_all.append(train_acc.double().item() / train_num)
#         val_loss_all.append(val_loss / val_num)
#         val_acc_all.append(val_acc.double().item() / val_num)
#         print('{} Train Loss:{:.4f} Train Acc: {:.4f}'.format(epoch, train_loss_all[-1], train_acc_all[-1]))
#         print('{} Val Loss:{:.4f} Val Acc: {:.4f}'.format(epoch, val_loss_all[-1], val_acc_all[-1]))
#         torch.save(model, './models/classifier_epoch_' + str(epoch+1) + '.pkl')
#         if val_acc_all[-1] > best_acc:
#             best_acc = val_acc_all[-1]
#             best_model_wts = copy.deepcopy(model.state_dict())
#         time_use = time.time() - since
#         print("Train and val complete in {:.0f}m {:0f}s".format(time_use // 60, time_use % 60))
#     utils.write_losses_test('./val_loss_all.csv', val_loss_all)
#     utils.write_losses_test('./val_Acc_all.csv', val_acc_all)
#     model.load_state_dict(best_model_wts)
#     return model


def train_vgg(model, train_data_loader, test_data_loader, criterion, optimizer, num_epochs=25, save_path='./txt_data/',
              save_line=3, save_flag=1, save_number=10):
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    train_loss_all = []
    train_acc_all = []
    val_loss_all = []
    val_acc_all = []
    txt_data_all = []
    since = time.time()
    for epoch in range(num_epochs):
        print('_'*10)
        print('Epoch {}/{}'.format(epoch, num_epochs))
        train_loss = 0.0
        train_acc = 0.0
        train_num = 0
        val_loss = 0.0
        val_acc = 0.0
        val_num = 0
        for step, (images, labels) in enumerate(train_data_loader):
            images = images.to(device)
            labels = labels.to(device)
            out_put = model(images)
            pre_lab = torch.argmax(out_put, 1)
            loss = criterion(out_put, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            train_acc += torch.sum(pre_lab == labels.data)
            train_num += images.size(0)
            if epoch >= save_line and step != 0 and step % int(len(train_data_loader)/save_number) == 0:
                if save_flag == 1:
                    # c_param, l_param, little_c, little_l = display_shape_x(model.state_dict(), 512)
                    # torch.save([c_param, l_param, little_c, little_l],
                    #            save_path + '_' + str(epoch) + '_' + str(step) + '_.pkl')
                    torch.save(model, save_path + '_' + str(epoch) + '_' + str(step) + '_.pkl')
                else:
                    pass
                # param_c_map, param_l_map = display_shape_x(model.state_dict(), base_size=513)
                # if param_c_map != None and param_l_map != None:
                #     feature_c_code = feature_c_code_create(param_c_map.to(device), device)
                #     feature_l_code = feature_l_code_create(param_l_map.to(device), device)
                #     feature_mask_code = feature_code_create(torch.cat([param_c_map.to(device),
                #                                                        param_l_map.to(device)], dim=1), device)
                #     feature_code = torch.cat([feature_c_code, feature_l_code, feature_mask_code], dim=0)
                # elif param_c_map != None and param_l_map == None:
                #     feature_c_code = feature_c_code_create(param_c_map.to(device), device)
                #     # feature_l_code = feature_l_code_create(param_l_map.to(device), device)
                #     feature_mask_code = feature_code_create(param_c_map.to(device), device)
                #     feature_code = torch.cat([feature_c_code, feature_mask_code], dim=0)
                # elif param_c_map == None and param_l_map != None:
                #     # feature_c_code = feature_c_code_create(param_c_map.to(device), device)
                #     feature_l_code = feature_l_code_create(param_l_map.to(device), device)
                #     feature_mask_code = feature_code_create(param_l_map.to(device), device)
                #     feature_code = torch.cat([feature_l_code, feature_mask_code], dim=0)
                # print('feature code shape: ', feature_code.shape)
                # pca = PCA(n_components=2)
                # newX = pca.fit_transform(np.transpose(feature_code.cpu().detach().numpy(), (1, 0)))
                # PCA_score = pca.explained_variance_ratio_
                # print('PCA score: ', PCA_score)
                # if PCA_score[0] > PCA_score[1]:
                #     txt_data = newX[:, 0]
                #     # print(txt_data)
                #     # exit()
                #     txt_data_all.append(txt_data)
                # else:
                #     txt_data = newX[:, 1]
                #     txt_data_all.append(txt_data)
                # print(save_path + '_' + str(epoch) + '_' + str(step) + '_.pkl', ' is ok!')
                # print('-'*60)
            if step != 0 and step % 1000 == 0:
                print('training: {:.0f} epoch --{:.0f} steps '.format(epoch, step))
                # torch.save(model, 'I:/model_hash_3/models/vgg11_model_' + str(epoch) + '_' + str(step) + '_.pkl')
        with torch.no_grad():
            for step, (images, labels) in enumerate(test_data_loader):
                model.eval()
                images = images.to(device)
                labels = labels.to(device)
                out_put = model(images)
                pre_lab = torch.argmax(out_put, 1)
                loss = criterion(out_put, labels)
                val_loss += loss.item() * images.size(0)
                val_acc += torch.sum(pre_lab == labels.data)
                val_num += images.size(0)
                if step != 0 and step % 1000 == 0:
                    print('val: {:.0f} epoch --{:.0f} steps '.format(epoch, step))
        train_loss_all.append(train_loss / train_num)
        train_acc_all.append(train_acc.double().item() / train_num)
        val_loss_all.append(val_loss / val_num)
        val_acc_all.append(val_acc.double().item() / val_num)
        print('{} Train Loss:{:.4f} Train Acc: {:.4f}'.format(epoch, train_loss_all[-1], train_acc_all[-1]))
        print('{} Val Loss:{:.4f} Val Acc: {:.4f}'.format(epoch, val_loss_all[-1], val_acc_all[-1]))
        # torch.save(model, './models/classifier_epoch_' + str(epoch+1) + '.pkl')
        # torch.save(model, 'I:/model_hash_3/models/vgg11_model_' + str(epoch) + '_.pkl')
        if val_acc_all[-1] > best_acc:
            best_acc = val_acc_all[-1]
            best_model_wts = copy.deepcopy(model.state_dict())
        time_use = time.time() - since
        print("Train and val complete in {:.0f}m {:0f}s".format(time_use // 60, time_use % 60))
    # utils.write_losses_test('./val_loss_all.csv', val_loss_all)
    # utils.write_losses_test('./val_Acc_all.csv', val_acc_all)
    # np.savetxt(save_path, txt_data_all)
    model.load_state_dict(best_model_wts)
    return model


def test_vgg(model, test_data_loader, criterion, num_epochs=1):
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    val_loss_all = []
    val_acc_all = []
    txt_data_all = []
    val_loss = 0.0
    val_acc = 0.0
    val_num = 0
    since = time.time()
    for epoch in range(num_epochs):
        with torch.no_grad():
            for step, (images, labels) in enumerate(test_data_loader):
                model.eval()
                images = images.to(device)
                labels = labels.to(device)
                out_put = model(images)
                pre_lab = torch.argmax(out_put, 1)
                loss = criterion(out_put, labels)
                val_loss += loss.item() * images.size(0)
                val_acc += torch.sum(pre_lab == labels.data)
                val_num += images.size(0)
                if step != 0 and step % 1000 == 0:
                    print('val: {:.0f} epoch --{:.0f} steps '.format(epoch, step))
        val_loss_all.append(val_loss / val_num)
        val_acc_all.append(val_acc.double().item() / val_num)
        print('{} Val Loss:{:.4f} Val Acc: {:.4f}'.format(epoch, val_loss_all[-1], val_acc_all[-1]))
        # torch.save(model, './models/classifier_epoch_' + str(epoch+1) + '.pkl')
        # torch.save(model, 'I:/model_hash_3/models/vgg11_model_' + str(epoch) + '_.pkl')
        # if val_acc_all[-1] > best_acc:
        #     best_acc = val_acc_all[-1]
        #     best_model_wts = copy.deepcopy(model.state_dict())
        time_use = time.time() - since
        print("Train and val complete in {:.0f}m {:0f}s".format(time_use // 60, time_use % 60))
    # utils.write_losses_test('./val_loss_all.csv', val_loss_all)
    # utils.write_losses_test('./val_Acc_all.csv', val_acc_all)
    # np.savetxt(save_path, txt_data_all)
    model.load_state_dict(best_model_wts)
    return model


def train_hash_layer(model, train_data_loader, test_data_loader, criterion, optimizer, epochs=2):
    best_loss = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    train_loss_all = []
    val_loss_all = []
    since = time.time()
    for epoch in range(epochs):
        print('_' * 10)
        print('Epoch {}/{}'.format(epoch, epochs))
        train_loss = 0.0
        train_num = 0
        val_loss = 0.0
        val_num = 0
        for step, feature_code in enumerate(train_data_loader):
            feature_code = feature_code.to(device).to(torch.float32)
            hash_code = model(feature_code)
            loss_sim = torch.sigmoid(criterion(hash_code[0], hash_code[:190]))
            loss_dif = torch.sigmoid(criterion(hash_code[:190], hash_code[190:380]))
            loss = loss_sim - loss_dif
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_num += step
        with torch.no_grad():
            for step, feature_code in enumerate(test_data_loader):
                feature_code = feature_code.to(device).to(torch.float32)
                hash_code = model(feature_code)
                loss_sim = torch.sigmoid(criterion(hash_code[0], hash_code[:190]))
                loss_dif = torch.sigmoid(criterion(hash_code[:190], hash_code[190:380]))
                loss = loss_sim - loss_dif
                val_loss += loss.item()
                val_num += step
        train_loss_all.append(train_loss / train_num)
        val_loss_all.append(val_loss / val_num)
        print('{} Val Loss:{:.4f}'.format(epoch, val_loss_all[-1]))
        if epoch == 0:
            best_loss = val_loss
        elif val_loss < best_loss:
            best_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_model_wts)
            torch.save(model, 'I:/model_hash_3/hash_model/hash_layer_5.pkl')
        time_use = time.time() - since
        print("Train and val complete in {:.0f}m {:0f}s".format(time_use // 60, time_use % 60))
    model.load_state_dict(best_model_wts)
    return model


def test_model(model, test_data_loader, criterion, test_rate=0.8):
    print('_' * 10)
    test_loss = 0.0
    test_acc = 0.0
    test_num = 0
    for step, (c_x, c_y) in enumerate(test_data_loader):
        if step > test_rate*len(test_data_loader):
            c_x = c_x.to(device)
            c_y = c_y.to(device)
            model.eval()
            out_put = model(c_x)
            pre_lab = torch.argmax(out_put, 1)
            loss = criterion(out_put, c_y)
            test_loss += loss.item() * c_x.size(0)
            test_acc += torch.sum(pre_lab == c_y.data)
            test_num += c_x.size(0)
    test_loss = test_loss / test_num
    test_acc = test_acc.double().item() / test_num
    print('Val Loss:{:.4f} Val Acc: {:.4f}'.format(test_loss, test_acc))


def conv_parameter_display(model_, kernel_num):
    print('_'*10 + 'Model' + '_'*10)
    for name, param in model_.named_parameters():
        print(name)
        if name == '0.weight':
            print(param.shape)
            print(param[kernel_num[0], kernel_num[1]])
        else:
            print(param.shape)
            print(param[kernel_num[0]])
    print('_'*10 + 'End' + '_'*10)


def linear_parameter_display(model_, number):
    for name, param in model_.named_parameters():
        if name == str(number) + '.weight':
            print(name)
            print(param.shape)
            print(param[0:5, 0:5])


def conv_layer_view(layer):
    w_layer = []
    tamp = []
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if '0.weight' in name:
                param = param.cpu().detach().numpy()
                for i in range(param.shape[0]):
                    for j in range(param.shape[1]):
                        if j == 0:
                            tamp = param[i, 0]
                        else:
                            tamp = np.concatenate((tamp, param[i, j]), axis=1)
                    if i == 0:
                        w_layer = tamp
                    else:
                        w_layer = np.concatenate((w_layer, tamp), axis=0)
    return w_layer


def linear_layer_view(layer, number):
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if str(number) + '.weight' in name:
                param_ = param.cpu().detach().numpy()
                print(param_.shape)
    return param_


def anti_conv_layer_view(layer_viewed, kernel_size):
    layer = []
    tamp = []
    for i in range(int(layer_viewed.shape[0] / kernel_size)):
        for j in range(int(layer_viewed.shape[1] / kernel_size)):
            tamp.append(layer_viewed[i*kernel_size:i*kernel_size+kernel_size, j*kernel_size:j*kernel_size+kernel_size])
        layer.append(tamp)
        tamp = []
    layer = np.array(layer)
    print(layer.shape)
    return torch.Tensor(layer).cuda()


def method_1(layer):
    layer_viewed = conv_layer_view(layer)
    secret = np.random.choice([0, 0.0001], (layer_viewed.shape[0], layer_viewed.shape[1]))
    layer_viewed += secret
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if '0.weight' in name:
                param.copy_(anti_conv_layer_view(layer_viewed=layer_viewed, kernel_size=3))


def method_2(layer, number):
    layer_viewed = linear_layer_view(layer, number=number)

    secret = np.random.choice([0, 0.0001], (layer_viewed.shape[0], layer_viewed.shape[1]))
    layer_viewed += secret
    layer_viewed = torch.Tensor(layer_viewed)
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if str(number) + '.weight' in name:
                param.copy_(layer_viewed)


def mean_create(param, device):
    flatten = Flatten()
    param = flatten(param)
    param_sort, _ = torch.sort(param)
    param_sort = param_sort.unsqueeze(0).unsqueeze(0)
    param_grad = torch.conv1d(input=param_sort, weight=torch.Tensor([-1, 1]).unsqueeze(0).unsqueeze(0).to(device), bias=None)
    _, arg_sort = torch.sort(param_grad)
    arg_sort, _ = torch.sort(arg_sort[0, 0, arg_sort.shape[2]-1051:arg_sort.shape[2]-950])
    mean_hash_code = []
    for i in range(50):
        mean_hash_code.append(torch.mean(param_sort[0, 0, arg_sort[i]:arg_sort[i+1]]))
    return torch.Tensor(mean_hash_code)


def mean_create_x(param, bins, device):
    flatten = Flatten()
    param = flatten(param)
    param_sort, _ = torch.sort(param)
    param_sort = param_sort.unsqueeze(0).unsqueeze(0)
    param_grad = torch.conv1d(input=param_sort, weight=torch.Tensor([-1, 1]).unsqueeze(0).unsqueeze(0).to(device), bias=None)
    _, arg_sort = torch.sort(param_grad)
    arg_sort, _ = torch.sort(arg_sort[0, 0,
                             arg_sort.shape[2]-int(arg_sort.shape[2]*0.1):
                             arg_sort.shape[2]-int(arg_sort.shape[2]*0.1)+bins+1])
    mean_hash_code = []
    for i in range(bins):
        mean_hash_code.append(torch.mean(param_sort[0, 0, arg_sort[i]:arg_sort[i+1]]))
    return torch.Tensor(mean_hash_code)


# def display_shape_x(param, base_size):
#     flatten = Flatten()
#     c = 0
#     d = 0
#     for j in range(len(list(param))):
#         if len(param[str(list(param)[j])].shape) == 4:
#             if c == 0:
#                 param_view = flatten(param[str(list(param)[j])])
#                 param_c_all = param_view
#             else:
#                 param_view = flatten(param[str(list(param)[j])])
#                 param_c_all = torch.cat([param_c_all, param_view], dim=0)
#             c += 1
#         if len(param[str(list(param)[j])].shape) == 2:
#             if d == 0:
#                 param_view = flatten(param[str(list(param)[j])])
#                 param_d_all = param_view
#             else:
#                 param_view = flatten(param[str(list(param)[j])])
#                 param_d_all = torch.cat([param_d_all, param_view], dim=0)
#             d += 1
#     # little = param_all[base_size**2 * int(param_all.shape[0] / base_size**2):-1]
#     # param_2 = param_c_all[:base_size**2 * int(param_c_all.shape[0] / base_size**2)]
#     # little = param_all[base_size**2 * int(param_all.shape[0] / base_size**2):-1]
#     # param_3 = param_d_all[:base_size**2 * int(param_d_all.shape[0] / base_size**2)]
#     if c != 0:
#         if int(param_c_all.shape[0] / base_size**2) == 0:
#             zeros = torch.zeros(size=[base_size * base_size])
#             zeros[:param_c_all.shape[0]] = param_c_all
#             param_2 = zeros
#         else:
#             param_2 = param_c_all[:base_size**2 * int(param_c_all.shape[0] / base_size**2)]
#         param_c_map = torch.reshape(param_2,
#                                     (int(param_2.shape[0] / base_size**2),
#                                      int(math.sqrt(base_size**2)),
#                                      int(math.sqrt(base_size**2)))).unsqueeze(0)
#     if d != 0:
#         if int(param_d_all.shape[0] / base_size**2) == 0:
#             zeros = torch.zeros(size=[base_size * base_size])
#             zeros[:param_d_all.shape[0]] = param_d_all
#             param_3 = zeros
#         else:
#             param_3 = param_d_all[:base_size**2 * int(param_d_all.shape[0] / base_size**2)]
#         param_d_map = torch.reshape(param_3,
#                                     (int(param_3.shape[0] / base_size**2),
#                                      int(math.sqrt(base_size**2)),
#                                      int(math.sqrt(base_size**2)))).unsqueeze(0)
#     # print(param_c_map.shape, ', ', param_d_map.shape)
#     if c != 0 and d != 0:
#         param_map = torch.cat([param_c_map.to(device), param_d_map.to(device)], dim=1)
#     elif c != 0 and d == 0:
#         param_map = param_c_map.to(device)
#         param_d_map = None
#     elif d != 0 and c == 0:
#         param_map = param_d_map.to(device)
#         param_c_map = None
#     return param_c_map, param_d_map


# def display_shape_x_climp(param, base_size):
#     flatten = Flatten()
#     c = 0
#     d = 0
#     for j in range(len(list(param))):
#         if len(param[str(list(param)[j])].shape) == 4:
#             if c == 0:
#                 param_view = clip_image_x(flatten(param[str(list(param)[j])]))
#                 param_c_all = param_view
#             else:
#                 param_view = clip_image_x(flatten(param[str(list(param)[j])]))
#                 param_c_all = torch.cat([param_c_all, param_view], dim=0)
#             c += 1
#         if len(param[str(list(param)[j])].shape) == 2:
#             if d == 0:
#                 param_view = clip_image_x(flatten(param[str(list(param)[j])]))
#                 param_d_all = param_view
#             else:
#                 param_view = clip_image_x(flatten(param[str(list(param)[j])]))
#                 param_d_all = torch.cat([param_d_all, param_view], dim=0)
#             d += 1
#     # little = param_all[base_size**2 * int(param_all.shape[0] / base_size**2):-1]
#     # param_2 = param_c_all[:base_size**2 * int(param_c_all.shape[0] / base_size**2)]
#     # little = param_all[base_size**2 * int(param_all.shape[0] / base_size**2):-1]
#     # param_3 = param_d_all[:base_size**2 * int(param_d_all.shape[0] / base_size**2)]
#     if c != 0:
#         if int(param_c_all.shape[0] / base_size**2) == 0:
#             zeros = torch.zeros(size=[base_size * base_size])
#             zeros[:param_c_all.shape[0]] = param_c_all
#             param_2 = zeros
#         else:
#             param_2 = param_c_all[:base_size**2 * int(param_c_all.shape[0] / base_size**2)]
#         param_c_map = torch.reshape(param_2,
#                                     (int(param_2.shape[0] / base_size**2),
#                                      int(math.sqrt(base_size**2)),
#                                      int(math.sqrt(base_size**2)))).unsqueeze(0)
#     if d != 0:
#         if int(param_d_all.shape[0] / base_size**2) == 0:
#             zeros = torch.zeros(size=[base_size * base_size])
#             zeros[:param_d_all.shape[0]] = param_d_all
#             param_3 = zeros
#         else:
#             param_3 = param_d_all[:base_size**2 * int(param_d_all.shape[0] / base_size**2)]
#         param_d_map = torch.reshape(param_3,
#                                     (int(param_3.shape[0] / base_size**2),
#                                      int(math.sqrt(base_size**2)),
#                                      int(math.sqrt(base_size**2)))).unsqueeze(0)
#     # print(param_c_map.shape, ', ', param_d_map.shape)
#     if c != 0 and d != 0:
#         param_map = torch.cat([param_c_map.to(device), param_d_map.to(device)], dim=1)
#     elif c != 0 and d == 0:
#         param_map = param_c_map.to(device)
#         param_d_map = None
#     elif d != 0 and c == 0:
#         param_map = param_d_map.to(device)
#         param_c_map = None
#     return param_map


def clip_image_x(image, range=10):
    image = (image - torch.min(image)) / (torch.max(image) - torch.min(image))
    image = image*range+1
    # image = image.clamp(max=5, min=-5)
    return image
#
#
# def clip_image(image):
#     image = (image - torch.min(image)) / (torch.max(image) - torch.min(image))
#     return image
#
#
# def param_change(param, device):
#     mean_code = mean_create_x(param, device)
#     tamp = torch.abs(mean_code) + mean_code
#     tamp[tamp == 0] = 1000
#     high_arg = torch.argmin(tamp)
#     high = torch.mean(mean_code[high_arg:high_arg+2]).to(device)
#     low = torch.mean(mean_code[high_arg-2:high_arg]).to(device)
#     param[param > high] = high
#     param[param < low] = low
#     param = clip_image_x(param)
#     return param


# def feature_c_code_create(param_map, device):
#     print('param shape: ', param_map.shape)
#     flatten = torch.nn.Flatten()
#     mean_matrix = torch.Tensor([[1/9, 1/9, 1/9],
#                                 [1/9, 1/9, 1/9],
#                                 [1/9, 1/9, 1/9]]).unsqueeze(0).unsqueeze(0).to(device)
#     for i in range(param_map.shape[1]):
#         if i == 0:
#             mean_code = torch.conv2d(input=clip_image_x(param_map[0, i].unsqueeze(0).unsqueeze(0)),
#                                      weight=mean_matrix, stride=(3, 3))
#             mean_code_all = flatten(mean_code)
#         else:
#             mean_code = torch.conv2d(input=clip_image_x(param_map[0, i].unsqueeze(0).unsqueeze(0)),
#                                      weight=mean_matrix, stride=(3, 3))
#             mean_code = flatten(mean_code)
#             mean_code_all = torch.cat([mean_code_all, mean_code], dim=0)
#     mean_code_sort, _ = torch.sort(torch.reshape(mean_code_all, ([mean_code_all.shape[0]*mean_code_all.shape[1]])))
#     if int(mean_code_sort.shape[0]/(param_map.shape[2]**2)) > 5:
#         for i in range(int((mean_code_sort.shape[0]/(param_map.shape[2]**2))/5)):
#             if i == 0:
#                 tamp, _, _ = K_Means_Pytorch.KMeans(mean_code_sort[i*5*param_map.shape[2]**2:
#                                                                    (i+1)*5*param_map.shape[2]**2],
#                                                     k=252, maxIters=2)
#                 centroids = tamp.unsqueeze(0)
#             elif i == int(mean_code_sort.shape[0]/(param_map.shape[2]**2))-1:
#                 tamp, _, _ = K_Means_Pytorch.KMeans(mean_code_sort[i*5*param_map.shape[2]**2:-1],
#                                                     k=252, maxIters=2)
#                 centroids = torch.cat([centroids, tamp.unsqueeze(0)], dim=0)
#             else:
#                 tamp, _, _ = K_Means_Pytorch.KMeans(mean_code_sort[i*5*param_map.shape[2]**2:
#                                                                    (i+1)*5*param_map.shape[2]**2],
#                                                     k=252, maxIters=2)
#                 centroids = torch.cat([centroids, tamp.unsqueeze(0)], dim=0)
#     else:
#         tamp, _, _ = K_Means_Pytorch.KMeans(mean_code_sort, k=252, maxIters=2)
#         centroids = tamp.unsqueeze(0)
#     centroids = centroids.to(device)
#     param_map = param_change(param_map, device)
#     print('param map shape: ', param_map.shape)
#     for i in range(param_map.shape[1]):
#         if i == 0:
#             hist = clip_image(torch.histc(input=param_map[0, i], bins=252))
#             entropy_code = hist + 1e-5
#             entropy_code = torch.log2(1/entropy_code)*entropy_code
#             entropy_code_all = entropy_code.unsqueeze(0)
#         else:
#             hist = clip_image(torch.histc(input=param_map[0, i], bins=252))
#             entropy_code = hist + 1e-5
#             entropy_code = torch.log2(1/entropy_code)*entropy_code
#             entropy_code_all = torch.cat([entropy_code_all, entropy_code.unsqueeze(0)], dim=0)
#     feature_code = torch.cat([centroids, entropy_code_all], dim=0)
#     return feature_code
#
#
# def feature_l_code_create(param_map, device):
#     down_sample = nn.Upsample(scale_factor=(0.5, 0.5))
#     param_map = down_sample(param_map)
#     print('param shape: ', param_map.shape)
#
#     mean_code_sort, _ = torch.sort(torch.reshape(param_map,
#                                                  ([param_map.shape[0]*param_map.shape[1]*param_map.shape[2]*param_map.shape[3]])))
#     if int(mean_code_sort.shape[0]/(param_map.shape[2]**2)) > 5:
#         for i in range(int((mean_code_sort.shape[0]/(param_map.shape[2]**2))/5)):
#             if i == 0:
#                 tamp, _, _ = K_Means_Pytorch.KMeans(mean_code_sort[i*5*param_map.shape[2]**2:
#                                                                    (i+1)*5*param_map.shape[2]**2],
#                                                     k=252, maxIters=2)
#                 centroids = tamp.unsqueeze(0)
#             elif i == int(mean_code_sort.shape[0]/(param_map.shape[2]**2))-1:
#                 tamp, _, _ = K_Means_Pytorch.KMeans(mean_code_sort[i*5*param_map.shape[2]**2:-1],
#                                                     k=252, maxIters=2)
#                 centroids = torch.cat([centroids, tamp.unsqueeze(0)], dim=0)
#             else:
#                 tamp, _, _ = K_Means_Pytorch.KMeans(mean_code_sort[i*5*param_map.shape[2]**2:
#                                                                    (i+1)*5*param_map.shape[2]**2],
#                                                     k=252, maxIters=2)
#                 centroids = torch.cat([centroids, tamp.unsqueeze(0)], dim=0)
#     else:
#         tamp, _, _ = K_Means_Pytorch.KMeans(mean_code_sort, k=252, maxIters=2)
#         centroids = tamp.unsqueeze(0)
#     centroids = centroids.to(device)
#     param_map = param_change(param_map, device)
#     print('param map shape: ', param_map.shape)
#     for i in range(param_map.shape[1]):
#         if i == 0:
#             hist = clip_image(torch.histc(input=param_map[0, i], bins=252))
#             entropy_code = hist + 1e-5
#             entropy_code = torch.log2(1/entropy_code)*entropy_code
#             entropy_code_all = entropy_code.unsqueeze(0)
#         else:
#             hist = clip_image(torch.histc(input=param_map[0, i], bins=252))
#             entropy_code = hist + 1e-5
#             entropy_code = torch.log2(1/entropy_code)*entropy_code
#             entropy_code_all = torch.cat([entropy_code_all, entropy_code.unsqueeze(0)], dim=0)
#     feature_code = torch.cat([centroids, entropy_code_all], dim=0)
#     return feature_code
#
#
# def feature_code_create(param_map, device):
#     l1_prune = prune.L1Unstructured(0.8)
#     default_mask = torch.ones(param_map.shape).to(device)
#     mask = l1_prune.compute_mask(param_map, default_mask).to(device)
#     l_sum = torch.sum(mask, dim=2).to(device)
#     h_sum = torch.sum(mask, dim=3).to(device)
#     sum_ = torch.cat([torch.flatten(l_sum), torch.flatten(h_sum)], dim=0).to(device)
#     sum_ = clip_image(torch.reshape(sum_[:int(sum_.shape[0]/252)*252], (int(sum_.shape[0]/252), 252)))*10
#     return sum_


if __name__ == '__main__':
    # ----------------------------------------------
    test_model = models.mobilenet_v2(pretrained=True)
    print(test_model)
    exit()
    # ----------------------------------------------
    vgg11_1 = models.vgg11(pretrained=True)
    vgg11_relu2selu = vgg11(pretrained=True)
    resnet18_relu2selu = resnet18(pretrained=True)
    print(vgg11_1)
    print('-'*30)
    print(vgg11_relu2selu)
    print('-'*30)
    print(resnet18_relu2selu)
    exit()
    # ----------------------------------------------
    data = np.loadtxt('I:/model_hash_3/txt_data/model_code_data_1.txt')
    label_data = np.loadtxt('I:/model_hash_3/txt_data/label_1.txt')
    train_data = data[:3]
    train_label = label_data[:3]
    test_data = data[3:5]
    test_label = label_data[3:5]
    linear_svr = SVR(kernel='linear')
    linear_svr.fit(train_data, train_label)
    linear_predict = linear_svr.predict(test_data)

    mean_squared_error(linear_predict, test_label)
    mean_absolute_error(linear_predict, test_label)
    exit()
    # -----------------------------------------------
    # device = 'cpu'
    # mse_loss = nn.MSELoss()
    # train_list_proto = os.listdir('I:/model_hash_3/test_data_3/')
    # trainset_proto = list(map(lambda x: os.path.join('I:/model_hash_3/test_data_3/', x), train_list_proto))
    # param_1, _ = display_shape_x(torch.load(str(trainset_proto[0])).state_dict(), base_size=252)
    # feature_code = feature_c_code_create(param_1.to(device), device)
    # print('feature code shape', feature_code.shape)
    # pca = PCA(n_components=2)
    # newX = pca.fit_transform(feature_code.cpu().detach().numpy())
    # print(pca.explained_variance_ratio_)
    # print(newX.shape)
    # print(newX[:, 0])
    # exit()
    # trainset_len_proto = len(trainset_proto)
    # mse_loss_all = []
    # with torch.no_grad():
    #     for i in range(trainset_len_proto-1):
    #         # i += 25
    #         print(i)
    #         for j in range(trainset_len_proto-1-i):
    #             a = j + 1 + i
    #             print(a)
    #             param_1, _ = display_shape_x(torch.load(str(trainset_proto[i])).state_dict(), base_size=256)
    #             param_2, _ = display_shape_x(torch.load(str(trainset_proto[a])).state_dict(), base_size=256)
    #             param_1 = param_1.to(device)
    #             param_2 = param_2.to(device)
    #             code_1 = clip_image_x(mean_create(param_1, device))
    #             code_2 = clip_image_x(mean_create(param_2, device))
    #             mse_loss_all.append(mse_loss(code_1, code_2).item())
    #         utils.write_losses_test('I:/model_hash_3/vgg_loss_6.csv', mse_loss_all)
    #         mse_loss_all = []
    #         print(str(trainset_proto[i]), 'is ok!')
    # exit()
    # -----------------------------------------------
    # # model = torch.load('./models/classifier.pkl')
    # # conv_parameter_display(model.conv2, [10, 0])
    # # conv2_view = conv_layer_view(model.conv2)
    # # method_1(model.conv2, conv2_view)
    # # conv_parameter_display(model.conv2, [10, 0])
    # # linear_parameter_display(model.classifier, 4)
    # # method_2(model.classifier, 4)
    # # linear_parameter_display(model.classifier, 4)
    # test_data = FashionMNIST(root="./data/FashionMNIST", train=True, transform=transforms.ToTensor(), download=True)
    # test_loader = Data.DataLoader(dataset=test_data, batch_size=64, shuffle=False, num_workers=2)
    # # criterion = nn.CrossEntropyLoss()
    # # test_model(model, test_loader, test_rate=0.8, criterion=criterion)
    # mse_loss = nn.MSELoss()
    # feature_map_all = []
    # loss_all = []
    # with torch.no_grad():
    #     for i in range(25):
    #         model = torch.load('./models/classifier_epoch_' + str(i+1) + '.pkl')
    #         for step, (c_x, c_y) in enumerate(test_loader):
    #             c_x = c_x.to(device)
    #             c_y = c_y.to(device)
    #             feature_map = utils.feature_map_sum(model.state_dict(), c_x[10].unsqueeze(0), device)
    #             feature_map_all.append(feature_map)
    #             break
    #             # for i in range(feature_map.shape[0]):
    #             #     plt.subplot(1, 3, i+1)
    #             #     plt.imshow(utils.clip_image_n(feature_map[i].cpu().detach().numpy()))
    #             #     plt.title('feature map: ' + str(i+1))
    #             #     if i > 0:
    #             #         loss = mse_loss(utils.clip_image(feature_map[i]),
    #             #                         utils.clip_image(feature_map[i-1]))
    #             #         print('mse loss of ', i+1, ' is: ', loss.item())
    #             # plt.show()
    #     for i in range(25):
    #         loss_all = []
    #         for j in range(25):
    #             if j != i:
    #                 loss = mse_loss(utils.clip_image(feature_map_all[i]), utils.clip_image(feature_map_all[j]))
    #                 loss_all.append(loss.item())
    #                 print('loss of ' + str(i+1) + ' and ' + str(j+1) + ' is: ', loss.item())
    #         utils.write_losses_test('./loss_of_feature_map_2.csv', loss_all)
    exit()
