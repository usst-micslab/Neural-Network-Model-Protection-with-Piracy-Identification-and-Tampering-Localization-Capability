import numpy as np
from PIL import Image, ImageOps
import os
import torch
import torch.utils.data as Data
import torch.nn.functional as F
import matplotlib.pyplot as plt
import time
import copy
import pandas as pd
from torchvision import transforms
from matplotlib import image
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def trainset_all(path, size, number):
    train_list = os.listdir(path)
    trainset = list(map(lambda x: os.path.join(path, x), train_list))
    trainset_len = len(trainset)
    # print('trainset_len: ', trainset_len)
    # print('trainset[0]: ', trainset[0])
    image = []
    for i in range(number):
        im = Image.open(trainset[i]).convert("RGB")
        # print('trainset '+str(i), ':', trainset[i])
        im = ImageOps.fit(im, (size, size))
        im = np.array(im, dtype=np.float32) / 255
        image.append(im)
    image = np.transpose(np.array(image), (0, 3, 1, 2))
    print('image.shape: ', image.shape)
    # plt.imshow(image[0])
    return image


def detector_dataset(in_path, out_path):
    fp = open(out_path, 'w', encoding='utf-8')
    train_list = os.listdir(in_path + '2017/')
    train_label_list = os.listdir(in_path + '_label/')
    trainset = list(map(lambda x: os.path.join(in_path + '2017/', x), train_list))
    trainset_label = list(map(lambda x: os.path.join(in_path + '_label/', x), train_label_list))
    train_len = len(trainset)
    for i in range(train_len):
        fp.write(str(trainset[i]) + ',')
        fp.write(str(trainset_label[i]))
        fp.write('\n')
    fp.close()


def data_txt_creat(in_path, out_path):
    detector_dataset(in_path=in_path, out_path=out_path)


def image2label(image, colormap):
    cm2lbl = np.zeros(256**3)
    for i, cm in enumerate(colormap):
        cm2lbl[(cm[0]*256+cm[1]*256+cm[2])] = i
    image = np.array(image, dtype="int64")
    ix = (image[:, :, 0]*256+image[:, :, 1]*256+image[:, :, 2])
    image2 = cm2lbl[ix]
    return image2


def rand_crop(data, label, high, width):
    im_width, im_high = data.size
    left = np.random.randint(0, im_width - width)
    top = np.random.randint(0, im_high - high)
    right = left + width
    bottom = top + high
    data = data.crop((left, top, right, bottom))
    label = label.crop((left, top, right, bottom))
    return data, label


def img_transforms(data, label, high, width, colormap):
    data, label = rand_crop(data, label, high, width)
    data_tfs = transforms.Compose([transforms.ToTensor(),
                                   transforms.Normalize([0.485, 0.456, 0.406],
                                                        [0.229, 0.224, 0.225])])
    data = data_tfs(data)
    label = torch.from_numpy(image2label(label, colormap))
    return data, label


def inv_normalize_image(data):
    rgb_mean = np.array([0.485, 0.456, 0.406])
    rgb_std = np.array([0.229, 0.224, 0.225])
    data = data.astype('float32') * rgb_std + rgb_mean
    return data.clip(0, 1)


def label2image(prelabel, colormap):
    h, w = prelabel.shape
    prelabel = prelabel.reshape(h*w, -1)
    image = np.zeros((h*w, 3), dtype="int32")
    for ii in range(len(colormap)):
        index = np.where(prelabel == ii)
        image[index, :] = colormap[ii]
    return image.reshape(h, w, 3)
    # b_x_numpy = b_x.data.numpy()
    # b_x_numpy = b_x_numpy.transpose(0, 2, 3, 1)
    # b_y_numpy = b_y.data.numpy()
    # plt.figure(figsize=(16, 6))


def read_image_path(root = "D:/ML_Data/data/voc/VOCdevkit/VOC2012/ImageSets/Segmentation/train.txt"):
    image = np.loadtxt(root, dtype=str)
    n = len(image)
    data, label = [None] * n, [None] * n
    for i, fname in enumerate(image):
        data[i] = "D:/ML_Data/data/voc/VOCdevkit/VOC2012/JPEGImages/%s.jpg"%(fname)
        label[i] = "D:/ML_Data/data/voc/VOCdevkit/VOC2012/SegmentationClass/%s.png"%(fname)
    return data, label





