import copy
import os
import imageio
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

#########
class GetLoader(Dataset):
    def __init__(self, data_root):
        self.data = data_root
    # index是根据batchsize划分数据后得到的索引，最后将data和对应的labels进行一起返回
    def __getitem__(self, index):
        data = self.data[index]
        return data
    # 该函数返回数据大小长度，目的是DataLoader方便划分，如果不知道大小，DataLoader会一脸懵逼
    def __len__(self):
        return len(self.data)

######
def load_structures(path, num):
    structure_path = path
    strus = []
    for i in range(num):
        file = np.load(structure_path + str(i) + '.npz')
        robot_data = file.f
        structure = robot_data.arr_0
        pa_s = padding_structure(structure)
        strus.append(pa_s)
    strus = np.array(strus)
    ## 归一化
    max_value = np.max(strus)
    nor_s = ((strus / max_value) - 0.5) * 2
    stru_tensor = torch.Tensor(nor_s)
    return stru_tensor



def padding_structure(s):
    old_shape =  s.shape
    padding_size = 4
    chanel = 1
    tmp_s = np.zeros((chanel, old_shape[0] * padding_size, old_shape[1] * padding_size))
    for i in range(old_shape[0]):
        for j in range(old_shape[1]):
            for t in range(chanel):
                tmp_s[t, i * padding_size:i * padding_size + padding_size,
            j * padding_size:j * padding_size + padding_size] = s[i, j]
    return tmp_s


def load_training_data(path, num, batch_size):
    strus = load_structures(path, num)
    torch_data = GetLoader(strus)
    return DataLoader(torch_data, batch_size=batch_size, shuffle=True)


## data_type，训练数据的类型
## material,表示训练数据是材料类型矩阵
## img，表示训练数据是颜色矩阵（黑、灰、橙、蓝）
def get_img_shape(data_type):
    if data_type == 'material':
        return (1, 10, 10)
    else:
        return (1, 20, 20)




## 把structure转换长可以训练模型的数据
## 40*5*5 --> 40*1*20*20
def struture_to_traing_data(structures):
    padding_size = 4
    h = structures[0].shape[0]
    w = structures[0].shape[1]
    size = len(structures)
    ## 先归一化
    array_s = np.array(structures)
    max_value = np.max(array_s)
    nor_s = ((array_s / max_value) - 0.5)*2
    ## 然后再对数据进行扩充
    pad_s = []
    for i in range(size):
        tmp_s = np.zeros((1, h * padding_size, w * padding_size))
        s = nor_s[i]
        for i in range(h):
            for j in range(w):
                tmp_s[0, i * padding_size:i * padding_size + padding_size, j * padding_size:j * padding_size + padding_size] = s[i, j]
        pad_s.append(tmp_s)
    array_pad_s = np.array(pad_s)
    tor_pad_s = torch.Tensor(array_pad_s)
    return tor_pad_s



## 把采样的数据转换成结构数据
## fil_indx记录了不合法数据的id
## n*20*20 --> n*5*5
def samples_to_structure(data, fil_indx):
    ## 获取一些常用的值
    psize = 4
    size = data.shape[0]
    h = data.shape[2]
    w = data.shape[3]
    normal_h = int(h / psize)
    normal_w = int(w / psize)
    normal_ss = []
    for k in range(size):
        ## 如果当前数据是合法的
        if k not in fil_indx:
            ##  去掉通道
            tmp_pad_s = data[k, 0]
            normal_s = np.zeros((normal_h, normal_w))
            for i in range(normal_h):
                for j in range(normal_w):
                    tmp_ave = np.average(tmp_pad_s[i*psize:(i + 1)*psize, j*psize:(j + 1)*psize])
                    int_value = np.round(tmp_ave)
                    if int_value < 0:
                        int_value = 0
                    if int_value > 4:
                        int_value = 4
                    if int_value == -0.:
                        int_value = 0
                    normal_s[i, j] = int_value
            normal_ss.append(normal_s)
    return normal_ss



## 判断生成的形态是够合法
def filter(samples):
    ## 获取一些常用的值
    psize = 4
    size = samples.shape[0]
    h = samples.shape[2]
    w = samples.shape[3]
    voxel_num = (h/psize)*(w/psize)
    deserted_indx = []
    for k in range(size):
        ## 记录不合法的类型数量
        tmp_count = 0
        ## 去掉通道
        tmp_pad_s = samples[k, 0]
        for i in range(0, h, psize):
            for j in range(0, w, psize):
                tmp_std = np.std(tmp_pad_s[i:i+psize, j:j+psize])
                if tmp_std > 1.0:
                    tmp_count = tmp_count + 1
        if tmp_count > voxel_num / 3:
            deserted_indx.append(k)
    return deserted_indx

