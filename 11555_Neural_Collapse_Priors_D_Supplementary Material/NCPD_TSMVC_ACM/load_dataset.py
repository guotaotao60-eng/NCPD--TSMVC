from __future__ import print_function
from __future__ import absolute_import
from __future__ import with_statement
import scipy.io as sio
from sklearn.preprocessing import MinMaxScaler
import os
import torch
import numpy as np
from torch.utils.data import Dataset
import math
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
import torch.nn.functional as F
import dill

scaler = MinMaxScaler()

# def load_data(data_name, ratio, view, class_num, seed, add_noise):
#
#     filepath_1 = f'F:/code&data/Noise_train_test_data/Gaussian_noise/{data_name[:-4]}_train.pth'
#     train_dataset = torch.load(filepath_1)
#
#     filepath_2 = f'F:/code&data/Noise_train_test_data/Gaussian_noise/{data_name[:-4]}_test.pth'
#     test_dataset = torch.load(filepath_2)
#
#     train_labeled_idxs, train_unlabeled_idxs = x_u_split(data_name, class_num, ratio, train_dataset.labels)
#
#     train_labeled_dataset = ssl(train_labeled_idxs, train_dataset)
#     train_unlabeled_dataset = ssl(train_unlabeled_idxs, train_dataset)
#
#     return train_labeled_dataset, train_unlabeled_dataset, test_dataset

# def load_data(data_name, ratio, view, class_num, seed, add_noise):
#
#     Base_data = My_data('C:/Users/wangx/Desktop/code/Data/', data_name, view, 5, 0, seed, add_noise=add_noise)
#
#     train_dataset = Get_data(Base_data, 'train_test')
#     test_dataset = Get_data(Base_data, 'test')
#
#     return train_dataset, test_dataset

def load_data(data_name, ratio, view, class_num, seed, add_noise):
    Base_data = My_data('/home/msia110/GTT/NCPDTSMVC_ACM/data', data_name, view, 5, 0, seed, add_noise=add_noise)

    # train_data = Get_data(Base_data, 'all')
    train_data = Get_data(Base_data, 'train_test')

    test_dataset = Get_data(Base_data, 'test')

    train_labeled_idxs, train_unlabeled_idxs = x_u_split(data_name, class_num, ratio, train_data.labels)

    train_labeled_dataset = ssl(train_labeled_idxs, train_data)

    train_unlabeled_dataset = ssl(train_unlabeled_idxs, train_data)

    return train_labeled_dataset, train_unlabeled_dataset, test_dataset

# def load_data(data_name, ratio, view, class_num, seed, add_noise):
#
#     Base_data = My_data('C:/Users/wangx/Desktop/code/Data/', data_name, view, 5, 0, seed, add_noise=add_noise)
#
#     train_data = Get_data(Base_data, 'all')
#
#     return train_data

def data_info(dataset):

    if dataset == "ACM.mat":
        dims = [1870, 3025, 3025, 3025, 3025]
        beg = [0,1870, 4895, 7920,10945]
        end = [1870, 4895, 7920,10945,13970]
        view = 5
        data_size = 3025
        class_num = 3
    elif dataset == "Animal.mat":
        dims = [2689, 2000, 2001, 2000]
        beg = [0,2689, 4689, 6690]
        end = [2689, 4689, 6690, 8690]
        view = 4
        data_size = 11673
        class_num = 20
    elif dataset == "cifar10.mat":
        dims = [512, 2048, 1024]
        beg = [0, 512, 2560]
        end = [512, 2560, 3584]
        view = 3
        data_size = 50000
        class_num = 10
    elif dataset == "Cora.mat":
        dims = [2708, 1433,2706,2706]
        beg = [0,2708,4141,6847]
        end =[2708,4141,6847,9553]
        view = 4
        data_size = 2708
        class_num = 7
    elif dataset == "LandUse_21.mat":
        dims = [20, 59, 40]
        beg = [0, 20, 79]
        end = [20, 79, 119]
        view = 3
        data_size = 2100
        class_num = 21
    elif dataset == "MNIST_fea.mat":
        dims = [342, 1024, 64]
        beg = [0,342,1366]
        end = [342,1366, 1430]
        view = 3
        data_size = 60000
        class_num = 10
    else:
        raise NotImplementedError
    return dims, view, data_size, class_num, beg, end


def x_u_split(data_name, num_class, rate, labels):

    # # 按类别取标签数据
    # # labe_per_class = math.floor(int(len(labels) * args.rate) // args.num_class)
    labels = np.array(labels)
    labeled_idx = []
    unlabeled_idx = np.array(range(len(labels)))
    for i in range(num_class):
        idx = np.where(labels == i)[0]
        labe_per_class = math.floor(len(idx) * rate)
        idx = np.random.choice(idx, labe_per_class, False)
        
        labeled_idx.extend(idx)

    unlabeled_idx = unlabeled_idx.tolist()
    unlabeled_idx = list(set(unlabeled_idx)-set(labeled_idx))
    unlabeled_idx = np.array(unlabeled_idx)
    labeled_idx = np.array(labeled_idx)

    # assert len(labeled_idx) == args.num_labeled  # assert 关键词用语测试代码中的条件是否返回true
    #
    # if args.expand_labels or args.num_labeled < args.batch_size:
    #     num_expand_x = math.ceil(
    #         args.batch_size * args.eval_step / args.num_labeled)
    #     labeled_idx = np.hstack([labeled_idx for _ in range(num_expand_x)])
    # np.random.shuffle(labeled_idx)

    # index = data_name.find(".mat")
    # if index != -1:
    #     dataname = data_name[:index]
    # else:
    #     print("There is no .mat.")

    # load labeled and unlabeled data
    # labeled_idx = np.load(f'C:/Users/wangx/Desktop/code/Idx/{dataname}/' + f'label_{dataname}.mat_{rate}.npy')
    # unlabeled_idx = np.load(f'C:/Users/wangx/Desktop/code/Idx/{dataname}/' + f'unlabel_{dataname}.mat_{rate}.npy')

    # labeled_idx = np.load(f'C:/Users/wangx/Desktop/code/Idx/{dataname}/' + f'label_{dataname}_{rate}.npy')
    # unlabeled_idx = np.load(f'C:/Users/wangx/Desktop/code/Idx/{dataname}/' + f'unlabel_{dataname}_{rate}.npy')

    return labeled_idx, unlabeled_idx


class My_data(Dataset):
    def __init__(self, root_dir, datatxt, view_num, flod, numbers, seed,
                 transform=None, target_transform=None,
                 add_noise=False):
        path = os.path.join(root_dir, datatxt)
        data = sio.loadmat(path)

        dataX = data['X']
        dataY = data["Y"]
        dataY = dataY - 1
        images = []
        labels = []
        features = {}
        self.trains = {}
        self.vals = {}
        for i in range(view_num):
            features["{0}".format(i)] = dataX[0][i]
            # data = features["{0}".format(i)].astype(np.float32)
            # noise = np.random.normal(loc=0.0, scale=1, size=data.shape).astype(np.float32)
            # features["{0}".format(i)] = data + noise
        for i in range(features["{0}".format(0)].shape[0]):
            label = dataY[i][0]

            image = features["{0}".format(0)][i]
            image = image.astype(np.float32)
            image = torch.Tensor(image)
            image = image.view(image.size(0), -1)
            image = torch.t(image)
            image = image.float()
            for j in range(1, view_num):
                a = features["{0}".format(j)][i].astype(np.double)
                a = torch.Tensor(a)
                a = a.view(a.size(0), -1)
                a = torch.t(a)
                a = a.float()
                image = torch.cat((image, a), 1)
            images.append(image)
            labels.append(label)
        self.images = images
        self.labels = labels

        self.transform = transform
        self.target_transform = target_transform

        self.train, self.test, self.train_label, self.test_label = train_test_split(self.images, self.labels,
                                                                                    test_size=0.2, random_state=0,
                                                                                    stratify=self.labels)                                                 
        dims, _, _, _, beg, end = data_info(datatxt)
        if add_noise == False:
            self.images = np.vstack(self.images)
            view = [self.images[:, b:e] for b, e in zip(beg, end)]
            for i in range(view_num):
                view[i] = normalize(view[i])
            self.images = np.concatenate(view, axis=1)
            print(self.images.shape)
#--------------------------------------------------------分析证据学习OOD样本识别能力设置：在测试数据中一半为原数据，一半加噪声
        elif add_noise == True:
            print("add noise!")
            self.train = np.vstack(self.train)
            train = [self.train[:, b:e] for b, e in zip(beg, end)]

            for i in range(view_num):
                train[i] = normalize(train[i])

            self.train = np.concatenate(train, axis=1)
            self.test = np.vstack(self.test)

            hsample_1, hsample_2, hsample_3, hsample_4 = np.array_split(self.test, 4, axis=0)
            print(hsample_1.shape)
            print(hsample_2.shape)
            print(hsample_3.shape)
            print(hsample_4.shape)
            # test_sample = torch.squeeze(torch.stack(self.test, dim=0))  # transfer to tensor
            # print(test_sample.size())

            # split test samples into two parts
            # hsample_1, hsample_2, hsample_3, hsample_4 = test_sample.chunk(4, dim=0)
            # print(hsample_1.size(), hsample_2.size(), hsample_3.size(), hsample_4.size())

            # if len(dims) % 2 != 0:
            #     idx = len(dims) - 1
            #     dims = dims[:idx]
            # index = int(len(dims) / 2)
            # hview_1 = np.sum(dims[:index])  # half view
            # hview_2 = np.sum(dims[index:])

            # generate gaussian noise
            # dims = [64, 225, 144, 73, 128]    # nus-wide
            # beg = [0, 64, 289, 433, 506]
            # end = [64, 289, 433, 506, 634]
            # noise_1 = np.random.normal(loc=0, scale=10, size=hsample_2[:, 64:289].size())
            # noise_2 = np.random.normal(loc=0, scale=10, size=hsample_2[:, 289:433].size())
            # noise_3 = np.random.normal(loc=0, scale=10, size=hsample_2[:, 506:634].size())
            # hsample_2[:, 64:289] = torch.tensor(normalize(hsample_2[:, 64:289].numpy() + noise_1), dtype=torch.float32)
            # hsample_2[:, 289:433] = torch.tensor(normalize(hsample_2[:, 289:433].numpy() + noise_2), dtype=torch.float32)
            # hsample_2[:, 506:634] = torch.tensor(normalize(hsample_2[:, 506:634].numpy() + noise_3), dtype=torch.float32)

            # print("add Gaussian noise to half of samples")
            hsample_1 = [hsample_1[:, b:e] for b, e in zip(beg, end)]
            hsample_2 = [hsample_2[:, b:e] for b, e in zip(beg, end)]
            hsample_3 = [hsample_3[:, b:e] for b, e in zip(beg, end)]
            hsample_4 = [hsample_4[:, b:e] for b, e in zip(beg, end)]


            
            for i in range(view_num):
                hsample_1[i] = normalize(hsample_1[i])

                # add gaussian noise
                # print("add gaussian noise")
                # hsample_2[i] = scaler.fit_transform(hsample_2[i])
                # GN_noise = np.random.normal(loc=0, scale=10, size=hsample_2[i].shape)
                # hsample_2[i] = scaler.fit_transform((hsample_2[i] + GN_noise.astype(np.float32)))
                hsample_2[i] = normalize(hsample_2[i])

                # add exponential noise
                # print("add exponential noise")
                # hsample_3[i] = scaler.fit_transform(hsample_3[i])
                GN_noise = np.random.normal(loc=0, scale=10, size=hsample_3[i].shape)
                hsample_3[i] = scaler.fit_transform((hsample_3[i] +  0.2*GN_noise.astype(np.float32)))
                # EN_noise = np.random.exponential(scale=100, size=hsample_3[i].shape)
                # hsample_3[i] = scaler.fit_transform((hsample_3[i] +  EN_noise.astype(np.float32)))

                # add uniform noise
                # print("add uniform noise")
                # hsample_4[i] = scaler.fit_transform(hsample_4[i])
                hsample_4[i] = scaler.fit_transform((hsample_4[i] +  0.2*GN_noise.astype(np.float32)))
                # EN_noise1 = np.random.exponential(scale=100, size=hsample_4[i].shape)
                # hsample_4[i] = scaler.fit_transform((hsample_4[i] +  EN_noise1.astype(np.float32)))

            hsample_1 = np.concatenate(hsample_1, axis=1)
            # print(hsample_1.dtype)
            hsample_2 = np.concatenate(hsample_2, axis=1)
            # print(hsample_2.dtype)
            hsample_3 = np.concatenate(hsample_3, axis=1)
            # print(hsample_3.dtype)
            hsample_4 = np.concatenate(hsample_4, axis=1)
            # print(hsample_4.dtype)

            self.test = np.concatenate((hsample_1, hsample_2, hsample_3, hsample_4), axis=0)
            self.test = list(np.split(self.test, 1, axis=0)[0])
             # --- 这里直接“返回”索引的体现：实例属性存储索引字典 ---
            n = len(self.test)
            base_size = n // 4
            extras = n % 4
            split_sizes = [(base_size + 1) if i < extras else base_size for i in range(4)]

            start = 0
            self.noise_test_indices = {}
            noise_names = ["no_noise", "gaussian", "exponential", "uniform"]
            for idx, size in enumerate(split_sizes):
                end = start + size
                # 这里直接将索引存储到self.noise_test_indices
                self.noise_test_indices[noise_names[idx]] = list(range(start, end))
                start = end
 

        kf = StratifiedKFold(n_splits=flod, shuffle=True, random_state=6)
        index = 0
        for train, val in kf.split(self.train, self.train_label):
            self.trains["{0}".format(index)] = train
            self.vals["{0}".format(index)] = val
            index += 1
        self.trainset = []
        self.trainset_label = []
        self.valset = []
        self.valset_label = []

        for i in self.trains["{0}".format(numbers)]:    # numbers: 交叉验证选择
            self.trainset.append(self.train[i])
            self.trainset_label.append(self.train_label[i])
        for i in self.vals["{0}".format(numbers)]:
            self.valset.append(self.train[i])
            self.valset_label.append(self.train_label[i])


class Get_data(Dataset):

    def __init__(self, datasetobj, state):

        self.state = state
        if self.state == 'train':
            self.data = datasetobj.trainset
            self.labels = datasetobj.trainset_label
        elif self.state == 'test':
            self.data = datasetobj.test
            self.labels = datasetobj.test_label
        elif self.state == 'val':
            self.data = datasetobj.valset
            self.labels = datasetobj.valset_label
        elif self.state == 'train_test':
            self.data = datasetobj.train
            self.labels = datasetobj.train_label
        elif self.state == 'all':
            self.data = datasetobj.images
            self.labels = datasetobj.labels

    def __getitem__(self, index):
        img, label = self.data[index], self.labels[index]

        return img, label

    def __len__(self):

        return len(list(self.data))


class ssl(Dataset):
    def __init__(self, indexs, datasetobj):
        if indexs is not None:
            self.data = [datasetobj.data[idx] for idx in indexs]
            self.labels = np.array(datasetobj.labels)[indexs]

    def __getitem__(self, index):
        img, label = self.data[index], self.labels[index]

        return img, label

    def __len__(self):
        return len(list(self.data))


def normalize(x, min=0):
    if min == 0:
        scaler = MinMaxScaler((0, 1))
    else:  # min=-1
        scaler = MinMaxScaler((-1, 1))
    norm_x = scaler.fit_transform(x)
    return norm_x
