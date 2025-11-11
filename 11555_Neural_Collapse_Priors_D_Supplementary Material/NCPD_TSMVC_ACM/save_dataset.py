#!/usr/bin/python3
# -*- coding: utf-8 -*-
# @Time    : 2023/7/26 10:53
# @Author  : Xiaoli Wang
import argparse
import torch

import dill as dill

from load_dataset import data_info, load_data

parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', type=str, default='handwritten.mat')
parser.add_argument('--add_noise', type=bool, default=True)
parser.add_argument('--seed', default=42, type=int)
parser.add_argument('--ratio', default=0.05, type=float,
                    help='labeled data of training')

args = parser.parse_args()

dims, view, data_size, class_num, beg, end = data_info(args.dataset)
train_dataset, test_dataset = load_data(args.dataset, args.ratio, view, class_num,
                                                                 args.seed, add_noise=args.add_noise)


# save data
# with open('F:/code&data/Noise_train_test_data/Gaussian_noise/train_cub_all.pkl', 'wb') as f:
#     dill.dump(train_dataset, f)
#
# with open('F:/code&data/Noise_train_test_data/Gaussian_noise/test_cub_all.pkl', 'wb') as f:
#     dill.dump(test_dataset, f)

# save data with torch.save
filepath = f'F:/code&data/Noise_train_test_data/Gaussian_noise/{args.dataset[:-4]}_train.pth'
torch.save(train_dataset, filepath)

filepath = f'F:/code&data/Noise_train_test_data/Gaussian_noise/{args.dataset[:-4]}_test.pth'
torch.save(test_dataset, filepath)

