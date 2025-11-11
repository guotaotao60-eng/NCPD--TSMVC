import time
import torch
from network import Network
from metric import test
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import RandomSampler,BatchSampler
import numpy as np
import torch.nn.functional as F
import argparse
import random
from loss import Loss
from TSNE import Tsne_cluster
from load_dataset import data_info, load_data
from utils import *
import os
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description='train')
parser.add_argument('--dataset', default='ACM.mat')
parser.add_argument('--add_noise', type=bool, default=False)
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--seeds', nargs='+', type=int, default=[40,41,42,43,44,45,46,47,48,49],
                    help='List of random seeds')
parser.add_argument('--ratios', nargs='+', type=float, default=[0.2],
                    help='List of label ratios for training')
parser.add_argument("--con_epochs", type=int, default=70)
parser.add_argument("--feature_dim", default=128)
parser.add_argument("--learning_rate", default=0.00003)
parser.add_argument("--n_iters_per_epoch", default=20)
parser.add_argument('--lambda-epochs', type=int, default=10, metavar='N',
                        help='gradually increase the value of lambda from 0 to 1')

# parameters
parser.add_argument("--τI", default=0.5,type=float)
parser.add_argument("--τP", default=2)
parser.add_argument('--mu', type=int, default=1,
                        help='factor of train batch size of unlabeled samples')


args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

n_iters_all = args.n_iters_per_epoch * args.con_epochs


def warm_up(epoch, lambda_epochs, labeled_iter, labeled_trainloader):

    model.train()
    ce_meter = AverageMeter()

    pred = []
    labels = []
    epoch_avg_weight_normalized = []
    weights_all_batches = []

    for batch_idx in range(args.n_iters_per_epoch):

        try:
            inputs_x, targets_x = labeled_iter.__next__()
        except:
            labeled_iter = iter(labeled_trainloader)
            inputs_x, targets_x = labeled_iter.__next__()
            
        inputs_x = torch.squeeze(inputs_x.to(device))   # 128

        targets_x = torch.squeeze(targets_x.long().to(device))

        labels.extend(targets_x.cpu())
        # X=1
        xs = inputs_x

        xs = [xs[:,b:e] for b, e in zip(beg, end)]

        optimizer.zero_grad()
        es, zs = model(xs)
        num_classes = 3  #类别数
        zs_labeled = [F.normalize(z, dim=1) for z in zs]
        prototypes,label_p = compute_prototypes(zs_labeled, targets_x, num_classes)
        ps, alphas, alpha_a, evidence_a, S_a, u_a = model. forward_cluster_att( zs_labeled)#有标签数据的优化
        
        ps_p, alphas_p, alpha_a_p, evidence_a_p, S_a_p, u_a_p,W = model. forward_cluster_att1(prototypes)#提取原型先验
        weights_all_batches.append(W.detach().cpu())

        pred.extend(evidence_a.detach().cpu().numpy())
        ce_loss = []

        for v in range(view): 
            ce_loss.append(torch.mean(criterion.ce_loss(targets_x, alphas[v], epoch, lambda_epochs)))
            ce_loss.append(torch.mean(criterion.ce_loss(label_p[0], alphas_p[v], epoch, lambda_epochs)))

        ce_loss.append(torch.mean(criterion.ce_loss(targets_x, alpha_a, epoch, lambda_epochs)))
        ce_loss.append(torch.mean(criterion.ce_loss(label_p[0], alpha_a_p, epoch, lambda_epochs)))
      

        loss = sum(ce_loss)
        loss.backward()
        optimizer.step()
    
    weights_all_batches_tensor = torch.stack(weights_all_batches)  # shape: [num_batches, class_num, feat_dim]
    epoch_avg_weight = weights_all_batches_tensor.mean(dim=0)
    norm = epoch_avg_weight.norm(p=2, dim=1, keepdim=True)
    epoch_avg_weight_normalized = epoch_avg_weight / (norm )
    prototypes1111 = [ epoch_avg_weight_normalized.clone() for _ in range(view)]

    predicts = np.argmax(np.array(pred), axis=1)
    ce_meter.update(sum(ce_loss).item())

    labels = np.array(labels)

    ACC = accuracy_score(labels, predicts)

    print('Training {}'.format(epoch), 'Ce_loss:{:.4f}'.format(ce_meter.avg),
          'Train ACC:{:.4f}'.format(ACC))

    return ce_meter.avg, ACC,epoch_avg_weight_normalized,label_p[0]

def compute_prototypes(zs, y, num_classes):
    """
    返回每个视图的原型及其对应标签。
    Returns:
        prototypes_list: list of [num_classes, D] tensors
        labels_list: list of [num_classes] tensors(表示原型的类别标签)
    """
    device = zs[0].device
    prototypes_list = []
    labels_list = []
    for z in zs:
        D = z.shape[1]
        prototypes = torch.zeros((num_classes, D), device=device)
        labels = torch.arange(num_classes, dtype=torch.long, device=device)
        for cls in range(num_classes):
            mask = (y == cls)
            if mask.sum() > 0:
                cls_features = z[mask]
                proto = cls_features.mean(dim=0, keepdim=True)
                proto = F.normalize(proto, dim=1)
                prototypes[cls] = proto.squeeze(0)
                labels[cls] = cls  # 标记原型的标签
        prototypes_list.append(prototypes)
        labels_list.append(labels)
    return prototypes_list, labels_list


def contrastive_train(epoch, lambda_epochs, labeled_iter, unlabeled_iter, labeled_trainloader, unlabeled_trainloader,prototype,label_p):
    model.train()
    tot_meter = AverageMeter()
    con_label_meter = AverageMeter()
    con_feature_meter = AverageMeter()
    label_feature_meter = AverageMeter()
    ce_meter = AverageMeter()
    pred = []
    labels = []
    s_s_1 = []
    correct_samples= []
    incorrect_samples = []
    features_all_batches = {v: [] for v in range(view)}     # 存储每个视图所有batch的样本特征
    prototypes_all_batches = {v: [] for v in range(view)}   # 存储每个视图所有batch的原型
    labels_all_batches = [] 
    prototypes_labels_all_batches = []
    prototype = prototype.to(device)

    for batch_idx in range(args.n_iters_per_epoch):

        try:
            inputs_x, targets_x = labeled_iter.__next__()
        except:
            labeled_iter = iter(labeled_trainloader)
            inputs_x, targets_x = labeled_iter.__next__()
        try:
            inputs_u, targets_u = unlabeled_iter.__next__()
        except:
            unlabeled_iter = iter(unlabeled_trainloader)
            inputs_u, targets_u = unlabeled_iter.__next__()

        inputs_x = torch.squeeze(inputs_x.to(device))   # 128有标签
        inputs_u = torch.squeeze(inputs_u.to(device))   # 128无标签
        bx = inputs_x.size(0)#有标签数据的数量
        
        targets_x = torch.squeeze(targets_x.long().to(device))
        targets_u = torch.squeeze(targets_u.long())

        labels.extend(targets_u)#无标签数据的真实标签
        label11=targets_u
        label11 = label11.to(targets_x.device)
        all_targets = torch.cat([targets_x, label11], dim=0)
        xs = torch.cat((inputs_x, inputs_u), dim=0)#[256, dim]，按行拼接

        xs = [xs[:,b:e] for b, e in zip(beg, end)]#按列拼接，表示将所有视图的维度拼接在一起

        optimizer.zero_grad()
        
        es, zs = model(xs)#得到特征Z
        zs_normalized = [F.normalize(z, dim=1) for z in zs]
        prototypes = [prototype.clone() for _ in range(view)]
        z, p, atten = model.apply_cross_attention(zs_normalized,prototypes)#得到attention优化后的原型和特征
        z1, p1 = model.apply_projection_and_normalize_z_proto(z, p)#把优化特征和原型通过线性层,已归一化
        total_loss, loss_dict =criterion.compute_view_loss(z1, p1, atten)#对比学习
        ps, alphas, alpha_a, evidence_a, S_a, u_a = model. forward_cluster_att(z1)#融合与证据损失
        
        ps_p, alphas_p, alpha_a_p, evidence_a_p, S_a_p, u_a_p,W = model. forward_cluster_att1(p1)#融合与证据损失


        for v in range(view):
         features_all_batches[v].append(z1[v].detach().cpu())     # 每个视图的样本特征
         prototypes_all_batches[v].append(p1[v].detach().cpu())   # 每个视图的原型
        labels_all_batches.append(all_targets.detach().cpu())
        prototypes_labels_all_batches.append(label_p.detach().cpu())
        


        pred.extend(evidence_a[bx:].detach().cpu().numpy())

        con_label_loss = []
        con_feature_loss = []
        label_feature_loss = []
        ce_loss = []
        for v in range(view): 
            # Dirichlet distribution
            ce_loss.append(torch.mean(criterion.ce_loss(targets_x, alphas[v][:bx], epoch, lambda_epochs)))
            ce_loss.append(torch.mean(criterion.ce_loss(label_p, alphas_p[v], epoch, lambda_epochs)))
        # print(len(targets_x))

        ce_loss.append(torch.mean(criterion.ce_loss(targets_x, alpha_a[:bx], epoch, lambda_epochs)))
        ce_loss.append(torch.mean(criterion.ce_loss(label_p, alpha_a_p, epoch, lambda_epochs)))

        loss = 5*sum(ce_loss) + total_loss

        loss.backward()
        optimizer.step()

    
    lf_loss = sum(label_feature_loss)
    if lf_loss == 0:
        lf_loss = torch.tensor(lf_loss)


    ce_meter.update(sum(ce_loss).item())
    
    tot_meter.update(loss.item())

    predicts = np.argmax(np.array(pred), axis=1)
    labels = np.array(labels)
    ACC = accuracy_score(labels, predicts)

    print('Training {}'.format(epoch), 'Loss:{:.6f}'.format(tot_meter.avg),'Ce_loss:{:.4f}'.format(ce_meter.avg),'Train ACC:{:.4f}'.format(ACC))
    return tot_meter.avg, ce_meter.avg, con_label_meter.avg, con_feature_meter.avg, ACC,

def main(seed):
    def setup_seed(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True

    setup_seed(seed)

    '''半监督加载数据集'''
    dims, view, data_size, class_num, beg, end = data_info(args.dataset)
    labeled_dataset, unlabeled_dataset, test_dataset = load_data(
        args.dataset, args.ratio, view, class_num,
        seed, add_noise=args.add_noise
    )

    sampler_x = RandomSampler(labeled_dataset, replacement=True,
                              num_samples=args.n_iters_per_epoch * int(args.batch_size))
    batch_sampler_x = BatchSampler(sampler_x, int(args.batch_size), drop_last=True)
    labeled_trainloader = DataLoader(labeled_dataset, num_workers=0,
                                     batch_sampler=batch_sampler_x, pin_memory=False)

    sampler_u = RandomSampler(unlabeled_dataset, replacement=True,
                              num_samples=args.n_iters_per_epoch * int(args.batch_size) * args.mu)
    batch_sampler_u = BatchSampler(sampler_u, int(args.batch_size) * args.mu, drop_last=True)
    unlabeled_trainloader = DataLoader(unlabeled_dataset, num_workers=0,
                                       batch_sampler=batch_sampler_u, pin_memory=False)

    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=False)

    labeled_iter = iter(labeled_trainloader)
    unlabeled_iter = iter(unlabeled_trainloader)

    model = Network(view, dims, args.feature_dim, class_num, device).to(device)


    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    criterion = Loss(args.batch_size, class_num, args.τI, args.τP,device).to(device)

    return model, optimizer, criterion, labeled_iter, unlabeled_iter, test_loader, beg, end, view, labeled_trainloader, unlabeled_trainloader




if __name__ == '__main__':
    for r in range(len(args.ratios)):
        args.ratio = args.ratios[r]  # 当前标签率
        all_results = []
        for seed in args.seeds:
            print(f"\nRunning experiment with seed={seed}, label ratio={ args.ratio}")
            test_acc_set = []
            test_f1_set = []

            for i in range(1):

                model, optimizer, criterion, labeled_iter, \
                unlabeled_iter, test_loader, beg, end, view, \
                labeled_trainloader, unlabeled_trainloader = main(seed)

                train_best_acc = 0.
                test_best_acc = 0.
                epoch = 1

                while epoch <= 20:
                    sup_loss, train_acc,prototype,label_p = warm_up(epoch, args.lambda_epochs, labeled_iter, labeled_trainloader)#提取原型先验
                    epoch += 1

                while epoch <= args.con_epochs + 5:
                    train_loss, sup_loss, con_label_loss, con_feature_loss, train_acc= contrastive_train(
                        epoch, args.lambda_epochs, labeled_iter, unlabeled_iter,
                        labeled_trainloader, unlabeled_trainloader,prototype,label_p
                    )#正式训练
                    if train_acc > train_best_acc:
                        train_best_acc = train_acc
                        train_best_epoch = epoch
                    epoch += 1

                tot_loss, test_acc, test_f1 = test(
                    model, test_loader, device, beg, end, view, criterion, epoch, args,prototype,label_p
                )

                test_acc_set.append(test_acc)
                test_f1_set.append(test_f1)

                list1 = [args.dataset, seed, i, args.ratio, args.τI, args.τP,train_best_acc, train_best_epoch,
                         test_best_acc, train_acc, test_acc, test_f1, 0, 0, 0, 0]
                data = pd.DataFrame([list1])

            print("calculate mean acc and f1-score")
            mean_acc = np.mean(test_acc_set)
            print(f"Seed {seed} — Test Accuracy: {mean_acc:.4f} ")
            all_results.append([seed, mean_acc])
            list2 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                     0, 0, 0, 0, 0, 0, 0, mean_acc,]
            data = pd.DataFrame([list2])
            # data.to_csv('./results/handwritten.csv', mode='a', header=False, index=False)
    print("\n========== Final Summary Across All Seeds ==========")
    print("Seed\tMean Acc")
    for result in all_results:
         seed, mean_acc= result
         print(f"{seed}\t{mean_acc:.4f}\t") 
    final_df = pd.DataFrame(all_results, columns=["Seed", "Mean_Acc",])
    mean_acc_list = [x[1] for x in all_results]

# 计算跨种子平均和标准差
    overall_mean_acc = np.mean(mean_acc_list)


    print("\n========== Overall Performance Across All Seeds ==========")
    print(f"Overall Mean Acc: {overall_mean_acc:.4f}")


