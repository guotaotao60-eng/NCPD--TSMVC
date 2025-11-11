import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler


class InstanceLoss(nn.Module):
    def __init__(self, batch_size, temperature):
        super(InstanceLoss, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.mask = self.mask_correlated_samples(batch_size)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        mask = mask.bool()
        return mask

    def forward(self, z_i, z_j):
        self.batch_size = z_i.size(0)
        self.mask = self.mask_correlated_samples(self.batch_size)
        N = 2 * self.batch_size
        z = torch.cat((z_i, z_j), dim=0)

        sim = torch.matmul(z, z.T) / self.temperature
        sim_i_j = torch.diag(sim, self.batch_size)
        sim_j_i = torch.diag(sim, -self.batch_size)

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_samples = sim[self.mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss


# --- PrototypeLoss: 原型对比损失 ---
class PrototypeLoss(nn.Module):
    def __init__(self, batch_size, temperature):
        super(PrototypeLoss, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.lamda = 0.75 / self.temperature
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        mask = mask.bool()
        return mask

    def forward(self, z_i, z_j):
        # 注意：z_i和z_j形状都应是(batch_size, dim)
        self.batch_size = z_i.size(0)
        self.mask = self.mask_correlated_samples(self.batch_size // 2)
        N = self.batch_size

        sim = torch.matmul(z_i, z_j.T) / self.temperature  # 计算相似度
        sim_i_i = torch.diag(sim)
        sim_i_i = self.lamda - torch.abs(sim_i_i - self.lamda)
        positive_samples = sim_i_i.reshape(N, 1)

        negative_samples = sim[self.mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss


# --- Attention 正则损失函数
def attention_reg(c_i):
    p_i = c_i.sum(0).view(-1)
    p_i /= p_i.sum()

    ne_i = math.log(p_i.size(0)) + (p_i * torch.log(p_i + 1e-10)).sum()
    loss_ne = ne_i

    ne_i_onehot = -torch.sum(c_i * torch.log(c_i + 1e-8), dim=1).mean()
    loss_onehot = ne_i_onehot* 0.02 

    return loss_ne + loss_onehot




class Loss(nn.Module):
    def __init__(self, batch_size, class_num, τI, τP,device):
        super(Loss, self).__init__()
        self.class_num = class_num
        self.device = device
        self.eps = 1e-10
        self.mask = self.mask_correlated_samples(batch_size)
        self.similarity = nn.CosineSimilarity(dim=2)
        self.criterion = nn.CrossEntropyLoss(reduction="sum").to(self.device)
        self.function = nn.PairwiseDistance(p=2, eps=1e-6).to(self.device)
        self.annealing_method = 'step'
        self.annealing_start = 0.01
        
        self.ins = InstanceLoss(batch_size,τI)
        self.pro = PrototypeLoss(batch_size,τP)

  
    def compute_view_loss(self, z_list, p_list, atten_list):
     total_ins_loss = 0
     total_pro_loss = 0
     total_atten_loss = 0
     for i in range(len(z_list)):
        for j in range(len(z_list)):
            if i != j:
                total_ins_loss += self.ins(z_list[i], z_list[j])
 
     for i in range(len(p_list)):
        for j in range(len(p_list)):
            if i != j:
                prototype_cat_1 = torch.cat([p_list[i], p_list[j]], dim=0)
                prototype_cat_2 = torch.cat([p_list[j],p_list[i]], dim=0)
                total_pro_loss += self.pro(prototype_cat_1, prototype_cat_2)

     for atten in atten_list:
        total_atten_loss += attention_reg(atten)
     num_z_pairs = len(z_list) * (len(z_list) - 1)
     num_p_pairs = len(p_list) * (len(p_list) - 1)
     num_atten = len(atten_list)

     if num_z_pairs > 0:
      total_ins_loss /= num_z_pairs
     if num_p_pairs > 0:
      total_pro_loss /= num_p_pairs
     if num_atten > 0:
      total_atten_loss /= num_atten
     
     total_loss =10*total_ins_loss + 0.1*total_pro_loss + 10*total_atten_loss

     return total_loss, {
        'ins_loss': total_ins_loss.item(),
        'pro_loss': total_pro_loss.item(),
        'atten_loss': total_atten_loss.item() }
    



    def mask_correlated_samples(self, N):
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(N//2):
            mask[i, N//2 + i] = 0
            mask[N//2 + i, i] = 0
        mask = mask.bool()
        return mask


    def KL(self, alpha, c):

        beta = torch.ones((1, c)).cuda()
        S_alpha = torch.sum(alpha, dim=1, keepdim=True)
        S_beta = torch.sum(beta, dim=1, keepdim=True)
        lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
        lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)
        dg0 = torch.digamma(S_alpha)
        dg1 = torch.digamma(alpha)
        kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
        return kl

    def compute_annealing_coef(self, global_step, total_epoch, annealing_step):
        epoch_num, total_epoch = global_step, total_epoch
        # annealing coefficient
        if self.annealing_method == 'step':
            annealing_coef = torch.min(torch.tensor(
                1.0, dtype=torch.float32), torch.tensor(epoch_num / annealing_step, dtype=torch.float32))
        elif self.annealing_method == 'exp':
            annealing_start = torch.tensor(self.annealing_start, dtype=torch.float32)
            annealing_coef = annealing_start * torch.exp(-torch.log(annealing_start) / total_epoch * epoch_num)
        else:
            raise NotImplementedError
        return annealing_coef

    def ce_loss(self, p, alpha, global_step, annealing_step):   # annealing_step: lambda_epochs; global_step: current num of epoch
        if isinstance(alpha, list):
         alpha = torch.stack(alpha, dim=0)
      
        S = torch.sum(alpha, dim=1, keepdim=True)
        E = alpha - 1
        label = F.one_hot(p, num_classes=self.class_num)
        A = torch.sum(label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
        # A = torch.sum(label * (torch.log(S) - torch.log(alpha)), dim=1, keepdim=True)

        annealing_coef = min(1, global_step / annealing_step)
        # annealing_coef = self.compute_annealing_coef(global_step, 50, annealing_step)

        # with_kldiv
        alp = E * (1 - label) + 1
        # print("alp.shape:", alp.shape)
        # print("class_num:",  self.class_num)

        # print("alpha stats:")
        # print("min:", alp.min().item())
        # print("max:", alp.max().item())
        # print("any nan:", torch.isnan(alp).any().item())
        # print("any inf:", torch.isinf(alp).any().item())
        B = annealing_coef * self.KL(alp, self.class_num)

        # with_avuloss
        pred_scores, pred_cls = torch.max(alpha/S, 1, keepdim=True)
        uncertainty = self.class_num / S
        acc_match = torch.reshape(torch.eq(pred_cls, p.unsqueeze(1)).float(), (-1, 1))

        acc_uncertain = -pred_scores * torch.log(1-uncertainty + self.eps)
        inacc_certain = -(1-pred_scores) * torch.log(uncertainty + self.eps)

        avu_loss = annealing_coef * acc_match * acc_uncertain + (1 - annealing_coef) * (
            1 - acc_match) * inacc_certain

        # return A + avu_loss
        return A + B

    def forward_label(self, q_i, q_j):
        p_i = q_i.sum(0).view(-1)
        p_i /= p_i.sum()

        ne_i = math.log(p_i.size(0)) + (p_i * torch.log(p_i)).sum()         #  math.log(p_i.size(0))的作用
        p_j = q_j.sum(0).view(-1)
        p_j /= p_j.sum()

        ne_j = math.log(p_j.size(0)) + (p_j * torch.log(p_j)).sum()
        entropy = ne_i + ne_j

        q_i = q_i.t()
        q_j = q_j.t()
        N = 2 * self.class_num
        q = torch.cat((q_i, q_j), dim=0)#拼接[ 2 * self.class_num,样本数]

        sim = self.similarity(q.unsqueeze(1), q.unsqueeze(0)) / self.temperature_l      # 为什么要unsqueeze
        sim_i_j = torch.diag(sim, self.class_num)
        sim_j_i = torch.diag(sim, -self.class_num)

        positive_clusters = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        mask = self.mask_correlated_samples(N)
        negative_clusters = sim[mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_clusters.device).long()
        logits = torch.cat((positive_clusters, negative_clusters), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N
        return loss + entropy

def normalize(x, min=0):
    if min == 0:
        scaler = MinMaxScaler([0, 1])
    else:  # min=-1
        scaler = MinMaxScaler((-1, 1))
    norm_x = scaler.fit_transform(x)
    return norm_x


