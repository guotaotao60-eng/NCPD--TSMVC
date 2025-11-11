import torch.nn as nn
from torch.nn.functional import normalize
from torch.nn import init
import torch
import math
import matplotlib.pyplot as plt
import os
from collections import Counter
import torch.nn.functional as F
from einops import rearrange
class Encoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            # nn.Linear(512, 512),
            # nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            # nn.Linear(1024, feature_dim)
            nn.Linear(1024, feature_dim)
        )

    def forward(self, x):
        return self.encoder(x)


class cross_attn(nn.Module):
    def __init__(self, dim=128, num=10, head=1):
        super(cross_attn, self).__init__()
        self.scale = dim ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj1 = nn.Linear(dim, dim, bias=True)
        self.v_proj2 = nn.Linear(dim, dim, bias=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.num_heads = head
        self.dim = dim
        self.num = num
        self.proj_z = nn.Identity()
        self.proj_c = nn.Identity()

    def forward(self, z, prototype):
        # print(prototype.shape)
        B = z.size(0)
        q = rearrange(
            self.q_proj(self.norm1(z)),
            "n (h c)-> h n c",
            h=self.num_heads,
            n=B,
            c=self.dim // self.num_heads,
        )
        k = rearrange(
            self.k_proj(self.norm2(prototype)),
            "n (h c)-> h n c",
            n=self.num,
            h=self.num_heads,
            c=self.dim // self.num_heads,
        )
        v = rearrange(
            self.v_proj1(self.norm2(prototype)),
            "n (h c)-> h n c",
            n=self.num,
            h=self.num_heads,
            c=self.dim // self.num_heads,
        )
        v1 = rearrange(
            self.v_proj2(self.norm1(z)),
            "n (h c)-> h n c",
            h=self.num_heads,
            n=B,
            c=self.dim // self.num_heads,
        )
        sim = (q @ k.transpose(-2, -1)) * self.scale
        attn = sim.softmax(dim=-1)
        z_c = rearrange(
            attn @ v,
            "h n c -> n (h c)",
            h=self.num_heads,
            n=B,
            c=self.dim // self.num_heads,
        )#对原型优化
        c_z = rearrange(
            attn.transpose(-2, -1) @ v1,
            "h n c -> n (h c)",
            h=self.num_heads,
            n=self.num,
            c=self.dim // self.num_heads,
        )#对特征优化
        z_c = self.proj_z(z_c)
        c_z = self.proj_c(c_z)
        return z_c, c_z, attn, v, z



class Network(nn.Module):
    def __init__(self, view, input_size, feature_dim, class_num, device):
        super(Network, self).__init__()
        self.encoders = []
        self.class_num = class_num
        for v in range(view):
            self.encoders.append(Encoder(input_size[v], feature_dim).to(device))
        self.encoders = nn.ModuleList(self.encoders)
        self.label_contrastive_module = nn.Sequential(
            nn.Linear(feature_dim, self.class_num),
            nn.Softplus()
        )
        self.label_contrastive_module1 = nn.Sequential(
            nn.Linear(feature_dim, self.class_num),
            nn.Softplus()
        )

        
        self.projector1 = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),  # hidden layer
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.projector2 = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),  # hidden layer
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
        )

        self.cross_img = cross_attn(dim=128, num=3, head=1)
        
        self.view = view
        # self.cross_img = nn.ModuleList([cross_attn(dim=128, num=15, head=1) for _ in range(self.view)])
        self.apply(self.weights_init('kaiming'))

    def weights_init(self, init_type='gaussian'):
        def init_fun(m):
            classname = m.__class__.__name__
            if (classname.find('Conv') == 0 or classname.find('Linear') == 0) and hasattr(m, 'weight'):
                # print(m.__class__.__name__)
                if init_type == 'gaussian':
                    init.normal_(m.weight, 0.0, 0.02)
                elif init_type == 'xavier':
                    init.xavier_normal_(m.weight, gain=math.sqrt(2))
                elif init_type == 'kaiming':
                    init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                elif init_type == 'orthogonal':
                    init.orthogonal_(m.weight, gain=math.sqrt(2))
                elif init_type == 'default':
                    pass
                else:
                    assert 0, "Unsupported initialization: {}".format(init_type)
                if hasattr(m, 'bias') and m.bias is not None:
                    init.constant_(m.bias, 0.0)

        return init_fun
    

    def apply_cross_attention(self, zs, prototypes):
     zs_updated = []
     prototypes_updated = []
     attn_list = []  # 用于保存每个视图的注意力分布

     for v in range(self.view):
        z = zs[v]         # 已归一化的输入特征
        proto = prototypes[v]  # 原始原型

        # Cross attention 输出
        # z_c, c_z, attn, v_raw, z_raw = self.cross_img[v](z, proto)
        z_c, c_z, attn, v_raw, z_raw = self.cross_img(z, proto)

        # 对 cross attention 输出进行归一化
        z_c_norm = F.normalize(z_c, p=2, dim=-1)
        c_z_norm = F.normalize(c_z, p=2, dim=-1)

        # 加残差
        z_new = z + z_c_norm
        proto_new = proto + c_z_norm

        z1 = F.normalize(z_new, p=2, dim=-1)
        c1 = F.normalize(proto_new, p=2, dim=-1)

        zs_updated.append(z1)
        prototypes_updated.append(c1)
        attn_list.append(attn)

     return zs_updated, prototypes_updated, attn_list


    def apply_projection_and_normalize_z_proto(self, zs, prototypes):

     norm_zs = []
     norm_protos = []

     for z, proto in zip(zs, prototypes):
        z_proj = self.projector1(z)           # 映射特征
        proto_proj = self.projector2(proto)    # 映射原型

        z_norm = F.normalize(z_proj, p=2, dim=1)
        proto_norm = F.normalize(proto_proj, p=2, dim=1)

        norm_zs.append(z_norm)
        norm_protos.append(proto_norm)

     return norm_zs, norm_protos



    
    def DS_Combin(self, alpha):
        """
        :param alpha: All Dirichlet distribution parameters.
        :return: Combined Dirichlet distribution parameters.
        """
        def DS_Combin_two(alpha1, alpha2):
            """
            :param alpha1: Dirichlet distribution parameters of view 1
            :param alpha2: Dirichlet distribution parameters of view 2
            :return: Combined Dirichlet distribution parameters
            """
            alpha = dict()
            alpha[0], alpha[1] = alpha1, alpha2
            b, S, E, u = dict(), dict(), dict(), dict()
            for v in range(2):
                S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
                E[v] = alpha[v] - 1
                b[v] = E[v] / (S[v].expand(E[v].shape))
                u[v] = self.class_num / S[v]

            # b^0 @ b^(0+1)
            bb = torch.bmm(b[0].view(-1, self.class_num, 1), b[1].view(-1, 1, self.class_num))
            # b^0 * u^1
            uv1_expand = u[1].expand(b[0].shape)
            bu = torch.mul(b[0], uv1_expand)
            # b^1 * u^0
            uv_expand = u[0].expand(b[0].shape)
            ub = torch.mul(b[1], uv_expand)
            # calculate C
            bb_sum = torch.sum(bb, dim=(1, 2), out=None)
            bb_diag = torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
            C = bb_sum - bb_diag

            # calculate b^a
            b_a = (torch.mul(b[0], b[1]) + bu + ub) / ((1 - C).view(-1, 1).expand(b[0].shape))
            # calculate u^a
            u_a = torch.mul(u[0], u[1]) / ((1 - C).view(-1, 1).expand(u[0].shape))

            # calculate new S
            S_a = self.class_num / u_a
            # calculate new e_k
            e_a = torch.mul(b_a, S_a.expand(b_a.shape))
            alpha_a = e_a + 1
            return alpha_a, S_a, u_a

        for v in range(len(alpha) - 1):
            if v == 0:
                alpha_a, S_a, u_a = DS_Combin_two(alpha[0], alpha[1])
            else:
                alpha_a, S_a, u_a = DS_Combin_two(alpha_a, alpha[v + 1])
        return alpha_a, S_a, u_a


    def forward(self, xs):
        es = []
        zs = []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            z = F.normalize(z, dim=1)
            e = self.label_contrastive_module(z)
            zs.append(z)
            es.append(e)
        return es, zs

    def forward_cluster(self, xs):
        ps = []
        alphas = []
        us = []
        save_dir = "./uncertainty_fig"
        os.makedirs(save_dir, exist_ok=True)
        uncertainty_all_views = {v: [] for v in range(3)}  # 存储每个视图的不确定性
        uncertainty_correct_views = {v: [] for v in range(3)}
        uncertainty_incorrect_views = {v: [] for v in range(3)}
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            z = F.normalize(z, dim=1)
            evidence = self.label_contrastive_module(z)
            alpha = evidence + 1

            S = torch.sum(alpha, dim=1, keepdim=True)
            u = self.class_num / S

            p = alpha / S
            # p = normalize(p)

            us.append(u)
            ps.append(p)
            alphas.append(alpha)


        alpha_a, S_a, u_a = self.DS_Combin(alphas)

        evidence_a = alpha_a - 1
        # p_a = alpha_a / S_a

        # return ps, alphas, alpha_a, evidence_a, S_a, u_a,uncertainty_all_views,uncertainty_correct_views,uncertainty_incorrect_views
        return ps, alphas, alpha_a, evidence_a, S_a, u_a
    


    def forward_cluster_att1(self, xs):#类中心输入共享分类器提取归一化权重
        ps = []
        alphas = []
        us = []
        Ws = []
        for v in range(self.view):
            x = xs[v]
            evidence = self.label_contrastive_module1(x)
            alpha = evidence + 1

            S = torch.sum(alpha, dim=1, keepdim=True)
            u = self.class_num / S

            p = alpha / S
            # p = normalize(p)
            

            us.append(u)
            ps.append(p)
            alphas.append(alpha)

        fc = self.label_contrastive_module1[0]  # 获取 Linear 层
        w = fc.weight.detach().clone()


        alpha_a, S_a, u_a = self.DS_Combin(alphas)

        evidence_a = alpha_a - 1
        # p_a = alpha_a / S_a

        # return ps, alphas, alpha_a, evidence_a, S_a, u_a,uncertainty_all_views,uncertainty_correct_views,uncertainty_incorrect_views
        return ps, alphas, alpha_a, evidence_a, S_a, u_a,w



    def forward_cluster_att(self, xs):
        ps = []
        alphas = []
        us = []
        for v in range(self.view):
            x = xs[v]
            evidence = self.label_contrastive_module(x)
            alpha = evidence + 1

            S = torch.sum(alpha, dim=1, keepdim=True)
            u = self.class_num / S

            p = alpha / S
            # p = normalize(p)

            us.append(u)
            ps.append(p)
            alphas.append(alpha)


        alpha_a, S_a, u_a = self.DS_Combin(alphas)

        evidence_a = alpha_a - 1
        # p_a = alpha_a / S_a

        # return ps, alphas, alpha_a, evidence_a, S_a, u_a,uncertainty_all_views,uncertainty_correct_views,uncertainty_incorrect_views
        return ps, alphas, alpha_a, evidence_a, S_a, u_a


