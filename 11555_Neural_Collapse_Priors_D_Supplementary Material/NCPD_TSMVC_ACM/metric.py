from sklearn.metrics import accuracy_score, f1_score, roc_curve, auc
from utils import AverageMeter,Normalize
import numpy as np
import torch
import torch.nn.functional as F
from TSNE1 import Tsne_cluster
def test(model, test_loader, device, beg, end, view, criterion, epoch, args,prototype,label_p):

    tot_meter = AverageMeter()
    label_feature_meter = AverageMeter()
    ce_meter = AverageMeter()

    model.eval()

    ce_loss = []
    label_feature_loss = []
    pred = []
    labels = []
    u = []  # save uncertainty

    features_all_batches = [[] for _ in range(view)]
    labels_all_batches = []  # 每个 batch 的样本标签
    prototypes_all_batches = {v: [] for v in range(view)}
    prototypes_labels_all_batches = []
    prototype = prototype.to(device)

    for batch_idx, (xs, y) in enumerate(test_loader):
        xs = torch.squeeze(xs.to(device))
        xs = [xs[:, b:e] for b, e in zip(beg, end)]
        y = y.long().to(device)


        labels.extend(y.cpu())

        with torch.no_grad():
            es, zs = model(xs)
            zs_normalized = [F.normalize(z, dim=1) for z in zs]
            prototypes = [prototype.clone() for _ in range(view)]
            Z, P, atten = model.apply_cross_attention(zs_normalized,prototypes)#得
            z1, p1 =model.apply_projection_and_normalize_z_proto(Z,P)
            ps, alphas, alpha_a, evidence_a, S_a, u_a = model. forward_cluster_att(z1)
            for v in range(view):
             features_all_batches[v].append(z1[v].detach().cpu())     # 每个视图的样本特征
             prototypes_all_batches[v].append(p1[v].detach().cpu())   # 每个视图的原型
            labels_all_batches.append(torch.argmax(evidence_a, dim=1).detach().cpu())
            prototypes_labels_all_batches.append(label_p.detach().cpu())

            for v in range(view):

                ce_loss.append(torch.mean(criterion.ce_loss(y, alphas[v], epoch, args.lambda_epochs)))

            ce_loss.append(torch.mean(criterion.ce_loss(y, alpha_a, epoch, args.lambda_epochs)))

            pred.extend(evidence_a.cpu().numpy())

            loss = sum(ce_loss) 
        lf_loss = sum(label_feature_loss)
        if lf_loss == 0:
            lf_loss = torch.tensor(lf_loss)

      
        label_feature_meter.update(lf_loss.item())
        tot_meter.update(loss.item())
#---------------------------------------------------------画加噪下的TSNE图
    # for v in range(view):
    #    sample_feats = torch.cat(features_all_batches[v], dim=0)               # [N, dim]
    #    proto_feats = torch.cat(prototypes_all_batches[v], dim=0)                 # [num_classes, dim]
    #    sample_labels = torch.cat(labels_all_batches, dim=0)                      # [N]
    #    proto_labels = torch.cat(prototypes_labels_all_batches, dim=0)            # [num_classes]

    #    Tsne_cluster(sample_feats, sample_labels, proto_feats, proto_labels,
    #              datasets=f"归一化{epoch}", v=v)


    


    result = np.array(u)

    predicts = np.argmax(np.array(pred), axis=1)

    ACC = accuracy_score(labels, predicts)
    F1 = f1_score(labels, predicts, average='macro')

    print('Test {}'.format(epoch), 'Loss:{:.6f}'.format(tot_meter.avg),'Ce_loss:{:.4f}'.format(ce_meter.avg),'Test ACC:{:.4f}'.format(ACC))

    return tot_meter.avg, ACC, F1

def u_test(model, test_loader, device, beg, end, args):
    model.eval()

    for batch_idx, (xs, y) in enumerate(test_loader):

        xs = torch.squeeze(xs.to(device))
        xs = [xs[:, b:e] for b, e in zip(beg, end)]

        u = []

        with torch.no_grad():

            ps, alphas, alpha_a, evidence_a, S_a, u_a = model.forward_cluster(xs)
            u.extend(u_a.cpu().numpy()) 

    result = np.array(u)
    np.savetxt(f"C:/Users/wangx/PycharmProjects/VisualProject/data/Gaussian_noise/TSMVC/uncertainty_all_{args.dataset[:-4]}.txt", result)

    return result


