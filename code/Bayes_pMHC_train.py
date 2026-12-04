from __future__ import division
import numpy as np
import pandas as pd
import time
import random
import pickle
import warnings
from collections import Counter
from tqdm import tqdm
import math
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as Data
import torch.nn.functional as F
import argparse
import itertools
from sklearn.metrics import precision_recall_curve
from Model.BayesRCNA import BayespMHCModel
from Dataset.encode import make_pMHC_multitask_data, make_pMHC_EL_data
from Dataset.dataloader import pMHC_BA_DataSet, pMHC_EL_DataSet
from utils.metrics import base_ba_performances, base_ba_performances_to_pd, base_cls_performances, base_el_performances_to_pd, base_transfer


vocab = {'C': 1, 'W': 2, 'V': 3, 'A': 4, 'H': 5, 'T': 6, 'E': 7, 'K': 8, 'N': 9, 'P': 10, 'I': 11, 'L': 12, 'S': 13, 'D': 14, 'G': 15, 'Q': 16, 'R': 17, 'Y': 18, 'F': 19, 'M': 20, '-': 0}
vocab_size = len(vocab)
f_mean = lambda l: sum(l) / len(l)

class LabelSmoothingLoss(nn.Module):
    def __init__(self, epsilon=0.1, reduction='mean'):
        super(LabelSmoothingLoss, self).__init__()
        self.epsilon = epsilon
        self.reduction = reduction

    def forward(self, logits, targets):
        K = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        targets = F.one_hot(targets, num_classes=K)

        targets = (1 - self.epsilon) * targets + self.epsilon / K
        loss = (-targets * log_probs).sum(dim=-1)

        if self.reduction == 'none':
            return loss
        elif self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()

class WeightedFocalLoss(nn.Module):
    "Non weighted version of Focal Loss"

    def __init__(self, device, alpha=.25, gamma=2):
        super(WeightedFocalLoss, self).__init__()
        self.alpha = torch.tensor([alpha, 1 - alpha]).to(device)
        self.gamma = gamma

    def forward(self, inputs, targets):
        # BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        targets = targets.type(torch.long)
        at = self.alpha.gather(0, targets.data.view(-1))
        pt = torch.exp(-BCE_loss)
        F_loss = at * (1 - pt) ** self.gamma * BCE_loss
        return F_loss.mean()
    
class LambdaRankMSE(nn.Module):
    def __init__(self, lambda_weight=0.5, mse_weight=0.5, sigma=1.0):
        """
        Args:
            lambda_weight: LambdaRank 的权重
            mse_weight: MSE 的权重
            sigma: LambdaRank 的平滑参数
        """
        super().__init__()
        self.lambda_weight = lambda_weight
        self.mse_weight = mse_weight
        self.sigma = sigma
        #self.mse_loss = nn.MSELoss(reduction='mean')
        self.mse_loss = nn.HuberLoss(reduction='mean', delta=1) 

    def compute_lambda_rank(self, y_pred, y_true):
        """
        计算 LambdaRank 损失项
        参考: https://www.microsoft.com/en-us/research/uploads/prod/2016/02/MSR-TR-2010-82.pdf
        """
        batch_size = y_pred.size(0)
        
        pred_diff = y_pred.unsqueeze(1) - y_pred.unsqueeze(0)  # s_i - s_j
        true_diff = y_true.unsqueeze(1) - y_true.unsqueeze(0)  # y_i - y_j
        
        S_ij = torch.sign(true_diff)  # 1 if y_i > y_j, -1 otherwise
        S_ij[true_diff == 0] = 0  # 处理相等的样本
        delta_ndcg = torch.abs(true_diff)  
        
        lambda_ij = (self.sigma / (1 + torch.exp(-self.sigma * pred_diff))) * S_ij
        
        loss = -torch.sum(lambda_ij * delta_ndcg) / (batch_size ** 2)
        return loss

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred: 模型输出 [B, 1]
            y_true: 真实标签 [B]
        """
        # 确保形状匹配
        y_pred = y_pred.squeeze(-1)  # [B, 1] → [B] 
        # 计算 MSE 损失
        mse = self.mse_loss(y_pred, y_true)   
        # 计算 LambdaRank 损失
        lambda_loss = self.compute_lambda_rank(y_pred, y_true)
        # 加权平均
        total_loss = self.mse_weight * mse + self.lambda_weight * lambda_loss
        return total_loss
    
    
class BayesCombinedWeightedLoss(nn.Module):
    def __init__(self, 
                 focal_alpha=0.5, 
                 rank_alpha=0.5, 
                 device="cuda",
                 # FocalLoss参数
                 focal_alpha_class=0.5, 
                 focal_gamma=1.5,
                 # LambdaRankMSE参数
                 lambda_weight=0.5, 
                 mse_weight=0.5, 
                 sigma=1.0):
        super().__init__()
        # 初始化两个损失函数
        self.focal_loss = WeightedFocalLoss(
            device=device, 
            alpha=focal_alpha_class, 
            gamma=focal_gamma
        )
        self.rank_loss = LambdaRankMSE(
            lambda_weight=lambda_weight,
            mse_weight=mse_weight,
            sigma=sigma
        )
        
        # 设置加权参数
        self.focal_alpha = focal_alpha
        self.rank_alpha = rank_alpha

    def forward(self, inputs, targets, y_pred, y_true, kl_div, n_epochs, epoch):
        """
        同时处理两种损失：
        - inputs: 分类任务的logits [B, C]
        - targets: 分类标签 [B]
        - y_pred: 回归任务的预测值 [B, 1]
        - y_true: 回归真实值 [B]
        """
        # 计算焦点损失
        loss_focal = self.focal_loss(inputs, targets)
        
        # 计算排序回归损失
        loss_rank = self.rank_loss(y_pred, y_true)
        kl_weight = 2**(n_epochs - epoch) / (2**n_epochs - epoch)
        # 加权平均
        total_loss = self.focal_alpha * loss_focal + self.rank_alpha * loss_rank
        total_loss = kl_weight * kl_div + total_loss #kl weight from BayeSpeech
        return total_loss, loss_focal, loss_rank, kl_div
    
    
def EL_data_with_loader(type_='train', batch_size=1024, pep_max_len=11, hla_max_len=34, datapath='../data/pMHC/', encodings='d', optional=False):

    print(os.path.abspath(datapath))
    path = Path(datapath) / 'el' / '{}_data.csv'.format(type_)
    if optional and not path.is_file():
        print(f'Optional evaluation skipped: {path.name} was not supplied.')
        return (None,) * 5
    data = pd.read_csv(path, index_col=False)

    pep_inputs, hla_inputs, labels, pep_extra, hla_extra = make_pMHC_EL_data(data, pep_max_len, hla_max_len, encodings=encodings)
    loader = Data.DataLoader(pMHC_EL_DataSet(pep_inputs, hla_inputs, labels, pep_extra, hla_extra), batch_size, shuffle=False, num_workers=0)

    return data, pep_inputs, hla_inputs, labels, loader
    

def pMHC_train_data_with_loader(type_='train', batch_size=1024, pep_max_len=11, hla_max_len=34, datapath='../data/pMHC/', encodings='d'):

    print(os.path.abspath(datapath))
    eldata = pd.read_csv(os.path.join(datapath, 'el', 'el_{}_data.csv'.format(type_)), index_col=False)
    badata = pd.read_csv(os.path.join(datapath, 'ba', 'ba_{}_data.csv'.format(type_)), index_col=False)

    el_data, ba_data = make_pMHC_multitask_data(eldata, badata, pep_max_len, hla_max_len, encodings=encodings)
    el_pep_inputs, el_hla_inputs, el_labels, el_pep_extra, el_hla_extra = el_data
    ba_pep_inputs, ba_hla_inputs, ba_labels, ba_pep_extra, ba_hla_extra = ba_data
    
    el_loader = Data.DataLoader(pMHC_EL_DataSet(el_pep_inputs, el_hla_inputs, el_labels, el_pep_extra, el_hla_extra), batch_size, shuffle=False, num_workers=0)
    ba_loader = Data.DataLoader(pMHC_BA_DataSet(ba_pep_inputs, ba_hla_inputs, ba_labels, ba_pep_extra, ba_hla_extra), batch_size, shuffle=False, num_workers=0)

    return eldata, el_pep_inputs, el_hla_inputs, el_labels, el_loader, badata, ba_pep_inputs, ba_hla_inputs, ba_labels, ba_loader


def create_dual_loader(el_loader, ba_loader, batch_size, num_workers=0):
    """
    创建两个 batch 数量相同的 DataLoader（自动循环短的数据集）
    Args:
        dataset1: 数据集1
        dataset2: 数据集2
        batch_size1: 数据集1的批大小
        batch_size2: 数据集2的批大小
    Returns:
        loader1, loader2: 同步的 DataLoader
    """
    print(len(el_loader), len(ba_loader))
    max_batches = max(len(el_loader), len(ba_loader))
    
    # 使用 cycle 循环较短的 DataLoader
    if len(el_loader) < max_batches:
        el_loader = itertools.cycle(el_loader)
    if len(ba_loader) < max_batches:
        ba_loader = itertools.cycle(ba_loader)
    
    return el_loader, ba_loader, max_batches


def train_step(model, el_loader, ba_iter, fold, epoch, epochs, device, el_data, ba_data, criterion, optimizer, batch_size):

    #默认EL loader的batch数多于BA，默认采用相同的batch_size
    
    time_train_ep = 0
    model.train()
    
    y_true_train_el_list, y_prob_train_el_list = [], []
    y_true_train_ba_list, y_pred_train_ba_list = [], []
    loss_train_list, dec_attns_train_list, el_loss_list, ba_loss_list = [], [], [], []
    
    for train_el_pep_inputs, train_el_hla_inputs, train_el_labels, train_el_pep_extra, train_el_hla_extra in tqdm(el_loader):
        '''
        pep_inputs: [batch_size, pep_len]
        hla_inputs: [batch_size, hla_len]
        train_outputs: [batch_size, 2]
        '''
        train_el_pep_inputs, train_el_hla_inputs, train_el_labels, train_el_pep_extra, train_el_hla_extra = train_el_pep_inputs.to(
            device), train_el_hla_inputs.to(device), train_el_labels.to(device), train_el_pep_extra.to(device), train_el_hla_extra.to(device)
        ba_batch = next(ba_iter)
        train_ba_pep_inputs, train_ba_hla_inputs, train_ba_labels, train_ba_pep_extra, train_ba_hla_extra = [x.to(device) for x in ba_batch]

        t1 = time.time()
        model.BAprojection.eval()
        train_el_outputs, _ = model.forward_el(train_el_pep_inputs, train_el_hla_inputs, train_el_pep_extra, train_el_hla_extra)
        model.BAprojection.train()
        model.ELprojection.eval()
        train_ba_outputs, kl_div = model.forward_ba(train_ba_pep_inputs, train_ba_hla_inputs, train_ba_pep_extra, train_ba_hla_extra)
        model.ELprojection.train()
        train_loss, el_loss, ba_loss, kl_div_loss = criterion(train_el_outputs, train_el_labels, train_ba_outputs, train_ba_labels, kl_div, epochs, epoch)
        time_train_ep += time.time() - t1

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        y_true_train_el = train_el_labels.cpu().numpy()
        y_prob_train_el = nn.Softmax(dim=1)(train_el_outputs)[:, 1].cpu().detach().numpy()
        y_true_train_ba = train_ba_labels.cpu().detach().numpy()
        y_pred_train_ba = train_ba_outputs.squeeze().cpu().detach().numpy()

        y_true_train_el_list.extend(y_true_train_el)
        y_prob_train_el_list.extend(y_prob_train_el)
        y_true_train_ba_list.extend(y_true_train_ba)
        y_pred_train_ba_list.extend(y_pred_train_ba)
        loss_train_list.append(train_loss)
        el_loss_list.append(el_loss)
        ba_loss_list.append(ba_loss)

    y_pred_train_el_list = base_transfer(y_prob_train_el_list, threshold=0.5)
    ys_train = (y_true_train_el_list, y_pred_train_el_list, y_prob_train_el_list, y_true_train_ba_list, y_pred_train_ba_list)

    print('Exp-{}****Train (Ep avg): Epoch-{}/{} | Loss = {:.4f} | el_Loss = {:.4f} | ba_Loss = {:.4f} | kl_div = {:.4f} | Time = {:.4f} sec'.format(fold, epoch, epochs,
                                                                                              f_mean(loss_train_list),
                                                                                              f_mean(el_loss_list),
                                                                                              f_mean(ba_loss_list),
                                                                                              kl_div_loss, 
                                                                                              time_train_ep))
    #TODO 写pMHC performance
    print('##########  EL matrics ###############')
    metrics_train_el = base_cls_performances(y_true_train_el_list, y_pred_train_el_list, y_prob_train_el_list, el_data, print_=True)
    print('##########  BA matrics ###############')
    metrics_train_ba = base_ba_performances(y_true_train_ba_list, y_pred_train_ba_list, ba_data, print_=True)

    return ys_train, loss_train_list, metrics_train_el, metrics_train_ba, time_train_ep


def el_eval_step(model, val_loader, fold, epoch, epochs, device, threshold, data, criterion, test = False):

    model.eval()
    with torch.no_grad():
        loss_val_list, dec_attns_val_list = [], []
        y_true_val_list, y_prob_val_list = [], []
        for val_pep_inputs, val_hla_inputs, val_labels, train_pep_extra, train_hla_extra in tqdm(val_loader):
            val_pep_inputs, val_hla_inputs, val_labels, train_pep_extra, train_hla_extra = val_pep_inputs.to(device), val_hla_inputs.to(
                device), val_labels.to(device), train_pep_extra.to(device), train_hla_extra.to(device)
            val_outputs, _ = model.forward_el(val_pep_inputs, val_hla_inputs, train_pep_extra, train_hla_extra)
            val_loss = criterion.focal_loss.forward(val_outputs, val_labels)

            y_true_val = val_labels.cpu().numpy()
            y_prob_val = nn.Softmax(dim=1)(val_outputs)[:, 1].cpu().detach().numpy()

            y_true_val_list.extend(y_true_val)
            y_prob_val_list.extend(y_prob_val)
            loss_val_list.append(val_loss)
            
        if test is False:
            precision, recall, thresholds_ = precision_recall_curve(y_true_val_list, y_prob_val_list)
            best_index = np.argmax(precision * recall)
            threshold = thresholds_[best_index]
            print('best_threshold = ', threshold)

        y_pred_val_list = base_transfer(y_prob_val_list, threshold)
        ys_val = (y_true_val_list, y_pred_val_list, y_prob_val_list)

        print('Exp-{} ****EL  Test  Epoch-{}/{}: Loss = {:.6f}'.format(fold, epoch, epochs, f_mean(loss_val_list)))
        metrics_val = base_cls_performances(y_true_val_list, y_pred_val_list, y_prob_val_list, data, print_=True)
    return ys_val, loss_val_list, metrics_val


def ba_eval_step(model, val_loader, fold, epoch, epochs, device, data, criterion):

    model.eval()
    with torch.no_grad():
        loss_val_list, dec_attns_val_list = [], []
        y_true_val_list, y_pred_val_list = [], []
        for val_pep_inputs, val_hla_inputs, val_labels, train_pep_extra, train_hla_extra in tqdm(val_loader):
            val_pep_inputs, val_hla_inputs, val_labels, train_pep_extra, train_hla_extra = val_pep_inputs.to(device), val_hla_inputs.to(
                device), val_labels.to(device), train_pep_extra.to(device), train_hla_extra.to(device)
            val_outputs, _ = model.forward_ba(val_pep_inputs, val_hla_inputs, train_pep_extra, train_hla_extra)
            val_loss = criterion.rank_loss.forward(val_outputs, val_labels)

            y_true_val = val_labels.cpu().detach().numpy()
            y_pred_val = val_outputs.squeeze().cpu().detach().numpy()

            y_true_val_list.extend(y_true_val)
            y_pred_val_list.extend(y_pred_val)
            loss_val_list.append(val_loss)

        ys_val = (y_true_val_list, y_pred_val_list)

        print('Exp-{} ****BA  Test  Epoch-{}/{}: Loss = {:.6f}'.format(fold, epoch, epochs, f_mean(loss_val_list)))
        metrics_val = base_ba_performances(y_true_val_list, y_pred_val_list, data, print_=True)
    return ys_val, loss_val_list, metrics_val


def ba2el_eval_step(model, val_loader, fold, epoch, epochs, device, data, criterion):

    model.eval()
    with torch.no_grad():
        loss_val_list, dec_attns_val_list = [], []
        y_true_val_list, y_prob_val_list = [], []
        for val_pep_inputs, val_hla_inputs, val_labels, train_pep_extra, train_hla_extra in tqdm(val_loader):
            val_pep_inputs, val_hla_inputs, val_labels, train_pep_extra, train_hla_extra = val_pep_inputs.to(device), val_hla_inputs.to(
                device), val_labels.to(device), train_pep_extra.to(device), train_hla_extra.to(device)
            val_outputs, _ = model.forward_ba(val_pep_inputs, val_hla_inputs, train_pep_extra, train_hla_extra)

            y_true_val = val_labels.cpu().detach().numpy()
            y_prob_val = val_outputs.squeeze().cpu().detach().numpy()

            y_true_val_list.extend(y_true_val)
            y_prob_val_list.extend(y_prob_val)

        y_pred_val_list = base_transfer(y_prob_val_list, 1. - math.log(500)/math.log(50000))
        y_pred_val_list = [0 if x < 0 else 1 if x > 1 else x for x in y_pred_val_list]
        ys_val = (y_true_val_list, y_pred_val_list, y_prob_val_list)

        print('Exp-{} ****EL  Test  Using  NBA  Epoch-{}/{}'.format(fold, epoch, epochs))
        metrics_val = base_cls_performances(y_true_val_list, y_pred_val_list, y_prob_val_list, data, print_=True)
    return ys_val, loss_val_list, metrics_val

def save_predictions(test_type, modelname, test_data, ys_test, output_root=None):
    """保存测试集预测结果到CSV"""
        
    y_true, y_pred, y_prob = ys_test
    results_df = pd.DataFrame({
        "MHC": test_data["MHC"],        
        "Peptide": test_data["Peptide"],
        "prob": y_prob                  
    })
    directory = (Path(output_root) / Path(modelname).stem if output_root is not None
                 else Path('./results') / modelname)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / f'{test_type}_predictions.csv'
    results_df.to_csv(output_path, index=False, float_format="%.4f")
    print(f"预测结果已保存至 {output_path}")
    return str(output_path)

def save_ba_predictions(test_type, modelname, test_data, ys_test, output_root=None):
    """保存测试集预测结果到CSV"""
        
    y_true, y_pred = ys_test
    results_df = pd.DataFrame({
        "MHC": test_data["MHC"],        
        "Peptide": test_data["Peptide"],
        "pred": y_pred                  
    })
    directory = (Path(output_root) / Path(modelname).stem if output_root is not None
                 else Path('./results') / modelname)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / f'{test_type}_predictions.csv'
    results_df.to_csv(output_path, index=False, float_format="%.4f")
    print(f"预测结果已保存至 {output_path}")
    return str(output_path)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog='RCNA', description="Train RCNA-pMHC model")

    parser.add_argument("--pep_max_len", default=11, type=int, help="The max length of Pep sequence.")
    parser.add_argument("--hla_max_len", default=34, type=int, help="The max length of HLA sequence.")
    parser.add_argument("--batch_size", default=1024, type=int, help="The number of batch size.")
    parser.add_argument("--epochs", default=20, type=int, help="The number of epochs.")
    parser.add_argument("--device", default="cuda", help="Set the device number.")
    parser.add_argument("--alpha", default=0.75, type=float, help="Parameter of focal loss.")
    parser.add_argument("--gamma", default=2, type=float, help="Parameter of focal loss.")
    parser.add_argument("--threshold", default=0.5, type=float, help="The threshold during evaluation.")
    parser.add_argument("--lr", default=1e-3, type=float, help="Set the learning rate.")
    parser.add_argument("--output_dir", default="./checkpoints/pMHC", type=str, help="The path to save the model.")
    parser.add_argument("--d_model", default=64 , type=int, help="The dimension of embedding space.")
    parser.add_argument("--e_layers", default=3, type=int, help="The number of encoder layers.")
    parser.add_argument("--dim", default=64, type=int, help="The dimension of sliding attention.")
    parser.add_argument("--n_heads", default=9, type=int, help="The number of heads.")
    parser.add_argument("--sigma", default=1., help="The bandwidth of space matrix.")
    parser.add_argument("--window_size", default="default", type=str, choices=['1', '2', '3', '4'],
                        help="The parameter to control the window size during the sliding process.")
    parser.add_argument("--d_ff", default=512, type=int, help="The dimension of FeedForward layer.")
    parser.add_argument("--interact_layers", default=1, type=int, help="The number of sliding attention layers.")
    parser.add_argument("--exp", default=1, type=int, help="The number of experiments.")
    parser.add_argument("--data_dir", default='./data/pMHC/', type=str, help="The root path of data files.")
    parser.add_argument("--encodings", default='bd', type=str, help='extra encodings, d for default, b for blousom, a for atchley')
    parser.add_argument("--weight_decay", default=0.01, type=float, help="weight decay of optimizer")
    parser.add_argument("--loss_alpha", default=0.5, type=float, help="EL task weight; BA task weight is one minus this value.")
    parser.add_argument("--seed", default=0, type=int, help='Random seed for new training runs.')

    args = parser.parse_args()
    
    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        args.device = "cpu"
    device = torch.device(args.device)
    tgt_len = args.pep_max_len + args.hla_max_len
    dir_saver = args.output_dir
    datapath = args.data_dir
    print(datapath)
    
    encodings = args.encodings
    
    enc_feat = args.d_model
    if 'a' in encodings:
        enc_feat += 5
    if 'b' in encodings:
        enc_feat += 20
        
    el_ys_train_fold_dict, ba_ys_train_fold_dict, el_ys_val_fold_dict = {}, {}, {}
    ba_ys_val_fold_dict = {}
    el_train_fold_metrics_list, el_val_fold_metrics_list = [], []
    ba_train_fold_metrics_list, ba_val_fold_metrics_list, ba2el_val_fold_metrics_list = [], [], []
    ext_fold_metrics_list, neoantigen_list, ba2el_ext_fold_metrics_list, ba2el_neoantigen_list,= [], [], [], []
    
    attns_train_fold_dict, attns_val_fold_dict = {}, {}
    loss_train_fold_dict, el_loss_val_fold_dict, ba_loss_val_fold_dict = {}, {}, {}
    
    ext_data, ext_pep_inputs, ext_hla_inputs, ext_labels, ext_loader = EL_data_with_loader(
        type_='external', batch_size=args.batch_size, pep_max_len=args.pep_max_len,
        hla_max_len=args.hla_max_len, datapath=datapath, encodings=encodings, optional=True)

    neo_data, neo_pep_inputs, neo_hla_inputs, neo_labels, neo_loader = EL_data_with_loader(
        type_='neoantigen', batch_size=args.batch_size, pep_max_len=args.pep_max_len,
        hla_max_len=args.hla_max_len, datapath=datapath, encodings=encodings, optional=True)
    
    neot_data, neot_pep_inputs, neot_hla_inputs, neot_labels, neot_loader = EL_data_with_loader(
        type_='neotransfer', batch_size=args.batch_size, pep_max_len=args.pep_max_len,
        hla_max_len=args.hla_max_len, datapath=datapath, encodings=encodings, optional=True)
    
    for exp in range(0, args.exp):
        modelname = f'pMHC_{exp + 1}.pt'
        path_saver = str(Path(dir_saver) / modelname)
        if Path(path_saver).exists():
            raise FileExistsError(f'{path_saver} already exists; choose a new --output_dir.')
        set_seed(args.seed)
        print('=====pMHC Train Exp-{}====='.format(exp))
        print('-----Generate data loader-----')

        train_el_data, train_el_pep_inputs, train_el_hla_inputs, train_el_labels, train_el_loader, \
            train_ba_data, train_ba_pep_inputs, train_ba_hla_inputs, train_ba_labels, train_ba_loader = pMHC_train_data_with_loader(
            type_='train', batch_size=args.batch_size, pep_max_len=args.pep_max_len, hla_max_len=args.hla_max_len, datapath=datapath, encodings=encodings)
        val_el_data, val_el_pep_inputs, val_el_hla_inputs, val_el_labels, val_el_loader, \
            val_ba_data, val_ba_pep_inputs, val_ba_hla_inputs, val_ba_labels, val_ba_loader = pMHC_train_data_with_loader(
            type_='val', batch_size=args.batch_size, pep_max_len=args.pep_max_len, hla_max_len=args.hla_max_len, datapath=datapath, encodings=encodings)
        print('Exp-{} EL Label info: Train = {} | Val = {}'.format(exp, Counter(train_el_data.Label),
                                                                 Counter(val_el_data.Label)))
        print('Exp-{} BA Label info: Train = {} | Val = {}'.format(exp, len(train_ba_data.BA),
                                                                 len(val_ba_data.BA)))

        el_loader, ba_loader, max_batches = create_dual_loader(train_el_loader, train_ba_loader, args.batch_size)
        ba_iter = iter(ba_loader)
        
        print('-----Compile model-----')
        model = BayespMHCModel(device=device,
                          vocab_size=vocab_size,
                          d_model=args.d_model,
                          e_layers=args.e_layers,
                          d=args.dim,
                          n_heads=args.n_heads,
                          sigma=args.sigma,
                          window_threshold=args.window_size,
                          d_ff=args.d_ff,
                          interact_layers=args.interact_layers,
                          hla_max_len=args.hla_max_len, 
                          enc_feat=enc_feat).to(device)
        
        criterion = BayesCombinedWeightedLoss(focal_alpha_class=args.alpha, focal_gamma=args.gamma, device=device, focal_alpha=args.loss_alpha, rank_alpha= 1-args.loss_alpha)
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        print('-----Train-----')
        prediction_root = Path(dir_saver) / 'predictions'
        print('dir_saver: ', dir_saver)
        print('path_saver: ', path_saver)

        metric_best, ep_best = 0, -1
        time_train = 0
        loss_train_list =[]

        for epoch in range(1, args.epochs + 1):
            ys_train, loss_train_list, metrics_train_el, metrics_train_ba, time_train_ep = train_step(model, el_loader, ba_iter, exp, epoch,
                                                                                 args.epochs, device, train_el_data, train_ba_data, 
                                                                                 criterion, optimizer, args.batch_size)
            ys_el_val, loss_el_val_list, metrics_el_val = el_eval_step(model, val_el_loader, exp, epoch, args.epochs,
                                                           device, args.threshold, val_el_data, criterion=criterion)
            ys_ba_val, loss_ba_val_list, metrics_ba_val = ba_eval_step(model, val_ba_loader, exp, epoch, args.epochs,
                                                           device, val_el_data, criterion=criterion)
            if neo_loader is not None:
                ys_res_ba2el_neo, loss_res_ba2el_neo_list, metrics_res_ba2el_neo = ba2el_eval_step(model, neo_loader, exp, epoch, args.epochs,
                                                                              device, neo_data, criterion=criterion)
            if neot_loader is not None:
                ys_res_ba2el_neot, loss_res_ba2el_neot_list, metrics_res_ba2el_neot = ba2el_eval_step(model, neot_loader, exp, epoch, args.epochs,
                                                                              device, neot_data, criterion=criterion)
            
            metrics_ep_avg_ba = (-metrics_ba_val[0] + metrics_ba_val[1])
            metrics_ep_avg_el = (0.5*metrics_el_val[0] + metrics_el_val[2] + 0.5*metrics_el_val[-2]) / 2
            if metrics_ep_avg_ba + metrics_ep_avg_el > metric_best:
                metric_best, ep_best = metrics_ep_avg_ba + metrics_ep_avg_el, epoch
                if not os.path.exists(dir_saver):
                    os.makedirs(dir_saver)
                print('****Saving model: Best epoch = {} | mixed_metrics_Best_avg = {:.4f}'.format(ep_best, metric_best))
                print('*****Path saver: ', path_saver)
                torch.save(model.eval().state_dict(), path_saver)

            time_train += time_train_ep

        print('-----Optimization Finished!-----')
        print('-----Evaluate Results-----')

        if ep_best >= 0:
            print('*****Path saver: ', path_saver)
            model.load_state_dict(torch.load(path_saver, map_location=device, weights_only=True))
            model_eval = model.eval()

            ys_res_el_train, loss_res_el_train_list, metrics_res_el_train = el_eval_step(model_eval, train_el_loader, exp, ep_best, args.epochs,
                                                           device, args.threshold, val_el_data, criterion=criterion)
            ys_res_ba_train, loss_res_ba_train_list, metrics_res_ba_train = ba_eval_step(model_eval, train_ba_loader, exp, ep_best, args.epochs,
                                                           device, val_el_data, criterion=criterion)
            ys_res_el_val, loss_res_el_val_list, metrics_res_el_val = el_eval_step(model_eval, val_el_loader, exp, ep_best, args.epochs,
                                                           device, args.threshold, val_el_data, criterion=criterion, test=True)
            save_predictions('independent', modelname, val_el_data, ys_res_el_val, output_root=prediction_root)
            ys_res_ba_val, loss_res_ba_val_list, metrics_res_ba_val = ba_eval_step(model_eval, val_ba_loader, exp, ep_best, args.epochs,
                                                           device, val_el_data, criterion=criterion)
            if ext_loader is not None:
                ys_res_ext, loss_res_ext_list, metrics_res_ext = el_eval_step(model_eval, ext_loader, exp, ep_best, args.epochs,
                                                                              device, args.threshold, ext_data, criterion=criterion, test=True)
                save_predictions('external', modelname, ext_data, ys_res_ext, output_root=prediction_root)
                ext_fold_metrics_list.append(metrics_res_ext)
            if neo_loader is not None:
                ys_res_neo, loss_res_neo_list, metrics_res_neo = el_eval_step(model_eval, neo_loader, exp, ep_best, args.epochs,
                                                                              device, args.threshold, neo_data, criterion=criterion)
                save_predictions('neoantigen_el', modelname, neo_data, ys_res_neo, output_root=prediction_root)
                ys_res_ba2el_neo, loss_res_ba2el_neo_list, metrics_res_ba2el_neo = ba2el_eval_step(model_eval, neo_loader, exp, ep_best, args.epochs,
                                                                              device, neo_data, criterion=criterion)
                save_predictions('neoantigen', modelname, neo_data, ys_res_ba2el_neo, output_root=prediction_root)
                neoantigen_list.append(metrics_res_neo)
                ba2el_neoantigen_list.append(metrics_res_ba2el_neo)
            if neot_loader is not None:
                ys_res_neot, loss_res_neot_list, metrics_res_neot = el_eval_step(model_eval, neot_loader, exp, ep_best, args.epochs,
                                                                              device, args.threshold, neot_data, criterion=criterion)
                save_predictions('neotransfer_el', modelname, neot_data, ys_res_neot, output_root=prediction_root)
                ys_res_ba2el_neot, loss_res_ba2el_neot_list, metrics_res_ba2el_neot = ba2el_eval_step(model_eval, neot_loader, exp, ep_best, args.epochs,
                                                                              device, neot_data, criterion=criterion)
                save_predictions('neotransfer', modelname, neot_data, ys_res_ba2el_neot, output_root=prediction_root)
            save_ba_predictions('ba',modelname, val_ba_data, ys_res_ba_val, output_root=prediction_root)

            el_train_fold_metrics_list.append(metrics_res_el_train)
            el_val_fold_metrics_list.append(metrics_res_el_val)
            ba_train_fold_metrics_list.append(metrics_res_ba_train)
            ba_val_fold_metrics_list.append(metrics_res_ba_val)
            

            el_ys_train_fold_dict[exp], ba_ys_train_fold_dict[exp], el_ys_val_fold_dict[exp], ba_ys_val_fold_dict[exp] = ys_res_el_train, ys_res_ba_train, ys_res_el_val, ys_res_ba_val
            loss_train_fold_dict[exp], el_loss_val_fold_dict[exp], ba_loss_val_fold_dict[exp] = loss_train_list, loss_res_el_val_list, loss_res_ba_val_list

        print("Total training time: {:6.2f} sec".format(time_train))
        
    Path(dir_saver).mkdir(parents=True, exist_ok=True)
    with open(Path(dir_saver) / 'train_el.pkl', 'wb') as f:
        pickle.dump(el_ys_train_fold_dict, f)
    with open(Path(dir_saver) / 'train_ba.pkl', 'wb') as f:
        pickle.dump(ba_ys_train_fold_dict, f)
    with open(Path(dir_saver) / 'val_el.pkl', 'wb') as f:
        pickle.dump(el_ys_val_fold_dict, f)
    with open(Path(dir_saver) / 'val_ba.pkl', 'wb') as f:
        pickle.dump(ba_ys_val_fold_dict, f)
    
