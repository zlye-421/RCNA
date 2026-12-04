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
from Model.BayesRCNA import BayespMHCTCRModel3
from Dataset.encode import make_pTCR_data
from utils.metrics import base_cls_performances, base_transfer
from Dataset.dataloader import pTCRDataSet

ROOT = Path(__file__).resolve().parents[1]
STANDARD_KL = {"unipMHC": 0.10, "unimix": 0.15}

vocab = {'C': 1, 'W': 2, 'V': 3, 'A': 4, 'H': 5, 'T': 6, 'E': 7, 'K': 8, 'N': 9, 'P': 10, 'I': 11, 'L': 12, 'S': 13, 'D': 14, 'G': 15, 'Q': 16, 'R': 17, 'Y': 18, 'F': 19, 'M': 20, '-': 0}
vocab_size = len(vocab)
f_mean = lambda l: sum(l) / len(l)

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
    
class BayesWeightedFocalLoss(nn.Module):
    def __init__(self, 
                 device="cuda",
                 # FocalLoss参数
                 alpha=0.5, 
                 gamma=1.5,
                 kl_multiplier=1.0,
                ):
        super().__init__()
        self.kl_multiplier = kl_multiplier
        # 初始化两个损失函数
        self.focal_loss = WeightedFocalLoss(
            device=device, 
            alpha=alpha, 
            gamma=gamma
        )

    def forward(self, inputs, targets, kl_div, n_epochs, epoch, batchsize):
        """
        同时处理两种损失：
        - inputs: 分类任务的logits [B, C]
        - targets: 分类标签 [B]
        - y_pred: 回归任务的预测值 [B, 1]
        - y_true: 回归真实值 [B]
        """
        # 计算焦点损失
        loss_focal = self.focal_loss(inputs, targets)
        kl_weight = 2**(n_epochs - epoch) / (2**n_epochs - epoch)
        loss_kl = kl_div / batchsize
        # 加权平均
        total_loss = kl_weight * (self.kl_multiplier * kl_div / batchsize) + loss_focal
        return total_loss, loss_focal, loss_kl
    

def data_with_loader(type_='train', batch_size=1024, pep_max_len=11, hla_max_len=34, tcr_max_len=30, datapath='../data/pTCR/', encodings='d', optional=False):

    print(os.path.abspath(datapath))
    path = Path(datapath) / '{}_data.csv'.format(type_)
    if optional and not path.is_file():
        print(f'Optional evaluation skipped: {path.name} was not supplied.')
        return (None,) * 6
    data = pd.read_csv(path, index_col=False)

    pep_inputs, hla_inputs, tcr_inputs, labels, pep_extra, hla_extra = make_pTCR_data(data, pep_max_len, hla_max_len, tcr_max_len, encodings=encodings)
    loader = Data.DataLoader(pTCRDataSet(pep_inputs, hla_inputs, tcr_inputs, labels, pep_extra, hla_extra), batch_size, shuffle=False, num_workers=0)

    return data, pep_inputs, hla_inputs, tcr_inputs, labels, loader


def train_step(model, train_loader, fold, epoch, epochs, device, threshold, data, criterion, optimizer, bsz):

    time_train_ep = 0
    model.train()
    y_true_train_list, y_prob_train_list = [], []
    loss_train_list, loss_focal_list, loss_kldiv_list, dec_attns_train_list = [], [], [], []
    for train_pep_inputs, train_hla_inputs, train_tcr_inputs, train_labels, train_pep_extra, train_hla_extra in tqdm(train_loader):
        '''
        pep_inputs: [batch_size, pep_len]
        hla_inputs: [batch_size, hla_len]
        train_outputs: [batch_size, 2]
        '''
        train_pep_inputs, train_hla_inputs, train_tcr_inputs, train_labels, train_pep_extra, train_hla_extra = train_pep_inputs.to(
            device), train_hla_inputs.to(device), train_tcr_inputs.to(device), train_labels.to(device), train_pep_extra.to(device), train_hla_extra.to(device)

        t1 = time.time()
        train_outputs, _, kl_div = model.forward(train_pep_inputs, train_hla_inputs, train_pep_extra, train_hla_extra, train_tcr_inputs)
        train_loss, focal_loss, kl_div_loss = criterion(train_outputs, train_labels, kl_div, epochs, epoch, bsz)
        time_train_ep += time.time() - t1

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        y_true_train = train_labels.cpu().numpy()
        y_prob_train = nn.Softmax(dim=1)(train_outputs)[:, 1].cpu().detach().numpy()

        y_true_train_list.extend(y_true_train)
        y_prob_train_list.extend(y_prob_train)
        loss_train_list.append(train_loss)
        loss_focal_list.append(focal_loss)
        loss_kldiv_list.append(kl_div_loss)

    y_pred_train_list = base_transfer(y_prob_train_list, threshold)
    ys_train = (y_true_train_list, y_pred_train_list, y_prob_train_list)

    print('Exp-{}****Train (Ep avg): Epoch-{}/{} | Loss = {:.4f} | Focal Loss = {:.4f} | KLdiv Loss = {:.4f} | Time = {:.4f} sec'.format(fold, epoch, epochs,
                                                                                              f_mean(loss_train_list),
                                                                                              f_mean(loss_focal_list),
                                                                                              f_mean(loss_kldiv_list),
                                                                                              time_train_ep))
    metrics_train = base_cls_performances(y_true_train_list, y_pred_train_list, y_prob_train_list, data, print_=True)

    return ys_train, loss_train_list, metrics_train, time_train_ep


def eval_step(model, val_loader, fold, epoch, epochs, device, threshold, data, criterion):

    model.eval()
    with torch.no_grad():
        loss_val_list, dec_attns_val_list = [], []
        y_true_val_list, y_prob_val_list = [], []
        for val_pep_inputs, val_hla_inputs, val_tcr_inputs, val_labels, train_pep_extra, train_hla_extra in tqdm(val_loader):
            val_pep_inputs, val_hla_inputs, val_tcr_inputs, val_labels, train_pep_extra, train_hla_extra = val_pep_inputs.to(device), val_hla_inputs.to(
                device), val_tcr_inputs.to(device), val_labels.to(device), train_pep_extra.to(device), train_hla_extra.to(device)
            val_outputs, _, _ = model.forward(val_pep_inputs, val_hla_inputs, train_pep_extra, train_hla_extra, val_tcr_inputs)
            val_loss = criterion.focal_loss(val_outputs, val_labels)

            y_true_val = val_labels.cpu().numpy()
            y_prob_val = nn.Softmax(dim=1)(val_outputs)[:, 1].cpu().detach().numpy()

            y_true_val_list.extend(y_true_val)
            y_prob_val_list.extend(y_prob_val)
            loss_val_list.append(val_loss)

        y_pred_val_list = base_transfer(y_prob_val_list, threshold)
        ys_val = (y_true_val_list, y_pred_val_list, y_prob_val_list)

        print('Exp-{} ****Test  Epoch-{}/{}: Loss = {:.6f}'.format(fold, epoch, epochs, f_mean(loss_val_list)))
        metrics_val = base_cls_performances(y_true_val_list, y_pred_val_list, y_prob_val_list, data, print_=True)
    return ys_val, loss_val_list, metrics_val


def save_predictions(test_type, modelname, test_data, ys_test, data_type, output_root=None):
    """保存测试集预测结果到CSV"""
        
    y_true, y_pred, y_prob = ys_test
    results_df = pd.DataFrame({
        "MHC": test_data["MHC"],        
        "Peptide": test_data["Peptide"],
        "CDR3b": test_data["CDR3b"], 
        "prob": y_prob                  
    })
    directory = (Path(output_root) / Path(modelname).stem if output_root is not None
                 else Path('./ptcr_results') / data_type / modelname)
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
    parser = argparse.ArgumentParser(prog='RCNA', description="Train the RCNA TCR recognition model")

    parser.add_argument("--pep_max_len", default=11, type=int, help="The max length of Pep sequence.")
    parser.add_argument("--hla_max_len", default=34, type=int, help="The max length of HLA sequence.")
    parser.add_argument("--tcr_max_len", default=25, type=int, help="The max length of TCR sequence.")
    parser.add_argument("--batch_size", default=1024, type=int, help="The number of batch size.")
    parser.add_argument("--epochs", default=20, type=int, help="The number of epochs.")
    parser.add_argument("--device", default="cuda", help="Set the device number.")
    parser.add_argument("--alpha", default=0.75, type=float, help="Parameter of focal loss.")
    parser.add_argument("--gamma", default=2, type=float, help="Parameter of focal loss.")
    parser.add_argument("--threshold", default=0.5, type=float, help="The threshold during evaluation.")
    parser.add_argument("--lr", default=1e-3, type=float, help="Set the learning rate.")
    parser.add_argument("--output_dir", default="./checkpoints/pTCR", type=str, help="The path to save the model.")
    parser.add_argument("--d_model", default=64 , type=int, help="The dimension of embedding space.")
    parser.add_argument("--e_layers", default=3, type=int, help="The number of encoder layers.")
    parser.add_argument("--dim", default=64, type=int, help="The dimension of sliding attention.")
    parser.add_argument("--n_heads", default=9, type=int, help="The number of heads.")
    parser.add_argument("--sigma", default=1., help="The bandwidth of space matrix.")
    parser.add_argument("--window_size", default="default", type=str, choices=['1', '2', '3', '4'],
                        help="The parameter to control the window size during the sliding process.")
    parser.add_argument("--d_ff", default=512, type=int, help="The dimension of FeedForward layer.")
    parser.add_argument("--interact_layers", default=1, type=int, help="The number of sliding attention layers.")
    parser.add_argument("--d_layers", default=1, type=int, help="The number of decoder layers.")
    parser.add_argument("--exp", default=1, type=int, help="The number of experiments.")
    parser.add_argument("--data_dir", default='./data/pTCR/', type=str, help="The root path of data files.")
    parser.add_argument("--data_name", default='unimix', type=str, choices=['random', 'unipep', 'reftcr', 'unimix','unipMHC', 'randompMHC', 'mixedTCR', 'randomTCR'],
                        help="Choose different datasets generated by different negative datasampling.")
    parser.add_argument("--encodings", default='bd', type=str, help='extra encodings, d for default, b for blousom, a for atchley')
    parser.add_argument("--weight_decay", default=0.01, type=float, help="weight decay of optimizer")
    parser.add_argument("--loss_alpha", default=0.5, type=float, help="weight decay of optimizer")
    parser.add_argument("--seed", default=0, type=int, help='Random seed for new training runs.')
    parser.add_argument("--pretrained-model", type=Path, default=ROOT.parent / "model_weights" / "pMHC_1.pt",
                        help="Presentation checkpoint used for initialization and prior transfer.")
    parser.add_argument("--kl-multiplier", type=float, default=None,
                        help="Multiplier for the scheduled KL term. Defaults: unipMHC 0.10, unimix 0.15, other strategies 1.0.")

    args = parser.parse_args()
    if args.kl_multiplier is None:
        args.kl_multiplier = STANDARD_KL.get(args.data_name, 1.0)
    if not math.isfinite(args.kl_multiplier) or args.kl_multiplier < 0:
        parser.error("--kl-multiplier must be finite and nonnegative")
    if not args.pretrained_model.is_file():
        parser.error(f"Presentation checkpoint not found: {args.pretrained_model}")
    print(f"Training strategy: {args.data_name}; KL multiplier: {args.kl_multiplier:g}")
    
    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        args.device = "cpu"
    device = torch.device(args.device)
    tgt_len = args.pep_max_len + args.hla_max_len
    dir_saver = args.output_dir
    datapath = os.path.join(args.data_dir, args.data_name)
    print(datapath)
    
    encodings = args.encodings
    
    enc_feat = args.d_model
    if 'a' in encodings:
        enc_feat += 5
    if 'b' in encodings:
        enc_feat += 20
        
    idp_data, idp_pep_inputs, idp_hla_inputs, idp_tcr_inputs, idp_labels, idp_loader = data_with_loader(
        type_='independent_test', batch_size=args.batch_size, pep_max_len=args.pep_max_len,
        hla_max_len=args.hla_max_len, tcr_max_len=args.tcr_max_len, datapath=datapath, encodings=encodings, optional=True)

    test_data, test_pep_inputs, test_hla_inputs, test_tcr_inputs, test_labels, test_loader = data_with_loader(
        type_='neo_test', batch_size=args.batch_size, pep_max_len=args.pep_max_len,
        hla_max_len=args.hla_max_len, tcr_max_len=args.tcr_max_len, datapath=datapath, encodings=encodings, optional=True)
    
    ys_train_fold_dict, ys_val_fold_dict = {}, {}
    train_fold_metrics_list, val_fold_metrics_list, idp_fold_metrics_list = [], [], []
    neoantigen_list = []
    #dbpepneo_fold_metrics_list = []

    attns_train_fold_dict, attns_val_fold_dict = {}, {}
    loss_train_fold_dict, loss_val_fold_dict = {}, {}

    for exp in range(0, args.exp):
        modelname = f'TCR_{exp + 1}.pt'
        path_saver = str(Path(dir_saver) / modelname)
        if Path(path_saver).exists():
            raise FileExistsError(f'{path_saver} already exists; choose a new --output_dir.')
        set_seed(args.seed)
        print('=====Exp-{}====='.format(exp))
        print('-----Generate data loader-----')

        train_data, train_pep_inputs, train_hla_inputs, train_tcr_inputs, train_labels, train_loader = data_with_loader(
            type_='train', batch_size=args.batch_size, pep_max_len=args.pep_max_len, hla_max_len=args.hla_max_len, tcr_max_len=args.tcr_max_len, datapath=datapath, encodings=encodings)
        val_data, val_pep_inputs, val_hla_inputs, val_tcr_inputs, val_labels, val_loader = data_with_loader(
            type_='val', batch_size=args.batch_size, pep_max_len=args.pep_max_len, hla_max_len=args.hla_max_len, tcr_max_len=args.tcr_max_len, datapath=datapath, encodings=encodings)
        print('Exp-{} Label info: Train = {} | Val = {}'.format(exp, Counter(train_data.Label),
                                                                 Counter(val_data.Label)))

        print('-----Compile model-----')
        model = BayespMHCTCRModel3(device=device,
                            vocab_size=vocab_size,
                            d_model=args.d_model,
                            e_layers=args.e_layers,
                            d=args.dim,
                            n_heads=args.n_heads,
                            sigma=args.sigma,
                            window_threshold=args.window_size,
                            d_ff=args.d_ff,
                            interact_layers=args.interact_layers,
                            tgt_len=tgt_len,
                            hla_max_len=args.hla_max_len,
                            d_layers=args.d_layers, 
                            enc_feat = enc_feat).to(device)
        model.load_pMHC_pretrain(str(args.pretrained_model), transfer_prior=True)
        criterion = BayesWeightedFocalLoss(device=device, alpha=args.alpha, gamma=args.gamma,
                                          kl_multiplier=args.kl_multiplier)
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        print('-----Train-----')
        prediction_root = Path(dir_saver) / 'predictions'
        print('dir_saver: ', dir_saver)
        print('path_saver: ', path_saver)

        metric_best, ep_best = 0, -1
        time_train = 0

        for epoch in range(1, args.epochs + 1):
            ys_train, loss_train_list, metrics_train, time_train_ep = train_step(model, train_loader, exp, epoch,
                                                                                 args.epochs, device, args.threshold, train_data, criterion=criterion, 
                                                                                 optimizer=optimizer, bsz=args.batch_size)
            ys_val, loss_val_list, metrics_val = eval_step(model, val_loader, exp, epoch, args.epochs,
                                                           device, args.threshold, val_data, criterion=criterion)
            if idp_loader is not None:
                ys_res_idp, loss_res_idp_list, metrics_res_idp = eval_step(model, idp_loader, exp, epoch, args.epochs,
                                                                              device, args.threshold, idp_data, criterion=criterion)
            if test_loader is not None:
                ys_res_test, loss_res_test_list, metrics_res_test = eval_step(model, test_loader, exp, epoch, args.epochs,
                                                                              device, args.threshold, test_data, criterion=criterion)
            if epoch == args.epochs:
                save_predictions('vallast', modelname, val_data, ys_val, args.data_name, output_root=prediction_root)
                if test_loader is not None:
                    save_predictions('neolast', modelname, test_data, ys_res_test, args.data_name, output_root=prediction_root)
            #0401ablation
            #metrics_ep_avg = (metrics_val[0] + metrics_val[2]) / 2
            metrics_ep_avg = (0.5*metrics_val[0] + metrics_val[2]) / 2
            if metrics_ep_avg > metric_best:
                metric_best, ep_best = metrics_ep_avg, epoch
                if not os.path.exists(dir_saver):
                    os.makedirs(dir_saver)
                print('****Saving model: Best epoch = {} | 2metrics_Best_avg = {:.4f}'.format(ep_best, metric_best))
                print('*****Path saver: ', path_saver)
                torch.save(model.eval().state_dict(), path_saver)

            time_train += time_train_ep
        #torch.save(model.eval().state_dict(), str(path_saver)+'last')

        print('-----Optimization Finished!-----')
        print('-----Evaluate Results-----')

        if ep_best >= 0:
            print('*****Path saver: ', path_saver)
            model.load_state_dict(torch.load(path_saver, map_location=device, weights_only=True))
            model_eval = model.eval()

            ys_res_train, loss_res_train_list, metrics_res_train = eval_step(model_eval, train_loader, exp, ep_best,
                                                                             args.epochs, device, args.threshold, train_data, criterion=criterion)
            ys_res_val, loss_res_val_list, metrics_res_val = eval_step(model_eval, val_loader, exp, ep_best, args.epochs,
                                                                       device, args.threshold, val_data, criterion=criterion)
            save_predictions('val', modelname, val_data, ys_res_val, args.data_name, output_root=prediction_root)
            if idp_loader is not None:
                ys_res_idp, loss_res_idp_list, metrics_res_idp = eval_step(model_eval, idp_loader, exp, epoch, args.epochs,
                                                                              device, args.threshold, idp_data, criterion=criterion)
                save_predictions('idp', modelname, idp_data, ys_res_idp, args.data_name, output_root=prediction_root)
                idp_fold_metrics_list.append(metrics_res_idp)
            if test_loader is not None:
                ys_res_test, loss_res_test_list, metrics_res_test = eval_step(model_eval, test_loader, exp, epoch, args.epochs,
                                                                              device, args.threshold, test_data, criterion=criterion)
                save_predictions('neo', modelname, test_data, ys_res_test, args.data_name, output_root=prediction_root)
                neoantigen_list.append(metrics_res_test)

            train_fold_metrics_list.append(metrics_res_train)
            val_fold_metrics_list.append(metrics_res_val)
            

            ys_train_fold_dict[exp], ys_val_fold_dict[exp] = ys_res_train, ys_res_val
            loss_train_fold_dict[exp], loss_val_fold_dict[exp] = loss_res_train_list, loss_res_val_list

        print("Total training time: {:6.2f} sec".format(time_train))

