from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score, auc
from sklearn.metrics import precision_recall_curve, mean_squared_error
import os
import numpy as np
import pandas as pd
from collections import Counter


def calculate_ppvn(y_true, y_scores, n, return_all = False):

    sorted_indices = sorted(range(len(y_scores)), key=lambda i: y_scores[i], reverse=True)
    sorted_y_true = [y_true[i] for i in sorted_indices]
    if return_all is True:
        ppvn_list = []
        for i in range(1, n+1):
            ppvn_list.append(sum(sorted_y_true[:i])/i)
        return ppvn_list
    ppvn = sum(sorted_y_true[:n])/n
    return ppvn


def dcg_at_k(r, k):
    
    r = np.asarray(r)[:k]
    if r.size:
        return np.sum(r / np.log2(np.arange(2, r.size + 2)))
    return 0.0


def ndcg_at_k(r, k):

    dcg_max = dcg_at_k(sorted(r, reverse=True), k)
    if not dcg_max:
        return 0.0
    return dcg_at_k(r, k) / dcg_max


def compute_ndcg(true_labels, pred_scores, k):
    '''compute NDCG@K metrics'''

    sorted_indices = np.argsort(pred_scores)[::-1]
    sorted_labels = np.array(true_labels)[sorted_indices]
    ndcg = ndcg_at_k(sorted_labels, k+1)
    
    return ndcg


def base_cls_performances(y_true, y_pred, y_prob, data, print_=True):

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel().tolist()
    accuracy = (tp + tn) / (tn + fp + fn + tp)
    if print_:
        print('tn = {}, fp = {}, fn = {}, tp = {}'.format(tn, fp, fn, tp))
        print('y_pred: 0 = {} | 1 = {}'.format(Counter(y_pred)[0], Counter(y_pred)[1]))
        print('y_true: 0 = {} | 1 = {}'.format(Counter(y_true)[0], Counter(y_true)[1]))
    mcc = -1
    try:
        mcc = ((tp * tn) - (fn * fp)) / np.sqrt(float((tp + fn) * (tn + fp) * (tp + fp) * (tn + fn)))
        print('MCC Score: ', mcc)

    except:
        print('MCC Error: ', (tp + fn) * (tn + fp) * (tp + fp) * (tn + fn))
        mcc = -1
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    try:
        recall = tp / (tp + fn)
    except:
        recall = np.nan

    try:
        precision = tp / (tp + fp)
    except:
        precision = np.nan

    try:
        f1 = 2 * precision * recall / (precision + recall)
    except:
        f1 = np.nan

    roc_auc = roc_auc_score(y_true, y_prob)
    prec, reca, _ = precision_recall_curve(y_true, y_prob)
    aupr = auc(reca, prec)
    n = Counter(y_true)[1]
    ppvn = calculate_ppvn(y_true, y_prob, n)
    #ppvn_list = calculate_ppvn(y_true, y_prob, n, return_all=True)
    ppvn_list = []
    ndcg_all = compute_ndcg(y_true, y_prob, n)
    if print_:
        print('auc={:.4f}|aupr={:.4f}|ppvn={:.4f}'.format(roc_auc, aupr, ppvn))
        print('ndcg @all={:.4f}| mcc={:.4f}'.format(ndcg_all, mcc))

    return (roc_auc, aupr, ppvn, ndcg_all, mcc, ppvn_list)

def base_ba_performances(y_true, y_pred, data, print_=True):
    """
    适配 BA 任务（回归）的评估函数，复用原始代码中的 compute_ndcg 接口
    输入: 
        y_true: 真实结合强度值列表（连续值）
        y_pred: 预测结合强度值列表（连续值）
        data: 原数据 (保持参数兼容性)
        print_: 是否打印结果
    返回值:
        Tuple (rmse, ndcg_all)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    # 计算 RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    n = len(y_true)  # 取全体样本计算 ndcg（或根据具体需求设置）
    ndcg_all = compute_ndcg(y_true, y_pred, n)
    
    # 打印结果（保持原有格式）
    if print_:
        print(f'RMSE = {rmse:.4f} | NDCG (n={n}) = {ndcg_all:.4f}')
    
    return (rmse, ndcg_all)


def base_transfer(y_prob, threshold=0.5):
    return np.array([[0, 1][x > threshold] for x in y_prob])

def base_el_performances_to_pd(performances_dict):
    metrics_name = ['roc_auc', 'aupr', 'ppvn', 'ndcg@all', 'mcc', 'ppvn_all']
    performances_pd = pd.DataFrame(performances_dict, columns=metrics_name)
    return performances_pd

def base_ba_performances_to_pd(performances_dict):
    metrics_name = ['RMSE', 'NDCG']
    performances_pd = pd.DataFrame(performances_dict, columns=metrics_name)
    return performances_pd