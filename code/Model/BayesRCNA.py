import torch
import torch.nn as nn
import random
import warnings
import numpy as np
from Model.DualAttention import BayesIntercoder
from Model.SubLayer import PoswiseFeedForwardNet, BayesFeedForward, TripletAttention, Linear_BBB
from einops.layers.torch import Rearrange

random.seed(1226)
warnings.filterwarnings("ignore")

def index2onehot(pep, hla, tcr, device):

    acid = torch.tensor([14, 7, 0]).to(device)
    alkali = torch.tensor([5, 8, 17, 0]).to(device)
    hydrophobic = torch.tensor([19, 4, 12, 20, 11, 2, 10, 3, 0]).to(device)
    hydrogen = torch.tensor([17, 8, 14, 7, 13, 9, 6, 16, 5, 18, 2, 0]).to(device)

    pep_code = torch.zeros_like(pep).type('torch.FloatTensor').to(pep.device).unsqueeze(-1).repeat(1, 1, 4)
    hla_code = torch.zeros_like(hla).type('torch.FloatTensor').to(hla.device).unsqueeze(-1).repeat(1, 1, 4)

    pep_code[:, :, 0][torch.isin(pep, acid)] = 1.
    hla_code[:, :, 0][torch.isin(hla, acid)] = 1.

    pep_code[:, :, 1][torch.isin(pep, alkali)] = 1.
    hla_code[:, :, 1][torch.isin(hla, alkali)] = 1.

    pep_code[:, :, 2][torch.isin(pep, hydrophobic)] = 1.
    hla_code[:, :, 2][torch.isin(hla, hydrophobic)] = 1.

    pep_code[:, :, 3][torch.isin(pep, hydrogen)] = 1.
    hla_code[:, :, 3][torch.isin(hla, hydrogen)] = 1.
    
    if tcr is not None:
        tcr_code = torch.zeros_like(tcr).type('torch.FloatTensor').to(tcr.device).unsqueeze(-1).repeat(1, 1, 4)
        tcr_code[:, :, 0][torch.isin(tcr, acid)] = 1.
        tcr_code[:, :, 1][torch.isin(tcr, alkali)] = 1.
        tcr_code[:, :, 2][torch.isin(tcr, hydrophobic)] = 1.
        tcr_code[:, :, 3][torch.isin(tcr, hydrogen)] = 1.
        return pep_code, hla_code, tcr_code

    tcr_code = None
    return pep_code, hla_code, tcr_code


def get_attn_pad_mask(seq_q, seq_k):
    '''
    seq_q: [batch_size, seq_len]
    seq_k: [batch_size, seq_len]
    seq_len could be src_len or it could be tgt_len
    seq_len in seq_q and seq_len in seq_k maybe not equal
    '''
    batch_size, len_q = seq_q.shape[0], seq_q.shape[1]
    batch_size, len_k = seq_k.shape[0], seq_k.shape[1]
    # eq(zero) is PAD token
    pad_attn_mask = seq_k.data.eq(0).unsqueeze(1)  # [batch_size, 1, len_k]
    return pad_attn_mask.expand(batch_size, len_q, len_k)  # [batch_size, len_q, len_k]


class SeqEncoderLayer(nn.Module):
    def __init__(self, d_model):
        super(SeqEncoderLayer, self).__init__()
        self.cov1 = torch.nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1, stride=1)
        self.bn1 = torch.nn.BatchNorm1d(d_model)
        self.relu = torch.nn.ReLU(inplace=True)
        self.cov2 = torch.nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1, stride=1)
        self.bn2 = torch.nn.BatchNorm1d(d_model)

    def forward(self, enc_inputs):
        '''
        enc_inputs: [batch_size, src_len, d_model]
        enc_self_attn_mask: [batch_size, src_len, src_len]
        '''
        # enc_outputs: [batch_size, src_len, d_model], attn: [batch_size, n_heads, src_len, src_len]
        x = self.cov1(enc_inputs)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.cov2(x)
        x = self.bn2(x)

        x = x + enc_inputs
        enc_outputs = self.relu(x)

        return enc_outputs
    
    
class SeqEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, e_layers):
        super(SeqEncoder, self).__init__()
        self.src_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.layers = nn.ModuleList([SeqEncoderLayer(d_model=d_model) for _ in range(e_layers)])

    def forward(self, enc_inputs):
        '''
        enc_inputs: [batch_size, src_len]
        '''
        enc_outputs = self.src_emb(enc_inputs)
        enc_outputs = enc_outputs.transpose(1, 2)
        for layer in self.layers:
            # enc_outputs: [batch_size, src_len, d_model], enc_self_attn: [batch_size, n_heads, src_len, src_len]
            enc_outputs = layer(enc_outputs)
        enc_outputs = enc_outputs.transpose(2, 1)
        return enc_outputs
    
    
class HLAEncoderLayer(nn.Module):
    def __init__(self, d_model):
        super(HLAEncoderLayer, self).__init__()

        self.convBlock1 = SeqEncoderLayer(d_model=d_model)
        self.convBlock2 = SeqEncoderLayer(d_model=d_model)
        self.convBlock3 = SeqEncoderLayer(d_model=d_model)

    def forward(self, enc_inputs):
        '''
        enc_inputs: [batch_size, src_len, d_model]
        enc_self_attn_mask: [batch_size, src_len, src_len]
        '''
        HLA_1 = enc_inputs[:, :, 4:18]
        HLA_2 = torch.cat([enc_inputs[:, :, :4], enc_inputs[:, :, 18:24]], dim=-1)
        HLA_3 = enc_inputs[:, :, 24:]

        # enc_outputs: [batch_size, src_len, d_model], attn: [batch_size, n_heads, src_len, src_len]
        HLA_1_outputs = self.convBlock1(HLA_1)
        HLA_2_outputs = self.convBlock2(HLA_2)
        HLA_3_outputs = self.convBlock3(HLA_3)

        enc_outputs = torch.cat([HLA_2_outputs[:, :, :4], HLA_1_outputs, HLA_2_outputs[:, :, 4:], HLA_3_outputs], dim=-1)
        return enc_outputs


class HLAEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, e_layers):
        super(HLAEncoder, self).__init__()
        self.src_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        # self.pos_emb = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([HLAEncoderLayer(d_model) for _ in range(e_layers)])

    def forward(self, enc_inputs):
        '''
        enc_inputs: [batch_size, src_len]
        '''
        enc_outputs = self.src_emb(enc_inputs)
        enc_outputs = enc_outputs.transpose(1, 2)
        for layer in self.layers:
            # enc_outputs: [batch_size, src_len, d_model], enc_self_attn: [batch_size, n_heads, src_len, src_len]
            enc_outputs = layer(enc_outputs)
        enc_outputs = enc_outputs.transpose(2, 1)
        return enc_outputs
    
    
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, d, n_heads, device):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.d = d
        self.n_heads = n_heads
        self.device = device
        self.W_Q = nn.Linear(d_model, d * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d * n_heads, bias=False)
        self.fc = nn.Linear(n_heads * d, d_model, bias=False)
    def forward(self, input_Q, input_V, attn):
        # Q: B,lenQ,d    V: B,lenV,d
        #return B,lenQ,d

        residual, batch_size = input_Q, input_Q.size(0)
        Q = self.W_Q(input_Q).view(batch_size, -1, self.n_heads, self.d).transpose(1, 2)
        V = self.W_V(input_V).view(batch_size, -1, self.n_heads, self.d).transpose(1, 2)
        attn = nn.Softmax(dim=-1)(attn)
        attn = torch.where(torch.isnan(attn), torch.full_like(attn, 0), attn)
        context = torch.matmul(attn, V) + (1 - attn.sum(-1).unsqueeze(-1)) * Q
        context = context.transpose(1, 2).reshape(batch_size, -1, self.n_heads * self.d)
        output = self.fc(context)
        return nn.LayerNorm(self.d_model).to(self.device)(output + residual), attn

    
class TripletDecoder(nn.Module):
    def __init__(self, d_model, device):
        super(TripletDecoder, self).__init__()
        self.d_model = d_model
        self.triple_attn = TripletAttention().to(device)
        
        self.projection = nn.Sequential(    
            Rearrange('b c h w -> b (c h w)'),
            # 线性层序列
            nn.Linear(d_model * 25 * 45, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        ).to(device)
        self.dropout = nn.Dropout(0.2)

    def forward(self, pmhc_inputs, tcr_inputs, pmhc_example, tcr_example):
        ptcr_attn_mask = get_attn_pad_mask(tcr_example, pmhc_example)  # [B, 25, 45]
        B, d = pmhc_inputs.size(0), pmhc_inputs.size(2)  # 获取batch和通道维度
        # 维度扩展操作
        ptcr_attn_mask = ptcr_attn_mask.unsqueeze(1)      # [B,1,25,45]
        ptcr_attn_mask = ptcr_attn_mask.expand(B, d, 25, 45)  # [B,d,25,45]
        attn_map = torch.matmul(
            tcr_inputs.transpose(2,1).unsqueeze(-1),  # [B, d, 25, 1]
            pmhc_inputs.transpose(2,1).unsqueeze(-2)  # [B, d, 1, 45]
        )  # -> [B, d, 25, 45]

        attn_map = attn_map.masked_fill(ptcr_attn_mask == True, 0)
        attn_residual = attn_map
        attn_map = self.triple_attn(attn_map)  # 保持 [B, d, 25, 45]
        attn_map = attn_map + attn_residual
        output = self.dropout(self.projection(attn_map))  # -> [B, 2]
        
        return output, attn_map
    
    
class TripletDecoder2(nn.Module):
    def __init__(self, d_model, device):
        super(TripletDecoder2, self).__init__()
        self.d_model = d_model
        self.triple_attn = TripletAttention().to(device)
        
        self.projection = nn.Sequential(    
            Rearrange('b c h w -> b (c h w)'),
            # 线性层序列
            nn.Linear(d_model * 25 * 45, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        ).to(device)
        self.dropout = nn.Dropout(0.2)

    def forward(self, pmhc_inputs, tcr_inputs, pmhc_example, tcr_example, return_attn_value=False):
        ptcr_attn_mask = get_attn_pad_mask(tcr_example, pmhc_example)  # [B, 25, 45]
        B, d = pmhc_inputs.size(0), pmhc_inputs.size(2)  # 获取batch和通道维度
        # 维度扩展操作
        ptcr_attn_mask = ptcr_attn_mask.unsqueeze(1)      # [B,1,25,45]
        ptcr_attn_mask = ptcr_attn_mask.expand(B, d, 25, 45)  # [B,d,25,45]
        attn_map = torch.matmul(
            tcr_inputs.transpose(2,1).unsqueeze(-1) ,  # [B, d, 25, 1]
            pmhc_inputs.transpose(2,1).unsqueeze(-2)   # [B, d, 1, 45]
        ) / torch.sqrt(torch.tensor(d)) # -> [B, d, 25, 45]

        attn_residual = attn_map
        attn_feat = self.triple_attn(attn_map)
        attn_map_ = attn_map
        #attn_map = self.softmax_2d(attn_map.masked_fill(ptcr_attn_mask == True, -1e9))
        attn_map = self.softmax_2d(attn_feat.masked_fill(ptcr_attn_mask == True, -1e9))
        attn_map = torch.where(torch.isnan(attn_map), torch.full_like(attn_map, 0), attn_map)
        attn_feat = attn_feat + attn_residual
        output = self.dropout(self.projection(attn_feat))  # -> [B, 2]
        
        if return_attn_value:
            return output, attn_map_
        
        return output, attn_map
    
    def softmax_2d(self, x):
        """将25×45的二维空间视为整体进行Softmax"""
        B, d = x.shape[0], x.shape[1]
        x_flat = x.view(B, d, -1)        # [B, d, 25 * 45]
        probs = torch.softmax(x_flat, dim=-1)
        return probs.view(B, d, 25, 45)  # 恢复原始形状
    

class BayespMHCModel(nn.Module):
    def __init__(self, device, vocab_size, d_model, e_layers, d, n_heads, sigma, window_threshold, d_ff, interact_layers, hla_max_len, enc_feat):
        super().__init__()
        self.device = device
        self.pep_encoder = SeqEncoder(vocab_size, d_model, e_layers).to(device)
        self.hla_encoder = HLAEncoder(vocab_size, d_model, e_layers).to(device)
        self.pep_extra_encoder = nn.Linear(enc_feat, d_model).to(device)
        self.hla_extra_encoder = nn.Linear(enc_feat, d_model).to(device)
        
        self.binaryInteraction = BayesIntercoder(d_model, d, n_heads, sigma, window_threshold, device, d_ff, interact_layers).to(device)
        
        # pMHC专用投影层
        self.ELprojection = nn.Sequential(
            nn.Linear(45 * d_model, 256),  # 调整输入维度
            nn.ReLU(True),
            nn.BatchNorm1d(256),
            nn.Linear(256, 64),
            nn.ReLU(True),
            nn.Linear(64, 3)
        ).to(device)
        
        self.BAprojection = nn.Sequential(
            nn.Linear(45 * d_model, 256),  # 调整输入维度
            nn.ReLU(True),
            nn.BatchNorm1d(256),
            nn.Linear(256, 64),
            nn.ReLU(True),
            nn.Linear(64, 1)
        ).to(device)
        self.dropout = nn.Dropout(0.2)
        self.hla_max_len = hla_max_len
        self.kl_div = 0.0

    def forward_features(self, pep_inputs, hla_inputs, pep_extra, hla_extra, return_binary_attn = False):
        pep_code, hla_code, _ = index2onehot(pep_inputs, hla_inputs, None, self.device)
        
        binary_mask = torch.matmul(pep_code, hla_code.transpose(-1, -2))
        binary_mask[binary_mask > 0] = 1
        
        pep_pos = (torch.arange(11).type('torch.FloatTensor').to(self.device) + 1.) * (33 / 11.) - 0.5*(33 / 11.)
        hla_pos = torch.arange(34).type('torch.FloatTensor').to(self.device)
        pep2hla = torch.exp(-torch.square(hla_pos.unsqueeze(1) - pep_pos.unsqueeze(0))/(2*1.5*1.5))
        pep2hla[pep2hla < 1e-3] = -np.inf
        pep2hla[pep2hla >= 1e-3] = 1.
        pep2hla = torch.softmax(pep2hla, dim=-1).unsqueeze(0)  # [batch-size, 34, 11]
        
        pep_enc_outputs = self.pep_encoder(pep_inputs)
        hla_enc_outputs = self.hla_encoder(hla_inputs)
        
        if pep_extra.shape[-1]>0:
            pep_enc_outputs_ext = torch.cat((pep_enc_outputs, pep_extra), -1)
            hla_enc_outputs_ext = torch.cat((hla_enc_outputs, hla_extra), -1)
            
            pep_enc_outputs = self.pep_extra_encoder(pep_enc_outputs_ext) + pep_enc_outputs
            hla_enc_outputs = self.hla_extra_encoder(hla_enc_outputs_ext) + hla_enc_outputs
        
        pep_inter, hla_inter, binary_pep_attn, _, pep_attn = self.binaryInteraction(
            pep_enc_outputs, hla_enc_outputs, binary_mask,
            get_attn_pad_mask(pep_inputs, hla_inputs),
            get_attn_pad_mask(hla_inputs, pep_inputs),
            pep_inputs.clone().gt(0).sum(-1).unsqueeze(-1),
            None
        )
        
        pep_output = pep_enc_outputs + pep_inter
        hla_output = hla_enc_outputs + hla_inter
        binary_enc_outputs = torch.cat((pep_output, hla_output), 1)
        
        if return_binary_attn:
            return binary_enc_outputs, hla_pos, binary_pep_attn, pep_attn
        self.kl_div = self.binaryInteraction.kl_div
        return binary_enc_outputs, hla_pos, pep_attn, pep2hla, self.kl_div
    
    def forward_el(self, pep_inputs, hla_inputs, pep_extra, hla_extra, return_attn=False):
        if return_attn:
            kl_div = self.binaryInteraction.kl_div
            pMHC_feature, _, attn, _ = self.forward_features(pep_inputs, hla_inputs, pep_extra, hla_extra, return_binary_attn=True)
        else:
            pMHC_feature, _, attn, _, kl_div = self.forward_features(pep_inputs, hla_inputs, pep_extra, hla_extra, return_binary_attn=False)
        dec_outputs = pMHC_feature.view(pMHC_feature.shape[0], -1)
        if return_attn:
            return self.dropout(self.ELprojection(dec_outputs)), kl_div, attn
        return self.dropout(self.ELprojection(dec_outputs)), kl_div
    
    def forward_ba(self, pep_inputs, hla_inputs, pep_extra, hla_extra, return_attn=False):
        if return_attn:
            kl_div = self.binaryInteraction.kl_div
            pMHC_feature, _, attn, _ = self.forward_features(pep_inputs, hla_inputs, pep_extra, hla_extra, return_binary_attn=True)
        else:
            pMHC_feature, _, attn, _, kl_div = self.forward_features(pep_inputs, hla_inputs, pep_extra, hla_extra, return_binary_attn=False)
        dec_outputs = pMHC_feature.view(pMHC_feature.shape[0], -1)
        if return_attn:
            return self.dropout(self.BAprojection(dec_outputs)), kl_div, attn
        return self.dropout(self.BAprojection(dec_outputs)), kl_div
 
    
class BayespMHCTCRModel2(nn.Module):
    def __init__(self, device, vocab_size, d_model, e_layers, d, n_heads, sigma, window_threshold, d_ff, interact_layers, tgt_len, hla_max_len, d_layers, enc_feat):
        super().__init__()
        # 新增TCR相关组件
        self.hla_max_len = hla_max_len
        self.device = device
        
        self.pMHCencoder = BayespMHCModel(self.device, vocab_size, d_model, e_layers, d, n_heads, sigma, window_threshold, d_ff, interact_layers, self.hla_max_len, enc_feat)
        self.tcr_encoder = SeqEncoder(vocab_size, d_model, e_layers).to(device)
        self.ternaryInteraction = BayesIntercoder(d_model, d, n_heads, sigma, window_threshold, device, d_ff, interact_layers).to(device)
        self.decoder = TripletDecoder(d_model, device)
        self.kl_div = 0.0

    def forward(self, pep_inputs, hla_inputs, pep_extra, hla_extra, tcr_inputs, get_enhanced_attn_map=False):
        # 获取pMHC特征
        binary_features, hla_pos, pep_attn, pep2hla, pMHC_kl_div = self.pMHCencoder.forward_features(pep_inputs, hla_inputs, pep_extra, hla_extra)
        pep_code, hla_code, tcr_code = index2onehot(pep_inputs, hla_inputs, tcr_inputs, self.device)
        
        # 处理TCR部分
        ternary_mask = torch.matmul(tcr_code, torch.cat([pep_code, hla_code], dim=-2).transpose(-1, -2))
        ternary_mask[ternary_mask > 0] = 1
        
        tcr_pos = (torch.arange(25).type('torch.FloatTensor').to(self.device) + 1.) * (33 / 25.) - 0.5*(33 / 25.)
        tcr2hla = torch.exp(-torch.square(hla_pos.unsqueeze(1) - tcr_pos.unsqueeze(0))/(2*0.5*0.5))
        tcr2hla[tcr2hla < 1e-3] = -np.inf
        tcr2hla[tcr2hla >= 1e-3] = 1.
        tcr2hla = torch.softmax(tcr2hla, dim=-1).unsqueeze(0)  # [batch-size, 34, 30]
        
        # TCR编码
        tcr_enc_outputs = self.tcr_encoder(tcr_inputs)
        
        # 三元交互
        tcr_inter_outputs, binary_inter_outputs, tribble_attn, _, tcr_attn = self.ternaryInteraction(
            tcr_enc_outputs, binary_features,
            ternary_mask,
            get_attn_pad_mask(tcr_inputs, torch.cat([pep_inputs, hla_inputs], -1)),
            get_attn_pad_mask(torch.cat([pep_inputs, hla_inputs], -1), tcr_inputs),
            tcr_inputs.clone().gt(0).sum(-1).unsqueeze(-1),
            pep_inputs.clone().gt(0).sum(-1).unsqueeze(-1)
        )
        
        # 解码器处理
        pmhc_dec_embedding = (binary_features + binary_inter_outputs)
        tcr_dec_embedding = (tcr_enc_outputs + tcr_inter_outputs)
        
        # 通过解码器
        #dec_logits, attn_map = self.decoder(pmhc_dec_embedding, tcr_dec_embedding, torch.cat([hla_inputs, pep_inputs], -1), tcr_inputs)
        dec_logits, attn_map = self.decoder(pmhc_dec_embedding, tcr_dec_embedding, torch.cat([pep_inputs, hla_inputs], -1), tcr_inputs)
        
        # 组合最终特征
        self.kl_div = pMHC_kl_div + self.ternaryInteraction.kl_div
        if get_enhanced_attn_map:
            return dec_logits.view(-1, dec_logits.size(-1)), tribble_attn, attn_map, self.kl_div
        return dec_logits.view(-1, dec_logits.size(-1)), tribble_attn, self.kl_div
    
    def load_pMHC_pretrain(self, pretrain_model):
        self.pMHCencoder.load_state_dict(torch.load(pretrain_model, map_location='cpu'))
        print("pretrained model loaded")
        
        
class BayespMHCTCRModel3(nn.Module):
    def __init__(self, device, vocab_size, d_model, e_layers, d, n_heads, sigma, window_threshold, d_ff, interact_layers, tgt_len, hla_max_len, d_layers, enc_feat):
        super().__init__()
        # 新增TCR相关组件
        self.hla_max_len = hla_max_len
        self.device = device
        
        self.pMHCencoder = BayespMHCModel(self.device, vocab_size, d_model, e_layers, d, n_heads, sigma, window_threshold, d_ff, interact_layers, self.hla_max_len, enc_feat)
        self.tcr_encoder = SeqEncoder(vocab_size, d_model, e_layers).to(device)
        self.ternaryInteraction = BayesIntercoder(d_model, d, n_heads, sigma, window_threshold, device, d_ff, interact_layers).to(device)
        self.decoder = TripletDecoder2(d_model, device)
        self.kl_div = 0.0

    def forward(self, pep_inputs, hla_inputs, pep_extra, hla_extra, tcr_inputs, get_enhanced_attn_map=False):
        # 获取pMHC特征
        binary_features, hla_pos, pep_attn, pep2hla, pMHC_kl_div = self.pMHCencoder.forward_features(pep_inputs, hla_inputs, pep_extra, hla_extra)
        pep_code, hla_code, tcr_code = index2onehot(pep_inputs, hla_inputs, tcr_inputs, self.device)
        
        # 处理TCR部分
        ternary_mask = torch.matmul(tcr_code, torch.cat([pep_code, hla_code], dim=-2).transpose(-1, -2))
        ternary_mask[ternary_mask > 0] = 1
        
        tcr_pos = (torch.arange(25).type('torch.FloatTensor').to(self.device) + 1.) * (33 / 25.) - 0.5*(33 / 25.)
        tcr2hla = torch.exp(-torch.square(hla_pos.unsqueeze(1) - tcr_pos.unsqueeze(0))/(2*0.5*0.5))
        tcr2hla[tcr2hla < 1e-3] = -np.inf
        tcr2hla[tcr2hla >= 1e-3] = 1.
        tcr2hla = torch.softmax(tcr2hla, dim=-1).unsqueeze(0)  # [batch-size, 34, 30]
        
        # TCR编码
        tcr_enc_outputs = self.tcr_encoder(tcr_inputs)
        
        # 三元交互
        tcr_inter_outputs, binary_inter_outputs, tribble_attn, _, tcr_attn = self.ternaryInteraction(
            tcr_enc_outputs, binary_features,
            ternary_mask,
            get_attn_pad_mask(tcr_inputs, torch.cat([pep_inputs, hla_inputs], -1)),
            get_attn_pad_mask(torch.cat([pep_inputs, hla_inputs], -1), tcr_inputs),
            tcr_inputs.clone().gt(0).sum(-1).unsqueeze(-1),
            pep_inputs.clone().gt(0).sum(-1).unsqueeze(-1)
        )
        
        # 解码器处理
        pmhc_dec_embedding = (binary_features + binary_inter_outputs)
        tcr_dec_embedding = (tcr_enc_outputs + tcr_inter_outputs)
        
        # 通过解码器
        dec_logits, attn_map = self.decoder(pmhc_dec_embedding, tcr_dec_embedding, torch.cat([pep_inputs, hla_inputs], -1), tcr_inputs)
        
        # 组合最终特征
        self.kl_div = pMHC_kl_div + self.ternaryInteraction.kl_div
        if get_enhanced_attn_map:
            return dec_logits.view(-1, dec_logits.size(-1)), tribble_attn, attn_map, self.kl_div
        return dec_logits.view(-1, dec_logits.size(-1)), tribble_attn, self.kl_div
    
    def load_pMHC_pretrain(self, pretrain_model, transfer_prior=True):
        self.pMHCencoder.load_state_dict(
            torch.load(pretrain_model, map_location='cpu')
        )

        layer_count = 0
        for layer in self.pMHCencoder.modules():
            if isinstance(layer, Linear_BBB):
                layer_count += 1
                if transfer_prior:
                    layer.set_prior_from_current_posterior()
                else:
                    layer.clear_transferred_prior()

        if transfer_prior and layer_count == 0:
            print("No Linear_BBB layers found in pMHCencoder")

        print(
            "pretrained model loaded; transferred KL prior: {}; "
            "pMHC Linear_BBB layers: {}".format(transfer_prior, layer_count)
        )
    