import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import random
import warnings

random.seed(1234)
warnings.filterwarnings("ignore")

class PoswiseFeedForwardNet(nn.Module):
    def __init__(self, device, d_model, d_ff):
        super(PoswiseFeedForwardNet, self).__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, d_model, bias=False)
        )
    def forward(self, inputs):
        '''
        inputs: [batch_size, seq_len, d_model]
        '''
        residual = inputs
        output = self.fc(inputs)
        return nn.LayerNorm(self.d_model).to(self.device)(output + residual)  # [batch_size, seq_len, d_model]
    
class Linear_BBB(nn.Module):
    """Bayesian linear layer with an optional fixed transferred prior."""

    def __init__(self, input_features, output_features, prior_var=1.):
        super(Linear_BBB, self).__init__()
        self.input_features = input_features
        self.output_features = output_features

        self.w_mu = nn.Parameter(torch.zeros(output_features, input_features))
        self.w_rho = nn.Parameter(torch.zeros(output_features, input_features))
        self.b_mu = nn.Parameter(torch.zeros(output_features))
        self.b_rho = nn.Parameter(torch.zeros(output_features))

        self.w = None
        self.b = None
        self.kl_div = 0.0

        # 保留旧属性；旧版计算并未使用它。
        self.prior = torch.distributions.Normal(0, prior_var)

        # 不写入 state_dict，以兼容已有 pHLA/TCR 权重文件。
        self.register_buffer("prior_w_mu", None, persistent=False)
        self.register_buffer("prior_w_sigma", None, persistent=False)
        self.register_buffer("prior_b_mu", None, persistent=False)
        self.register_buffer("prior_b_sigma", None, persistent=False)

    def set_prior_from_current_posterior(self):
        """在加载 pHLA 权重后，冻结其当前变分分布作为 TCR 阶段先验。"""
        self.prior_w_mu = self.w_mu.detach().clone()
        self.prior_w_sigma = torch.log1p(
            torch.exp(self.w_rho.detach())
        ).clone()
        self.prior_b_mu = self.b_mu.detach().clone()
        self.prior_b_sigma = torch.log1p(
            torch.exp(self.b_rho.detach())
        ).clone()

    def clear_transferred_prior(self):
        self.prior_w_mu = None
        self.prior_w_sigma = None
        self.prior_b_mu = None
        self.prior_b_sigma = None

    def forward(self, x):
        w_sigma = torch.log1p(torch.exp(self.w_rho))
        b_sigma = torch.log1p(torch.exp(self.b_rho))

        if self.training:
            epsilon_w = torch.randn_like(w_sigma)
            epsilon_b = torch.randn_like(b_sigma)
            w = self.w_mu + w_sigma * epsilon_w
            b = self.b_mu + b_sigma * epsilon_b
        else:
            w = self.w_mu
            b = self.b_mu

        if self.prior_w_mu is None:
            # 旧行为：KL(q || N(0, 1))；公式保持原样。
            self.kl_div = 0.5 * (
                torch.sum(
                    w_sigma**2 + self.w_mu**2
                    - torch.log(w_sigma**2) - 1
                )
                + torch.sum(
                    b_sigma**2 + self.b_mu**2
                    - torch.log(b_sigma**2) - 1
                )
            )
        else:
            # 新行为：KL(q_TCR || q_pHLA)，先验参数是冻结快照。
            w_kl = (
                torch.log(self.prior_w_sigma / w_sigma) + (w_sigma**2 + (self.w_mu - self.prior_w_mu)**2) / (2 * self.prior_w_sigma**2) - 0.5
            )
            b_kl = (
                torch.log(self.prior_b_sigma / b_sigma) + (b_sigma**2 + (self.b_mu - self.prior_b_mu)**2) / (2 * self.prior_b_sigma**2) - 0.5
            )
            self.kl_div = torch.sum(w_kl) + torch.sum(b_kl)

        return F.linear(x, w, b)
    
class BayesFeedForward(nn.Module):
    def __init__(self, device, d_model, d_ff):
        super(BayesFeedForward, self).__init__()
        
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.kl_div = 0.0
        self.bff = nn.Sequential(
            Linear_BBB(d_model, d_ff),
            nn.GELU(),
            Linear_BBB(d_ff, d_model)
        )
        
    def forward(self, inputs):
        '''
        inputs: [batch_size, seq_len, d_model]
        '''
        self.kl_div = 0
        residual = inputs
        output = self.bff(inputs)
        output = nn.LayerNorm(self.d_model).to(self.device)(output + residual)
        self.kl_div = self.bff[0].kl_div + self.bff[2].kl_div
        return output  # [batch_size, seq_len, d_model]
    
class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes,eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None
    
    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat( (torch.max(x,1)[0].unsqueeze(1), torch.mean(x,1).unsqueeze(1)), dim=1)

class SpatialGate(nn.Module):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 3
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size-1) // 2, relu=False)
    
    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid_(x_out) 
        return x * scale

class TripletAttention(nn.Module):
    def __init__(self, no_spatial=False):
        super(TripletAttention, self).__init__()
        self.ChannelGateH = SpatialGate()
        self.ChannelGateW = SpatialGate()
        self.no_spatial=no_spatial
        if not no_spatial:
            self.SpatialGate = SpatialGate()
    
    def forward(self, x):
        # x [B.C.H.W]
        x_perm1 = x.permute(0,2,1,3).contiguous()
        x_out1 = self.ChannelGateH(x_perm1)
        x_out11 = x_out1.permute(0,2,1,3).contiguous()
        x_perm2 = x.permute(0,3,2,1).contiguous()
        x_out2 = self.ChannelGateW(x_perm2)
        x_out21 = x_out2.permute(0,3,2,1).contiguous()
        if not self.no_spatial:
            x_out = self.SpatialGate(x)
            x_out = (1/3)*(x_out + x_out11 + x_out21)
        else:
            x_out = (1/2)*(x_out11 + x_out21)
        return x_out #[B.C.H.W]
