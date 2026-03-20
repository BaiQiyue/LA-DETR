# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation

# from src.core import register


# __all__ = ['HybridEncoder']



# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 
#         # self.__delattr__('conv1')
#         # self.__delattr__('conv2')

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# # transformer
# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         # channel projection
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         # encoder transformer
#         encoder_layer = TransformerEncoderLayer(
#             hidden_dim, 
#             nhead=nhead,
#             dim_feedforward=dim_feedforward, 
#             dropout=dropout,
#             activation=enc_act)

#         self.encoder = nn.ModuleList([
#             TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
#         ])

#         # top-down fpn
#         self.lateral_convs = nn.ModuleList()
#         self.fpn_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#             self.fpn_blocks.append(
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         # bottom-up pan
#         self.downsample_convs = nn.ModuleList()
#         self.pan_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             self.downsample_convs.append(
#                 ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
#             )
#             self.pan_blocks.append(
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)
#                 # self.register_buffer(f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         '''
#         '''
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # encoder
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 h, w = proj_feats[enc_ind].shape[2:]
#                 # flatten [B, C, H, W] to [B, HxW, C]
#                 src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
#                 if self.training or self.eval_spatial_size is None:
#                     pos_embed = self.build_2d_sincos_position_embedding(
#                         w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
#                 else:
#                     pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

#                 memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
#                 proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
#                 # print([x.is_contiguous() for x in proj_feats ])

#         # broadcasting and fusion
#         inner_outs = [proj_feats[-1]]
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]
#             feat_low = proj_feats[idx - 1]
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
#             upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
#             inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](torch.concat([upsample_feat, feat_low], dim=1))
#             inner_outs.insert(0, inner_out)

#         outs = [inner_outs[0]]
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]
#             feat_high = inner_outs[idx + 1]
#             downsample_feat = self.downsample_convs[idx](feat_low)
#             out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_high], dim=1))
#             outs.append(out)

#         return outs




# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .HFFE import HFFE  # 导入HFFE模块

# from src.core import register


# __all__ = ['HybridEncoder']



# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 
#         # self.__delattr__('conv1')
#         # self.__delattr__('conv2')

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# # transformer
# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         # channel projection
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         # encoder transformer
#         encoder_layer = TransformerEncoderLayer(
#             hidden_dim, 
#             nhead=nhead,
#             dim_feedforward=dim_feedforward, 
#             dropout=dropout,
#             activation=enc_act)

#         self.encoder = nn.ModuleList([
#             TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
#         ])

#         # top-down fpn - 全部使用HFFE替换CSPRepLayer
#         self.lateral_convs = nn.ModuleList()
#         self.hffe_fpn = nn.ModuleList()  # 替换原来的fpn_blocks
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#             # 使用HFFE进行特征融合
#             self.hffe_fpn.append(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
#             )

#         # bottom-up pan - 全部使用HFFE替换CSPRepLayer
#         self.downsample_convs = nn.ModuleList()
#         self.hffe_pan = nn.ModuleList()  # 替换原来的pan_blocks
#         for _ in range(len(in_channels) - 1):
#             self.downsample_convs.append(
#                 ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
#             )
#             # 使用HFFE进行特征融合
#             self.hffe_pan.append(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
#             )

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         '''
#         '''
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # encoder
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 h, w = proj_feats[enc_ind].shape[2:]
#                 # flatten [B, C, H, W] to [B, HxW, C]
#                 src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
#                 if self.training or self.eval_spatial_size is None:
#                     pos_embed = self.build_2d_sincos_position_embedding(
#                         w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
#                 else:
#                     pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

#                 memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
#                 proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

#         # broadcasting and fusion with HFFE
#         inner_outs = [proj_feats[-1]]
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]
#             feat_low = proj_feats[idx - 1]
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
#             upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
            
#             # 使用HFFE进行特征融合，替换原来的torch.concat + CSPRepLayer
#             inner_out = self.hffe_fpn[len(self.in_channels)-1-idx]((feat_low, upsample_feat))
#             inner_outs.insert(0, inner_out)

#         outs = [inner_outs[0]]
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]
#             feat_high = inner_outs[idx + 1]
#             downsample_feat = self.downsample_convs[idx](feat_low)
            
#             # 使用HFFE进行特征融合，替换原来的torch.concat + CSPRepLayer
#             out = self.hffe_pan[idx]((downsample_feat, feat_high))
#             outs.append(out)

#         return outs


# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .HFFE import HFFE  # 导入HFFE模块

# from src.core import register


# __all__ = ['HybridEncoder']


# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         encoder_layer = TransformerEncoderLayer(
#             hidden_dim, 
#             nhead=nhead,
#             dim_feedforward=dim_feedforward, 
#             dropout=dropout,
#             activation=enc_act)

#         self.encoder = nn.ModuleList([
#             TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
#         ])

#         self.lateral_convs = nn.ModuleList()
#         self.fpn_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#             self.fpn_blocks.append(nn.Sequential(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             ))

#         self.downsample_convs = nn.ModuleList()
#         self.pan_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             self.downsample_convs.append(
#                 ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
#             )
#             self.pan_blocks.append(nn.Sequential(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             ))

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 h, w = proj_feats[enc_ind].shape[2:]
#                 src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
#                 if self.training or self.eval_spatial_size is None:
#                     pos_embed = self.build_2d_sincos_position_embedding(
#                         w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
#                 else:
#                     pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

#                 memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
#                 proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

#         inner_outs = [proj_feats[-1]]
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]
#             feat_low = proj_feats[idx - 1]
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
#             upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
            
#             hffe_out = self.fpn_blocks[len(self.in_channels)-1-idx][0]((feat_low, upsample_feat))
#             inner_out = self.fpn_blocks[len(self.in_channels)-1-idx][1](
#                 torch.cat([feat_low, upsample_feat], dim=1)
#             )
            
#             inner_outs.insert(0, inner_out)

#         outs = [inner_outs[0]]
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]
#             feat_high = inner_outs[idx + 1]
#             downsample_feat = self.downsample_convs[idx](feat_low)
            
#             hffe_out = self.pan_blocks[idx][0]((downsample_feat, feat_high))
#             out = self.pan_blocks[idx][1](
#                 torch.cat([downsample_feat, feat_high], dim=1)
#             )
            
#             outs.append(out)

#         return outs






# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .HFFE import HFFE  # 导入HFFE模块

# from src.core import register


# __all__ = ['HybridEncoder']


# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class RepC3(nn.Module):
#     """RepC3模块，匹配配置文件中的[256, 0.5]参数"""
#     def __init__(self, in_channels, out_channels, num_blocks=3, expansion=0.5, act='silu'):
#         super().__init__()
#         hidden_channels = int(out_channels * expansion)
        
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, act=act)
        
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act)
#             for _ in range(num_blocks)
#         ])
        
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         # channel projection (对应配置文件第8行)
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         # AIFI (对应配置文件第9行)
#         encoder_layer = TransformerEncoderLayer(
#             hidden_dim, 
#             nhead=nhead,
#             dim_feedforward=dim_feedforward, 
#             dropout=dropout,
#             activation=enc_act)

#         self.encoder = nn.ModuleList([
#             TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) 
#             for _ in range(len(use_encoder_idx))
#         ])

#         # 配置文件中的 lateral_convs (对应第10、13行)
#         # 注意：配置文件有 lateral_convs.0 和 lateral_convs.1
#         self.lateral_convs = nn.ModuleList()
#         # lateral_convs.0 (第10行，对应Y5)
#         self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#         # lateral_convs.1 (第13行，对应Y4)
#         self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))

#         # FPN blocks (对应配置文件第11-12、14-15行)
#         # fpn_blocks.0: HFFE + RepC3 (第11-12行)
#         self.fpn_blocks = nn.ModuleList()
#         self.fpn_blocks.append(nn.Sequential(
#             HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#             RepC3(hidden_dim, hidden_dim, num_blocks=3, expansion=0.5, act=act)
#         ))
#         # fpn_blocks.1: HFFE + RepC3 (第14-15行)
#         self.fpn_blocks.append(nn.Sequential(
#             HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#             RepC3(hidden_dim, hidden_dim, num_blocks=3, expansion=0.5, act=act)
#         ))

#         # PAN blocks (对应配置文件第16-17、18-19行)
#         # pan_blocks.0: HFFE + RepC3 (第16-17行)
#         self.pan_blocks = nn.ModuleList()
#         self.pan_blocks.append(nn.Sequential(
#             HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#             RepC3(hidden_dim, hidden_dim, num_blocks=3, expansion=0.5, act=act)
#         ))
#         # pan_blocks.1: HFFE + RepC3 (第18-19行)
#         self.pan_blocks.append(nn.Sequential(
#             HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#             RepC3(hidden_dim, hidden_dim, num_blocks=3, expansion=0.5, act=act)
#         ))

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim / 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         """前向传播，严格按照配置文件结构"""
#         assert len(feats) == len(self.in_channels)
        
#         # 1. input projection (第8行)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # 2. AIFI (第9行) - 处理最高层特征 (C5/P5)
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 h, w = proj_feats[enc_ind].shape[2:]
#                 src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                
#                 if self.training or self.eval_spatial_size is None:
#                     pos_embed = self.build_2d_sincos_position_embedding(
#                         w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
#                 else:
#                     pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

#                 memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
#                 proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

#         # 3. 配置文件第10行：Y5 = lateral_convs.0(AIFI输出)
#         y5 = self.lateral_convs[0](proj_feats[2])  # 最高层特征索引为2
        
#         # 4. FPN路径第一级 (第11-13行)
#         # 第11行：[[6, -1], 1, HFFE, [256]] - 融合C4和upsample后的Y5
#         # 注意：配置文件中的6对应backbone的C4特征
#         y5_up = F.interpolate(y5, scale_factor=2.0, mode='nearest')
#         # HFFE融合C4和upsample后的Y5
#         hffe_output_1 = self.fpn_blocks[0][0]((proj_feats[1], y5_up))  # proj_feats[1]是C4
#         # 第12行：RepC3处理
#         fpn_output_1 = self.fpn_blocks[0][1](hffe_output_1)
#         # 第13行：Y4 = lateral_convs.1(fpn_output_1)
#         y4 = self.lateral_convs[1](fpn_output_1)
        
#         # 5. FPN路径第二级 (第14-15行)
#         # 第14行：[[5, -1], 1, HFFE, [256]] - 融合C3和upsample后的Y4
#         # 注意：配置文件中的5对应backbone的C3特征
#         y4_up = F.interpolate(y4, scale_factor=2.0, mode='nearest')
#         # HFFE融合C3和upsample后的Y4
#         hffe_output_2 = self.fpn_blocks[1][0]((proj_feats[0], y4_up))  # proj_feats[0]是C3
#         # 第15行：RepC3处理，得到X3 (fpn_blocks.1)
#         x3 = self.fpn_blocks[1][1](hffe_output_2)
        
#         # 6. PAN路径第一级 (第16-17行)
#         # 第16行：[[13, -1], 1, HFFE, [256]] - 融合Y4和downsample后的X3
#         # 注意：配置文件中的13对应Y4
#         x3_down = F.interpolate(x3, scale_factor=0.5, mode='nearest')  # 相当于3x3 stride=2 conv
#         # HFFE融合Y4和downsample后的X3
#         hffe_output_3 = self.pan_blocks[0][0]((y4, x3_down))
#         # 第17行：RepC3处理，得到F4 (pan_blocks.0)
#         f4 = self.pan_blocks[0][1](hffe_output_3)
        
#         # 7. PAN路径第二级 (第18-19行)
#         # 第18行：[[10, -1], 1, HFFE, [256]] - 融合Y5和downsample后的F4
#         # 注意：配置文件中的10对应Y5
#         f4_down = F.interpolate(f4, scale_factor=0.5, mode='nearest')  # 相当于3x3 stride=2 conv
#         # HFFE融合Y5和downsample后的F4
#         hffe_output_4 = self.pan_blocks[1][0]((y5, f4_down))
#         # 第19行：RepC3处理，得到F5 (pan_blocks.1)
#         f5 = self.pan_blocks[1][1](hffe_output_4)
        
#         # 8. 返回三个特征层：X3, F4, F5 (对应配置文件第20行的[15, 17, 19])
#         return [x3, f4, f5]


# # 保留CSPRepLayer以备不时之需
# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


#________________________________________________________

# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .HFFE import HFFE  # 导入HFFE模块
# from .MALA import TransformerEncoderLayer_MALA  # 导入MALA模块

# from src.core import register


# __all__ = ['HybridEncoder']


# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward=1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         # channel projection
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         # MALA encoder - 使用MALA替换原来的TransformerEncoderLayer
#         # 注意：MALA的参数名为c1（输入通道数）和cm（中间层通道数）
#         self.encoder = nn.ModuleList([
#             TransformerEncoderLayer_MALA(
#                 c1=hidden_dim,  # 输入通道数
#                 cm=dim_feedforward,  # 中间层通道数（feedforward维度）
#                 num_heads=nhead,
#                 dropout=dropout,
#                 act=get_activation(enc_act)  # 注意：MALA使用act，不是activation
#             ) for _ in range(len(use_encoder_idx))
#         ])

#         # top-down fpn with HFFE
#         self.lateral_convs = nn.ModuleList()
#         self.fpn_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#             self.fpn_blocks.append(nn.Sequential(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             ))

#         # bottom-up pan with HFFE
#         self.downsample_convs = nn.ModuleList()
#         self.pan_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             self.downsample_convs.append(
#                 ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
#             )
#             self.pan_blocks.append(nn.Sequential(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             ))

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 # 注意：MALA使用内置的RoPE，这里的位置编码主要用于缓存
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # MALA encoder processing
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 # MALA直接在2D特征上操作，不需要展平操作
#                 proj_feats[enc_ind] = self.encoder[i](proj_feats[enc_ind])

#         # broadcasting and fusion with HFFE
#         inner_outs = [proj_feats[-1]]
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]
#             feat_low = proj_feats[idx - 1]
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
#             upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
            
#             hffe_out = self.fpn_blocks[len(self.in_channels)-1-idx][0]((feat_low, upsample_feat))
#             inner_out = self.fpn_blocks[len(self.in_channels)-1-idx][1](
#                 torch.cat([feat_low, upsample_feat], dim=1)
#             )
            
#             inner_outs.insert(0, inner_out)

#         outs = [inner_outs[0]]
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]
#             feat_high = inner_outs[idx + 1]
#             downsample_feat = self.downsample_convs[idx](feat_low)
            
#             hffe_out = self.pan_blocks[idx][0]((downsample_feat, feat_high))
#             out = self.pan_blocks[idx][1](
#                 torch.cat([downsample_feat, feat_high], dim=1)
#             )
            
#             outs.append(out)

#         return outs

#_____________________________________以上是HFFE和MALA双替换的代码——————————————————
# 下面是HFEE第二种替换，（输入feat_low和feat_high的代码）
# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .HFFE import HFFE  # 导入HFFE模块

# from src.core import register


# __all__ = ['HybridEncoder']


# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         encoder_layer = TransformerEncoderLayer(
#             hidden_dim, 
#             nhead=nhead,
#             dim_feedforward=dim_feedforward, 
#             dropout=dropout,
#             activation=enc_act)

#         self.encoder = nn.ModuleList([
#             TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
#         ])

#         # FPN部分：自顶向下传播
#         self.lateral_convs = nn.ModuleList()
#         self.fpn_hffe = nn.ModuleList()  # HFFE用于特征融合
#         self.fpn_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#             # HFFE用于融合feat_low和feat_high，HFFE内部会将feat_high上采样到feat_low的尺寸
#             self.fpn_hffe.append(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
#             )
#             # CSPRepLayer进行进一步处理
#             self.fpn_blocks.append(
#                 CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         # PAN部分：自底向上传播
#         # 注意：PAN路径中我们移除了downsample_convs，因为HFFE会处理分辨率对齐
#         self.pan_hffe = nn.ModuleList()  # HFFE用于特征融合
#         self.pan_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             # HFFE用于融合feat_high和feat_low，HFFE内部会将feat_low上采样到feat_high的尺寸
#             # 注意：输入顺序与FPN相反！
#             self.pan_hffe.append(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
#             )
#             # CSPRepLayer进行进一步处理
#             self.pan_blocks.append(
#                 CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # 编码器部分
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 h, w = proj_feats[enc_ind].shape[2:]
#                 src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
#                 if self.training or self.eval_spatial_size is None:
#                     pos_embed = self.build_2d_sincos_position_embedding(
#                         w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
#                 else:
#                     pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

#                 memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
#                 proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

#         # ==================== FPN路径：自顶向下传播与融合 ====================
#         inner_outs = [proj_feats[-1]]  # 初始：最高层特征（如C5，20×20）
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]  # 当前最高层特征
#             feat_low = proj_feats[idx - 1]  # 下一层特征
            
#             # lateral_conv调整通道
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
            
#             # HFFE融合：输入(feat_low, feat_high)
#             # HFFE内部会将feat_high上采样到feat_low的尺寸
#             hffe_fused = self.fpn_hffe[len(self.in_channels)-1-idx]((feat_low, feat_high))
            
#             # CSPRepLayer进一步处理
#             inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](hffe_fused)
            
#             # 插入到列表开头
#             inner_outs.insert(0, inner_out)
        
#         # 此时inner_outs包含三个不同分辨率的特征：[P3, P4, P5]

#         # ==================== PAN路径：自底向上传播与融合 ====================
#         outs = [inner_outs[0]]  # 初始：最高分辨率特征（P3，如80×80）
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]  # 当前输出特征（如80×80）
#             feat_high = inner_outs[idx + 1]  # 来自inner_outs的高层特征（如40×40）
            
#             # 关键：HFFE融合，输入顺序为(feat_high, feat_low)
#             # HFFE内部会将feat_low上采样到feat_high的尺寸
#             hffe_fused = self.pan_hffe[idx]((feat_high, feat_low))
            
#             # CSPRepLayer进一步处理
#             out = self.pan_blocks[idx](hffe_fused)
            
#             # 添加到输出列表
#             outs.append(out)
        
#         # 最终outs包含三个不同尺度的特征：[80×80, 40×40, 20×20]
#         return outs






# # 以下是HFFE第三种替换的代码（feat_low+upsample_feat）
# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .HFFE import HFFE  # 导入HFFE模块

# from src.core import register


# __all__ = ['HybridEncoder']


# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         encoder_layer = TransformerEncoderLayer(
#             hidden_dim, 
#             nhead=nhead,
#             dim_feedforward=dim_feedforward, 
#             dropout=dropout,
#             activation=enc_act)

#         self.encoder = nn.ModuleList([
#             TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
#         ])

#         # FPN部分：自顶向下传播
#         self.lateral_convs = nn.ModuleList()
#         self.fpn_hffe = nn.ModuleList()  # HFFE用于特征融合
#         self.fpn_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#             # HFFE用于融合feat_low和上采样后的feat_high
#             self.fpn_hffe.append(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
#             )
#             # CSPRepLayer进行进一步处理
#             self.fpn_blocks.append(
#                 CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         # PAN部分：自底向上传播
#         self.downsample_convs = nn.ModuleList()
#         self.pan_hffe = nn.ModuleList()  # HFFE用于特征融合
#         self.pan_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             self.downsample_convs.append(
#                 ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
#             )
#             # HFFE用于融合下采样后的feat_low和feat_high
#             self.pan_hffe.append(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
#             )
#             # CSPRepLayer进行进一步处理
#             self.pan_blocks.append(
#                 CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # 编码器部分
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 h, w = proj_feats[enc_ind].shape[2:]
#                 src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
#                 if self.training or self.eval_spatial_size is None:
#                     pos_embed = self.build_2d_sincos_position_embedding(
#                         w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
#                 else:
#                     pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

#                 memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
#                 proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

#         # ==================== FPN路径：自顶向下传播与融合 ====================
#         inner_outs = [proj_feats[-1]]  # 初始：最高层特征（如C5，20×20）
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]  # 当前最高层特征
#             feat_low = proj_feats[idx - 1]  # 下一层特征
            
#             # lateral_conv调整通道
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
            
#             # 上采样feat_high到feat_low的尺寸
#             upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
            
#             # HFFE融合：输入(feat_low, upsample_feat)
#             # 注意：两个特征现在尺寸相同
#             hffe_fused = self.fpn_hffe[len(self.in_channels)-1-idx]((feat_low, upsample_feat))
            
#             # CSPRepLayer进一步处理
#             inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](hffe_fused)
            
#             # 插入到列表开头
#             inner_outs.insert(0, inner_out)
        
#         # 此时inner_outs包含三个不同分辨率的特征：[P3, P4, P5]

#         # ==================== PAN路径：自底向上传播与融合 ====================
#         outs = [inner_outs[0]]  # 初始：最高分辨率特征（P3，如80×80）
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]  # 当前输出特征（如80×80）
#             feat_high = inner_outs[idx + 1]  # 来自inner_outs的高层特征（如40×40）
            
#             # 下采样feat_low到下一个尺度
#             downsample_feat = self.downsample_convs[idx](feat_low)
            
#             # HFFE融合：输入(downsample_feat, feat_high)
#             # 注意：HFFE内部会将feat_high上采样到downsample_feat的尺寸
#             hffe_fused = self.pan_hffe[idx]((downsample_feat, feat_high))
            
#             # CSPRepLayer进一步处理
#             out = self.pan_blocks[idx](hffe_fused)
            
#             # 添加到输出列表
#             outs.append(out)
        
#         # 最终outs包含三个不同尺度的特征：[80×80, 40×40, 20×20]
#         return outs

# #以下是MALAcorrect第一次替换的代码，似乎num_encoder_layers没有用到
# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .MALA import TransformerEncoderLayer_MALA  # 导入MALA模块

# from src.core import register


# __all__ = ['HybridEncoder']



# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 
#         # self.__delattr__('conv1')
#         # self.__delattr__('conv2')

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# # transformer
# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         # channel projection
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         # encoder transformer - 使用MALA模块替换原来的TransformerEncoderLayer
#         self.encoder = nn.ModuleList([
#             TransformerEncoderLayer_MALA(
#                 c1=hidden_dim,
#                 cm=dim_feedforward,
#                 num_heads=nhead,
#                 dropout=dropout,
#                 act=nn.GELU() if enc_act.lower() == 'gelu' else nn.ReLU(),
#                 normalize_before=False
#             ) for _ in range(len(use_encoder_idx))
#         ])

#         # top-down fpn
#         self.lateral_convs = nn.ModuleList()
#         self.fpn_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#             self.fpn_blocks.append(
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         # bottom-up pan
#         self.downsample_convs = nn.ModuleList()
#         self.pan_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             self.downsample_convs.append(
#                 ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
#             )
#             self.pan_blocks.append(
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)
#                 # self.register_buffer(f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         '''
#         '''
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # encoder - 直接使用MALA模块处理4D特征图
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 # MALA模块直接处理4D特征图 (B, C, H, W)
#                 mala_encoder = self.encoder[i]
                
#                 # 将特征图输入MALA模块
#                 # 注意：MALA模块内部可能使用不同的归一化方式（LayerNorm vs BatchNorm）
#                 memory = mala_encoder(proj_feats[enc_ind])
                
#                 # 更新特征图
#                 proj_feats[enc_ind] = memory

#         # broadcasting and fusion
#         inner_outs = [proj_feats[-1]]
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]
#             feat_low = proj_feats[idx - 1]
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
#             upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
#             inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](torch.concat([upsample_feat, feat_low], dim=1))
#             inner_outs.insert(0, inner_out)

#         outs = [inner_outs[0]]
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]
#             feat_high = inner_outs[idx + 1]
#             downsample_feat = self.downsample_convs[idx](feat_low)
#             out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_high], dim=1))
#             outs.append(out)

#         return outs





#  以下是MALA再次修改的代码：num_encoder_Layers=6
# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .MALA import TransformerEncoderLayer_MALA  # 导入MALA模块

# from src.core import register


# __all__ = ['HybridEncoder']



# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 
#         # self.__delattr__('conv1')
#         # self.__delattr__('conv2')

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# # transformer
# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=6,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         # channel projection
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         # encoder transformer - 使用MALA模块替换原来的TransformerEncoderLayer
#         # 创建MALA encoder层，保持与原始相同的层数
#         self.encoder = nn.ModuleList()
#         for _ in range(len(use_encoder_idx)):
#             # 为每个encoder创建num_encoder_layers个MALA层
#             mala_layers = []
#             for _ in range(num_encoder_layers):
#                 mala_layer = TransformerEncoderLayer_MALA(
#                     c1=hidden_dim,
#                     cm=dim_feedforward,
#                     num_heads=nhead,
#                     dropout=dropout,
#                     act=nn.GELU() if enc_act.lower() == 'gelu' else nn.ReLU(),
#                     normalize_before=False
#                 )
#                 mala_layers.append(mala_layer)
#             # 用Sequential包装这些层
#             self.encoder.append(nn.Sequential(*mala_layers))

#         # top-down fpn
#         self.lateral_convs = nn.ModuleList()
#         self.fpn_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#             self.fpn_blocks.append(
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         # bottom-up pan
#         self.downsample_convs = nn.ModuleList()
#         self.pan_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             self.downsample_convs.append(
#                 ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
#             )
#             self.pan_blocks.append(
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)
#                 # self.register_buffer(f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         '''
#         '''
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # encoder - MALA模块直接处理4D特征图 (B, C, H, W)
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 # 获取对应的MALA encoder（包含多个层）
#                 mala_encoder = self.encoder[i]
                
#                 # MALA模块直接处理4D特征图，不需要flatten和permute
#                 # 遍历MALA encoder中的所有层
#                 memory = proj_feats[enc_ind]
#                 for layer in mala_encoder:
#                     # MALA层直接处理4D特征图
#                     memory = layer(memory)
                
#                 # 更新特征图
#                 proj_feats[enc_ind] = memory

#         # broadcasting and fusion
#         inner_outs = [proj_feats[-1]]
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]
#             feat_low = proj_feats[idx - 1]
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
#             upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
#             inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](torch.concat([upsample_feat, feat_low], dim=1))
#             inner_outs.insert(0, inner_out)

#         outs = [inner_outs[0]]
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]
#             feat_high = inner_outs[idx + 1]
#             downsample_feat = self.downsample_convs[idx](feat_low)
#             out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_high], dim=1))
#             outs.append(out)

#         return outs

#HFFE+6层+残差连接
# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .HFFE import HFFE  # 导入HFFE模块

# from src.core import register


# __all__ = ['HybridEncoder', 'EnhancedFusionBlock']


# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# class EnhancedFusionBlock(nn.Module):
#     """增强的融合块，包含残差连接"""
#     def __init__(self, hidden_dim, depth_mult=1.0, expansion=1.0, act='silu'):
#         super().__init__()
#         # 主路径：HFFE特征融合 + CSPRepLayer处理
#         self.hffe = HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
#         self.csp = CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
        
#         # 残差路径：1×1卷积调整特征
#         self.residual = ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act)
        
#         # 可选的注意力机制（进一步提升）
#         self.attention = nn.Sequential(
#             nn.Conv2d(hidden_dim, hidden_dim // 16, 1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(hidden_dim // 16, hidden_dim, 1),
#             nn.Sigmoid()
#         )
        
#     def forward(self, feat1, feat2):
#         """
#         参数:
#             feat1: 第一个输入特征（通常是分辨率较高的特征）
#             feat2: 第二个输入特征（需要上采样的特征）
#         返回:
#             融合后的特征，带有残差连接
#         """
#         # 主路径：深度特征融合
#         hffe_out = self.hffe((feat1, feat2))
#         csp_out = self.csp(hffe_out)
        
#         # 残差路径：保留原始特征信息
#         residual_out = self.residual(feat1)
        
#         # 可选的注意力加权
#         attention_weight = self.attention(csp_out + residual_out)
        
#         # 残差连接 + 注意力加权
#         output = attention_weight * (csp_out + residual_out)
        
#         return output


# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None,
#                  use_enhanced_fusion=True):  # 新增：是否使用增强融合
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size
#         self.use_enhanced_fusion = use_enhanced_fusion

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         encoder_layer = TransformerEncoderLayer(
#             hidden_dim, 
#             nhead=nhead,
#             dim_feedforward=dim_feedforward, 
#             dropout=dropout,
#             activation=enc_act)

#         self.encoder = nn.ModuleList([
#             TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
#         ])

#         # FPN部分：自顶向下传播
#         self.lateral_convs = nn.ModuleList()
#         self.fpn_fusion_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
            
#             # 根据配置选择融合块类型
#             if use_enhanced_fusion:
#                 self.fpn_fusion_blocks.append(
#                     EnhancedFusionBlock(hidden_dim, depth_mult, expansion, act)
#                 )
#             else:
#                 # 原始版本：HFFE + CSPRepLayer（无残差连接）
#                 self.fpn_fusion_blocks.append(nn.Sequential(
#                     HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#                     CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#                 ))

#         # PAN部分：自底向上传播
#         self.downsample_convs = nn.ModuleList()
#         self.pan_fusion_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             self.downsample_convs.append(
#                 ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
#             )
            
#             # 根据配置选择融合块类型
#             if use_enhanced_fusion:
#                 self.pan_fusion_blocks.append(
#                     EnhancedFusionBlock(hidden_dim, depth_mult, expansion, act)
#                 )
#             else:
#                 # 原始版本
#                 self.pan_fusion_blocks.append(nn.Sequential(
#                     HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim),
#                     CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#                 ))

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # 编码器部分
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 h, w = proj_feats[enc_ind].shape[2:]
#                 src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
#                 if self.training or self.eval_spatial_size is None:
#                     pos_embed = self.build_2d_sincos_position_embedding(
#                         w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
#                 else:
#                     pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

#                 memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
#                 proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

#         # ==================== FPN路径：自顶向下传播与融合 ====================
#         inner_outs = [proj_feats[-1]]  # 初始：最高层特征（如C5，20×20）
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]  # 当前最高层特征
#             feat_low = proj_feats[idx - 1]  # 下一层特征
            
#             # lateral_conv调整通道
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
            
#             # 上采样feat_high到feat_low的尺寸
#             upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
            
#             # 使用融合块进行特征融合
#             if self.use_enhanced_fusion:
#                 # EnhancedFusionBlock版本
#                 fusion_block = self.fpn_fusion_blocks[len(self.in_channels)-1-idx]
#                 inner_out = fusion_block(feat_low, upsample_feat)
#             else:
#                 # 原始版本
#                 fusion_module = self.fpn_fusion_blocks[len(self.in_channels)-1-idx]
#                 inner_out = fusion_module((feat_low, upsample_feat))
            
#             # 插入到列表开头
#             inner_outs.insert(0, inner_out)
        
#         # 此时inner_outs包含三个不同分辨率的特征：[P3, P4, P5]

#         # ==================== PAN路径：自底向上传播与融合 ====================
#         outs = [inner_outs[0]]  # 初始：最高分辨率特征（P3，如80×80）
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]  # 当前输出特征（如80×80）
#             feat_high = inner_outs[idx + 1]  # 来自inner_outs的高层特征（如40×40）
            
#             # 下采样feat_low到下一个尺度
#             downsample_feat = self.downsample_convs[idx](feat_low)
            
#             # 使用融合块进行特征融合
#             if self.use_enhanced_fusion:
#                 # EnhancedFusionBlock版本
#                 fusion_block = self.pan_fusion_blocks[idx]
#                 out = fusion_block(downsample_feat, feat_high)
#             else:
#                 # 原始版本
#                 fusion_module = self.pan_fusion_blocks[idx]
#                 out = fusion_module((downsample_feat, feat_high))
            
#             # 添加到输出列表
#             outs.append(out)
        
#         # 最终outs包含三个不同尺度的特征：[80×80, 40×40, 20×20]
#         return outs

#以下是HFFE的第一种修改，直接从feat中取高低层特征
# '''by lyuwenyu
# '''

# import copy
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from .utils import get_activation
# from .HFFE import HFFE  # 导入HFFE模块

# from src.core import register

# __all__ = ['HybridEncoder']


# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in,
#             ch_out,
#             kernel_size,
#             stride,
#             padding=(kernel_size - 1) // 2 if padding is None else padding,
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act)

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act)

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)

#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation)

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward=1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides

#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         encoder_layer = TransformerEncoderLayer(
#             hidden_dim,
#             nhead=nhead,
#             dim_feedforward=dim_feedforward,
#             dropout=dropout,
#             activation=enc_act)

#         self.encoder = nn.ModuleList([
#             TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
#         ])

#         # ==================== FPN部分：自顶向下传播 ====================
#         # 完全移除lateral_convs，让HFFE处理所有特征融合
#         self.fpn_hffe = nn.ModuleList()  # HFFE用于特征融合
#         self.fpn_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.fpn_hffe.append(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
#             )
#             # CSPRepLayer进行进一步处理
#             self.fpn_blocks.append(
#                 CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         # ==================== PAN部分：自底向上传播 ====================
#         self.pan_hffe = nn.ModuleList()  # HFFE用于特征融合
#         self.pan_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             # HFFE用于融合feat_high和feat_low
#             self.pan_hffe.append(
#                 HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
#             )
#             # CSPRepLayer进行进一步处理
#             self.pan_blocks.append(
#                 CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

#         # 编码器部分
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 h, w = proj_feats[enc_ind].shape[2:]
#                 src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
#                 if self.training or self.eval_spatial_size is None:
#                     pos_embed = self.build_2d_sincos_position_embedding(
#                         w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
#                 else:
#                     pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)

#                 memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
#                 proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

#         # ==================== FPN路径：自顶向下传播与融合 ====================
#         # 初始：最高层特征（如C5，20×20）
#         inner_outs = [proj_feats[-1]]
        
#         # 从最高层向最低层遍历
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             # 当前最高层特征（已处理的特征）
#             feat_high = inner_outs[0]
#             # 原始低层特征（未处理的下一层）
#             feat_low = proj_feats[idx - 1]
            
#             # HFFE融合：输入(feat_low, feat_high)
#             # HFFE内部会自动将feat_high上采样到feat_low的尺寸
#             hffe_fused = self.fpn_hffe[len(self.in_channels) - 1 - idx]((feat_low, feat_high))
            
#             # CSPRepLayer进一步处理
#             inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](hffe_fused)
            
#             # 将处理后的特征插入到列表开头
#             inner_outs.insert(0, inner_out)

#         # 此时inner_outs包含三个不同分辨率的特征：[P3, P4, C5]
#         # 注意：C5是原始特征，未经过FPN处理

#         # ==================== PAN路径：自底向上传播与融合 ====================
#         # 初始：最高分辨率特征（P3，如80×80）
#         outs = [inner_outs[0]]
        
#         for idx in range(len(self.in_channels) - 1):
#             # 当前输出特征（已处理）
#             feat_low = outs[-1]
#             # 来自inner_outs的高层特征
#             feat_high = inner_outs[idx + 1]
            
#             # HFFE融合，输入顺序为(feat_high, feat_low)
#             # HFFE内部会自动将feat_low上采样到feat_high的尺寸
#             hffe_fused = self.pan_hffe[idx]((feat_high, feat_low))
            
#             # CSPRepLayer进一步处理
#             out = self.pan_blocks[idx](hffe_fused)
            
#             # 添加到输出列表
#             outs.append(out)

#         # 最终outs包含三个不同尺度的特征：[P3, N4, N5]
#         return outs


#以下是MALA正确修改的代码
# '''by lyuwenyu
# '''

# import copy
# import torch 
# import torch.nn as nn 
# import torch.nn.functional as F 

# from .utils import get_activation
# from .MALA import TransformerEncoderLayer_MALA  # 导入MALA模块

# from src.core import register


# __all__ = ['HybridEncoder']



# class ConvNormLayer(nn.Module):
#     def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
#         super().__init__()
#         self.conv = nn.Conv2d(
#             ch_in, 
#             ch_out, 
#             kernel_size, 
#             stride, 
#             padding=(kernel_size-1)//2 if padding is None else padding, 
#             bias=bias)
#         self.norm = nn.BatchNorm2d(ch_out)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         return self.act(self.norm(self.conv(x)))


# class RepVggBlock(nn.Module):
#     def __init__(self, ch_in, ch_out, act='relu'):
#         super().__init__()
#         self.ch_in = ch_in
#         self.ch_out = ch_out
#         self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
#         self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
#         self.act = nn.Identity() if act is None else get_activation(act) 

#     def forward(self, x):
#         if hasattr(self, 'conv'):
#             y = self.conv(x)
#         else:
#             y = self.conv1(x) + self.conv2(x)

#         return self.act(y)

#     def convert_to_deploy(self):
#         if not hasattr(self, 'conv'):
#             self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

#         kernel, bias = self.get_equivalent_kernel_bias()
#         self.conv.weight.data = kernel
#         self.conv.bias.data = bias 
#         # self.__delattr__('conv1')
#         # self.__delattr__('conv2')

#     def get_equivalent_kernel_bias(self):
#         kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
#         kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        
#         return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

#     def _pad_1x1_to_3x3_tensor(self, kernel1x1):
#         if kernel1x1 is None:
#             return 0
#         else:
#             return F.pad(kernel1x1, [1, 1, 1, 1])

#     def _fuse_bn_tensor(self, branch: ConvNormLayer):
#         if branch is None:
#             return 0, 0
#         kernel = branch.conv.weight
#         running_mean = branch.norm.running_mean
#         running_var = branch.norm.running_var
#         gamma = branch.norm.weight
#         beta = branch.norm.bias
#         eps = branch.norm.eps
#         std = (running_var + eps).sqrt()
#         t = (gamma / std).reshape(-1, 1, 1, 1)
#         return kernel * t, beta - running_mean * gamma / std


# class CSPRepLayer(nn.Module):
#     def __init__(self,
#                  in_channels,
#                  out_channels,
#                  num_blocks=3,
#                  expansion=1.0,
#                  bias=None,
#                  act="silu"):
#         super(CSPRepLayer, self).__init__()
#         hidden_channels = int(out_channels * expansion)
#         self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
#         self.bottlenecks = nn.Sequential(*[
#             RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
#         ])
#         if hidden_channels != out_channels:
#             self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
#         else:
#             self.conv3 = nn.Identity()

#     def forward(self, x):
#         x_1 = self.conv1(x)
#         x_1 = self.bottlenecks(x_1)
#         x_2 = self.conv2(x)
#         return self.conv3(x_1 + x_2)


# # transformer
# class TransformerEncoderLayer(nn.Module):
#     def __init__(self,
#                  d_model,
#                  nhead,
#                  dim_feedforward=2048,
#                  dropout=0.1,
#                  activation="relu",
#                  normalize_before=False):
#         super().__init__()
#         self.normalize_before = normalize_before

#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.activation = get_activation(activation) 

#     @staticmethod
#     def with_pos_embed(tensor, pos_embed):
#         return tensor if pos_embed is None else tensor + pos_embed

#     def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
#         residual = src
#         if self.normalize_before:
#             src = self.norm1(src)
#         q = k = self.with_pos_embed(src, pos_embed)
#         src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

#         src = residual + self.dropout1(src)
#         if not self.normalize_before:
#             src = self.norm1(src)

#         residual = src
#         if self.normalize_before:
#             src = self.norm2(src)
#         src = self.linear2(self.dropout(self.activation(self.linear1(src))))
#         src = residual + self.dropout2(src)
#         if not self.normalize_before:
#             src = self.norm2(src)
#         return src


# class TransformerEncoder(nn.Module):
#     def __init__(self, encoder_layer, num_layers, norm=None):
#         super(TransformerEncoder, self).__init__()
#         self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
#         self.num_layers = num_layers
#         self.norm = norm

#     def forward(self, src, src_mask=None, src_key_padding_mask=None, pos_embed=None) -> torch.Tensor:
#         output = src
#         for layer in self.layers:
#             output = layer(output, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask, pos=pos_embed)

#         if self.norm is not None:
#             output = self.norm(output)

#         return output


# @register
# class HybridEncoder(nn.Module):
#     def __init__(self,
#                  in_channels=[512, 1024, 2048],
#                  feat_strides=[8, 16, 32],
#                  hidden_dim=256,
#                  nhead=8,
#                  dim_feedforward = 1024,
#                  dropout=0.0,
#                  enc_act='gelu',
#                  use_encoder_idx=[2],
#                  num_encoder_layers=1,
#                  pe_temperature=10000,
#                  expansion=1.0,
#                  depth_mult=1.0,
#                  act='silu',
#                  eval_spatial_size=None):
#         super().__init__()
#         self.in_channels = in_channels
#         self.feat_strides = feat_strides
#         self.hidden_dim = hidden_dim
#         self.use_encoder_idx = use_encoder_idx
#         self.num_encoder_layers = num_encoder_layers
#         self.pe_temperature = pe_temperature
#         self.eval_spatial_size = eval_spatial_size

#         self.out_channels = [hidden_dim for _ in range(len(in_channels))]
#         self.out_strides = feat_strides
        
#         # channel projection
#         self.input_proj = nn.ModuleList()
#         for in_channel in in_channels:
#             self.input_proj.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
#                     nn.BatchNorm2d(hidden_dim)
#                 )
#             )

#         # encoder transformer - 使用MALA模块替换原来的TransformerEncoderLayer
#         encoder_layer = TransformerEncoderLayer_MALA(
#             c1=hidden_dim,
#             cm=dim_feedforward,
#             num_heads=nhead,
#             dropout=dropout,
#             act=nn.GELU() if enc_act.lower()=='gelu' else nn.ReLU(),
#             normalize_before=False
#         ) 
#         self.encoder = nn.ModuleList([
#             TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) for _ in range(len(use_encoder_idx))
#         ])

#         # top-down fpn
#         self.lateral_convs = nn.ModuleList()
#         self.fpn_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1, 0, -1):
#             self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
#             self.fpn_blocks.append(
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         # bottom-up pan
#         self.downsample_convs = nn.ModuleList()
#         self.pan_blocks = nn.ModuleList()
#         for _ in range(len(in_channels) - 1):
#             self.downsample_convs.append(
#                 ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
#             )
#             self.pan_blocks.append(
#                 CSPRepLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
#             )

#         self._reset_parameters()

#     def _reset_parameters(self):
#         if self.eval_spatial_size:
#             for idx in self.use_encoder_idx:
#                 stride = self.feat_strides[idx]
#                 pos_embed = self.build_2d_sincos_position_embedding(
#                     self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
#                     self.hidden_dim, self.pe_temperature)
#                 setattr(self, f'pos_embed{idx}', pos_embed)
#                 # self.register_buffer(f'pos_embed{idx}', pos_embed)

#     @staticmethod
#     def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
#         '''
#         '''
#         grid_w = torch.arange(int(w), dtype=torch.float32)
#         grid_h = torch.arange(int(h), dtype=torch.float32)
#         grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
#         assert embed_dim % 4 == 0, \
#             'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
#         pos_dim = embed_dim // 4
#         omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
#         omega = 1. / (temperature ** omega)

#         out_w = grid_w.flatten()[..., None] @ omega[None]
#         out_h = grid_h.flatten()[..., None] @ omega[None]

#         return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

#     def forward(self, feats):
#         assert len(feats) == len(self.in_channels)
#         proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
#         # encoder - 直接使用MALA模块处理4D特征图
#         if self.num_encoder_layers > 0:
#             for i, enc_ind in enumerate(self.use_encoder_idx):
#                 # MALA模块直接处理4D特征图 (B, C, H, W)
#                 mala_encoder = self.encoder[i]
                
#                 # 将特征图输入MALA模块
#                 # 注意：MALA模块内部可能使用不同的归一化方式（LayerNorm vs BatchNorm）
#                 memory = mala_encoder(proj_feats[enc_ind])
                
#                 # 更新特征图
#                 proj_feats[enc_ind] = memory

#         # broadcasting and fusion
#         inner_outs = [proj_feats[-1]]
#         for idx in range(len(self.in_channels) - 1, 0, -1):
#             feat_high = inner_outs[0]
#             feat_low = proj_feats[idx - 1]
#             feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
#             inner_outs[0] = feat_high
#             upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
#             inner_out = self.fpn_blocks[len(self.in_channels)-1-idx](torch.concat([upsample_feat, feat_low], dim=1))
#             inner_outs.insert(0, inner_out)

#         outs = [inner_outs[0]]
#         for idx in range(len(self.in_channels) - 1):
#             feat_low = outs[-1]
#             feat_high = inner_outs[idx + 1]
#             downsample_feat = self.downsample_convs[idx](feat_low)
#             out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_high], dim=1))
#             outs.append(out)

#         return outs



'''by lyuwenyu
'''

import copy
import torch 
import torch.nn as nn 
import torch.nn.functional as F 

from .utils import get_activation
from .HFFE import HFFE  # 导入HFFE模块
from .MALA import TransformerEncoderLayer_MALA  # 导入MALA模块

from src.core import register


__all__ = ['HybridEncoder']


class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in, 
            ch_out, 
            kernel_size, 
            stride, 
            padding=(kernel_size-1)//2 if padding is None else padding, 
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class RepVggBlock(nn.Module):
    def __init__(self, ch_in, ch_out, act='relu'):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        if hasattr(self, 'conv'):
            y = self.conv(x)
        else:
            y = self.conv1(x) + self.conv2(x)
        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, 'conv'):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias 

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: ConvNormLayer):
        if branch is None:
            return 0, 0
        kernel = branch.conv.weight
        running_mean = branch.norm.running_mean
        running_var = branch.norm.running_var
        gamma = branch.norm.weight
        beta = branch.norm.bias
        eps = branch.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class CSPRepLayer(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_blocks=3,
                 expansion=1.0,
                 bias=None,
                 act="silu"):
        super(CSPRepLayer, self).__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.conv2 = ConvNormLayer(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.bottlenecks = nn.Sequential(*[
            RepVggBlock(hidden_channels, hidden_channels, act=act) for _ in range(num_blocks)
        ])
        if hidden_channels != out_channels:
            self.conv3 = ConvNormLayer(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
        else:
            self.conv3 = nn.Identity()

    def forward(self, x):
        x_1 = self.conv1(x)
        x_1 = self.bottlenecks(x_1)
        x_2 = self.conv2(x)
        return self.conv3(x_1 + x_2)


class TransformerEncoder(nn.Module):
    """TransformerEncoder wrapper for MALA layers"""
    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos_embed=None) -> torch.Tensor:
        """
        MALA模块直接处理4D特征图，无需flatten
        Args:
            src: (B, C, H, W) 4D特征图
        Returns:
            output: (B, C, H, W) 4D特征图
        """
        output = src
        for layer in self.layers:
            # MALA层直接处理4D特征图
            output = layer(output, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask, pos=pos_embed)

        if self.norm is not None:
            output = self.norm(output)

        return output


@register
class HybridEncoder(nn.Module):
    """
    HybridEncoder with MALA (Transformer Encoder) + HFFE (FPN/PAN fusion)
    
    改进点：
    1. MALA: 替换原始TransformerEncoderLayer，直接处理4D特征图
    2. HFFE: 替换FPN/PAN中的concat融合，使用混合特征融合增强
    """
    def __init__(self,
                 in_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 hidden_dim=256,
                 nhead=8,
                 dim_feedforward=1024,
                 dropout=0.0,
                 enc_act='gelu',
                 use_encoder_idx=[2],
                 num_encoder_layers=1,
                 pe_temperature=10000,
                 expansion=1.0,
                 depth_mult=1.0,
                 act='silu',
                 eval_spatial_size=None):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size

        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides
        
        # ==================== Channel Projection ====================
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            self.input_proj.append(
                nn.Sequential(
                    nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden_dim)
                )
            )

        # ==================== MALA Transformer Encoder ====================
        encoder_layer = TransformerEncoderLayer_MALA(
            c1=hidden_dim,
            cm=dim_feedforward,
            num_heads=nhead,
            dropout=dropout,
            act=nn.GELU() if enc_act.lower() == 'gelu' else nn.ReLU(),
            normalize_before=False
        )
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers) 
            for _ in range(len(use_encoder_idx))
        ])

        # ==================== FPN with HFFE (Top-down) ====================
        self.lateral_convs = nn.ModuleList()
        self.fpn_hffe = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            self.lateral_convs.append(ConvNormLayer(hidden_dim, hidden_dim, 1, 1, act=act))
            # HFFE用于融合feat_low和上采样后的feat_high
            self.fpn_hffe.append(
                HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
            )
            # CSPRepLayer进行进一步处理（输入为hidden_dim，因为HFFE已融合）
            self.fpn_blocks.append(
                CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
            )

        # ==================== PAN with HFFE (Bottom-up) ====================
        self.downsample_convs = nn.ModuleList()
        self.pan_hffe = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                ConvNormLayer(hidden_dim, hidden_dim, 3, 2, act=act)
            )
            # HFFE用于融合下采样后的feat_low和feat_high
            self.pan_hffe.append(
                HFFE(in_channel=(hidden_dim, hidden_dim), out_channel=hidden_dim)
            )
            # CSPRepLayer进行进一步处理
            self.pan_blocks.append(
                CSPRepLayer(hidden_dim, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion)
            )

        self._reset_parameters()

    def _reset_parameters(self):
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        
        # ==================== MALA Encoder ====================
        # MALA模块直接处理4D特征图，无需flatten和位置编码
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                # MALA直接处理4D特征图 (B, C, H, W)
                memory = self.encoder[i](proj_feats[enc_ind])
                proj_feats[enc_ind] = memory

        # ==================== FPN with HFFE (Top-down) ====================
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            
            # lateral_conv调整通道
            feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_high)
            inner_outs[0] = feat_high
            
            # 上采样feat_high到feat_low的尺寸
            upsample_feat = F.interpolate(feat_high, scale_factor=2., mode='nearest')
            
            # HFFE融合：输入(feat_low, upsample_feat)
            hffe_fused = self.fpn_hffe[len(self.in_channels) - 1 - idx]((feat_low, upsample_feat))
            
            # CSPRepLayer进一步处理
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](hffe_fused)
            inner_outs.insert(0, inner_out)

        # ==================== PAN with HFFE (Bottom-up) ====================
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            
            # 下采样feat_low
            downsample_feat = self.downsample_convs[idx](feat_low)
            
            # HFFE融合：输入(downsample_feat, feat_high)
            hffe_fused = self.pan_hffe[idx]((downsample_feat, feat_high))
            
            # CSPRepLayer进一步处理
            out = self.pan_blocks[idx](hffe_fused)
            outs.append(out)

        return outs