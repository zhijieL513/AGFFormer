import torch
import torch.nn as nn
import torch.nn.functional as F
 
from DGFM import DGFM
from AGFA import PosAnatomyFactorized
from point_blocks import *


class AGFFormer(nn.Module): 
    def __init__(self, num_classes=17,points=10000, embed_dim=64, groups=1, res_expansion=1.0,
                 activation="relu", bias=True, use_xyz=True, normalize="anchor",
                 dim_expansion=[2, 2, 2], pre_blocks=[2, 2, 2], pos_blocks=[2, 2, 2],
                 k_neighbors=[32, 32, 32], reducers=[4, 4, 4],
                 de_dims=[512, 26, 128], de_blocks=[2,2,2],
                 gmp_dim=64,cls_dim=64, num_channels=24, **kwargs):
        super(AGFFormer, self).__init__()
        self.stages = len(pre_blocks)
        self.class_num = num_classes
        self.points = points
        self.embedding = ConvBNReLU1D(6, embed_dim, bias=bias, activation=activation) 
        
        assert len(pre_blocks) == len(k_neighbors) == len(reducers) == len(pos_blocks) == len(dim_expansion), \
            "Please check stage number consistent for pre_blocks, pos_blocks k_neighbors, reducers."
        self.local_grouper_list = nn.ModuleList()
        self.dgfmpp_list = nn.ModuleList()
        self.pre_blocks_list = nn.ModuleList()
        self.pos_blocks_list = nn.ModuleList()
        last_channel = embed_dim
        anchor_points = self.points
        en_dims = [last_channel]
        
        ### Building Encoder #####
        for i in range(len(pre_blocks)):
            out_channel = last_channel * dim_expansion[i]
            pre_block_num = pre_blocks[i]
            pos_block_num = pos_blocks[i]
            kneighbor = k_neighbors[i]
            reduce = reducers[i]
            anchor_points = anchor_points // reduce
            # append local_grouper_list
            local_grouper = LocalGrouper(last_channel, anchor_points, kneighbor, use_xyz, normalize)  # [b,g,k,d]
            self.local_grouper_list.append(local_grouper)

            self.dgfmpp_list.append(
                DGFM(
                    channels=last_channel,
                    k=kneighbor,
                    residual_init=0.10,
                )
            )

            # append pre_block_list
            pre_block_module = PreExtraction(last_channel, out_channel, pre_block_num, groups=groups,
                                             res_expansion=res_expansion,
                                             bias=bias, activation=activation, use_xyz=use_xyz)
            self.pre_blocks_list.append(pre_block_module)
            # append pos_block_list
            pos_block_module = PosAnatomyFactorized(out_channel, pos_block_num, groups=groups,pos_anchor_points=anchor_points // 5,
                                             res_expansion=res_expansion, bias=bias, activation=activation)
            self.pos_blocks_list.append(pos_block_module)

            last_channel = out_channel
            en_dims.append(last_channel)


        ### Building Decoder #####
        self.decode_list = nn.ModuleList()
        en_dims.reverse()
        de_dims.insert(0,en_dims[0])
        assert len(en_dims) ==len(de_dims) == len(de_blocks)+1
        for i in range(len(en_dims)-1):
            self.decode_list.append(
                PointNetFeaturePropagation(de_dims[i]+en_dims[i+1], de_dims[i+1],
                                           blocks=de_blocks[i], groups=groups, res_expansion=res_expansion,
                                           bias=bias, activation=activation)
            )

        self.act = get_activation(activation)


        self.gmp_map_list = nn.ModuleList()
        for en_dim in en_dims:
            self.gmp_map_list.append(ConvBNReLU1D(en_dim, gmp_dim, bias=bias, activation=activation))
        self.gmp_map_end = ConvBNReLU1D(gmp_dim*len(en_dims), gmp_dim, bias=bias, activation=activation)
        
        self.alpha = nn.Parameter(torch.ones([1,64]))
        self.beta = nn.Parameter(torch.zeros([1,64]))
        
        
        # classifier
        self.classifier = nn.Sequential(
            nn.Conv1d(64, 64, 1, bias=bias),
            nn.BatchNorm1d(64),
            nn.Dropout(),
            nn.Conv1d(64, num_classes, 1, bias=bias)
        )
        self.en_dims = en_dims


    def forward(self, x, return_aux=False):
        bs,_,_ = x.shape
        xyz = x[:, :3, :].permute(0, 2, 1)
        x = self.embedding(x)   
        
        xyz_list = [xyz]   
        x_list = [x]   
 
        aux_list = [] if return_aux else None

        for i in range(self.stages):

            (
                xyz,
                grouped_local,
                anchor_feature,
                neighbor_feature,
                grouped_xyz,
            ) = self.local_grouper_list[i](
                xyz,
                x.permute(0, 2, 1)
            )

            if return_aux:
                enhanced_anchor, stage_aux = self.dgfmpp_list[i](
                    xyz,
                    grouped_xyz,
                    anchor_feature,
                    neighbor_feature,
                    return_aux=True,
                )
                stage_aux["stage"] = i + 1
                aux_list.append(stage_aux)
            else:
                enhanced_anchor = self.dgfmpp_list[i](
                    xyz,
                    grouped_xyz,
                    anchor_feature,
                    neighbor_feature,
                    return_aux=False,
                )
 
            K = grouped_local.shape[2]
            anchor_context = enhanced_anchor.unsqueeze(2).expand(
                -1, -1, K, -1
            )
            x = torch.cat(
                [grouped_local, anchor_context],
                dim=-1,
            )

            x = self.pre_blocks_list[i](x)

            x = self.pos_blocks_list[i](
                x,
                xyz
            )
            
            
             
            xyz_list.append(xyz) 
            x_list.append(x) 
 
             
        xyz_list.reverse() 
        x_list.reverse() 
        
        x = x_list[0] 
        for i in range(len(self.decode_list)):
            x = self.decode_list[i](xyz_list[i+1], xyz_list[i], x_list[i+1],x)
 
        
        x = self.classifier(x) 
        x = F.log_softmax(x, dim=1) 
        x = x.permute(0, 2, 1) 

        if return_aux:
            return x, aux_list
        return x

 
 
 
def AGFFormer_seg(num_classes=15, num_channels=3, **kwargs) -> AGFFormer: 
    return AGFFormer(num_classes=num_classes, points=10000, embed_dim=64, groups=1, res_expansion=.25,
                 activation="relu", bias=True, use_xyz=True, normalize="anchor",
                 dim_expansion=[2, 2, 2], pre_blocks=[1, 1, 1], pos_blocks=[1, 1, 1],
                 k_neighbors=[32, 32, 32], reducers=[4, 4, 4],
                 de_dims=[256, 128, 64], de_blocks=[4, 4, 4],
                 gmp_dim=64,cls_dim=64, num_channels=num_channels, **kwargs)