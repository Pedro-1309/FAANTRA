import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import math
import os
import sys
import pdb
import torchvision.transforms as T
from einops import repeat, rearrange
from model.extras.transformer import Transformer
from model.extras.position import PositionalEncoding
import timm
from model.T_Deed_Modules.modules import EDSGPMIXERLayers
from model.T_Deed_Modules.shift import make_temporal_shift
from spatial_fusion import FrozenMultiModalExtractor, MidLevelSpatialFusion

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

class FUTR(nn.Module):

    def __init__(self, n_class, hidden_dim, src_pad_idx, device, args, n_query=8, n_head=8,
                 num_encoder_layers=6, num_decoder_layers=6, src_attn_mask=None, tgt_attn_mask=None):
        super().__init__()
        if num_decoder_layers < 1 and n_query > 1:
            raise ValueError(f"n_query must be 1 if no decoder is to be used\nGiven values are: {n_query} and {num_decoder_layers} respectively")
        self.encoder_only = num_decoder_layers == 0
        self.src_pad_idx = src_pad_idx
        self.device = device
        self.hidden_dim = hidden_dim
        self.feature_arch = args.feature_arch
        self.temp_arch = args.temporal_arch
        self.src_attn_mask = src_attn_mask
        self.tgt_attn_mask = tgt_attn_mask
        self.jointtrain_available = args.jointtrain is not None
        if self.feature_arch.startswith(('rny002', 'rny004', 'rny006', 'rny008')):
            self.features = timm.create_model({
                'rny002': 'regnety_002',
                'rny004': 'regnety_004',
                'rny006': 'regnety_006',
                'rny008': 'regnety_008',
            }[self.feature_arch.rsplit('_', 1)[0]], pretrained=True)
            feat_dim = self.features.head.fc.in_features

            # Remove final classification layer
            self.features.head.fc = nn.Identity()
            self.input_dim = feat_dim
        else:
            raise NotImplementedError(args.feature_arch)
        
        # Add Temporal Shift Modules
        # NOTE: NEED TO CHANGE 2ND ARGUMENT FOR CHEATING DATASET
        max_obs_len = int(args.clip_len*args.cheating_range[1])-int(args.clip_len*args.cheating_range[0]) if args.cheating_dataset else int(args.clip_len*max(args.obs_perc))
        if self.feature_arch.endswith('_gsm'):
            make_temporal_shift(self.features, max_obs_len, mode='gsm')
        elif self.feature_arch.endswith('_gsf'):
            make_temporal_shift(self.features, max_obs_len, mode='gsf')

        # Mid-level Spatial Fusion (RegNetY+GSF + DINOv2 offline/online + YOLO26m)
        self.use_spatial_fusion = getattr(args, 'use_spatial_fusion', True)
        self.use_dino = getattr(args, 'use_dino', True)
        self.use_yolo = getattr(args, 'use_yolo', True)
        self.use_offline_dino = self.use_dino and getattr(args, 'use_offline_dino', False)
        online_use_dino = self.use_dino and not self.use_offline_dino
        self._cfg_use_offline_dino = self.use_offline_dino

        if self.use_spatial_fusion:
            if online_use_dino or self.use_yolo:
                self.mm_extractor = FrozenMultiModalExtractor(
                    yolo_weights=getattr(args, 'yolo_weights', 'yolo26m.pt'),
                    dino_name=getattr(args, 'dino_name', 'dinov2_vitb14_reg'),
                    target_hw=(14, 25),
                    yolo_pool=getattr(args, 'yolo_pool', 'max'),
                    input_is_imagenet_norm=False,
                    chunk_size=getattr(args, 'fusion_chunk_size', 16),
                    use_amp=getattr(args, 'fusion_use_amp', False),
                    # use_amp=torch.cuda.is_available() and ("cuda" in str(device)),
                    use_dino=online_use_dino,   # False in modalità offline -> DINOv2 non entra in VRAM
                    use_yolo=self.use_yolo,
                )
                yolo_in_ch = self.mm_extractor.yolo_dim if self.use_yolo else 0
            else:
                self.mm_extractor = None
                yolo_in_ch = 0

            if self.use_offline_dino:
                dino_in_ch = getattr(args, 'dino_dim', 768)
            elif online_use_dino:
                dino_in_ch = self.mm_extractor.dino_dim
            else:
                dino_in_ch = 0

            self.spatial_fusion = MidLevelSpatialFusion(
                rgb_in_ch=self.input_dim,     # 440 per rny004
                dino_in_ch=dino_in_ch,        # 768 anche con DINOv2 offline
                yolo_in_ch=yolo_in_ch,        # 1280 per yolo26m (0 se off)
                branch_proj_ch=getattr(args, 'fusion_branch_ch', 128),
                out_dim=self.input_dim,
                fuse_kernel=getattr(args, 'fusion_kernel', 3),
                pool_type=getattr(args, 'fusion_pool_type', 'attention'),
                dropout=getattr(args, 'fusion_dropout', 0.1),
            )
        else:
            self.mm_extractor = None
            self.spatial_fusion = None

        if self.temp_arch == 'ed_sgp_mixer':
            #Positional encoding
            self.temp_enc = nn.Parameter(torch.normal(mean = 0, std = 1 / max_obs_len, size = (max_obs_len, self.input_dim)))
            self.temp_fine = EDSGPMIXERLayers(self.input_dim, max_obs_len, num_layers=args.n_layers, ks = args.sgp_ks, k = args.sgp_r, concat = True)

        self.input_embed = nn.Linear(self.input_dim, hidden_dim)
        self.transformer = Transformer(hidden_dim, n_head, num_encoder_layers, num_decoder_layers,
                                        hidden_dim*4, normalize_before=False)
        self.n_query = n_query
        self.args = args
        nn.init.xavier_uniform_(self.input_embed.weight)
        self.query_embed = nn.Embedding(self.n_query, hidden_dim)


        if args.seg :
            self.fc_seg = nn.Linear(hidden_dim, n_class)
            nn.init.xavier_uniform_(self.fc_seg.weight)
            if self.jointtrain_available:
                self.fc_seg_jointtrain = nn.Linear(hidden_dim, args.jointtrain['num_classes'] + 1)  # +1 for background class
                nn.init.xavier_uniform_(self.fc_seg_jointtrain.weight)

        if args.anticipate :
            # Anticipation head has the capacity to predict background class despite it not being anywhere in anticipation
            # To avoid this I will make the EOS token the same number as the background class
            self.fc = nn.Linear(hidden_dim, n_class - 1*args.actionness)
            nn.init.xavier_uniform_(self.fc.weight)
            self.fc_len = nn.Linear(hidden_dim, 1)
            nn.init.xavier_uniform_(self.fc_len.weight)
            if self.jointtrain_available:
                self.fc_jointtrain = nn.Linear(hidden_dim, args.jointtrain['num_classes'] + 1 - 1*args.actionness)
                nn.init.xavier_uniform_(self.fc_jointtrain.weight)
                self.fc_len_jointtrain = nn.Linear(hidden_dim, 1)
                nn.init.xavier_uniform_(self.fc_len_jointtrain.weight)
        
        if args.actionness :
            self.fc_actionness = nn.Linear(hidden_dim, 1)
            nn.init.xavier_uniform_(self.fc_actionness.weight)
            if self.jointtrain_available:
                self.fc_actionness_jointtrain = nn.Linear(hidden_dim, 1)
                nn.init.xavier_uniform_(self.fc_actionness_jointtrain.weight)

        if args.pos_emb:
            #pos embedding
            max_seq_len = args.max_pos_len
            self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_len, hidden_dim))
            nn.init.xavier_uniform_(self.pos_embedding)
            # Sinusoidal position encoding
            self.pos_enc = PositionalEncoding(hidden_dim)

        # Preprocessing
        # Augmentations
        self.augmentation = T.Compose([
            T.RandomApply([T.ColorJitter(hue = 0.2)], p = 0.25),
            T.RandomApply([T.ColorJitter(saturation = (0.7, 1.2))], p = 0.25),
            T.RandomApply([T.ColorJitter(brightness = (0.7, 1.2))], p = 0.25),
            T.RandomApply([T.ColorJitter(contrast = (0.7, 1.2))], p = 0.25),
            T.RandomApply([T.GaussianBlur(5)], p = 0.25) #,
            # T.RandomHorizontalFlip(),
        ])
        #Standarization
        self.standarization = T.Compose([
            T.Normalize(mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225)) #Imagenet mean and std
        ])
        
    def augment(self, x, dino_map=None):
        for i in range(x.shape[0]):
            x[i] = self.augmentation(x[i])
            if torch.rand(1).item() < 0.5:  # rand su CPU: nessun sync CUDA
                x[i] = torch.flip(x[i], dims=[-1])
                if dino_map is not None:
                    dino_map[i] = torch.flip(dino_map[i], dims=[-1])
        return x, dino_map

    def standarize(self, x):
        for i in range(x.shape[0]):
            x[i] = self.standarization(x[i])
        return x
    
    def set_online_dino(self, enabled: bool):
        """Attiva/disattiva temporaneamente DINOv2 online (es. durante val/test)."""
        if not (self.use_spatial_fusion and self.use_dino):
            return
        if enabled:
            target_device = next(self.parameters()).device
            if self.mm_extractor is None:
                self.mm_extractor = FrozenMultiModalExtractor(
                    yolo_weights=getattr(self.args, 'yolo_weights', 'yolo26m.pt'),
                    dino_name=getattr(self.args, 'dino_name', 'dinov2_vitb14_reg'),
                    target_hw=(14, 25),
                    yolo_pool=getattr(self.args, 'yolo_pool', 'max'),
                    input_is_imagenet_norm=False,
                    chunk_size=getattr(self.args, 'fusion_chunk_size', 16),
                    use_amp=getattr(self.args, 'fusion_use_amp', False),
                    use_dino=True,
                    use_yolo=False,
                ).to(target_device)
            else:
                self.mm_extractor.load_dino(device=target_device)
            self.mm_extractor.eval()
            self.use_offline_dino = False
        else:
            self.use_offline_dino = self._cfg_use_offline_dino
            if self.use_offline_dino:
                if self.mm_extractor is not None:
                    if self.use_yolo:
                        self.mm_extractor.unload_dino()
                    else:
                        self.mm_extractor = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # TODO: Implement proper frame pre-processing
    def forward(self, inputs, mode='train'):
        dino_map = None
        if mode == 'train':
            if len(inputs) == 3:
                src, src_label, dino_map = inputs
            else:
                src, src_label = inputs
            tgt_key_padding_mask = None
            src_key_padding_mask = get_pad_mask(src_label, self.src_pad_idx).to(self.device)
            memory_key_padding_mask = src_key_padding_mask.clone().to(self.device)
        else:
            if isinstance(inputs, (tuple, list)):
                src, dino_map = inputs
            else:
                src = inputs
            src_key_padding_mask = None
            memory_key_padding_mask = None
            tgt_key_padding_mask = None

        src_mask = self.src_attn_mask
        tgt_mask = self.tgt_attn_mask

        B, S, C, H, W = src.size()
        src = src / 255.0
        if dino_map is not None:
            dino_map = dino_map.to(device=src.device, non_blocking=True)
            if mode == "train":
                dino_map = dino_map.clone()
        if mode == "train":
            src, dino_map = self.augment(src, dino_map=dino_map)

        if self.use_spatial_fusion:
            online_dino, yolo_map = None, None
            if self.mm_extractor is not None:
                mm_dtype = torch.float16 if (self.mm_extractor.use_amp and src.is_cuda) else src.dtype
                online_dino, yolo_map = self.mm_extractor(src.reshape(-1, C, H, W), out_dtype=mm_dtype)

            if self.use_offline_dino:
                if dino_map is None:
                    raise ValueError(
                        "use_offline_dino=True ma dino_map non è stato passato a FUTR.forward "
                        f"(mode={mode!r}). Controlla DataLoader, train e eval_BAA."
                    )
                dino_flat = dino_map.reshape(B * S, *dino_map.shape[2:])
            elif self.use_dino:
                dino_flat = online_dino
            else:
                dino_flat = None

            src = self.standarize(src)
            rgb_map = self.features.forward_features(src.reshape(-1, C, H, W))

            # Upsample (10, 18) -> (14, 25) su GPU e allineamento dtype/device
            if dino_flat is not None:
                if dino_flat.shape[-2:] != rgb_map.shape[-2:]:
                    dino_flat = F.interpolate(
                        dino_flat.float(),
                        size=rgb_map.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                if dino_flat.dtype != rgb_map.dtype or dino_flat.device != rgb_map.device:
                    dino_flat = dino_flat.to(device=rgb_map.device, dtype=rgb_map.dtype)

            if yolo_map is not None and yolo_map.dtype != rgb_map.dtype:
                yolo_map = yolo_map.to(rgb_map.dtype)

            src = self.spatial_fusion(rgb_map, dino_flat, yolo_map, batch_size=B, seq_len=S)
        else:
            src = self.standarize(src)
            src = self.features(src.reshape(-1, C, H, W)).reshape(B, S, self.input_dim)

        if self.temp_arch == 'ed_sgp_mixer':
            src = src + self.temp_enc.expand(B, -1, -1)
            src = self.temp_fine(src)
        src = self.input_embed(src) #[B, S, C]
        src = F.relu(src)

        # action query embedding
        action_query = self.query_embed.weight
        action_query = action_query.unsqueeze(0).repeat(B, 1, 1)
        tgt = torch.zeros_like(action_query)

        # pos embedding
        if self.encoder_only:
            pos = self.pos_embedding[:, :S+1,].repeat(B, 1, 1)
            if src_key_padding_mask is not None:
                false_append = torch.tensor([False], device=src_key_padding_mask.device).expand((src_key_padding_mask.shape[0], 1))
                src_key_padding_mask = torch.cat((src_key_padding_mask, false_append),dim=1)
        else:
            pos = self.pos_embedding[:, :S,].repeat(B, 1, 1)
        src = rearrange(src, 'b t c -> t b c')
        tgt = rearrange(tgt, 'b t c -> t b c')
        pos = rearrange(pos, 'b t c -> t b c')
        action_query = rearrange(action_query, 'b t c -> t b c')
        src, tgt = self.transformer(src, tgt, src_key_padding_mask, src_mask, tgt_mask, None, action_query, pos, None)

        tgt = rearrange(tgt, 't b c -> b t c')
        src = rearrange(src, 't b c -> b t c')

        output = dict()
        if self.args.anticipate :
            # action anticipation
            output_class = self.fc(tgt) #[T, B, C]  Note: I actually think this is [B, T, C]
            offset = self.fc_len(tgt) #[B, T, 1]
            offset = offset.squeeze(2) #[B, T]
            if self.jointtrain_available:
                output_class_jointtrain = self.fc_jointtrain(tgt)
                offset_jointtrain = self.fc_len_jointtrain(tgt)
                offset_jointtrain = offset_jointtrain.squeeze(2)
                output_class = torch.cat([output_class, output_class_jointtrain], dim = 2)
                offset = torch.cat([offset, offset_jointtrain], dim = 1)
            output['offset'] = offset
            output['action'] = output_class

        if self.args.seg :
            # action segmentation
            tgt_seg = self.fc_seg(src)
            if self.jointtrain_available:
                tgt_seg_jointtrain = self.fc_seg_jointtrain(src)
                tgt_seg = torch.cat([tgt_seg, tgt_seg_jointtrain], dim = 2)
            output['seg'] = tgt_seg
        
        if self.args.actionness :
            # actionness
            actionness = self.fc_actionness(tgt)    #[B, T, 1]
            actionness = actionness.squeeze(2)      #[B, T]
            if self.jointtrain_available:
                actionness_jointtrain = self.fc_actionness_jointtrain(tgt)
                actionness_jointtrain = actionness_jointtrain.squeeze(2)      #[B, T]
                actionness = torch.cat([actionness, actionness_jointtrain], dim = 1)
            output['actionness'] = actionness

        return output


def get_pad_mask(seq, pad_idx):
    return (seq ==pad_idx)