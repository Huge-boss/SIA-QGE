#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
"""LLaVA-OneVision multimodal plumbing, reduced to what SIA-QGE needs.

Compared with upstream LLaVA-NeXT this file only keeps the *video* path:

* every sample is one video = ``n_rgb`` RGB frames followed by ``n_mel`` Mel-spectrogram tiles (``set_av_layout``);
* all frames go through the same frozen SigLIP tower and the shared frozen projector. With the asymmetric LoRA of SIA the
  Mel tiles use the vision adapter while RGB frames bypass it (``sia_rgb_uses_adapter = False``, the default);
* each frame is 2x2 average/bilinear pooled from 27x27=729 to 14x14=196 tokens and one ``image_newline`` token is
  appended to the whole video (LLaVA-OV ``one_token`` layout);
* the positions of the RGB block, the Mel block and the question tokens are recorded in ``self.qge_spans`` so that the
  QGE hooks (``sia_qge.qge``) know where to operate.
"""

import math
from abc import ABC, abstractmethod
from typing import List

import torch
import torch.nn as nn

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_projector.builder import build_vision_projector


class LlavaMetaModel:
    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)
        if hasattr(config, "mm_vision_tower"):
            delay_load = getattr(config, "delay_load", False)
            self.vision_tower = build_vision_tower(config, delay_load=delay_load)
            self.mm_projector = build_vision_projector(config, vision_cfg=self.vision_tower.config)
            if "unpad" in getattr(config, "mm_patch_merge_type", ""):
                self.image_newline = nn.Parameter(torch.empty(config.hidden_size, dtype=self.dtype))

    def get_vision_tower(self):
        vision_tower = getattr(self, "vision_tower", None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower


class LlavaMetaForCausalLM(ABC):
    # (n_rgb, n_mel) of the video(s) of the next forward pass; a list gives one entry per sample.
    av_layout = None
    # Paper setting: asymmetric LoRA -> the Stage-1 vision adapter only acts on Mel tiles.
    sia_rgb_uses_adapter = False

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    # ------------------------------------------------------------------------------------------------------------------
    def set_av_layout(self, n_rgb, n_mel=None):
        """Declare how many RGB frames / Mel tiles the next batch contains (int pair or list of pairs)."""
        self.av_layout = n_rgb if n_mel is None else (int(n_rgb), int(n_mel))

    def _layouts(self, n_samples: int, frames_per_sample: List[int]):
        lay = self.av_layout
        if lay is None:
            return [(f, 0) for f in frames_per_sample]
        if isinstance(lay, tuple):
            lay = [lay] * n_samples
        for (n_rgb, n_mel), f in zip(lay, frames_per_sample):
            if n_rgb + n_mel != f:
                raise ValueError(f"av_layout {(n_rgb, n_mel)} does not match {f} frames; call set_av_layout() first")
        return list(lay)

    def get_2dPool(self, image_feature, stride=2):
        height = width = self.get_vision_tower().num_patches_per_side
        num_frames, _, num_dim = image_feature.shape
        image_feature = image_feature.view(num_frames, height, width, -1).permute(0, 3, 1, 2).contiguous()
        mode = getattr(self.config, "mm_spatial_pool_mode", "bilinear")
        if mode == "average":
            image_feature = nn.functional.avg_pool2d(image_feature, stride)
        elif mode == "max":
            image_feature = nn.functional.max_pool2d(image_feature, stride)
        elif mode == "bilinear":
            scaled = [math.ceil(height / stride), math.ceil(width / stride)]
            image_feature = nn.functional.interpolate(image_feature, size=scaled, mode="bilinear")
        else:
            raise ValueError(f"Unexpected mm_spatial_pool_mode: {mode}")
        return image_feature.permute(0, 2, 3, 1).reshape(num_frames, -1, num_dim)

    # ------------------------------------------------------------------------------------------------------------------
    def _siglip_chunks(self, frames, chunk: int = 8):
        tower = self.get_vision_tower()
        return torch.cat([tower(frames[i : i + chunk]) for i in range(0, frames.shape[0], chunk)], dim=0)

    @torch.no_grad()
    def encode_av_frames(self, frames: torch.Tensor, n_rgb: int) -> torch.Tensor:
        """``frames [F,3,H,W]`` (RGB first, then Mel) -> projected tokens ``[F, 729, D]`` (no grad: vision + projector frozen)."""
        tower = self.get_vision_tower()
        peft = getattr(tower, "vision_tower", None)
        asym = (not self.sia_rgb_uses_adapter) and hasattr(peft, "disable_adapter") and 0 < n_rgb < frames.shape[0]
        if asym:  # RGB: frozen SigLIP; Mel: SigLIP + Stage-1 asymmetric LoRA
            with peft.disable_adapter():
                rgb = self._siglip_chunks(frames[:n_rgb])
            feats = torch.cat([rgb, self._siglip_chunks(frames[n_rgb:])], dim=0)
        elif hasattr(peft, "disable_adapter") and not self.sia_rgb_uses_adapter and n_rgb >= frames.shape[0]:
            with peft.disable_adapter():  # RGB-only input: never apply the Mel adapter
                feats = self._siglip_chunks(frames)
        else:
            feats = self._siglip_chunks(frames)
        proj = self.get_model().mm_projector
        p = next(proj.parameters())
        return proj(feats.to(device=p.device, dtype=p.dtype))

    # ------------------------------------------------------------------------------------------------------------------
    def prepare_inputs_labels_for_multimodal(self, input_ids, position_ids, attention_mask, past_key_values, labels, images,
                                             modalities=None, image_sizes=None):
        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        if torch.is_tensor(images):
            images = list(images.unbind(0)) if images.ndim == 5 else [images]
        images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
        layouts = self._layouts(len(images), [x.shape[0] for x in images])
        pool_stride = int(getattr(self.config, "mm_spatial_pool_stride", 2) or 2)

        video_features = []  # per sample: [F*ppf (+1 newline), D]
        for frames, (n_rgb, _) in zip(images, layouts):
            feat = self.get_2dPool(self.encode_av_frames(frames, n_rgb), pool_stride)  # [F, ppf, D]
            flat = feat.flatten(0, 1)
            if hasattr(self.get_model(), "image_newline"):
                flat = torch.cat((flat, self.get_model().image_newline[None].to(flat.device, flat.dtype)), dim=0)
            video_features.append(flat)

        _labels, _position_ids, _attention_mask = labels, position_ids, attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        input_ids = [ids[m] for ids, m in zip(input_ids, attention_mask)]
        labels = [lab[m] for lab, m in zip(labels, attention_mask)]
        im_end = getattr(self.config, "eos_token_id", 151645)
        im_end = im_end[0] if isinstance(im_end, (list, tuple)) else im_end

        new_input_embeds, new_labels, spans, vis_idx = [], [], [], 0
        for batch_idx, cur_ids in enumerate(input_ids):
            img_pos = (cur_ids == IMAGE_TOKEN_INDEX).nonzero().flatten().tolist()
            if not img_pos:
                emb = self.get_model().embed_tokens(cur_ids)
                new_input_embeds.append(emb)
                new_labels.append(labels[batch_idx])
                continue
            bounds = [-1] + img_pos + [cur_ids.shape[0]]
            cur_labels = labels[batch_idx]
            embeds, labs = [], []
            for seg in range(len(bounds) - 1):
                s, e = bounds[seg] + 1, bounds[seg + 1]
                if s < e:
                    embeds.append(self.get_model().embed_tokens(cur_ids[s:e]))
                    labs.append(cur_labels[s:e])
                if seg < len(img_pos):  # an <image> placeholder follows this text segment
                    mm = video_features[min(vis_idx, len(video_features) - 1)]
                    n_rgb, n_mel = layouts[min(vis_idx, len(layouts) - 1)]
                    start = sum(int(t.shape[0]) for t in embeds)
                    n_frames = n_rgb + n_mel
                    ppf = (mm.shape[0] - (mm.shape[0] % n_frames)) // n_frames if n_frames else 0
                    rest = cur_ids[img_pos[seg] + 1 :]
                    ends = (rest == im_end).nonzero().flatten()
                    q_len = int(ends[0]) if len(ends) else int(rest.shape[0])
                    spans.append({"batch": batch_idx, "v_start": start, "n_v": n_rgb * ppf, "n_a": n_mel * ppf,
                                  "n_rgb": n_rgb, "n_mel": n_mel, "n_patches": ppf,
                                  "q_start": start + int(mm.shape[0]), "q_end": start + int(mm.shape[0]) + q_len})
                    vis_idx += 1
                    embeds.append(mm)
                    labs.append(torch.full((mm.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))
            new_input_embeds.append(torch.cat([x.to(self.device) for x in embeds]))
            new_labels.append(torch.cat(labs))

        max_len_cfg = getattr(self.config, "tokenizer_model_max_length", None)
        new_input_embeds = [x[:max_len_cfg] for x in new_input_embeds]
        new_labels = [x[:max_len_cfg] for x in new_labels]

        max_len = max(x.shape[0] for x in new_input_embeds)
        bsz = len(new_input_embeds)
        padded_embeds = []
        padded_labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((bsz, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((bsz, max_len), dtype=position_ids.dtype, device=position_ids.device)
        left = getattr(self.config, "tokenizer_padding_side", "right") == "left"
        for i, (emb, lab) in enumerate(zip(new_input_embeds, new_labels)):
            n = emb.shape[0]
            pad = torch.zeros((max_len - n, emb.shape[1]), dtype=emb.dtype, device=emb.device)
            if left:
                padded_embeds.append(torch.cat((pad, emb), dim=0))
                if n > 0:
                    padded_labels[i, -n:] = lab
                    attention_mask[i, -n:] = True
                    position_ids[i, -n:] = torch.arange(0, n, dtype=position_ids.dtype, device=position_ids.device)
            else:
                padded_embeds.append(torch.cat((emb, pad), dim=0))
                if n > 0:
                    padded_labels[i, :n] = lab
                    attention_mask[i, :n] = True
                    position_ids[i, :n] = torch.arange(0, n, dtype=position_ids.dtype, device=position_ids.device)
        new_input_embeds = torch.stack(padded_embeds, dim=0)

        # --- QGE bookkeeping: shift for left padding, keep only spans that fully fit and contain both modalities
        kept = []
        for sp in spans:
            if left:
                sp = dict(sp)
                off = max_len - int(attention_mask[sp["batch"]].sum())
                for k in ("v_start", "q_start", "q_end"):
                    sp[k] += off
            sp["q_end"] = min(sp["q_end"], max_len)
            if sp["n_rgb"] > 0 and sp["n_mel"] > 0:
                kept.append(sp)
        self.qge_spans = kept

        new_labels = None if _labels is None else padded_labels
        attention_mask = None if _attention_mask is None else attention_mask.to(dtype=_attention_mask.dtype)
        position_ids = None if _position_ids is None else position_ids
        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels
