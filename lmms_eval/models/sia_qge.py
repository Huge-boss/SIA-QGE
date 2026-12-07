"""lmms-eval wrapper of SIA-QGE (Qwen2 LLaVA-OneVision + Stage-1 vision adapter + Stage-2 LLM-LoRA/QGE).

    python -m lmms_eval --model sia_qge \
        --model_args pretrained=XXX/llava-onevision-qwen2-7b-ov,vision_adapter=XXX/stage1/vision_adapter,stage2_dir=XXX/stage2_music \
        --tasks music_avqa_test --batch_size 1 --output_path XXX/results
"""

import json
import logging
from typing import List, Optional, Tuple

import torch
from accelerate import Accelerator
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

from llava.mm_utils import tokenizer_image_token
from llava.model.builder import load_pretrained_model
from sia_qge.chat import eval_prompt
from sia_qge.lora import load_llm_lora
from sia_qge.mel import video_to_mel_tiles
from sia_qge.qge import load_qge, unwrap
from sia_qge.sia import load_vision_adapter
from sia_qge.video import sample_rgb_frames

eval_logger = logging.getLogger("lmms-eval")


@register_model("sia_qge")
class SIAQGE(lmms):
    def __init__(
        self,
        pretrained: str,
        vision_adapter: str,
        stage2_dir: str,
        n_rgb: int = 4,
        n_mel: int = 4,
        max_length: int = 8192,
        batch_size: Optional[int] = 1,
        device: str = "cuda",
        **kwargs,
    ) -> None:
        super().__init__()
        assert int(batch_size) == 1, "SIA-QGE evaluation uses batch_size=1"
        assert not kwargs, f"Unexpected kwargs: {kwargs}"
        accelerator = Accelerator()
        self.accelerator = accelerator
        self._rank, self._world_size = accelerator.process_index, accelerator.num_processes
        local = accelerator.local_process_index % max(1, torch.cuda.device_count())
        self._device = torch.device(f"cuda:{local}") if torch.cuda.is_available() else torch.device("cpu")
        self.n_rgb, self.n_mel = int(n_rgb), int(n_mel)

        self._tokenizer, model, self._image_processor, _ = load_pretrained_model(
            pretrained, torch_dtype=torch.bfloat16, device=self._device,
            overwrite_config={"tokenizer_model_max_length": int(max_length)})
        model.to(self._device).eval()
        load_vision_adapter(model, vision_adapter)                        # Mel-only adapter (RGB bypasses it)
        peft_model = load_llm_lora(model, f"{stage2_dir}/lora_adapter", merge=True)
        load_qge(peft_model, f"{stage2_dir}/qge.pt", device=self._device)
        self._model = unwrap(peft_model).eval()
        self._im_end = self._tokenizer.convert_tokens_to_ids("<|im_end|>")

    @property
    def model(self):
        return self._model

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def batch_size(self):
        return 1

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("SIA-QGE is evaluated with generate_until only")

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _turns(context: str) -> list:
        """Plain string -> one human turn; JSON list of ``{from, value}`` dicts (AVSD) -> multi-turn chat."""
        if utils.is_json(context):
            parsed = json.loads(context)
            if isinstance(parsed, list) and parsed and all(isinstance(t, dict) and "from" in t for t in parsed):
                return parsed
        return [{"from": "human", "value": context}]

    @torch.inference_mode()
    def _answer(self, video_path: str, context: str, gen_kwargs: dict) -> str:
        rgb = sample_rgb_frames(video_path, self.n_rgb)
        mel = video_to_mel_tiles(video_path, self.n_mel)
        pixel = self._image_processor.preprocess(rgb + mel, return_tensors="pt")["pixel_values"]
        pixel = pixel.to(self._device, torch.bfloat16)
        prompt = eval_prompt(self._turns(context))
        input_ids = tokenizer_image_token(prompt, self._tokenizer, return_tensors="pt").unsqueeze(0).to(self._device)
        self._model.set_av_layout(len(rgb), len(mel))
        out = self._model.generate(
            input_ids, attention_mask=torch.ones_like(input_ids), images=[pixel], do_sample=False,
            max_new_tokens=int(gen_kwargs.get("max_new_tokens", 32)), eos_token_id=self._im_end,
            pad_token_id=self._tokenizer.pad_token_id or self._im_end, use_cache=True)
        return self._tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        for context, gen_kwargs, doc_to_visual, doc_id, task, split in [r.args for r in requests]:
            doc = self.task_dict[task][split][doc_id]
            video_path = doc_to_visual(doc)[0]
            try:
                text = self._answer(video_path, context, gen_kwargs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise
            res.append(text)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), text)
            pbar.update(1)
        pbar.close()
        return res
