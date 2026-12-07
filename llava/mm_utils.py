import torch
from transformers import StoppingCriteria

from llava.constants import IMAGE_TOKEN_INDEX


def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX, return_tensors=None):
    return tokenizer_multimodal_token(
        prompt,
        tokenizer,
        token_map={"<image>": image_token_index},
        return_tensors=return_tensors,
    )


def tokenizer_multimodal_token(prompt, tokenizer, token_map=None, return_tensors=None):
    token_map = token_map or {"<image>": IMAGE_TOKEN_INDEX}
    markers = sorted(token_map.keys(), key=len, reverse=True)

    input_ids = []
    while prompt:
        earliest = None
        earliest_idx = len(prompt)
        for marker in markers:
            idx = prompt.find(marker)
            if idx != -1 and idx < earliest_idx:
                earliest = marker
                earliest_idx = idx
        if earliest is None:
            chunk_ids = tokenizer(prompt).input_ids
            if input_ids and chunk_ids and chunk_ids[0] == tokenizer.bos_token_id:
                chunk_ids = chunk_ids[1:]
            input_ids.extend(chunk_ids)
            break
        if earliest_idx > 0:
            chunk_ids = tokenizer(prompt[:earliest_idx]).input_ids
            if input_ids and chunk_ids and chunk_ids[0] == tokenizer.bos_token_id:
                chunk_ids = chunk_ids[1:]
            input_ids.extend(chunk_ids)
        input_ids.append(token_map[earliest])
        prompt = prompt[earliest_idx + len(earliest) :]

    if return_tensors is not None:
        if return_tensors == "pt":
            return torch.tensor(input_ids, dtype=torch.long)
        raise ValueError(f"Unsupported tensor type: {return_tensors}")
    return input_ids


class KeywordsStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords, tokenizer, input_ids):
        self.keywords = keywords
        self.keyword_ids = []
        for keyword in keywords:
            cur_keyword_ids = tokenizer(keyword).input_ids
            if len(cur_keyword_ids) > 1 and cur_keyword_ids[0] == tokenizer.bos_token_id:
                cur_keyword_ids = cur_keyword_ids[1:]
            self.keyword_ids.append(torch.tensor(cur_keyword_ids))
        self.tokenizer = tokenizer
        self.start_len = input_ids.shape[1]

    def __call__(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        offset = min(output_ids.shape[1] - self.start_len, 3)
        self.keyword_ids = [keyword_id.to(output_ids.device) for keyword_id in self.keyword_ids]
        # Stop only when every sequence in the batch hits a keyword.
        batch_stop = True
        for b in range(output_ids.shape[0]):
            hit = False
            for keyword_id in self.keyword_ids:
                n = keyword_id.shape[0]
                if output_ids.shape[1] >= n and torch.equal(output_ids[b, -n:], keyword_id):
                    hit = True
                    break
            if not hit:
                text = self.tokenizer.decode(output_ids[b, -offset:], skip_special_tokens=True)
                hit = any(k in text for k in self.keywords)
            batch_stop = batch_stop and hit
        return batch_stop
