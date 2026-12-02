"""BLEURT scorer (D94) without the bleurt-pytorch package.

The PyTorch port of BLEURT-20 (lucadiliello/BLEURT-20, converted from Google's TF checkpoint) is a
BERT encoder with factorised embeddings: word/position/type embeddings of size `embedding_size`,
LayerNorm, a linear projection to `hidden_size`, post-LN transformer layers, a tanh pooler on the
first token and a linear regression head. That is exactly transformers' RemBERT
(`RemBertForSequenceClassification`), so the checkpoint loads into it after renaming two prefixes.
bleurt-pytorch itself targets transformers 4.x and is not installable next to our pinned 5.x.

Input: [CLS] reference [SEP] candidate [SEP] (reference first, as in BLEURT), SentencePiece
tokenizer with the checkpoint's spm.model (bleurt-pytorch uses the DeBERTa-v2 SentencePiece
tokenizer class for it; so do we). Token IDs equal SentencePiece's own once whitespace runs are
collapsed, which we do on all inputs. Checked against the scores published in bleurt-pytorch's README
(tests/test_bleurt.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from hbench.config import BleurtCfg

_RENAME = (("bleurt.", "rembert."), ("rembert.encoder.embedding_projection.", "rembert.encoder.embedding_hidden_mapping_in."))
_IGNORED_PREFIXES = ("cls.",)  # pre-training heads, if present in a checkpoint
_IGNORED_SUFFIXES = ("position_ids", "token_type_ids")  # buffers


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class BleurtScorer:
    def __init__(self, cfg: BleurtCfg):
        from huggingface_hub import snapshot_download
        from transformers import DebertaV2Tokenizer, RemBertConfig, RemBertForSequenceClassification

        self.cfg = cfg
        path = Path(snapshot_download(cfg.hf_id, revision=cfg.revision, allow_patterns=["config.json", "pytorch_model.bin", "spm.model"]))
        self.commit = path.name  # snapshot directory = resolved commit hash
        c = json.loads((path / "config.json").read_text())
        rc = RemBertConfig(
            vocab_size=c["vocab_size"], hidden_size=c["hidden_size"], num_hidden_layers=c["num_hidden_layers"],
            num_attention_heads=c["num_attention_heads"], intermediate_size=c["intermediate_size"], hidden_act=c["hidden_act"],
            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, classifier_dropout_prob=0.0,
            max_position_embeddings=c["max_position_embeddings"], type_vocab_size=c["type_vocab_size"],
            layer_norm_eps=c["layer_norm_eps"], pad_token_id=c["pad_token_id"],
            input_embedding_size=c["embedding_size"], output_embedding_size=c["output_embedding_size"], num_labels=1,
        )
        model = RemBertForSequenceClassification(rc)
        sd = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
        renamed = {}
        for k, v in sd.items():
            for a, b in _RENAME:
                if k.startswith(a):
                    k = b + k[len(a):]
            renamed[k] = v
        renamed = {k: v for k, v in renamed.items() if not k.startswith(_IGNORED_PREFIXES) and not k.endswith(_IGNORED_SUFFIXES)}
        missing, unexpected = model.load_state_dict(renamed, strict=False)
        missing = [k for k in missing if not k.endswith(_IGNORED_SUFFIXES)]
        if missing or unexpected:
            raise RuntimeError(f"BLEURT checkpoint does not match RemBERT: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.device = _device(cfg.device)
        self.model = model.to(self.device, dtype=torch.float32).eval()
        # from_pretrained converts spm.model to a fast tokenizer; constructing the class with vocab_file=
        # silently gives an empty vocabulary (all [UNK]) under transformers 5.
        self.tok = DebertaV2Tokenizer.from_pretrained(str(path), do_lower_case=False, split_by_punct=False)
        if self.tok.convert_tokens_to_ids("[UNK]") == self.tok("bird window", add_special_tokens=False)["input_ids"][0]:
            raise RuntimeError("BLEURT tokenizer maps ordinary words to [UNK]")
        logger.info(f"bleurt: {cfg.hf_id}@{self.commit} on {self.device}")

    @torch.no_grad()
    def score(self, references: list[str], candidates: list[str]) -> np.ndarray:
        """BLEURT(reference_i, candidate_i) for each pair; batches sorted by length (order restored)."""
        if len(references) != len(candidates):
            raise ValueError("references and candidates differ in length")
        # Runs of whitespace are collapsed: the converted fast tokenizer and SentencePiece differ only there.
        references = [" ".join(str(r).split()) for r in references]
        candidates = [" ".join(str(c).split()) for c in candidates]
        out = np.empty(len(references), dtype=np.float64)
        order = np.argsort([len(r) + len(c) for r, c in zip(references, candidates)], kind="stable")
        bs = self.cfg.batch_size
        for s in range(0, len(order), bs):
            idx = order[s : s + bs]
            enc = self.tok([references[i] for i in idx], [candidates[i] for i in idx], padding="longest", truncation=True,
                           max_length=self.cfg.max_length, return_tensors="pt").to(self.device)
            logits = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], token_type_ids=enc["token_type_ids"]).logits
            out[idx] = logits.flatten().double().cpu().numpy()
        return out
