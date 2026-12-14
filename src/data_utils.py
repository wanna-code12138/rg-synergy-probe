"""Corpus loading and token packing utilities for LLM synergy & perplexity probes."""

from __future__ import annotations

from typing import Any

import torch
from datasets import load_dataset


def _pack_token_batches(
    texts: list[str],
    tokenizer: Any,
    n_seqs: int = 64,
    seq_len: int = 128,
) -> torch.Tensor:
    """Concatenate tokenized texts and slice into `n_seqs` contiguous chunks of `seq_len`."""
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    all_ids: list[int] = []
    target_tokens = n_seqs * seq_len + 1
    for txt in texts:
        txt = txt.strip()
        if not txt:
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if not ids:
            continue
        all_ids.extend(ids)
        if eos_id is not None:
            all_ids.append(int(eos_id))
        if len(all_ids) >= target_tokens:
            break
    if len(all_ids) < n_seqs * seq_len:
        raise RuntimeError(f"Insufficient tokens collected: {len(all_ids)} < {n_seqs * seq_len}")
    arr = torch.tensor(all_ids[: n_seqs * seq_len], dtype=torch.long)
    return arr.view(n_seqs, seq_len)


def load_llm_corpora(
    tokenizer: Any,
    n_seqs: int = 64,
    seq_len: int = 128,
) -> dict[str, torch.Tensor]:
    """Load Simple (WikiText-2 prose) and Complex (GSM8K reasoning) token batches."""
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_texts = [
        row["text"]
        for row in wiki
        if len(row["text"].strip()) > 60 and not row["text"].strip().startswith("=")
    ]
    wiki_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wiki_val_texts = [
        row["text"]
        for row in wiki_val
        if len(row["text"].strip()) > 60 and not row["text"].strip().startswith("=")
    ]

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_texts = [
        f"Question: {row['question'].strip()}\nSolution: {row['answer'].strip()}"
        for row in gsm
    ]

    return {
        "simple": _pack_token_batches(wiki_val_texts, tokenizer, n_seqs=n_seqs, seq_len=seq_len),
        "complex": _pack_token_batches(gsm_texts, tokenizer, n_seqs=n_seqs, seq_len=seq_len),
        "ppl_wiki": _pack_token_batches(wiki_texts, tokenizer, n_seqs=n_seqs, seq_len=seq_len),
        "ppl_gsm8k": _pack_token_batches(gsm_texts, tokenizer, n_seqs=n_seqs, seq_len=seq_len),
    }
