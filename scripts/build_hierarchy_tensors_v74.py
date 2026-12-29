#!/usr/bin/env python3
"""Populate SymbioticHierarchy tensors from WordNet definitions + metadata.

Builds:
  word layer: separate surface/lemma vectors + word->sense pointers
  sense layer: separate sense vectors + sense->definition-chunk pointers
  metadata layer: 4 separate field vectors (POS, lexname/domain, relation
    summary, quality) + relation-type vectors + relation edge buffer

The v74 definition lexicon already stores every byte position of 65,536
definitions across 241,057 chunks in stored_shas order.  This script
reconstructs chunk ranges deterministically from the v74 write seed/order and
aligns WordNet metadata records by definition SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (  # noqa: E402
    load_unified_checkpoint,
    param_breakdown,
    param_count,
    save_unified_checkpoint,
)


def hash_vector(text: str, dim: int, salt: str = "v75") -> np.ndarray:
    vals = []
    counter = 0
    need = int(dim)
    while len(vals) < need:
        d = hashlib.blake2b(f"{salt}|{counter}|{text}".encode("utf-8"),
                            digest_size=64).digest()
        for b in d:
            vals.append((float(b) / 127.5) - 1.0)
            if len(vals) >= need:
                break
        counter += 1
    a = np.asarray(vals[:need], dtype=np.float32)
    n = float(np.linalg.norm(a))
    return a / max(n, 1e-8)


def parse_wordnet_line(raw_line: bytes):
    """Parse one WordNet data.* line and return transformed record + sha."""
    if raw_line.startswith(b"  "):
        return None
    line = raw_line.decode("utf-8", "ignore")
    if " | " not in line:
        return None
    left, gloss = line.split(" | ", 1)
    toks = left.split()
    if len(toks) < 5:
        return None
    try:
        wcnt = int(toks[3], 16)
        synset_offset = int(toks[0])
    except ValueError:
        return None
    lex_filenum = toks[1] if len(toks) > 1 else ""
    ss_type = toks[2] if len(toks) > 2 else "n"
    words = []
    for i in range(wcnt):
        idx = 4 + 2 * i
        if idx < len(toks):
            words.append(toks[idx].replace("_", " "))
    if not words:
        return None
    gloss = " ".join(gloss.strip().split())
    if len(gloss) < 12:
        return None
    txt = f"{', '.join(words)}: {gloss}"
    # Corpus line SHA-256 is computed on the line bytes without newline.
    b = txt.encode("utf-8", "ignore")
    pointers = []
    p_start = 4 + 2 * wcnt
    if p_start < len(toks):
        try:
            # w_cnt is hexadecimal in WordNet data.*; p_cnt is decimal.
            pcnt = int(toks[p_start], 10)
        except ValueError:
            pcnt = 0
        base = p_start + 1
        for j in range(pcnt):
            idx = base + 4 * j
            if idx + 3 < len(toks):
                sym = toks[idx]
                try:
                    toff = int(toks[idx + 1])
                except ValueError:
                    continue
                tpos = toks[idx + 2]
                pointers.append((sym, toff, tpos))
    return {
        "sha256": hashlib.sha256(b).hexdigest(),
        "text": txt,
        "words": words,
        "gloss": gloss,
        "pos": ss_type,
        "lex_filenum": lex_filenum,
        "offset": synset_offset,
        "pointers": pointers,
    }


def load_wordnet_metadata(zip_path: str):
    records = {}
    by_ref = {}
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        for fn in ("wordnet/data.noun", "wordnet/data.verb",
                   "wordnet/data.adj", "wordnet/data.adv"):
            if fn not in names:
                # Support synthetic tests with flat data.* names too.
                fn2 = Path(fn).name
                if fn2 in names:
                    fn = fn2
                else:
                    continue
            with z.open(fn) as f:
                for raw_line in f:
                    rec = parse_wordnet_line(raw_line)
                    if rec is None:
                        continue
                    records[rec["sha256"]] = rec
                    by_ref[(rec["pos"], rec["offset"])] = rec["sha256"]
    return records, by_ref


def reconstruct_chunk_ranges(stored_shas, corpus_by_sha, members):
    ranges = []
    cursor = 0
    for sh in stored_shas:
        ln = corpus_by_sha.get(sh)
        if ln is None:
            raise RuntimeError(f"stored sha missing from corpus: {sh}")
        T = len(ln) - 1
        n_ch = (T + int(members) - 1) // int(members)
        ranges.append((cursor, cursor + n_ch, T))
        cursor += n_ch
    return ranges, cursor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--wordnet-zip", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--write-seed", type=int, default=7401)
    ap.add_argument("--n-store", type=int, default=65536)
    ap.add_argument("--members", type=int, default=24)
    a = ap.parse_args()
    dev = a.device
    model, meta = load_unified_checkpoint(a.checkpoint, device=dev)
    model.eval()
    lex = model.definition_lexicon
    hier = model.hierarchy
    if lex is None or hier is None:
        raise RuntimeError("checkpoint must contain definition_lexicon and hierarchy")
    store = meta.get("defmem_lexicon_store") or {}
    stored_shas = list(store.get("stored_shas") or [])
    n_store = min(len(stored_shas), int(a.n_store), hier.senses)
    stored_shas = stored_shas[:n_store]
    if len(stored_shas) != hier.senses:
        print("WARN stored senses", len(stored_shas), "hierarchy senses",
              hier.senses, flush=True)
    raw = open(a.corpus, "rb").read()
    corpus_by_sha = {}
    for ln in raw.split(b"\n"):
        if ln:
            corpus_by_sha[hashlib.sha256(ln).hexdigest()] = ln
    ranges, total_chunks = reconstruct_chunk_ranges(stored_shas, corpus_by_sha,
                                                    a.members)
    if total_chunks > lex.concepts:
        raise RuntimeError(f"chunk mapping overflow {total_chunks}>{lex.concepts}")
    print("HIERARCHY_SENSE_CHUNKS", n_store, total_chunks,
          "lex_used", lex.num_used(), "max_chunks",
          max(r[1] - r[0] for r in ranges), flush=True)
    records, by_ref = load_wordnet_metadata(a.wordnet_zip)
    print("WORDNET_META_RECORDS", len(records), len(by_ref), flush=True)

    # Word vocabulary by frequency over stored senses.
    wc = {}
    for sid, sh in enumerate(stored_shas):
        rec = records.get(sh)
        if rec is None:
            continue
        for w in rec["words"]:
            wc[w] = wc.get(w, 0) + 1
    vocab = sorted(wc.items(), key=lambda kv: (-kv[1], kv[0]))[:hier.words]
    word_to_id = {w: i for i, (w, _) in enumerate(vocab)}
    print("HIERARCHY_WORDS", len(vocab), flush=True)

    # Word tensors and pointers.
    surface = np.zeros((hier.words, hier.word_dim), dtype=np.float32)
    lemma = np.zeros((hier.words, hier.word_dim), dtype=np.float32)
    wvalid = np.zeros((hier.words,), dtype=np.float32)
    w2s = np.full((hier.words, hier.max_senses_per_word), -1.0, dtype=np.float32)
    w2s_mask = np.zeros((hier.words, hier.max_senses_per_word), dtype=np.float32)
    word_sense_lists = [[] for _ in range(hier.words)]
    for sid, sh in enumerate(stored_shas):
        rec = records.get(sh)
        if rec is None:
            continue
        for w in rec["words"]:
            wid = word_to_id.get(w)
            if wid is None:
                continue
            lst = word_sense_lists[wid]
            if len(lst) < hier.max_senses_per_word and sid not in lst:
                lst.append(sid)
    for wid, (w, _) in enumerate(vocab):
        surface[wid] = hash_vector(w, hier.word_dim, salt="surface:v75")
        lemma[wid] = hash_vector(w.lower().replace(" ", "_"), hier.word_dim,
                                 salt="lemma:v75")
        wvalid[wid] = 1.0
        for j, sid in enumerate(word_sense_lists[wid][:hier.max_senses_per_word]):
            w2s[wid, j] = float(sid)
            w2s_mask[wid, j] = 1.0

    # Sense tensors from v74 lexicon concept keys.
    ck = lex.concept_keys.detach().float().cpu()
    sense_keys = np.zeros((hier.senses, hier.sense_dim), dtype=np.float32)
    sense_valid = np.zeros((hier.senses,), dtype=np.float32)
    sense_chunks = np.full((hier.senses, hier.max_chunks_per_sense), -1.0,
                           dtype=np.float32)
    sense_mask = np.zeros((hier.senses, hier.max_chunks_per_sense), dtype=np.float32)
    if hier.sense_dim <= int(ck.shape[1]):
        dim_slice = hier.sense_dim
    else:
        dim_slice = int(ck.shape[1])
    for sid, (lo, hi, T) in enumerate(ranges):
        n_ch = hi - lo
        if n_ch > hier.max_chunks_per_sense:
            raise RuntimeError(f"sense {sid} chunks {n_ch} > {hier.max_chunks_per_sense}")
        proc = ck[lo:hi, :dim_slice].mean(dim=0).numpy()
        if hier.sense_dim > dim_slice:
            proc = np.pad(proc, (0, hier.sense_dim - dim_slice))
        n = float(np.linalg.norm(proc))
        sense_keys[sid] = proc / max(n, 1e-8)
        sense_valid[sid] = 1.0
        for j, cid in enumerate(range(lo, hi)):
            sense_chunks[sid, j] = float(cid)
            sense_mask[sid, j] = 1.0

    # Relation type vocabulary from pointers of stored senses.
    rel_symbols = set()
    parsed_recs = []
    for sh in stored_shas:
        rec = records.get(sh)
        parsed_recs.append(rec)
        if rec is not None:
            for sym, toff, tpos in rec["pointers"]:
                if sym:
                    rel_symbols.add(sym)
    rel_list = sorted(rel_symbols)[:hier.relation_types]
    rel_to_id = {s: i for i, s in enumerate(rel_list)}
    rel_keys = np.zeros((hier.relation_types, hier.meta_dim), dtype=np.float32)
    for sym, idx in rel_to_id.items():
        rel_keys[idx] = hash_vector(sym, hier.meta_dim, salt="reltype:v75")
    meta_fields = np.zeros((hier.meta_fields, hier.senses, hier.meta_dim),
                           dtype=np.float32)
    meta_valid = np.zeros((hier.senses, hier.meta_fields), dtype=np.float32)
    edges = []
    max_edges = int(hier.max_relation_edges)
    for sid, sh in enumerate(stored_shas):
        rec = parsed_recs[sid]
        if rec is None:
            # fallback deterministic vectors from stored definition line
            ln = corpus_by_sha[sh]
            pos = "n"
            lexf = "00"
            words = []
            gloss = ln.decode("utf-8", "replace")
            pointers = []
        else:
            pos = rec["pos"]
            lexf = rec["lex_filenum"]
            words = rec["words"]
            gloss = rec["gloss"]
            pointers = rec["pointers"]
        meta_fields[0, sid] = hash_vector(f"pos:{pos}", hier.meta_dim,
                                          salt="pos:v75")
        meta_valid[sid, 0] = 1.0
        meta_fields[1, sid] = hash_vector(f"lex:{lexf}:{pos}", hier.meta_dim,
                                          salt="domain:v75")
        meta_valid[sid, 1] = 1.0
        rvecs = []
        for sym, toff, tpos in pointers:
            rid = rel_to_id.get(sym)
            if rid is not None:
                rvecs.append(rel_keys[rid])
        if rvecs:
            v = np.mean(np.stack(rvecs, 0), 0)
            n = float(np.linalg.norm(v))
            meta_fields[2, sid] = v / max(n, 1e-8)
            meta_valid[sid, 2] = 1.0
        else:
            meta_valid[sid, 2] = 0.0
        meta_fields[3, sid] = hash_vector(
            f"q:{len(words)}:{len(gloss)//16}:{pos}:{lexf}",
            hier.meta_dim, salt="quality:v75")
        meta_valid[sid, 3] = 1.0
    # Build edge list efficiently using sha->sense map.
    sha_to_sid = {sh: i for i, sh in enumerate(stored_shas)}
    edges = []
    for sid, rec in enumerate(parsed_recs):
        if rec is None:
            continue
        for sym, toff, tpos in rec["pointers"]:
            rid = rel_to_id.get(sym)
            if rid is None:
                continue
            target_sh = by_ref.get((tpos, toff))
            if target_sh is None:
                continue
            dst = sha_to_sid.get(target_sh)
            if dst is None:
                continue
            edges.append((float(sid), float(rid), float(dst)))
            if len(edges) >= max_edges:
                break
        if len(edges) >= max_edges:
            break
    print("HIERARCHY_META", "rel_types", len(rel_list), "edges", len(edges),
          "fields_valid", np.asarray(meta_valid).sum(axis=0).tolist(), flush=True)

    # Write into hierarchy module tensors.
    with torch.no_grad():
        hier.word_surface_keys.data.copy_(torch.from_numpy(surface).to(
            hier.word_surface_keys.device, hier.word_surface_keys.dtype))
        hier.word_lemma_keys.data.copy_(torch.from_numpy(lemma).to(
            hier.word_lemma_keys.device, hier.word_lemma_keys.dtype))
        hier.word_valid.data.copy_(torch.from_numpy(wvalid).to(
            hier.word_valid.device, hier.word_valid.dtype))
        hier.word_to_sense_ids.data.copy_(torch.from_numpy(w2s).to(
            hier.word_to_sense_ids.device, hier.word_to_sense_ids.dtype))
        hier.word_to_sense_mask.data.copy_(torch.from_numpy(w2s_mask).to(
            hier.word_to_sense_mask.device, hier.word_to_sense_mask.dtype))
        hier.sense_keys.data.copy_(torch.from_numpy(sense_keys).to(
            hier.sense_keys.device, hier.sense_keys.dtype))
        hier.sense_valid.data.copy_(torch.from_numpy(sense_valid).to(
            hier.sense_valid.device, hier.sense_valid.dtype))
        hier.sense_chunk_ids.data.copy_(torch.from_numpy(sense_chunks).to(
            hier.sense_chunk_ids.device, hier.sense_chunk_ids.dtype))
        hier.sense_chunk_mask.data.copy_(torch.from_numpy(sense_mask).to(
            hier.sense_chunk_mask.device, hier.sense_chunk_mask.dtype))
        hier.meta_pos_keys.data.copy_(torch.from_numpy(meta_fields[0]).to(
            hier.meta_pos_keys.device, hier.meta_pos_keys.dtype))
        hier.meta_domain_keys.data.copy_(torch.from_numpy(meta_fields[1]).to(
            hier.meta_domain_keys.device, hier.meta_domain_keys.dtype))
        hier.meta_relation_keys.data.copy_(torch.from_numpy(meta_fields[2]).to(
            hier.meta_relation_keys.device, hier.meta_relation_keys.dtype))
        hier.meta_quality_keys.data.copy_(torch.from_numpy(meta_fields[3]).to(
            hier.meta_quality_keys.device, hier.meta_quality_keys.dtype))
        hier.meta_valid.data.copy_(torch.from_numpy(meta_valid).to(
            hier.meta_valid.device, hier.meta_valid.dtype))
        hier.relation_type_keys.data.copy_(torch.from_numpy(rel_keys).to(
            hier.relation_type_keys.device, hier.relation_type_keys.dtype))
        hier.relation_edges.data.fill_(-1.0)
        if edges:
            e = torch.tensor(edges, dtype=torch.float32, device=hier.relation_edges.device)
            hier.relation_edges.data[:e.shape[0]] = e
    meta = dict(meta or {})
    meta["hierarchy_store"] = {
        "source_corpus": a.corpus,
        "source_wordnet_zip": a.wordnet_zip,
        "n_stored_senses": int(n_store),
        "n_words": len(vocab),
        "n_relation_types": len(rel_list),
        "n_relation_edges": len(edges),
        "chunk_total": int(total_chunks),
        "meta_valid_counts": np.asarray(meta_valid).sum(axis=0).tolist(),
        "fields": ["pos", "domain", "relation", "quality"],
        "members_per_chunk": int(a.members),
        "sense_dim": int(hier.sense_dim),
        "word_dim": int(hier.word_dim),
        "meta_dim": int(hier.meta_dim),
        "note": "surface/lemma/sense/4 metadata field vectors and relation graph stored as separate tensors; output gates remain zero until trained",
    }
    meta["params"] = param_count(model)
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    save_unified_checkpoint(a.out, model, meta)
    print("HIERARCHY_STORE_DONE", json.dumps({
        "out": a.out, "params": int(param_count(model)),
        "words": len(vocab), "senses": int(n_store),
        "chunks": int(total_chunks), "edges": len(edges),
        "relation_types": len(rel_list),
    }), flush=True)


if __name__ == "__main__":
    main()
