"""
MAPLE Binary GGUF Container Slicer for Qwen4-35B-A3B (qwen4exp architecture).

Streams raw quantized tensor slices directly from a source Qwen4 GGUF (-00001-of-00002.gguf)
without dequantizing or re-encoding, supporting all GGML block types (IQ1/IQ2/IQ3/IQ4/K-quants).
Slices all per-layer routed MoE tensors along axis -1 (expert axis, 256 -> target_k):
  - blk.{l}.ffn_gate_exps.weight  [2048, 512, E] -> [2048, 512, k']
  - blk.{l}.ffn_up_exps.weight    [2048, 512, E] -> [2048, 512, k']
  - blk.{l}.ffn_down_exps.weight  [512, 2048, E] -> [512, 2048, k']
  - blk.{l}.ffn_gate_inp.weight   [2048, E]      -> [2048, k']
  (Plus ffn_gate_up_exps / .scale / exp_probs_b.bias if present in any variant.)

Optional controls:
  --strip-mtp   Drop blk.40.* MTP speculative block (~0.49 GB saved) and update
                qwen4exp.block_count=40, nextn_predict_layers=0, and length-40 layer arrays.
  --strip-ple   Drop qwen4exp.ple.* KV metadata and blk.1.ple_* tensors (for standalone
                single-file ablation vs --ple SSD-offloaded Engram table).
  --drop-split  Remove split.no / split.count / split.tensors.count KV keys so the sliced
                file loads cleanly as a standalone primary GGUF (paired with --ple if PLE kept).
"""

import argparse
import json
import os
import struct
import time

EXPERT_TENSOR_PATTERNS = (
    "ffn_down_exps.weight",
    "ffn_down_exps.scale",
    "ffn_gate_exps.weight",
    "ffn_gate_exps.scale",
    "ffn_up_exps.weight",
    "ffn_up_exps.scale",
    "ffn_gate_up_exps.weight",
    "ffn_gate_up_exps.scale",
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
)


class _Cursor:
    def __init__(self, buf: bytes):
        self.buf = buf
        self.off = 0

    def unpack(self, fmt: str):
        sz = struct.calcsize(fmt)
        val = struct.unpack_from(fmt, self.buf, self.off)
        self.off += sz
        return val[0] if len(val) == 1 else val

    def read_str(self) -> str:
        n = self.unpack("<Q")
        s = self.buf[self.off : self.off + n].decode("utf-8", errors="replace")
        self.off += n
        return s

    def skip_val(self, vt: int):
        fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if vt in fixed:
            self.off += fixed[vt]
        elif vt == 8:
            n = self.unpack("<Q")
            self.off += n
        elif vt == 9:
            et = self.unpack("<I")
            cnt = self.unpack("<Q")
            if et in fixed:
                self.off += fixed[et] * cnt
            else:
                for _ in range(cnt):
                    self.skip_val(et)
        else:
            raise ValueError(f"Unsupported GGUF value type: {vt}")

    def read_val(self, vt: int):
        fmt_map = {
            0: "<B", 1: "<b", 2: "<H", 3: "<h",
            4: "<I", 5: "<i", 6: "<f", 7: "<B",
            10: "<Q", 11: "<q", 12: "<d",
        }
        if vt in fmt_map:
            v = self.unpack(fmt_map[vt])
            return bool(v) if vt == 7 else v
        if vt == 8:
            return self.read_str()
        if vt == 9:
            et = self.unpack("<I")
            cnt = self.unpack("<Q")
            return [self.read_val(et) for _ in range(cnt)]
        raise ValueError(f"Unsupported GGUF value type: {vt}")


def _pack_kv_str(key: str, val: str) -> bytes:
    kb = key.encode("utf-8")
    vb = val.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb


def _pack_kv_uint16(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IH", 2, val)


def _pack_kv_uint32(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, val)


def _pack_kv_int32(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<Ii", 5, val)


def _pack_kv_array_fixed(key: str, elem_type: int, vals: list[int]) -> bytes:
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q"}[elem_type]
    kb = key.encode("utf-8")
    out = bytearray()
    out += struct.pack("<Q", len(kb)) + kb
    out += struct.pack("<IIQ", 9, elem_type, len(vals))
    for v in vals:
        out += struct.pack(fmt, v)
    return bytes(out)


def _pack_tensor_info(name: str, dims: list[int], ttype: int, rel_off: int) -> bytes:
    nb = name.encode("utf-8")
    out = bytearray()
    out += struct.pack("<Q", len(nb)) + nb
    out += struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    out += struct.pack("<IQ", ttype, rel_off)
    return bytes(out)


def _align_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def slice_qwen4_gguf(
    src_path: str,
    map_path: str,
    dst_path: str,
    source_experts: int = 256,
    target_experts: int = 96,
    strip_mtp: bool = True,
    strip_ple: bool = False,
    drop_split_kv: bool = True,
    model_name: str | None = None,
):
    t0 = time.time()
    file_size = os.path.getsize(src_path)
    with open(map_path, "r", encoding="utf-8") as f:
        layer_experts = json.load(f)

    # 64 MiB prefix safely covers vocab (248,320 tokens) + merges + tensor table
    read_sz = min(file_size, 64 * 1024 * 1024)
    with open(src_path, "rb") as f:
        hdr_buf = f.read(read_sz)

    cur = _Cursor(hdr_buf)
    if hdr_buf[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic: {hdr_buf[:4]!r}")
    cur.off = 4
    version = cur.unpack("<I")
    n_tensors = cur.unpack("<Q")
    n_kv = cur.unpack("<Q")

    kv_entries = []
    alignment = 32
    arch = "qwen4exp"
    trunk_layers = 40
    for _ in range(n_kv):
        st = cur.off
        key = cur.read_str()
        vt = cur.unpack("<I")
        val = None
        if key in (
            "general.alignment",
            "general.architecture",
            "qwen4exp.block_count",
            "qwen4exp.attention.recurrent_layers",
            "qwen4exp.attention.compress_ratios",
        ):
            val = cur.read_val(vt)
            if key == "general.alignment":
                alignment = int(val)
            elif key == "general.architecture":
                arch = str(val)
        else:
            cur.skip_val(vt)
        en = cur.off
        kv_entries.append((key, vt, val, hdr_buf[st:en]))

    tinfos = []
    for _ in range(n_tensors):
        name = cur.read_str()
        nd = cur.unpack("<I")
        dims = [cur.unpack("<Q") for _ in range(nd)]
        ttype = cur.unpack("<I")
        rel_off = cur.unpack("<Q")
        tinfos.append((name, dims, ttype, rel_off))

    src_data_start = _align_up(cur.off, alignment)
    by_off = sorted(tinfos, key=lambda x: x[3])
    src_spans = {}
    for idx, (nm, _, _, ro) in enumerate(by_off):
        nxt = by_off[idx + 1][3] if idx + 1 < len(by_off) else (file_size - src_data_start)
        src_spans[nm] = nxt - ro

    # 1. Compute tensor plan first so split.tensors.count is exact
    out_tinfos = []
    cur_rel_off = 0
    dropped_tensors = 0
    sliced_tensors = 0
    for nm, dims, ttype, src_ro in tinfos:
        parts = nm.split(".")
        l_str = parts[1] if len(parts) > 2 and parts[0] == "blk" and parts[1].isdigit() else None
        l_idx = int(l_str) if l_str is not None else None

        if strip_mtp and l_idx is not None and l_idx >= trunk_layers:
            dropped_tensors += 1
            continue
        if strip_ple and ".ple_" in nm:
            dropped_tensors += 1
            continue

        is_exp_sliced = (
            l_str in layer_experts
            and len(dims) >= 1
            and dims[-1] == source_experts
            and any(pat in nm for pat in EXPERT_TENSOR_PATTERNS)
        )
        src_padded_bytes = src_spans[nm]
        if is_exp_sliced:
            if src_padded_bytes % source_experts != 0:
                raise ValueError(f"Span {src_padded_bytes} not divisible by {source_experts} for {nm} ({dims})")
            exp_stride = src_padded_bytes // source_experts
            new_dims = list(dims[:-1]) + [target_experts]
            out_bytes = exp_stride * target_experts
            selected = layer_experts[l_str]
            if len(selected) != target_experts:
                raise ValueError(f"Layer {l_str} has {len(selected)} experts, expected {target_experts}")
            out_tinfos.append((nm, new_dims, ttype, cur_rel_off, src_ro, out_bytes, exp_stride, selected))
            sliced_tensors += 1
        else:
            out_tinfos.append((nm, dims, ttype, cur_rel_off, src_ro, src_padded_bytes, 0, None))
        cur_rel_off = _align_up(cur_rel_off + out_tinfos[-1][5], alignment)

    # 2. Transform KV metadata
    out_n_tensors = len(out_tinfos)
    out_kv = bytearray()
    out_n_kv = 0
    for key, vt, val, raw_kv in kv_entries:
        if drop_split_kv and key.startswith("split."):
            continue
        if strip_mtp and key == f"{arch}.nextn_predict_layers":
            continue
        if strip_ple and (
            key.startswith(f"{arch}.ple.") or key == f"{arch}.embedding_length_per_layer_input"
        ):
            continue

        if key == f"{arch}.expert_count":
            out_kv += _pack_kv_uint32(key, target_experts)
        elif key == "split.tensors.count":
            # Split 1 holds out_n_tensors; split 2 holds 1 (per_layer_token_embd.weight), stored as INT32 (vt=5)
            out_kv += _pack_kv_int32(key, out_n_tensors + 1)
        elif strip_mtp and key == f"{arch}.block_count":
            out_kv += _pack_kv_uint32(key, trunk_layers)
        elif strip_mtp and key in (f"{arch}.attention.recurrent_layers", f"{arch}.attention.compress_ratios"):
            kb_len = len(key.encode("utf-8"))
            elem_type = struct.unpack_from("<I", raw_kv, 8 + kb_len + 4)[0]
            out_kv += _pack_kv_array_fixed(key, elem_type, list(val)[:trunk_layers])
        elif key == "general.name":
            nm = model_name or f"Qwen4-35B-A3B-MAPLE-{target_experts}exp"
            out_kv += _pack_kv_str(key, nm)
        elif key == "general.size_label":
            out_kv += _pack_kv_str(key, f"{target_experts}x{trunk_layers}L")
        else:
            out_kv += raw_kv
        out_n_kv += 1

    # 3. Assemble header + tensor table
    out_hdr = bytearray()
    out_hdr += struct.pack("<4sIQQ", b"GGUF", version, out_n_tensors, out_n_kv)
    out_hdr += out_kv
    for nm, dims, ttype, ro, _, _, _, _ in out_tinfos:
        out_hdr += _pack_tensor_info(nm, dims, ttype, ro)

    out_data_start = _align_up(len(out_hdr), alignment)
    if len(out_hdr) < out_data_start:
        out_hdr += b"\x00" * (out_data_start - len(out_hdr))

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    tmp_dst = dst_path + ".tmp"
    if os.path.exists(tmp_dst):
        os.remove(tmp_dst)

    print(
        f"[*] Slicing {os.path.basename(src_path)} -> {os.path.basename(dst_path)} | "
        f"{source_experts} -> {target_experts} exp/layer | strip_mtp={strip_mtp} strip_ple={strip_ple} | "
        f"tensors={out_n_tensors} (sliced={sliced_tensors}, dropped={dropped_tensors})",
        flush=True,
    )
    BUF = 16 * 1024 * 1024
    with open(src_path, "rb") as fin, open(tmp_dst, "wb") as fout:
        fout.write(out_hdr)
        written_rel = 0
        for idx, (nm, dims, ttype, ro, src_ro, out_bytes, exp_stride, selected) in enumerate(out_tinfos):
            if ro > written_rel:
                fout.write(b"\x00" * (ro - written_rel))
                written_rel = ro
            if selected is not None:
                base_off = src_data_start + src_ro
                for exp_id in selected:
                    fin.seek(base_off + exp_id * exp_stride)
                    data = fin.read(exp_stride)
                    if len(data) != exp_stride:
                        raise IOError(f"Short read on {nm} exp {exp_id}")
                    fout.write(data)
                written_rel += out_bytes
            else:
                fin.seek(src_data_start + src_ro)
                rem = out_bytes
                while rem > 0:
                    chunk = fin.read(min(BUF, rem))
                    if not chunk:
                        raise IOError(f"Unexpected EOF reading {nm}")
                    fout.write(chunk)
                    rem -= len(chunk)
                written_rel += out_bytes
            if (idx + 1) % 200 == 0 or idx == out_n_tensors - 1:
                print(f"  Progress: [{idx+1}/{out_n_tensors}] tensors | {(out_data_start + written_rel)/1e9:.3f} GB", flush=True)

    if os.path.exists(dst_path):
        os.remove(dst_path)
    os.rename(tmp_dst, dst_path)
    final_sz = os.path.getsize(dst_path)
    print(f"[+] Built MAPLE Qwen4 GGUF: {dst_path} ({final_sz:,} B = {final_sz/1e9:.4f} GB = {final_sz/(1024**3):.4f} GiB) in {time.time()-t0:.1f}s")
    return final_sz


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source-experts", type=int, default=256)
    p.add_argument("--target-experts", type=int, required=True)
    p.add_argument("--keep-mtp", action="store_true")
    p.add_argument("--strip-ple", action="store_true")
    p.add_argument("--keep-split-kv", action="store_true")
    p.add_argument("--model-name", default=None)
    args = p.parse_args()
    slice_qwen4_gguf(
        args.source,
        args.map,
        args.output,
        source_experts=args.source_experts,
        target_experts=args.target_experts,
        strip_mtp=not args.keep_mtp,
        strip_ple=args.strip_ple,
        drop_split_kv=not args.keep_split_kv,
        model_name=args.model_name,
    )
