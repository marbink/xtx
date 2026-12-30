#!/usr/bin/env python3
"""Weight-layout hash of the Qwen4 loader (refactor safety, docs/TESTING.md "Weight layout"). No GPU, no model needed.

  layout_hash.py report [SOURCE] [--dump FILE] [--variant NAME]   print the hash of each variant (and dump the layout lines)
  layout_hash.py check  [SOURCE] [--ref FILE.json]                 compare with the reference (exit 1 when a hash differs)
  layout_hash.py write-baseline [SOURCE] [--ref FILE.json]         store the reference (explicit only)
SOURCE: --fixture FILE (default tests/ref/qwen4_model.json: the metadata and the tensor table of the real GGUF) or
--model GGUF (the GGUF header of the first split and of the other splits next to it; also reads the router tensors to
decide the BF16 router as the engine does). Default --ref: tools/ref/weight_layout.json.

What it computes. A Python copy of the weight plan `weights::plan` (src/models/qwen4/model/weights.rs, `Plan::place/rows/
experts/raw/rows_q8/rows_bf16/rows_swapped`, the `mixer` padding rows, the block order: layers 0..n-1, LM head, token
embedding, MTP block). For each block it lists, in order:
  B  block index, label, total bytes
  C  device offset, tensor name, byte offset in the tensor, length      (a copy from the GGUF)
  H  device offset, conversion, tensor name, length                     (a host-converted tensor: Q4_K->Q8_0, F32->BF16)
  M  role, device offset, type, row length, rows, expert stride          (the matrix descriptor that the kernels get)
The tensor positions in the GGUF file are not used (only the names, types and shapes), so a different file order or a
re-split of the same tensors gives the same layout. Hash = SHA-256 of these lines (16 hex digits). Each variant is one
loader configuration: main (MTP on, QSA on, PLE on, prefill ub > 0, BF16 router, MTP mixers in Q8_0: the configuration of
the gates), and one variant per switch that changes the layout.

What it proves: the tensor table of the model (names, types, shapes) and the layout rules written here give the same
offsets, padding, conversions and matrix descriptors as the reference. With `check --model` it also proves that the GGUF on
disk still has the tensor table of the fixture.
What it does NOT prove: it does not run the Rust loader. A Rust refactor of the plan code is checked when the Rust plan
writes the same lines and this tool compares them (`layout_hash.py cmp-dump FILE`): the model-gated Tier 0 test
weight_plan_of_the_model_matches_layout_hash_py (no GPU, all variants) and the engine dump XTX_LAYOUT_DUMP=FILE. It does not check the tensor bytes, the activation buffers, the KV
cache or the prefill scratch (the launch trace and the VRAM line of perf.json cover those).
  layout_hash.py cmp-dump FILE [SOURCE] [--variant NAME]           compare a layout dump (same line format) with this copy
Exit: 0 pass, 1 a hash differs, 2 bad input. Standard library only.
"""
import hashlib
import json
import os
import re
import struct
import sys

PLE_TABLE = "per_layer_token_embd.weight"
# ggml type id -> (name as in tests/ref/qwen4_model.json, elements per block, bytes per block)  (src/core/gguf.rs QType)
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 30: ("BF16", 1, 2), 8: ("Q8_0", 32, 34), 10: ("Q2K", 256, 84),
        11: ("Q3K", 256, 110), 12: ("Q4K", 256, 144), 13: ("Q5K", 256, 176), 14: ("Q6K", 256, 210), 19: ("IQ1S", 256, 50),
        29: ("IQ1M", 256, 56), 16: ("IQ2XXS", 256, 66), 17: ("IQ2XS", 256, 74), 22: ("IQ2S", 256, 82),
        18: ("IQ3XXS", 256, 98), 21: ("IQ3S", 256, 110), 20: ("IQ4NL", 32, 18), 23: ("IQ4XS", 256, 136), 40: ("NVFP4", 64, 36)}
BLOCK = {n: (be, bb) for n, be, bb in GGML.values()}

VARIANTS = {  # name: loader configuration (defaults of the engine = main)
    "main": dict(mtp=True, qsa=True, ple=True, ub=True, router_bf16=None, mtp_q8=True),
    "router_f32": dict(mtp=True, qsa=True, ple=True, ub=True, router_bf16=False, mtp_q8=True),   # XTX_Q4_ROUTER_BF16=0
    "no_mtp": dict(mtp=False, qsa=True, ple=True, ub=True, router_bf16=None, mtp_q8=True),       # without --mtp
    "mtp_q4k": dict(mtp=True, qsa=True, ple=True, ub=True, router_bf16=None, mtp_q8=False),      # XTX_Q4_MTP_Q8=0
    "no_qsa": dict(mtp=True, qsa=False, ple=True, ub=True, router_bf16=None, mtp_q8=True),       # ctx <= 2051 or XTX_Q4_QSA=0
    "no_ple": dict(mtp=True, qsa=True, ple=False, ub=True, router_bf16=None, mtp_q8=True),       # --ple off
    "ub0": dict(mtp=True, qsa=True, ple=True, ub=False, router_bf16=None, mtp_q8=True),          # --ub 0 (no prefill GEMM copy)
}


# ------------------------------------------------------------------------------------------------ model source
def read_gguf_header(path):
    """(kv, tensors [(name, dims, type name, offset, file)], data_start) of one GGUF v3 file (header only)"""
    f = open(path, "rb")
    def rd(n):
        b = f.read(n)
        if len(b) != n: raise ValueError(f"{path}: truncated header")
        return b
    u32 = lambda: struct.unpack("<I", rd(4))[0]
    u64 = lambda: struct.unpack("<Q", rd(8))[0]
    def s(): return rd(u64()).decode("utf-8", "replace")
    SC = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    def val(t):
        if t in SC: fm = SC[t]; return struct.unpack(fm, rd(struct.calcsize(fm)))[0]
        if t == 8: return s()
        if t == 9:
            et = u32(); n = u64()
            if et in SC:  # bulk read of scalar arrays (the vocabulary arrays are large)
                fm = SC[et]; sz = struct.calcsize(fm); return list(struct.unpack("<" + fm[1] * n, rd(sz * n)))
            return [val(et) for _ in range(n)]
        raise ValueError(f"{path}: GGUF value type {t}")
    if rd(4) != b"GGUF": raise ValueError(f"{path}: not a GGUF file")
    if u32() != 3: raise ValueError(f"{path}: GGUF version not 3")
    nt, nkv = u64(), u64()
    kv = {}
    for _ in range(nkv):
        k = s(); kv[k] = val(u32())
    ts = []
    for _ in range(nt):
        name = s(); nd = u32(); dims = [u64() for _ in range(nd)]; t = u32(); off = u64()
        if t not in GGML: raise ValueError(f"{path}: tensor {name}: ggml type {t} not known")
        ts.append((name, dims, GGML[t][0], off))
    align = kv.get("general.alignment", 32)
    return kv, ts, (f.tell() + align - 1) // align * align


def split_paths(path):
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m: return [path]
    n = int(m.group(3))
    return [f"{m.group(1)}-{i + 1:05d}-of-{n:05d}.gguf" for i in range(n)]


class Model:
    """kv (qwen4exp.* keys), tensor table {name: (dims, type)}, n_vocab, and optionally a reader for tensor bytes"""
    def __init__(self, kv, tensors, n_vocab, reader=None, label=""):
        self.kv, self.t, self.n_vocab, self.reader, self.label = kv, tensors, n_vocab, reader, label

    @staticmethod
    def from_fixture(path):
        j = json.load(open(path))
        return Model(j["kv"], {n: (d, q) for n, d, q in j["tensors"]}, j["n_vocab"], None, os.path.basename(path))

    @staticmethod
    def from_gguf(path):
        files = [p for p in split_paths(path) if os.path.exists(p)]
        if path not in files: raise ValueError(f"no GGUF {path}")
        kv, tensors, loc = None, {}, {}
        for p in files:
            k, ts, ds = read_gguf_header(p)
            if kv is None: kv = k
            for name, dims, q, off in ts: tensors[name] = (dims, q); loc[name] = (p, ds + off)
        def reader(name, n):
            p, off = loc[name]
            with open(p, "rb") as f: f.seek(off); return f.read(n)
        n_vocab = len(kv.get("tokenizer.ggml.token_type", []))
        return Model(kv, tensors, n_vocab, reader, os.path.basename(path) + (f" (+{len(files) - 1} splits)" if len(files) > 1 else ""))

    def nbytes(self, name):
        dims, q = self.t[name]
        be, bb = BLOCK[q]
        n = 1
        for d in dims: n *= d
        return n // be * bb

    def table_hash(self):
        """hash of the tensor table: (name, type, shape) sorted by name; the file positions are not used"""
        h = hashlib.sha256()
        for n in sorted(self.t): h.update(f"{n} {self.t[n][1]} {self.t[n][0]}\n".encode())
        return h.hexdigest()[:16]

    def router_bf16_auto(self):
        """src/models/qwen4/model.rs router_bf16_init: BF16 when every router value is exactly a BF16 (low 16 bits 0)"""
        names = [n for n in self.t if n.endswith(".ffn_gate_inp.weight") or n.endswith(".ffn_gate_inp_shexp.weight")]
        if not names or any(self.t[n][1] != "F32" for n in names): return False
        if self.reader is None: return None  # unknown without the tensor bytes
        for n in names:
            b = self.reader(n, self.nbytes(n))
            if any(v & 0xFFFF for v in struct.unpack(f"<{len(b) // 4}I", b)): return False
        return True


# ------------------------------------------------------------------------------------------------ the plan (copy of q4model.rs)
class Plan:
    def __init__(self, m, label):
        self.m, self.label, self.bytes, self.lines = m, label, 0, []

    def place(self, n):
        o = -(-self.bytes // 256) * 256; self.bytes = o + n; return o

    def mat(self, role, off, q, k, nrows, estride=0):
        self.lines.append(f"M {role} {off} {q} {k} {nrows} {estride}")
        return dict(off=off, q=q, k=k, nrows=nrows)

    def rows(self, names, role=None):
        ts = [self.m.t[n] for n in names]
        q, k = ts[0][1], ts[0][0][0]
        if any(t[1] != q or t[0][0] != k for t in ts): raise ValueError(f"cannot concatenate {names}")
        total = sum(self.m.nbytes(n) for n in names)
        off = self.place(total); o = off
        for n in names:
            self.lines.append(f"C {o} {n} 0 {self.m.nbytes(n)}"); o += self.m.nbytes(n)
        nrows = sum(t[0][1] if len(t[0]) > 1 else 1 for t in ts)
        return self.mat(role or names[0], off, q, k, nrows)

    def raw(self, name):
        return self.rows([name])["off"]

    def experts(self, names, role=None):
        ts = [self.m.t[n] for n in names]
        t0 = ts[0]
        if any(t != t0 for t in ts): raise ValueError(f"cannot interleave {names}")
        ne = t0[0][2]; eb = self.m.nbytes(names[0]) // ne
        off = self.place(eb * ne * len(ts))
        for e in range(ne):
            for j, n in enumerate(names): self.lines.append(f"C {off + (e * len(ts) + j) * eb} {n} {e * eb} {eb}")
        return self.mat(role or names[0], off, t0[1], t0[0][0], t0[0][1] * len(ts), eb * len(ts))

    def rows_q8(self, name, room):
        dims, q = self.m.t[name]
        if q != "Q4K" or len(dims) != 2: raise ValueError(f"{name}: 2-D Q4_K expected")
        k, n = dims
        rb = k // 32 * 34
        off = self.place(rb * max(room, n))
        self.lines.append(f"H {off} q4k_to_q8_0 {name} {rb * n}")
        return self.mat(name + "#q8", off, "Q8_0", k, n)

    def rows_bf16(self, names):
        ts = [self.m.t[n] for n in names]
        k = ts[0][0][0]
        if any(t[1] != "F32" or t[0][0] != k for t in ts): raise ValueError(f"{names}: F32 tensors of one row length expected")
        ln = sum(self.m.nbytes(n) // 2 for n in names)
        off = self.place(ln)
        self.lines.append(f"H {off} f32_to_bf16 {'+'.join(names)} {ln}")
        nrows = sum(t[0][1] if len(t[0]) > 1 else 1 for t in ts)
        return self.mat(names[0] + "#bf16", off, "BF16", k, nrows)

    def rows_swapped(self, name, half, room):
        dims, q = self.m.t[name]
        n = dims[1]; rb = self.m.nbytes(name) // n
        off = self.place(rb * max(room, n))
        self.lines.append(f"C {off} {name} {half * rb} {(n - half) * rb}")
        self.lines.append(f"C {off + (n - half) * rb} {name} 0 {half * rb}")
        return self.mat(name + "#swapped", off, q, dims[0], room)

    def mixer(self, norm, down, up):
        self.raw(norm)
        dm = self.rows([down])
        dims = self.m.t[down][0]
        row_bytes = self.m.nbytes(down) // dims[1]
        self.place((-(-dm["nrows"] // 128) * 128 - dm["nrows"]) * row_bytes)   # padding rows of the prefill GEMM (260 -> 384)
        self.rows([up])

    def mixer_q8(self, norm, down, up):
        self.raw(norm)
        nd = self.m.t[down][0][1]
        self.rows_q8(down, -(-nd // 128) * 128)
        self.rows_q8(up, 0)


def kvget(m, key, default=None):
    return m.kv.get("qwen4exp." + key, default)


def build(m, cfg):
    """list of Plan in the engine's block order for one loader configuration"""
    nl_all = kvget(m, "block_count"); nn = kvget(m, "nextn_predict_layers", 0); nl = nl_all - nn
    rec = kvget(m, "attention.recurrent_layers")
    if rec is None:
        iv = kvget(m, "full_attention_interval", 4); rec = [i < nl and (i + 1) % iv != 0 for i in range(nl_all)]
    rec = [bool(x) for x in rec]
    ple_layers = kvget(m, "ple.layers", []) or []
    ple_on = cfg["ple"] and PLE_TABLE in m.t and len(ple_layers) > 0
    ple_layer = ple_layers[0] if ple_layers else None
    rbf = cfg["router_bf16"]
    if rbf is None:
        rbf = m.router_bf16_auto()
        if rbf is None: rbf = True   # fixture: no tensor bytes; the Qwen4 GGUF has exact BF16 routers (q4model.rs OPT-14a)
    if cfg["mtp"] and nn != 1: raise ValueError("--mtp: the model has no MTP block")
    plans = []; mtp_plan = None
    for il in range(nl + int(cfg["mtp"])):
        n = lambda s: f"blk.{il}.{s}"
        pl = Plan(m, f"layer {il}")
        attn = not rec[il]
        q8 = il == nl and cfg["mtp_q8"]
        mix = pl.mixer_q8 if q8 else pl.mixer
        mix(n("hc_attn_norm.weight"), n("hc_attn_down_inject.weight"), n("hc_attn_up.weight"))
        mix(n("hc_ffn_norm.weight"), n("hc_ffn_down_inject.weight"), n("hc_ffn_up.weight"))
        if attn:
            q, kv = n("attn_q.weight"), [n("attn_k.weight"), n("attn_v.weight")]
            if m.t[q][1] == m.t[kv[0]][1]: pl.rows([q] + kv)
            else: pl.rows([q]); pl.rows(kv)      # Q has another type (Q6_K) than K and V (Q8_0)
            pl.raw(n("attn_q_norm.weight")); pl.raw(n("attn_k_norm.weight"))
            pl.rows([n("attn_output.weight")])
            if cfg["qsa"]:
                pl.rows([n("indexer.k_proj.weight"), n("indexer.q_proj.weight")])
                pl.raw(n("indexer.k_norm.weight")); pl.raw(n("indexer.q_norm.weight"))
        else:
            pl.rows([n("attn_qkv_gate.weight")])
            pl.rows([n("ssm_beta_alpha.weight")])
            if cfg["ub"]: pl.rows_swapped(n("ssm_beta_alpha.weight"), 32, 128)
            for s in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight"): pl.raw(n(s))
            pl.rows([n("ssm_out.weight")])
        if ple_on and il == ple_layer:
            pl.rows([n("ple_key.weight"), n("ple_value.weight")])
            for s in ("ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight"): pl.raw(n(s))
        router = [n("ffn_gate_inp.weight"), n("ffn_gate_inp_shexp.weight")]
        r = pl.rows_bf16(router) if rbf else pl.rows(router)
        pl.experts([n("ffn_gate_exps.weight"), n("ffn_up_exps.weight")])
        pl.experts([n("ffn_down_exps.weight")])
        pl.rows([n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")])
        pl.rows([n("ffn_down_shexp.weight")])
        if r["nrows"] != 257: raise ValueError(f"router + shared gate: {r['nrows']} rows")
        if il == nl:
            pl.label = f"mtp {il}"
            pl.rows([n("nextn.eh_proj.weight")]); pl.raw(n("nextn.enorm.weight")); pl.raw(n("nextn.hnorm.weight"))
            mix(n("nextn.hc_head_norm.weight"), n("nextn.hc_head_down.weight"), n("nextn.hc_head_up.weight"))
            mtp_plan = pl
        else:
            plans.append(pl)
    hp = Plan(m, "head")
    hp.mixer("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")
    hp.rows(["output.weight"])
    ep = Plan(m, "token_embd")
    ep.rows(["token_embd.weight"])
    plans += [hp, ep] + ([mtp_plan] if mtp_plan else [])
    return plans, rbf


def layout_lines(plans):
    out = []
    for i, p in enumerate(plans):
        out.append(f"B {i} {p.label.replace(' ', '_')} {p.bytes}")
        out += p.lines
    return out


def h16(lines):
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()[:16]


def report(m):
    res = {"schema": "xtx-weight-layout/1", "source": m.label, "tensor_table": m.table_hash(), "variants": {}}
    for name, cfg in VARIANTS.items():
        plans, rbf = build(m, cfg)
        v = {"hash": h16(layout_lines(plans)), "bytes": sum(p.bytes for p in plans), "blocks": len(plans), "router_bf16": rbf}
        if name == "main":
            v["block_hashes"] = [h16(layout_lines([p])) for p in plans]
        res["variants"][name] = v
    return res


def show(r):
    print(f"source {r['source']}; tensor table hash {r['tensor_table']}")
    for n, v in r["variants"].items():
        print(f"  {n:<11} {v['hash']}  {v['blocks']} blocks, {v['bytes']} bytes ({v['bytes'] >> 20} MiB), router {'BF16' if v['router_bf16'] else 'F32'}")


def compare(ref, new):
    bad = 0
    if ref["tensor_table"] != new["tensor_table"]:
        print(f"FAIL  tensor table hash {ref['tensor_table']} -> {new['tensor_table']} (other names, types or shapes: another GGUF?)"); bad = 1
    for n in sorted(set(ref["variants"]) | set(new["variants"])):
        a, b = ref["variants"].get(n), new["variants"].get(n)
        if not a or not b: print(f"WARN  variant {n}: only in {'the reference' if a else 'this run'}"); continue
        if a["hash"] == b["hash"]: print(f"ok    {n:<11} {b['hash']} ({b['bytes']} bytes)"); continue
        bad = 1
        print(f"FAIL  {n:<11} {a['hash']} -> {b['hash']}, bytes {a['bytes']} -> {b['bytes']}")
        if "block_hashes" in a and "block_hashes" in b:
            for i, (x, y) in enumerate(zip(a["block_hashes"], b["block_hashes"])):
                if x != y: print(f"        block {i} changed")
            if len(a["block_hashes"]) != len(b["block_hashes"]): print(f"        block count {len(a['block_hashes'])} -> {len(b['block_hashes'])}")
    print("WEIGHT LAYOUT " + ("FAIL: the loader would place the weights differently (use --dump on both sides and diff)" if bad else "IDENTICAL"))
    return bad


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("report", "check", "write-baseline", "cmp-dump"): print(__doc__, file=sys.stderr); return 2
    def opt(n, d):
        return a[a.index(n) + 1] if n in a else d
    ref = opt("--ref", "tools/ref/weight_layout.json")
    try:
        m = Model.from_gguf(opt("--model", "")) if "--model" in a else Model.from_fixture(opt("--fixture", "tests/ref/qwen4_model.json"))
        if a[0] == "cmp-dump":
            v = opt("--variant", "main")
            want = layout_lines(build(m, VARIANTS[v])[0])
            got = [ln.rstrip("\n") for ln in open(a[1]) if ln.strip() and not ln.startswith("#")]
            for i, (x, y) in enumerate(zip(want, got)):
                if x != y:
                    blk = next((w for w in reversed(want[:i + 1]) if w.startswith("B ")), "?")
                    print(f"FAIL  line {i + 1} (block '{blk}'): expected '{x}', dump has '{y}'"); return 1
            if len(want) != len(got): print(f"FAIL  {len(want)} expected lines, the dump has {len(got)}"); return 1
            print(f"WEIGHT LAYOUT DUMP IDENTICAL ({len(want)} lines, variant {v}, hash {h16(want)})"); return 0
        r = report(m)
        if a[0] == "report":
            show(r)
            if "--dump" in a:
                with open(opt("--dump", ""), "w") as f: f.write("\n".join(layout_lines(build(m, VARIANTS[opt("--variant", "main")])[0])) + "\n")
            return 0
        if a[0] == "write-baseline":
            with open(ref, "w") as f: json.dump(r, f, indent=1); f.write("\n")
            show(r); print(f"baseline written: {ref}"); return 0
        if not os.path.exists(ref): print(f"no reference {ref}: run write-baseline first", file=sys.stderr); return 2
        return compare(json.load(open(ref)), r)
    except (ValueError, OSError, KeyError, struct.error) as e:
        print(f"layout_hash: {type(e).__name__}: {e}", file=sys.stderr); return 2


if __name__ == "__main__":
    sys.exit(main())
