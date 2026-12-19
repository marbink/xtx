#!/usr/bin/env python3
"""Kernel resource report (refactor safety, docs/TESTING.md). No GPU, no ROCm tool: reads the code objects directly.

  kernel_resources.py report [--kernels DIR] [--out FILE.json] [--top N]   print (and write) the resources of every kernel
  kernel_resources.py check  [--kernels DIR] [--ref FILE.json] [--strict]   compare with the baseline
  kernel_resources.py write-baseline [--kernels DIR] [--ref FILE.json]     store the baseline (explicit only)
  kernel_resources.py compare A.json B.json [--strict]                     compare two reports (for example two build trees)
Defaults: --kernels kernels (each *.hsaco), --ref tools/ref/kernel_resources.json.

Input: each kernels/*.hsaco is a clang offload bundle; the gfx1100 entry is an AMDGPU ELF code object. The tool reads
the NT_AMDGPU_METADATA note (msgpack, code object v4 / v5) and the ELF symbol table. Per kernel function (key
"<file>:<kernel>"): vgpr_count, sgpr_count, agpr_count (if present), vgpr_spill_count, sgpr_spill_count,
group_segment (static LDS bytes; the dynamic LDS of a launch is in the launch trace), private_segment (scratch bytes
per lane), dynamic stack, wavefront_size, max_flat_workgroup_size, kernarg_size, code_size (bytes of the function symbol).

Occupancy (assumption for gfx1100, RDNA3 Navi 31, wave32; the rules of LLVM AMDGPUBaseInfo for targets with 1.5x VGPRs):
  - one SIMD has 1536 VGPRs per lane in wave32 (192 KiB register file / 128 bytes per wave32 VGPR)
  - VGPRs are allocated in granules of 24 (wave32); at most 16 waves per SIMD (gfx10.3 and later)
  - waves_per_simd = min(16, floor(1536 / roundup(max(vgpr_count, 1), 24)))   (wave64: 768 VGPRs, granule 12, same rule)
    examples: 24 -> 16 (limit), 96 -> 16, 97 -> 13 (120), 128 -> 10 (144), 168 -> 9, 256 -> 6
  - SGPRs do not limit the occupancy on gfx10 and later (each wave has its own fixed SGPR set).
  - LDS: 128 KiB per WGP (2 CUs, 4 SIMDs, WGP mode, the hipcc default), allocated in steps of 1024 bytes:
    groups = floor(131072 / roundup(group_segment, 1024)); waves_lds = groups * ceil(max_flat_workgroup_size / 32) / 4
  - occupancy = min(waves_vgpr, waves_lds) (waves per SIMD). This is the figure of the compiler: on 2026-12-19 it agreed
    with the "; Occupancy:" line of the hipcc assembly (tools/isa_dump.sh) for all 221 kernels of dequant.hip, paged.hip
    and q4.hip (with 256- or 512-byte LDS steps: 219 of 221). The compiler uses max_flat_workgroup_size, not the block size
    of the launch, and only the static LDS: a launch with dynamic LDS (see the launch trace) can have a lower occupancy.
Check verdicts (each changed kernel gets one line):
  FAIL  new scratch (private_segment 0 -> > 0) or more scratch; more VGPR or SGPR spills; occupancy lower (a VGPR increase
        that crosses a 24-register granule boundary, or more static LDS); a dynamic stack that was not there
  WARN  waves_vgpr lower with the same occupancy (the kernel is LDS-limited at its maximum block size); static LDS larger;
        VGPR count higher with the same occupancy (with --strict a failure); kernel removed; kernel added;
        max_flat_workgroup_size or wavefront size changed
  info  other changes (code size, SGPR count, kernarg size, lower resource use)
Exit: 0 pass (warnings allowed), 1 FAIL (with --strict: any change), 2 bad input. Standard library only.
"""
import glob
import json
import os
import struct
import sys

TOTAL_VGPR = {32: 1536, 64: 768}
GRANULE = {32: 24, 64: 12}
MAX_WAVES = 16
LDS_WGP = 131072
LDS_STEP = 1024


def waves_per_simd(vgpr, wave=32):
    g = GRANULE.get(wave, 24)
    r = -(-max(vgpr, 1) // g) * g
    return min(MAX_WAVES, max(1, TOTAL_VGPR.get(wave, 1536) // r))


def occupancy(vgpr, lds, max_wg, wave=32):
    w = waves_per_simd(vgpr, wave)
    if lds:
        groups = LDS_WGP // (-(-lds // LDS_STEP) * LDS_STEP)
        w = min(w, max(1, groups * -(-max(max_wg, 1) // wave) // 4))
    return w


# ------------------------------------------------------------------------------------------------ msgpack (subset)
def mp_unpack(b, i=0):
    t = b[i]; i += 1
    if t <= 0x7F: return t, i
    if t >= 0xE0: return t - 0x100, i
    if 0x80 <= t <= 0x8F: return mp_map(b, i, t & 0x0F)
    if 0x90 <= t <= 0x9F: return mp_arr(b, i, t & 0x0F)
    if 0xA0 <= t <= 0xBF: n = t & 0x1F; return b[i:i + n].decode(errors="replace"), i + n
    if t == 0xC0: return None, i
    if t == 0xC2: return False, i
    if t == 0xC3: return True, i
    fmt = {0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q", 0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q", 0xCA: ">f", 0xCB: ">d"}
    if t in fmt:
        s = struct.calcsize(fmt[t]); return struct.unpack_from(fmt[t], b, i)[0], i + s
    ln = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I", 0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}
    if t in ln:
        s = struct.calcsize(ln[t]); n = struct.unpack_from(ln[t], b, i)[0]; i += s
        v = b[i:i + n]; return (v.decode(errors="replace") if t >= 0xD9 else bytes(v)), i + n
    if t in (0xDC, 0xDD):
        s = 2 if t == 0xDC else 4; n = int.from_bytes(b[i:i + s], "big"); return mp_arr(b, i + s, n)
    if t in (0xDE, 0xDF):
        s = 2 if t == 0xDE else 4; n = int.from_bytes(b[i:i + s], "big"); return mp_map(b, i + s, n)
    raise ValueError(f"msgpack type 0x{t:02x} not supported")


def mp_arr(b, i, n):
    out = []
    for _ in range(n):
        v, i = mp_unpack(b, i); out.append(v)
    return out, i


def mp_map(b, i, n):
    out = {}
    for _ in range(n):
        k, i = mp_unpack(b, i); v, i = mp_unpack(b, i); out[k] = v
    return out, i


# ------------------------------------------------------------------------------------------------ bundle and ELF
def bundle_entries(data):
    if not data.startswith(b"__CLANG_OFFLOAD_BUNDLE__"):
        return [("raw", data)] if data[:4] == b"\x7fELF" else []
    n = struct.unpack_from("<Q", data, 24)[0]; i = 32; out = []
    for _ in range(n):
        off, size, idl = struct.unpack_from("<QQQ", data, i); i += 24
        tid = data[i:i + idl].decode(); i += idl
        out.append((tid, data[off:off + size]))
    return out


def elf_info(e):
    if e[:4] != b"\x7fELF" or e[4] != 2: raise ValueError("not an ELF64 code object")
    shoff = struct.unpack_from("<Q", e, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", e, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", e, shoff + k * shentsize) for k in range(shnum)]
    meta, syms = None, {}
    for s in secs:
        stype, off, size = s[1], s[4], s[5]
        if stype == 7:  # SHT_NOTE
            j = off
            while j < off + size:
                nsz, dsz, nt = struct.unpack_from("<III", e, j); j += 12
                name = e[j:j + nsz].rstrip(b"\0"); j += (nsz + 3) & ~3
                desc = e[j:j + dsz]; j += (dsz + 3) & ~3
                if name == b"AMDGPU" and nt == 32: meta = mp_unpack(desc)[0]
        if stype == 2:  # SHT_SYMTAB
            strtab = secs[s[6]]; soff = strtab[4]; ent = s[9] or 24
            for k in range(size // ent):
                nm, info, _oth, _shn, _val, sz = struct.unpack_from("<IBBHQQ", e, off + k * ent)
                if info & 0xF == 2:  # STT_FUNC
                    end = e.index(b"\0", soff + nm); syms[e[soff + nm:end].decode(errors="replace")] = sz
    return meta, syms


def scan(kdir):
    res = {}
    files = sorted(glob.glob(os.path.join(kdir, "*.hsaco")))
    if not files: raise ValueError(f"no *.hsaco in {kdir}")
    for f in files:
        base = os.path.basename(f)[:-6]
        ents = [x for x in bundle_entries(open(f, "rb").read()) if "gfx1100" in x[0] or x[0] == "raw"]
        if not ents: raise ValueError(f"{f}: no gfx1100 code object in the bundle")
        meta, syms = elf_info(ents[0][1])
        if not meta: raise ValueError(f"{f}: no AMDGPU metadata note")
        for k in meta.get("amdhsa.kernels", []):
            name = k.get(".name", "?")
            sym = k.get(".symbol", name + ".kd")
            wave = k.get(".wavefront_size", 32)
            r = {"vgpr": k.get(".vgpr_count", 0), "sgpr": k.get(".sgpr_count", 0),
                 "vgpr_spill": k.get(".vgpr_spill_count", 0), "sgpr_spill": k.get(".sgpr_spill_count", 0),
                 "lds": k.get(".group_segment_fixed_size", 0), "scratch": k.get(".private_segment_fixed_size", 0),
                 "dyn_stack": bool(k.get(".uses_dynamic_stack", False)), "wave": wave,
                 "max_wg": k.get(".max_flat_workgroup_size", 0), "kernarg": k.get(".kernarg_segment_size", 0),
                 "code": syms.get(sym[:-3] if sym.endswith(".kd") else sym, 0)}
            if ".agpr_count" in k: r["agpr"] = k[".agpr_count"]
            r["waves_vgpr"] = waves_per_simd(r["vgpr"], wave)
            r["occ"] = occupancy(r["vgpr"], r["lds"], r["max_wg"], wave)
            res[f"{base}:{name}"] = r
    return res


FIELDS = ["vgpr", "sgpr", "vgpr_spill", "sgpr_spill", "lds", "scratch", "dyn_stack", "wave", "max_wg", "kernarg", "code"]


def save(res, path):
    """one line per kernel (readable git diffs): [FIELDS...] (+ agpr if present); occupancy is derived on load"""
    with open(path, "w") as f:
        f.write('{"schema": "xtx-kernel-resources/1", "target": "gfx1100", "fields": ' + json.dumps(FIELDS) + ',\n "kernels": {\n')
        items = sorted(res.items())
        for i, (k, r) in enumerate(items):
            v = [int(r[x]) for x in FIELDS] + ([r["agpr"]] if "agpr" in r else [])
            f.write(f"{json.dumps(k)}:{json.dumps(v, separators=(',', ':'))}" + (",\n" if i < len(items) - 1 else "\n"))
        f.write(" }}\n")


def load(path):
    j = json.load(open(path))
    ks = j.get("kernels", j)
    out = {}
    for k, v in ks.items():
        if isinstance(v, dict): r = dict(v)
        else:
            r = dict(zip(j.get("fields", FIELDS), v))
            if len(v) > len(FIELDS): r["agpr"] = v[len(FIELDS)]
        r["dyn_stack"] = bool(r.get("dyn_stack"))
        r["waves_vgpr"] = waves_per_simd(r["vgpr"], r["wave"])
        r["occ"] = occupancy(r["vgpr"], r["lds"], r["max_wg"], r["wave"])
        out[k] = r
    return out


def show(res, top):
    print(f"{len(res)} kernels. w_vgpr = waves/SIMD allowed by the VGPRs (gfx1100 wave32: 1536 VGPRs, granule 24, max 16);"
          " occ = min(w_vgpr, LDS limit at max_flat_workgroup_size), the compiler's occupancy")
    hdr = f"{'kernel':<56} {'vgpr':>4} {'sgpr':>4} {'w_vgpr':>6} {'occ':>3} {'lds':>6} {'scr':>4} {'spill':>5} {'maxwg':>5} {'karg':>4} {'code':>7}"
    print(hdr)
    rows = sorted(res.items(), key=lambda kv: (kv[1]["occ"], -kv[1]["vgpr"], kv[0]))
    for k, r in rows[:top] if top else rows:
        print(f"{k[:56]:<56} {r['vgpr']:>4} {r['sgpr']:>4} {r['waves_vgpr']:>6} {r['occ']:>3} {r['lds']:>6} {r['scratch']:>4} "
              f"{r['vgpr_spill'] + r['sgpr_spill']:>5} {r['max_wg']:>5} {r['kernarg']:>4} {r['code']:>7}")
    sc = [k for k, r in res.items() if r["scratch"] or r["vgpr_spill"] or r["sgpr_spill"] or r["dyn_stack"]]
    print(f"kernels with scratch, spills or a dynamic stack: {len(sc)}" + (": " + ", ".join(sc[:12]) + (" ..." if len(sc) > 12 else "") if sc else ""))
    hist = {}
    for r in res.values(): hist[r["occ"]] = hist.get(r["occ"], 0) + 1
    print("occupancy histogram (waves/SIMD: kernels): " + ", ".join(f"{w}: {n}" for w, n in sorted(hist.items())))


def compare(ref, new, strict):
    worst = 0
    lines = []
    for k in sorted(set(ref) | set(new)):
        a, b = ref.get(k), new.get(k)
        if a is None: lines.append(("WARN", k, f"kernel added (vgpr {b['vgpr']}, occupancy {b['occ']}, lds {b['lds']}, scratch {b['scratch']})")); continue
        if b is None: lines.append(("WARN", k, "kernel removed")); continue
        ch = {f: (a.get(f), b.get(f)) for f in set(a) | set(b) if a.get(f) != b.get(f)}
        if not ch: continue
        v, why = "info", []
        def up(lvl):
            nonlocal v
            order = {"info": 0, "WARN": 1, "FAIL": 2}
            if order[lvl] > order[v]: v = lvl
        if b["scratch"] > a["scratch"]: up("FAIL"); why.append(f"scratch {a['scratch']} -> {b['scratch']} B" + (" (NEW scratch)" if a["scratch"] == 0 else ""))
        if b["vgpr_spill"] > a["vgpr_spill"] or b["sgpr_spill"] > a["sgpr_spill"]:
            up("FAIL"); why.append(f"spills vgpr {a['vgpr_spill']} -> {b['vgpr_spill']}, sgpr {a['sgpr_spill']} -> {b['sgpr_spill']}")
        if b["dyn_stack"] and not a["dyn_stack"]: up("FAIL"); why.append("dynamic stack")
        if b["occ"] < a["occ"]: up("FAIL"); why.append(f"occupancy {a['occ']} -> {b['occ']} waves/SIMD (vgpr {a['vgpr']} -> {b['vgpr']}, lds {a['lds']} -> {b['lds']})")
        elif b["waves_vgpr"] < a["waves_vgpr"]: up("WARN"); why.append(f"waves_vgpr {a['waves_vgpr']} -> {b['waves_vgpr']} (vgpr {a['vgpr']} -> {b['vgpr']}; occupancy {b['occ']} unchanged: LDS-limited)")
        elif b["vgpr"] > a["vgpr"]: up("FAIL" if strict else "WARN"); why.append(f"vgpr {a['vgpr']} -> {b['vgpr']} (same occupancy {b['occ']})")
        if b["lds"] > a["lds"]: up("WARN"); why.append(f"static LDS {a['lds']} -> {b['lds']} B")
        if b["max_wg"] != a["max_wg"] or b["wave"] != a["wave"]: up("WARN"); why.append(f"max workgroup {a['max_wg']} -> {b['max_wg']}, wave {a['wave']} -> {b['wave']}")
        rest = [f for f in sorted(ch) if f not in ("scratch", "vgpr_spill", "sgpr_spill", "dyn_stack", "occ", "waves_vgpr", "vgpr", "lds", "max_wg", "wave")]
        if b["vgpr"] < a["vgpr"]: rest.insert(0, "vgpr")
        if b["lds"] < a["lds"]: rest.insert(0, "lds")
        if b["occ"] > a["occ"]: rest.insert(0, "occ")
        why += [f"{f} {ch[f][0]} -> {ch[f][1]}" for f in rest]
        if strict: up("FAIL")
        lines.append((v, k, "; ".join(why)))
    order = {"FAIL": 0, "WARN": 1, "info": 2}
    for v, k, w in sorted(lines, key=lambda x: (order[x[0]], x[1])):
        print(f"{v:<5} {k}: {w}")
        worst = max(worst, 2 - order[v])
    n = {x: sum(1 for l in lines if l[0] == x) for x in ("FAIL", "WARN", "info")}
    print(f"{len(ref)} -> {len(new)} kernels, {len(lines)} changed: {n['FAIL']} FAIL, {n['WARN']} WARN, {n['info']} info")
    if worst == 2:
        print("KERNEL RESOURCES FAIL: a kernel has new scratch, more spills or a lower occupancy. Look at the kernel source and"
              " its specialisation (template constants, launch bounds). If the change is intended, measure it (tools/ab_compare.sh)"
              " and run write-baseline.")
    elif worst == 1:
        print("KERNEL RESOURCES PASS with warnings: examine the WARN lines (LDS, VGPR, added or removed kernels).")
    else:
        print("KERNEL RESOURCES PASS" + (": no change" if not lines else ": only info changes"))
    return 1 if worst == 2 else 0


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("report", "check", "write-baseline", "compare"): print(__doc__, file=sys.stderr); return 2
    def opt(n, d):
        return a[a.index(n) + 1] if n in a else d
    kdir, ref, strict = opt("--kernels", "kernels"), opt("--ref", "tools/ref/kernel_resources.json"), "--strict" in a
    try:
        if a[0] == "compare":
            return compare(load(a[1]), load(a[2]), strict)
        res = scan(kdir)
        if a[0] == "report":
            show(res, int(opt("--top", "0")))
            if "--out" in a: save(res, opt("--out", ""))
            return 0
        if a[0] == "write-baseline":
            save(res, ref)
            print(f"baseline written: {ref} ({len(res)} kernels)"); return 0
        if not os.path.exists(ref): print(f"no baseline {ref}: run write-baseline first", file=sys.stderr); return 2
        return compare(load(ref), res, strict)
    except (ValueError, OSError, struct.error, KeyError) as e:
        print(f"kernel_resources: {e}", file=sys.stderr); return 2


if __name__ == "__main__":
    sys.exit(main())
