#!/usr/bin/env python3
"""M0 zero-regression & concurrent parity gate evaluator for xtx.

Compares a candidate benchmark directory against a golden baseline directory
across four hard PASS/FAIL gates (exit 0 = PASS, exit 1 = FAIL):
  Gate 1: Exact single-user output identity (0 tolerance)
  Gate 2: Concurrent stream parity vs single-user golden references (0 tolerance)
  Gate 3: Single-user performance non-regression (PP, Plain TG, MTP2, Multi-turn, Live)
  Gate 4: VRAM budget & post-run slot/page/error leak checks
"""
import argparse
import json
import os
import statistics
import sys


def load_json(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def pct_delta(base: float, cand: float) -> float:
    return 100.0 * (cand - base) / base


def short_mean(tg_short: dict, field: str) -> float:
    vals = []
    for k in ("prose", "code", "reason", "json"):
        r = tg_short.get(k) or {}
        v = get_ms_per_round(r) if field == "mtp2_ms_per_round" else float(r.get(field) or 0)
        if v > 0:
            vals.append(v)
    return statistics.mean(vals) if vals else 0.0


def get_ms_per_round(r: dict) -> float:
    v = float(r.get("mtp2_ms_per_round") or 0)
    if v > 0:
        return v
    tps = float(r.get("mtp2_tps") or 0)
    tpr = float(r.get("mtp2_tpr") or 0)
    return (1000.0 * tpr / tps) if (tps > 0 and tpr > 0) else 0.0


def multiturn_mean_ttft(mt: dict) -> float:
    turns = mt.get("turns") or []
    vals = [float(t["ttft_ms"]) for t in turns if "ttft_ms" in t]
    return statistics.mean(vals) if vals else 0.0


def get_summary_vram_peak(s: dict) -> float:
    v = float(s.get("vram_peak_mb") or 0)
    if v > 0:
        return v
    mt = s.get("multiturn") or {}
    mem = mt.get("stats_memory") or {}
    return float(mem.get("xtx_vram_peak_mb") or 0)


def main():
    ap = argparse.ArgumentParser(description="Evaluate zero-regression & concurrency gates")
    ap.add_argument("baseline_dir", help="Baseline directory (out/bench/<base>)")
    ap.add_argument("candidate_dir", help="Candidate directory (out/bench/<cand>)")
    ap.add_argument("--out", help="Optional Markdown gate report output path")
    ap.add_argument("--json-out", help="Optional JSON gate report output path")
    ap.add_argument("--live-only", action="store_true", help="Skip summary.json / decode-bench checks")
    ap.add_argument("--pp-tol", type=float, default=1.5, help="Max allowed Warm PP drop %% (default 1.5)")
    ap.add_argument("--tg-tol", type=float, default=1.5, help="Max allowed Plain TG drop / MTP round ms increase %% (default 1.5)")
    ap.add_argument("--mtp-tol", type=float, default=2.0, help="Max allowed MTP/live TG drop %% (default 2.0)")
    ap.add_argument("--ttft-tol", type=float, default=5.0, help="Max allowed TTFT increase %% (default 5.0)")
    ap.add_argument("--vram-budget", type=float, default=23500.0, help="Max allowed xtx VRAM peak MB (default 23500)")
    args = ap.parse_args()

    base_sum = None if args.live_only else load_json(os.path.join(args.baseline_dir, "summary.json"))
    cand_sum = None if args.live_only else load_json(os.path.join(args.candidate_dir, "summary.json"))
    base_conc = load_json(os.path.join(args.baseline_dir, "concurrent.json"))
    cand_conc = load_json(os.path.join(args.candidate_dir, "concurrent.json"))

    failures: list[dict] = []
    checks: list[dict] = []
    perf_rows: list[dict] = []

    def add_check(gate: str, name: str, ok: bool, detail: str):
        checks.append({"gate": gate, "name": name, "ok": ok, "detail": detail})
        if not ok:
            failures.append({"gate": gate, "name": name, "detail": detail})

    # ---- Gate 1: Exact Single-User Output Identity ----
    if not args.live_only:
        if base_sum is None or cand_sum is None:
            add_check("Gate 1", "summary.json present", False, f"Missing summary.json (base={base_sum is not None}, cand={cand_sum is not None})")
        else:
            bt_s, ct_s = base_sum.get("tg_short") or {}, cand_sum.get("tg_short") or {}
            for k in ("prose", "code", "reason", "json"):
                cr = ct_s.get(k) or {}
                br = bt_s.get(k) or {}
                ident_ok = bool(cr.get("identical", False))
                add_check("Gate 1", f"tg_short.{k}.identical", ident_ok, f"identical={cr.get('identical')}")
                bp, cp = br.get("generated_prefix", ""), cr.get("generated_prefix", "")
                if bp and cp:
                    add_check("Gate 1", f"tg_short.{k}.generated_prefix", bp == cp, f"base={bp} cand={cp}")

            bt_l, ct_l = base_sum.get("tg_long") or {}, cand_sum.get("tg_long") or {}
            for d in ("32768", "98304"):
                cr = ct_l.get(d) or {}
                br = bt_l.get(d) or {}
                ident_ok = bool(cr.get("identical", False))
                add_check("Gate 1", f"tg_long.{d}.identical", ident_ok, f"identical={cr.get('identical')}")
                bp, cp = br.get("generated_prefix", ""), cr.get("generated_prefix", "")
                if bp and cp:
                    add_check("Gate 1", f"tg_long.{d}.generated_prefix", bp == cp, f"base={bp} cand={cp}")

            b_turns = (base_sum.get("multiturn") or {}).get("turns") or []
            c_turns = (cand_sum.get("multiturn") or {}).get("turns") or []
            if len(b_turns) != len(c_turns) or not c_turns:
                add_check("Gate 1", "multiturn.turns.count", False, f"base={len(b_turns)} cand={len(c_turns)}")
            else:
                for i, (bt, ct) in enumerate(zip(b_turns, c_turns), 1):
                    b_sha, c_sha = bt.get("sha256", ""), ct.get("sha256", "")
                    add_check("Gate 1", f"multiturn.turn_{i}.sha256", bool(b_sha and b_sha == c_sha), f"base={b_sha} cand={c_sha}")

    if args.live_only and (base_conc is None or cand_conc is None):
        add_check("Gate 1", "concurrent.json present", False, f"Missing concurrent.json in --live-only mode (base={base_conc is not None}, cand={cand_conc is not None})")

    if base_conc is not None and cand_conc is not None:
        bsu = base_conc.get("single_user") or {}
        csu = cand_conc.get("single_user") or {}
        if not bsu or not csu:
            add_check("Gate 1", "concurrent.single_user.nonempty", False, f"base={len(bsu)} cand={len(csu)}")
        else:
            for pid, br in bsu.items():
                cr = csu.get(pid)
                if cr is None:
                    add_check("Gate 1", f"single_user.{pid}.present", False, "Missing in candidate concurrent.json")
                    continue
                ok_http = cr.get("http_status") == 200 and cr.get("error") is None and bool(cr.get("valid_tool_json", True))
                if pid == "s1_tools" and int(br.get("tool_count", 0)) > 0 and int(cr.get("tool_count", 0)) == 0:
                    ok_http = False
                add_check("Gate 1", f"single_user.{pid}.status", ok_http, f"http={cr.get('http_status')} valid_tool_json={cr.get('valid_tool_json')} tools={cr.get('tool_count')}")
                b_sha, c_sha = br.get("sha256_all", ""), cr.get("sha256_all", "")
                add_check("Gate 1", f"single_user.{pid}.sha256_all", bool(b_sha and b_sha == c_sha), f"base={b_sha[:12]} cand={c_sha[:12]}")

    # ---- Gate 2: Concurrent Stream Parity ----
    if cand_conc is not None:
        conc = cand_conc.get("concurrent") or {}
        for sc_name, sc in conc.items():
            ok_sc = bool(sc.get("parity_ok", False))
            streams = sc.get("streams") or []
            for idx, st in enumerate(streams):
                if st.get("cancelled"):
                    continue
                if st.get("http_status") != 200 or not st.get("valid_tool_json", True) or st.get("matched_ref") is False:
                    ok_sc = False
            detail = f"parity_ok={sc.get('parity_ok')} mismatches={len(sc.get('mismatches') or [])}"
            if sc.get("mismatches"):
                detail += f" first={json.dumps(sc['mismatches'][0], ensure_ascii=False)[:180]}"
            add_check("Gate 2", f"concurrent.{sc_name}.parity", ok_sc, detail)

    # ---- Gate 3: Single-User Performance Non-Regression ----
    def check_perf(metric: str, b_val: float, c_val: float, limit: float, higher_is_better: bool):
        if b_val <= 0 or c_val <= 0:
            add_check("Gate 3", metric, False, f"Invalid measurement base={b_val} cand={c_val}")
            return
        d = pct_delta(b_val, c_val)
        ok = (d >= -limit) if higher_is_better else (d <= limit)
        rule = f">= -{limit:.1f}%" if higher_is_better else f"<= +{limit:.1f}%"
        perf_rows.append({"metric": metric, "base": b_val, "cand": c_val, "delta_pct": d, "rule": rule, "ok": ok})
        add_check("Gate 3", metric, ok, f"base={b_val:.2f} cand={c_val:.2f} delta={d:+.2f}% (rule {rule})")

    if base_sum is not None and cand_sum is not None:
        bp, cp = base_sum.get("prefill") or {}, cand_sum.get("prefill") or {}
        for d in ("4096", "32768", "98304"):
            bv = float((bp.get(d) or {}).get("warm_median_tps") or 0)
            cv = float((cp.get(d) or {}).get("warm_median_tps") or 0)
            check_perf(f"Warm PP {int(d)//1024}k (tok/s)", bv, cv, args.pp_tol, True)

        bt_s, ct_s = base_sum.get("tg_short") or {}, cand_sum.get("tg_short") or {}
        check_perf("Plain TG short mean (tok/s)", short_mean(bt_s, "plain_tps"), short_mean(ct_s, "plain_tps"), args.tg_tol, True)
        check_perf("MTP2 ms/round short mean", short_mean(bt_s, "mtp2_ms_per_round"), short_mean(ct_s, "mtp2_ms_per_round"), args.tg_tol, False)
        check_perf("MTP2 TG short mean (tok/s)", short_mean(bt_s, "mtp2_tps"), short_mean(ct_s, "mtp2_tps"), args.mtp_tol, True)

        bt_l, ct_l = base_sum.get("tg_long") or {}, cand_sum.get("tg_long") or {}
        for d in ("32768", "98304"):
            br, cr = bt_l.get(d) or {}, ct_l.get(d) or {}
            lbl = f"{int(d)//1024}k"
            check_perf(f"Plain TG {lbl} (tok/s)", float(br.get("plain_tps") or 0), float(cr.get("plain_tps") or 0), args.tg_tol, True)
            check_perf(f"MTP2 ms/round {lbl}", get_ms_per_round(br), get_ms_per_round(cr), args.tg_tol, False)
            check_perf(f"MTP2 TG {lbl} (tok/s)", float(br.get("mtp2_tps") or 0), float(cr.get("mtp2_tps") or 0), args.mtp_tol, True)

        bmt, cmt = base_sum.get("multiturn") or {}, cand_sum.get("multiturn") or {}
        check_perf("Multi-turn agg TG (tok/s)", float(bmt.get("agg_tg_tps") or 0), float(cmt.get("agg_tg_tps") or 0), args.mtp_tol, True)
        check_perf("Multi-turn mean TTFT (ms)", multiturn_mean_ttft(bmt), multiturn_mean_ttft(cmt), args.ttft_tol, False)

    if base_conc is not None and cand_conc is not None:
        bss = base_conc.get("single_user_summary") or {}
        css = cand_conc.get("single_user_summary") or {}
        check_perf("Live single_user mean TG (tok/s)", float(bss.get("mean_tg_tps") or 0), float(css.get("mean_tg_tps") or 0), args.mtp_tol, True)
        check_perf("Live single_user mean TTFT (ms)", float(bss.get("mean_ttft_ms") or 0), float(css.get("mean_ttft_ms") or 0), args.ttft_tol, False)

    # ---- Gate 4: VRAM Budget & Resource Leaks ----
    if cand_sum is not None:
        v_sum = get_summary_vram_peak(cand_sum)
        if v_sum > 0:
            add_check("Gate 4", "summary.xtx_vram_peak_mb", v_sum <= args.vram_budget, f"{v_sum:.1f} MB <= {args.vram_budget:.1f} MB")

    if cand_conc is not None:
        pc = cand_conc.get("post_check") or {}
        mem = pc.get("memory") or {}
        v_conc = float(mem.get("xtx_vram_peak_mb") or 0)
        if v_conc > 0:
            add_check("Gate 4", "concurrent.xtx_vram_peak_mb", v_conc <= args.vram_budget, f"{v_conc:.1f} MB <= {args.vram_budget:.1f} MB")
        elif cand_sum is None or get_summary_vram_peak(cand_sum) <= 0:
            add_check("Gate 4", "xtx_vram_peak_mb.present", False, "No VRAM peak reported in summary.json or concurrent.json")

        srv = pc.get("server") or {}
        add_check("Gate 4", "post_check.server.idle", not bool(srv.get("busy", False)) and int(srv.get("queued", 0) or 0) == 0, f"busy={srv.get('busy')} queued={srv.get('queued')}")
        eng_err = int(pc.get("engine_errors", 0) or 0)
        tot_err = int(pc.get("total_errors", 0) or 0)
        add_check("Gate 4", "post_check.errors_zero", eng_err == 0 and tot_err == 0, f"engine_errors={eng_err} total_errors={tot_err}")
        kv_pool = pc.get("kv_pool")
        if isinstance(kv_pool, dict) and "active_pages" in kv_pool:
            act = int(kv_pool.get("active_pages", 0) or 0)
            add_check("Gate 4", "post_check.kv_pool.active_pages", act == 0, f"active_pages={act}")

    passed = len(failures) == 0

    # ---- Concurrency informational table ----
    conc_rows: list[dict] = []
    b_conc_map = (base_conc or {}).get("concurrent") or {}
    c_conc_map = (cand_conc or {}).get("concurrent") or {}
    all_sc = list(dict.fromkeys(list(b_conc_map.keys()) + list(c_conc_map.keys())))
    for sc_name in all_sc:
        bc = b_conc_map.get(sc_name) or {}
        cc = c_conc_map.get(sc_name) or {}
        b_agg = float(bc.get("agg_wall_tg_tps") or 0)
        c_agg = float(cc.get("agg_wall_tg_tps") or 0)
        b_per = float((bc.get("per_stream_tg_tps") or {}).get("mean") or 0)
        c_per = float((cc.get("per_stream_tg_tps") or {}).get("mean") or 0)
        c_ttft_max = float((cc.get("per_stream_ttft_ms") or {}).get("max") or 0)
        c_itl_max = float((cc.get("per_stream_itl_p95_ms") or {}).get("max") or 0)
        conc_rows.append({
            "scenario": sc_name,
            "base_agg_tg": b_agg,
            "cand_agg_tg": c_agg,
            "agg_delta_pct": pct_delta(b_agg, c_agg) if (b_agg > 0 and c_agg > 0) else None,
            "base_per_tg": b_per,
            "cand_per_tg": c_per,
            "cand_ttft_max_ms": c_ttft_max,
            "cand_itl_p95_max_ms": c_itl_max,
            "parity_ok": cc.get("parity_ok") if cc else None,
        })

    # ---- Markdown report ----
    verdict = "PASS" if passed else "FAIL"
    lines = [
        f"# Regression & Concurrency Gate Report: **{verdict}**",
        f"- Baseline: `{args.baseline_dir}`",
        f"- Candidate: `{args.candidate_dir}`",
        f"- Thresholds: PP `-{args.pp_tol}%`, Plain TG/MTP ms/round `+-{args.tg_tol}%`, MTP/Live TG `-{args.mtp_tol}%`, TTFT `+{args.ttft_tol}%`, VRAM `<= {args.vram_budget:.0f} MB`",
        f"- Checks: **{len(checks) - len(failures)}/{len(checks)} passed**, **{len(failures)} failed**",
        "",
    ]
    if failures:
        lines += ["## Failed Checks", "| Gate | Check | Detail |", "| --- | --- | --- |"]
        for f in failures:
            lines.append(f"| {f['gate']} | `{f['name']}` | {f['detail']} |")
        lines.append("")

    if perf_rows:
        lines += [
            "## Single-User Performance (Gate 3)",
            "| Metric | Baseline | Candidate | Delta | Rule | Status |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
        for r in perf_rows:
            st = "PASS" if r["ok"] else "**FAIL**"
            lines.append(f"| {r['metric']} | {r['base']:.2f} | {r['cand']:.2f} | {r['delta_pct']:+.2f}% | `{r['rule']}` | {st} |")
        lines.append("")

    if conc_rows:
        lines += [
            "## Concurrent Scenarios (Informational Throughput + Gate 2 Parity)",
            "| Scenario | Base Agg TG | Cand Agg TG | Agg Delta | Cand Mean Stream TG | Cand Max TTFT | Cand Max ITL p95 | Parity |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in conc_rows:
            d_str = f"{r['agg_delta_pct']:+.2f}%" if r["agg_delta_pct"] is not None else "n/a"
            p_str = "PASS" if r["parity_ok"] is True else ("**FAIL**" if r["parity_ok"] is False else "n/a")
            lines.append(
                f"| `{r['scenario']}` | {r['base_agg_tg']:.1f} | {r['cand_agg_tg']:.1f} | {d_str} | "
                f"{r['cand_per_tg']:.1f} | {r['cand_ttft_max_ms']:.1f} ms | {r['cand_itl_p95_max_ms']:.2f} ms | {p_str} |"
            )
        lines.append("")

    md = "\n".join(lines)
    print(md)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(md)

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({
                "passed": passed,
                "verdict": verdict,
                "baseline_dir": args.baseline_dir,
                "candidate_dir": args.candidate_dir,
                "failures": failures,
                "checks": checks,
                "perf_rows": perf_rows,
                "concurrent_rows": conc_rows,
            }, fh, indent=2)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
