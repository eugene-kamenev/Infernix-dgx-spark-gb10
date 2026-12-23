#!/usr/bin/env python3
"""Qwen4 configuration workflow: throughput, numerical quality, load time and gates.

The manifest names complete engine routes (artifact, drafter, KV, chunk, fast paths, env).
The workflow never edits a preset or an artifact. It runs the public Engine benchmark and the
numerical-quality tools, records every command and environment, and writes a summary with the
best prefill and decode route per workload among the configurations that have quality evidence.

Examples:
  python3 bench/qwen4/workflow.py run   --tier screen --case global_agentic --out /tmp/qwen4
  python3 bench/qwen4/workflow.py quality --tier screen --case global_agentic --out /tmp/qwen4
  python3 bench/qwen4/workflow.py load  --case global_agentic --out /tmp/qwen4
  python3 bench/qwen4/workflow.py gate  --level quick --out /tmp/qwen4
  python3 bench/qwen4/workflow.py report --out /tmp/qwen4

See bench/qwen4/README.md for the workload definitions, tiers and promotion rules.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "bench/qwen4/cases.json"
OUT_ROOT = REPO_ROOT / "profiles/bench/qwen4"


# ------------------------------------------------------------------------------------- manifests


def resolve_path(value: str | os.PathLike[str] | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if data.get("schema") != 1:
        raise SystemExit(f"{path}: unsupported manifest schema {data.get('schema')!r}")
    names: set[str] = set()
    for case in data.get("cases", []):
        name = case.get("name")
        if not isinstance(name, str) or not name:
            raise SystemExit(f"{path}: every case needs a non-empty name")
        if name in names:
            raise SystemExit(f"{path}: duplicate case name {name!r}")
        names.add(name)
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key == "env" and isinstance(value, dict):
            out["env"] = {**out.get("env", {}), **value}
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def select_cases(args: argparse.Namespace, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    defaults = manifest.get("defaults", {})
    all_names = {case["name"] for case in manifest.get("cases", [])}
    unknown = set(args.case or []) - all_names
    if unknown:
        raise SystemExit(f"unknown case(s): {', '.join(sorted(unknown))}")
    selected: list[dict[str, Any]] = []
    for raw in manifest.get("cases", []):
        if args.case and raw["name"] not in args.case:
            continue
        if args.group and raw.get("group") not in args.group:
            continue
        case = deep_merge(defaults, raw)
        case["name"] = raw["name"]
        case.setdefault("group", raw.get("group", "default"))
        selected.append(case)
    if not selected:
        raise SystemExit("no cases selected (check --case/--group)")
    return selected


def default_out(kind: str, tier: str | None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = f"{kind}-{tier}" if tier else kind
    return OUT_ROOT / f"{label}-{stamp}"


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=False) + "\n")
    tmp.replace(path)


def record_config(out: Path, snapshot: dict[str, Any]) -> None:
    """Keep the run directory's case metadata across run/quality/load commands."""
    path = out / "run_config.json"
    if path.exists():
        try:
            existing = read_json(path)
        except Exception:
            existing = {}
        if existing:
            cases = {case["name"]: case for case in existing.get("cases", []) if "name" in case}
            for case in snapshot.get("cases", []):
                cases[case["name"]] = case
            merged = {**existing, **snapshot, "cases": list(cases.values())}
            for key in ("quality_tier", "tier", "manifest", "manifest_path"):
                if key not in snapshot and key in existing:
                    merged[key] = existing[key]
            snapshot = merged
    write_json(path, snapshot)


def git_state() -> dict[str, Any]:
    def run(*argv: str) -> str:
        try:
            return subprocess.check_output(argv, cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    status = run("git", "status", "--porcelain")
    return {"head": run("git", "rev-parse", "HEAD"), "dirty": bool(status), "status": status}


def clean_env(case_env: dict[str, Any]) -> dict[str, str]:
    """Do not inherit stale INFERNIX_* switches from the caller's shell."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("INFERNIX_")}
    env.update({str(key): str(value) for key, value in (case_env or {}).items()})
    return env


def run_command(
    cmd: list[str],
    env: dict[str, str],
    log_path: Path,
    dry_run: bool,
    cwd: Path = REPO_ROOT,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        print(f"[dry-run] {shlex.join(cmd)}")
        return 0
    with log_path.open("w") as log:
        log.write(f"# cwd: {cwd}\n# command: {shlex.join(cmd)}\n# env: {json.dumps(sorted(env.items()))}\n")
        log.flush()
        return subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode


def tool(build_dir: Path, relative: str) -> Path:
    path = (build_dir / relative).resolve()
    return path


# ------------------------------------------------------------------------------------- workloads


def tier_workload(tier: str, concurrency: int) -> dict[str, Any]:
    """The fixed phase workload for a tier and concurrency.

    max_prompt is the longest prompt the corpus must contain; max_context is the Engine capacity
    used for the comparison (the smallest capacity that holds the largest workload, not the
    deployment's full window). Deployment window sizing is exercised by the load/serve gates.
    """
    if tier == "smoke":
        return {
            "flags": ["-pg", "1024,32"],
            "max_context": 8192,
            "max_prompt": 1024,
            "repetitions": 1,
            "warmup": 0,
        }
    if tier == "screen":
        if concurrency == 1:
            return {
                "flags": ["-p", "8192,32768,65536", "-pg", "8192,128;32768,128;65536,128"],
                "max_context": 131072,
                "max_prompt": 65536,
                "repetitions": 2,
                "warmup": 1,
            }
        return {
            "flags": ["-p", "8192,32768", "-pg", "8192,128;32768,128"],
            "max_context": 65536,
            "max_prompt": 32768,
            "repetitions": 2,
            "warmup": 1,
        }
    if tier == "full":
        if concurrency == 1:
            return {
                "flags": [
                    "-p",
                    "8192,32768,65536,131072",
                    "-pg",
                    "8192,128;32768,128;65536,128;131072,64",
                ],
                "max_context": 262144,
                "max_prompt": 131072,
                "repetitions": 3,
                "warmup": 1,
            }
        return {
            "flags": ["-p", "8192,32768,65536", "-pg", "8192,128;32768,128;65536,64"],
            "max_context": 131072,
            "max_prompt": 65536,
            "repetitions": 3,
            "warmup": 1,
        }
    raise ValueError(tier)


def ensure_corpus(path: Path, minimum_tokens: int, out_dir: Path, dry_run: bool) -> Path:
    if not path.exists():
        raise SystemExit(f"missing benchmark corpus {path}")
    tokens = path.read_text().split()
    if len(tokens) >= minimum_tokens:
        return path
    derived = out_dir / "corpus" / f"{path.stem}_{minimum_tokens}.ids"
    if not dry_run:
        derived.parent.mkdir(parents=True, exist_ok=True)
        repeated = (tokens * ((minimum_tokens + len(tokens) - 1) // len(tokens)))[:minimum_tokens]
        derived.write_text(" ".join(repeated) + "\n")
        write_json(
            derived.with_name(derived.name + ".manifest.json"),
            {
                "source": str(path),
                "source_tokens": len(tokens),
                "tokens": minimum_tokens,
                "note": "The source fixture was repeated to fill the requested length for throughput measurement only.",
            },
        )
    return derived


# ------------------------------------------------------------------------------------- bench args


def bench_common_args(case: dict[str, Any], corpus: Path, build_dir: Path) -> list[str]:
    bench = tool(build_dir, "bench/infernix_bench")
    cmd = [str(bench), "--weights", str(resolve_path(case["artifact"])), "--corpus", str(corpus)]
    if case.get("ngram"):
        cmd += ["--ngram-volume", str(resolve_path(case["ngram"]))]
        if case.get("ngram_residency"):
            cmd += ["--ngram-residency", str(case["ngram_residency"])]
    cmd += ["--kv-dtype", str(case.get("kv", "bf16"))]
    if case.get("prefill_chunk") is not None:
        cmd += ["--prefill-chunk", str(case["prefill_chunk"])]
    spec = case.get("spec", "none")
    if spec not in (None, "none"):
        cmd += ["--spec", str(spec)]
        if case.get("draft_model"):
            cmd += ["--draft-model", str(resolve_path(case["draft_model"]))]
        if case.get("draft_tokens") is not None:
            cmd += ["--draft-tokens", str(case["draft_tokens"])]
        tree = case.get("draft_tree_nodes")
        if tree is not None and str(tree) != "0" and spec == "dflash2":
            cmd += ["--draft-tree-nodes", str(tree)]
        if case.get("lm_head_draft"):
            cmd += ["--lm-head-draft"]
    if case.get("ngram_draft_tokens", 0):
        cmd += [
            "--ngram-draft-tokens",
            str(case["ngram_draft_tokens"]),
            "--ngram-min-match",
            str(case.get("ngram_min_match", 12)),
        ]
    if case.get("reproducible"):
        cmd += ["--reproducible"]
    else:
        for name in case.get("fast_paths") or []:
            cmd += ["--fast-path", str(name)]
    if case.get("a8_activations"):
        cmd += ["--a8-activations"]
    if case.get("expert_a4_activations"):
        cmd += ["--expert-a4-activations"]
    temperature = case.get("temperature")
    if temperature is not None:
        cmd += ["--temperature", str(temperature)]
        if case.get("top_p") is not None:
            cmd += ["--top-p", str(case["top_p"])]
        if case.get("top_k") is not None:
            cmd += ["--top-k", str(case["top_k"])]
        if case.get("min_p") is not None:
            cmd += ["--min-p", str(case["min_p"])]
    if case.get("seed") is not None:
        cmd += ["--seed", str(case["seed"])]
    return cmd


def command_run(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    cases = select_cases(args, manifest)
    out = (args.out or default_out("run", args.tier)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_dir = args.build_dir.resolve()
    corpus = resolve_path(args.corpus) if args.corpus else resolve_path(manifest.get("corpus"))
    if corpus is None:
        raise SystemExit("no benchmark corpus")
    snapshot = {
        "schema": 1,
        "kind": "qwen4_workflow_run",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "build_dir": str(build_dir),
        "tier": args.tier,
        "corpus": str(corpus),
        "manifest_path": str(args.manifest.resolve()),
        "manifest": manifest,
        "cases": cases,
    }
    record_config(out, snapshot)
    failures: list[str] = []
    for case in cases:
        name = case["name"]
        concurrency = int(case.get("concurrency", 1) or 1)
        workload = tier_workload(args.tier, concurrency)
        max_context = min(int(case.get("max_context") or workload["max_context"]), workload["max_context"])
        if max_context < workload["max_prompt"]:
            raise SystemExit(
                f"{name}: max_context {max_context} is smaller than the {workload['max_prompt']}-token prompt"
            )
        corpus_path = ensure_corpus(corpus, workload["max_prompt"], out, args.dry_run)
        out_json = out / "perf" / f"{sanitize(name)}.json"
        if args.resume and out_json.exists():
            continue
        cmd = bench_common_args(case, corpus_path, build_dir)
        cmd += workload["flags"]
        cmd += ["--concurrency", str(concurrency), "--max-ctx", str(max_context)]
        cmd += [
            "-r",
            str(args.repetitions if args.repetitions is not None else workload["repetitions"]),
            "--warmup",
            str(args.warmup if args.warmup is not None else workload["warmup"]),
            "-o",
            "json",
            "--output-file",
            str(out_json),
        ]
        env = clean_env(case.get("env", {}))
        status_path = out / "perf" / f"{sanitize(name)}.status.json"
        rc = run_command(cmd, env, out / "perf" / f"{sanitize(name)}.log", args.dry_run)
        if args.dry_run:
            continue
        write_json(
            status_path,
            {
                "name": name,
                "command": cmd,
                "env": {key: value for key, value in sorted(env.items()) if key.startswith("INFERNIX_")},
                "returncode": rc,
                "output": str(out_json),
                "log": str(out / "perf" / f"{sanitize(name)}.log"),
            },
        )
        print(f"{name}: exit={rc} -> {out_json}")
        if rc != 0:
            failures.append(name)
    if failures:
        print(f"failed cases: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


# ------------------------------------------------------------------------------------- quality


def prefill_quality_profile(manifest: dict[str, Any], tier: str) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = manifest.get("quality", {}).get("prefill")
    if not isinstance(cfg, dict):
        raise SystemExit("manifest has no quality.prefill section")
    profile = cfg.get(tier)
    if not isinstance(profile, dict):
        raise SystemExit(f"manifest has no quality.prefill.{tier} profile")
    return cfg, profile


def decode_quality_profile(manifest: dict[str, Any], tier: str) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = manifest.get("quality", {}).get("decode")
    if not isinstance(cfg, dict):
        raise SystemExit("manifest has no quality.decode section")
    profile = cfg.get(tier)
    if not isinstance(profile, dict):
        raise SystemExit(f"manifest has no quality.decode.{tier} profile")
    return cfg, profile


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def build_decode_corpus(manifest: dict[str, Any], out: Path) -> Path:
    files = manifest.get("quality", {}).get("decode", {}).get("corpus_files") or []
    parts = []
    for item in files:
        path = resolve_path(item)
        if path is None or not path.exists():
            raise SystemExit(f"missing decode quality corpus file {item}")
        parts.append(path.read_text())
    if not parts:
        raise SystemExit("quality.decode.corpus_files is empty")
    path = out / "quality" / "decode_corpus.txt"
    write_text(path, "\n".join(parts))
    write_json(
        path.with_name(path.name + ".manifest.json"),
        {
            "files": [str(resolve_path(item)) for item in files],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    )
    return path


def quality_reference_env(case_env: dict[str, Any]) -> dict[str, str]:
    # Placement is not an approximation; every other INFERNIX_* switch is excluded from a
    # reference run so the reference route cannot inherit a candidate's fast-path choice.
    return clean_env({"INFERNIX_EXPERTS_ON_GPU": case_env.get("INFERNIX_EXPERTS_ON_GPU", "1")})


def perplexity_common(
    artifact: Path,
    corpus_manifest: Path,
    ngram: Path | None,
    profile: dict[str, Any],
    out_dir: Path,
) -> list[str]:
    cmd = [
        "--corpus",
        str(corpus_manifest),
        "--context",
        str(profile["context"]),
        "--stride",
        str(profile["stride"]),
    ]
    if profile.get("quick"):
        cmd += ["--quick"]
    if ngram is not None:
        cmd += ["--ngram-volume", str(ngram)]
    return cmd


def route_flags(case: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if case.get("reproducible"):
        flags += ["--reproducible"]
    else:
        for name in case.get("fast_paths") or []:
            # The screened LM head is a generation/decode route; causal scoring refuses it.
            if name == "screened-lm-head":
                continue
            flags += ["--fast-path", str(name)]
    if case.get("expert_a4_activations"):
        flags += ["--expert-a4-activations"]
    if case.get("a8_activations"):
        flags += ["--a8-activations"]
    return flags


def command_quality(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    cases = select_cases(args, manifest)
    out = (args.out or default_out("quality", args.tier)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_dir = args.build_dir.resolve()
    prefill_cfg, prefill_profile = prefill_quality_profile(manifest, args.tier)
    decode_cfg, decode_profile = decode_quality_profile(manifest, args.tier)
    corpus_manifest = resolve_path(prefill_cfg["corpus"])
    if corpus_manifest is None:
        raise SystemExit("quality.prefill.corpus is missing")
    quality_corpus = build_decode_corpus(manifest, out) if not args.prefill_only else None
    snapshot = {
        "schema": 1,
        "kind": "qwen4_workflow_quality",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "build_dir": str(build_dir),
        "quality_tier": args.tier,
        "manifest_path": str(args.manifest.resolve()),
        "manifest": manifest,
        "cases": cases,
    }
    record_config(out, snapshot)
    failures: list[str] = []
    generated: dict[str, tuple[dict[str, Any], Path]] = {}
    ref_cache: dict[str, tuple[Path, Path]] = {}

    for case in cases:
        name = case["name"]
        safe = sanitize(name)
        case_quality = case.get("quality") if isinstance(case.get("quality"), dict) else {}
        artifact = resolve_path(case["artifact"])
        ngram = resolve_path(case.get("ngram"))
        if artifact is None:
            raise SystemExit(f"{name}: missing artifact")
        env = clean_env(case.get("env", {}))
        prefill_summary = out / "quality" / "prefill" / f"{safe}.json"

        if not args.decode_only and case_quality.get("prefill", True) and not (
            args.resume and prefill_summary.exists()
        ):
            ref_mode = prefill_cfg.get("reference", "reproducible")
            if ref_mode not in ("reproducible", "lossless", "design"):
                raise SystemExit(f"unknown quality.prefill.reference {ref_mode!r}")
            key_data: dict[str, Any] = {
                "artifact": str(artifact),
                "ngram": str(ngram) if ngram else None,
                "corpus": str(corpus_manifest),
                "reference": ref_mode,
                "quick": bool(prefill_profile.get("quick")),
                "context": prefill_profile["context"],
                "stride": prefill_profile["stride"],
            }
            if ref_mode == "design":
                key_data.update(
                    {
                        "kv": case.get("kv"),
                        "expert_a4_activations": bool(case.get("expert_a4_activations")),
                    }
                )
            key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()[:16]
            if key not in ref_cache:
                ref_bin = out / "quality" / "prefill" / f"ref-{key}.bin"
                ref_dir = out / "quality" / "prefill" / f"ref-{key}"
                ref_cache[key] = (ref_bin, ref_dir)
            ref_bin, ref_dir = ref_cache[key]
            if not (ref_bin.exists() and (ref_dir / "report.json").exists()):
                ref_cmd = [
                    str(tool(build_dir, "apps/infernix-perplexity")),
                    str(artifact),
                ]
                ref_cmd += perplexity_common(artifact, corpus_manifest, ngram, prefill_profile, ref_dir)
                ref_cmd += ["--prefill-chunk", str(prefill_profile["context"])]
                if ref_mode == "reproducible":
                    ref_cmd += ["--kv-dtype", "bf16", "--reproducible"]
                elif ref_mode == "lossless":
                    ref_cmd += ["--kv-dtype", "bf16", "--lossless"]
                else:
                    ref_cmd += ["--kv-dtype", str(case.get("kv", "bf16")), "--reference"]
                ref_cmd += ["--save-top-tokens", str(ref_bin)]
                if ref_mode == "design" and case.get("expert_a4_activations"):
                    ref_cmd += ["--expert-a4-activations"]
                ref_cmd += ["--output", str(ref_dir)]
                ref_env = quality_reference_env(case.get("env", {}))
                rc = run_command(ref_cmd, ref_env, out / "quality" / "prefill" / f"ref-{key}.log", args.dry_run)
                if rc != 0:
                    failures.append(f"{name}:prefill-reference")
                    continue
            candidate_dir = out / "quality" / "prefill" / safe
            candidate_cmd = [
                str(tool(build_dir, "apps/infernix-perplexity")),
                str(artifact),
            ]
            candidate_cmd += perplexity_common(
                artifact, corpus_manifest, ngram, prefill_profile, candidate_dir
            )
            candidate_cmd += ["--prefill-chunk", str(case.get("prefill_chunk", 8192))]
            candidate_cmd += ["--kv-dtype", str(case.get("kv", "bf16"))]
            candidate_cmd += ["--kl-reference", str(ref_bin)]
            candidate_cmd += route_flags(case)
            candidate_cmd += ["--output", str(candidate_dir)]
            rc = run_command(
                candidate_cmd, env, out / "quality" / "prefill" / f"{safe}.log", args.dry_run
            )
            if rc != 0:
                failures.append(f"{name}:prefill")
                continue
            if not args.dry_run:
                report = read_json(candidate_dir / "report.json")
                kl = report.get("kl_divergence") or {}
                write_json(
                    out / "quality" / "prefill" / f"{safe}.json",
                    {
                        "name": name,
                        "reference": ref_mode,
                        "reference_file": str(ref_bin),
                        "report": str(candidate_dir / "report.json"),
                        "overall": report.get("overall"),
                        "kl": {
                            "mean_kl": kl.get("mean_kl"),
                            "top1_agreement": kl.get("top1_agreement"),
                            "mean_delta_nll": kl.get("mean_delta_nll"),
                            "positions": kl.get("positions"),
                        },
                        "execution": report.get("execution"),
                    },
                )

        if not args.prefill_only and case_quality.get("decode", True):
            assert quality_corpus is not None
            gen_path = out / "quality" / "decode" / "gen" / f"{safe}.txt"
            if args.resume and gen_path.exists():
                generated[name] = (case, gen_path)
                continue
            gen_path.parent.mkdir(parents=True, exist_ok=True)
            gen_cmd = [
                str(tool(build_dir, "bench/infernix_decode_quality_gen")),
                str(artifact),
                str(quality_corpus),
                str(gen_path),
                str(decode_profile["segments"]),
                str(decode_profile["prompt_tokens"]),
                str(decode_profile["new_tokens"]),
            ]
            spec = str(case.get("spec", "none"))
            if spec == "none":
                gen_cmd += ["plain"]
            elif spec == "dflash":
                gen_cmd += ["dflash"]
            elif spec == "mtp":
                gen_cmd += ["mtp"]
            # dflash2 is this tool's default backend (no mode word).
            if spec != "none" and case.get("draft_model"):
                gen_cmd += [f"draft-model={resolve_path(case['draft_model'])}"]
            if spec != "none" and case.get("draft_tokens") is not None:
                if str(case["draft_tokens"]) == "auto":
                    gen_cmd += ["auto"]
                else:
                    gen_cmd += [f"drafts={int(case['draft_tokens'])}"]
            tree = case.get("draft_tree_nodes")
            if spec == "dflash2" and tree is not None and str(tree) != "0":
                gen_cmd += [f"tree={tree}"]
            if spec != "none" and not case.get("lm_head_draft", False):
                gen_cmd += ["full-head"]
            if case.get("ngram_draft_tokens", 0):
                gen_cmd += [
                    f"ngram={int(case['ngram_draft_tokens'])}",
                    f"min-match={int(case.get('ngram_min_match', 12))}",
                ]
            gen_cmd += [f"kv={case.get('kv', 'bf16')}"]
            if case.get("a8_activations"):
                gen_cmd += ["a8"]
            if case.get("expert_a4_activations"):
                gen_cmd += ["expert-a4"]
            if case.get("prefill_chunk") is not None:
                gen_cmd += [f"chunk={int(case['prefill_chunk'])}"]
            if case.get("reproducible"):
                gen_cmd += ["reproducible"]
            else:
                for fast in case.get("fast_paths") or []:
                    gen_cmd += [f"path={fast}"]
            if ngram is not None:
                gen_cmd += [f"ngram-volume={ngram}"]
            rc = run_command(gen_cmd, env, out / "quality" / "decode" / f"{safe}.log", args.dry_run)
            if rc != 0:
                failures.append(f"{name}:decode-gen")
                continue
            if not args.dry_run and not gen_path.exists():
                failures.append(f"{name}:decode-gen-no-output")
                continue
            if not args.dry_run:
                generated[name] = (case, gen_path)

    if args.dry_run:
        return 0
    if not args.prefill_only and generated:
        judge_cmd = [
            str(tool(build_dir, "bench/infernix_decode_quality_judge")),
        ]
        # Group by artifact and n-gram volume because the judge's reference is one model load.
        groups: dict[tuple[str, str], list[str]] = {}
        for name, (case, gen_path) in generated.items():
            artifact = str(resolve_path(case["artifact"]))
            ngram = str(resolve_path(case.get("ngram"))) if case.get("ngram") else ""
            groups.setdefault((artifact, ngram), []).append(name)
        for (artifact, ngram), names in groups.items():
            key = hashlib.sha256((artifact + "\0" + ngram).encode()).hexdigest()[:16]
            report_path = out / "quality" / "decode" / f"judge-{key}.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(tool(build_dir, "bench/infernix_decode_quality_judge"))]
            decode_ref = decode_cfg.get("reference", "stored-activations")
            if decode_ref == "stored-activations":
                cmd += ["--stored-activations"]
            elif decode_ref != "lossless":
                raise SystemExit(f"unknown quality.decode.reference {decode_ref!r}")
            if ngram:
                cmd += ["--ngram-volume", ngram]
            cmd += ["--report", str(report_path), artifact, str(quality_corpus)]
            cmd += [str(generated[name][1]) for name in names]
            judge_env = clean_env(
                {
                    "INFERNIX_EXPERTS_ON_GPU": manifest.get("defaults", {})
                    .get("env", {})
                    .get("INFERNIX_EXPERTS_ON_GPU", "1")
                }
            )
            rc = run_command(
                cmd, judge_env, out / "quality" / "decode" / f"judge-{key}.log", args.dry_run
            )
            if rc != 0:
                failures.append(f"decode-judge:{key}")
                continue
            report = read_json(report_path)
            by_file = {str(Path(run["file"]).resolve()): run for run in report.get("runs", [])}
            for name in names:
                run = by_file.get(str(generated[name][1].resolve()))
                if run is None:
                    failures.append(f"{name}:decode-judge-missing")
                    continue
                tokens = sum(seg["tokens"] for seg in run.get("segments", []))
                agree = sum(seg["agree"] for seg in run.get("segments", []))
                logprob = sum(seg["logprob"] for seg in run.get("segments", []))
                regret = sum(seg["regret"] for seg in run.get("segments", []))
                n = max(tokens, 1)
                write_json(
                    out / "quality" / "decode" / f"{sanitize(name)}.json",
                    {
                        "name": name,
                        "generator": str(generated[name][1]),
                        "report": str(report_path),
                        "reference": report.get("reference"),
                        "tokens": tokens,
                        "agreement": agree / n,
                        "mean_logprob": logprob / n,
                        "mean_regret": regret / n,
                        "segments": run.get("segments", []),
                    },
                )
    if failures:
        print(f"quality failures: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


# ------------------------------------------------------------------------------------- load time


def cache_paths(case: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    for key in ("artifact", "ngram", "draft_model"):
        path = resolve_path(case.get(key))
        if path is not None:
            paths.append(path)
    return paths


def drop_file_cache(paths: Iterable[Path]) -> None:
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            # The measurement is still labelled cold at the OS level only where fadvise works;
            # an unsupported filesystem leaves the run warm and the log records no drop.
            pass


def load_sample_summary(report: dict[str, Any]) -> dict[str, Any]:
    load = report.get("load", {})
    memory = report.get("memory", {})
    return {
        "load_seconds": load.get("load_seconds"),
        "upload_seconds": load.get("upload_seconds"),
        "artifact_bytes_read": load.get("artifact_bytes_read"),
        "host_to_device_bytes": load.get("host_to_device_bytes"),
        "peak_staging_bytes": load.get("peak_staging_bytes"),
        "weights_capacity_bytes": memory.get("weights", {}).get("capacity_bytes"),
        "sequence_capacity_bytes": memory.get("sequence", {}).get("capacity_bytes"),
        "kv_payload_bytes": memory.get("kv_payload_bytes"),
    }


def median_field(samples: list[dict[str, Any]], field: str) -> float | None:
    values = [s[field] for s in samples if isinstance(s.get(field), (int, float))]
    return statistics.median(values) if values else None


def command_load(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    cases = select_cases(args, manifest)
    out = (args.out or default_out("load", None)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_dir = args.build_dir.resolve()
    corpus = resolve_path(args.corpus) if args.corpus else resolve_path(manifest.get("corpus"))
    if corpus is None:
        raise SystemExit("no benchmark corpus")
    record_config(
        out,
        {
            "schema": 1,
            "kind": "qwen4_workflow_load",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "git": git_state(),
            "build_dir": str(build_dir),
            "manifest_path": str(args.manifest.resolve()),
            "manifest": manifest,
            "cases": cases,
        },
    )
    results: dict[str, Any] = {}
    for case in cases:
        name = case["name"]
        safe = sanitize(name)
        samples: list[dict[str, Any]] = []
        phases = ["cold", "warm"] if args.cache == "both" else [args.cache]
        env = clean_env(case.get("env", {}))
        if args.cache == "warm" and not args.dry_run:
            # A warm-only run still needs one unrecorded load to populate the page cache.
            cmd = bench_common_args(case, corpus, build_dir)
            cmd += [
                "-p", "128", "-r", "1", "--warmup", "0", "--concurrency", "1",
                "--max-ctx", "8192", "-o", "json",
                "--output-file", str(out / "load" / f"{safe}_warm_prime.json"),
            ]
            run_command(cmd, env, out / "load" / f"{safe}_warm_prime.log", args.dry_run)
        for phase in phases:
            count = args.samples
            for index in range(count):
                out_json = out / "load" / f"{safe}_{phase}_{index}.json"
                cmd = bench_common_args(case, corpus, build_dir)
                cmd += [
                    "-p",
                    "128",
                    "-r",
                    "1",
                    "--warmup",
                    "0",
                    "--concurrency",
                    "1",
                    "--max-ctx",
                    "8192",
                    "-o",
                    "json",
                    "--output-file",
                    str(out_json),
                ]
                if phase == "cold":
                    drop_file_cache(cache_paths(case))
                rc = run_command(cmd, env, out / "load" / f"{safe}_{phase}_{index}.log", args.dry_run)
                if args.dry_run:
                    continue
                if rc != 0:
                    results[name] = {"name": name, "error": f"{phase} sample {index} exit {rc}"}
                    break
                sample = load_sample_summary(read_json(out_json))
                sample["cache"] = phase
                sample["sample"] = index
                samples.append(sample)
        if args.dry_run:
            continue
        summary = {
            "name": name,
            "cache": args.cache,
            "samples": samples,
            "cold": {
                "load_seconds_median": median_field([s for s in samples if s["cache"] == "cold"], "load_seconds"),
                "upload_seconds_median": median_field(
                    [s for s in samples if s["cache"] == "cold"], "upload_seconds"
                ),
            },
            "warm": {
                "load_seconds_median": median_field([s for s in samples if s["cache"] == "warm"], "load_seconds"),
                "upload_seconds_median": median_field(
                    [s for s in samples if s["cache"] == "warm"], "upload_seconds"
                ),
            },
        }
        if "error" in results.get(name, {}):
            summary["error"] = results[name]["error"]
        results[name] = summary
        write_json(out / "load" / f"{safe}.json", summary)
        print(f"{name}: {json.dumps(summary['cold'])} cold, {json.dumps(summary['warm'])} warm")
    return 0


# ------------------------------------------------------------------------------------- gates


def command_gate(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    out = (args.out or default_out("gate", args.level)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_dir = args.build_dir.resolve()
    gate = manifest.get("gate", {})
    gate_env = {
        "INFERNIX_QWEN4_ARTIFACT": str(resolve_path(gate.get("qwen4_artifact", manifest["defaults"]["artifact"]))),
        "INFERNIX_QWEN4_NGRAM": str(resolve_path(gate.get("qwen4_ngram", manifest["defaults"]["ngram"]))),
    }
    if gate.get("qwen4_dflash2"):
        gate_env["INFERNIX_QWEN4_DFLASH2"] = str(resolve_path(gate["qwen4_dflash2"]))
    env = clean_env(gate_env)
    jobs = args.jobs
    if args.level == "full":
        cmd = [
            "ctest",
            "--test-dir",
            str(build_dir),
            "--output-on-failure",
            "--parallel",
            str(jobs),
        ]
        if gate.get("full_exclude_regex"):
            cmd += ["-E", str(gate["full_exclude_regex"])]
    else:
        # The Qwen4 host/unit suite, the stack gate and the protocol/feature regressions. `_real`
        # tests are reserved for the full gate (they load the real artifact and hold the GPU).
        regex = (
            "^(infernix_qwen4_exp_|infernix_cuda_stack_check$|infernix_screened_head_test$|"
            "infernix_openai_schema_test$|infernix_openai_responses_test$|"
            "infernix_openai_responses_store_test$|infernix_anthropic_schema_test$|"
            "infernix_tool_loop_guard_test$|infernix_serve_options_test$|infernix_qsa_select_test$|"
            "infernix_qsa_index_test$)"
        )
        cmd = [
            "ctest",
            "--test-dir",
            str(build_dir),
            "--output-on-failure",
            "--parallel",
            str(jobs),
            "-R",
            regex,
            "-E",
            "_real",
        ]
    rc = run_command(cmd, env, out / "gate" / f"ctest-{args.level}.log", args.dry_run)
    write_json(
        out / "gate" / f"gate-{args.level}.json",
        {
            "level": args.level,
            "build_dir": str(build_dir),
            "command": cmd,
            "environment": {key: value for key, value in sorted(env.items()) if key.startswith("INFERNIX_")},
            "returncode": rc,
            "log": str(out / "gate" / f"ctest-{args.level}.log"),
        },
    )
    print(f"gate {args.level}: exit={rc}")
    return 0 if rc == 0 else 1


# ------------------------------------------------------------------------------------- report


def pick_test(tests: dict[str, Any], names: Iterable[str]) -> dict[str, Any] | None:
    for name in names:
        if name in tests:
            return tests[name]
    return None


def metric(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def command_report(args: argparse.Namespace) -> int:
    out = args.out.resolve()
    perf_dir = out / "perf"
    if not perf_dir.exists():
        raise SystemExit(f"no perf directory under {out}")
    config_path = out / "run_config.json"
    if config_path.exists():
        config = read_json(config_path)
        manifest = config.get("manifest", {})
        case_meta = {case["name"]: case for case in config.get("cases", [])}
    else:
        manifest = {}
        case_meta = {}

    cases: dict[str, Any] = {}
    for path in sorted(perf_dir.glob("*.json")):
        if path.name.endswith(".status.json"):
            continue
        name = path.name[:-5]
        try:
            data = read_json(path)
        except Exception as error:  # report an invalid file, do not hide it
            cases[name] = {"name": name, "error": f"invalid perf JSON: {error}"}
            continue
        tests: dict[str, Any] = {}
        for test in data.get("tests", []):
            spec = test.get("speculative") or {}
            tests[test.get("label", "?")] = {
                "prefill_tok_s_median": metric(test.get("prefill_tok_s_median")),
                "decode_output_tok_s_median": metric(test.get("decode_output_tok_s_median")),
                "decode_engine_tok_s_median": metric(test.get("decode_engine_tok_s_median")),
                "prefill_seconds_median": metric(test.get("prefill_seconds_median")),
                "decode_seconds_median": metric(test.get("decode_seconds_median")),
                "acceptance_rate": spec.get("acceptance_rate"),
                "acceptance_length": spec.get("acceptance_length"),
                "speculative": spec,
            }
        load = data.get("load", {})
        cases[name] = {
            "name": name,
            "group": case_meta.get(name, {}).get("group"),
            "tests": tests,
            "load": {
                "load_seconds": metric(load.get("load_seconds")),
                "upload_seconds": metric(load.get("upload_seconds")),
                "artifact_bytes_read": load.get("artifact_bytes_read"),
                "host_to_device_bytes": load.get("host_to_device_bytes"),
            },
            "memory": data.get("memory"),
            "config": data.get("config"),
            "artifact": data.get("artifact"),
        }

    # Attach one-file quality/load summaries.
    for directory, suffix in (("quality/prefill", "quality_prefill"), ("quality/decode", "quality_decode")):
        for path in sorted((out / directory).glob("*.json")):
            try:
                data = read_json(path)
            except Exception:
                continue
            if not isinstance(data.get("name"), str):
                continue  # judge/reference reports are not case summaries
            if suffix == "quality_prefill" and "kl" not in data:
                continue
            if suffix == "quality_decode" and "agreement" not in data:
                continue
            name = data.get("name") or path.stem
            cases.setdefault(name, {"name": name, "tests": {}})[suffix] = data
    for path in sorted((out / "load").glob("*.json")):
        try:
            data = read_json(path)
        except Exception:
            continue
        if "samples" not in data or "cache" not in data:
            continue  # per-sample files are evidence, not the per-case summary
        name = data.get("name") or path.stem
        cases.setdefault(name, {"name": name, "tests": {}})["load_probe"] = data

    gate = None
    for path in sorted((out / "gate").glob("gate-*.json")):
        try:
            gate = read_json(path)
        except Exception:
            continue
    gate_ok = None if gate is None else gate.get("returncode") == 0

    labels = sorted({label for case in cases.values() for label in case.get("tests", {})})
    leaders_all: dict[str, Any] = {}
    leaders_quality: dict[str, Any] = {}
    for label in labels:
        for kind, field in (("prefill", "prefill_tok_s_median"), ("decode", "decode_output_tok_s_median")):
            ranked = []
            for name, case in cases.items():
                test = case.get("tests", {}).get(label)
                if not test:
                    continue
                value = test.get(field)
                if value is None:
                    continue
                quality_complete = bool(case.get("quality_prefill") and case.get("quality_decode"))
                ranked.append(
                    {
                        "case": name,
                        "value": value,
                        "quality_complete": quality_complete,
                    }
                )
            ranked.sort(key=lambda item: (-item["value"], item["case"]))
            if ranked:
                leaders_all.setdefault(kind, {})[label] = ranked
                eligible = [
                    item
                    for item in ranked
                    if item["quality_complete"] and gate_ok is not False
                ]
                if eligible:
                    leaders_quality.setdefault(kind, {})[label] = eligible

    summary = {
        "schema": 1,
        "kind": "qwen4_workflow_summary",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run": str(out),
        "git": git_state(),
        "quality_tier": config.get("quality_tier") if config_path.exists() else None,
        "gate": gate,
        "cases": cases,
        "leaders_all": leaders_all,
        "leaders_quality_complete": leaders_quality,
    }
    write_json(out / "summary.json", summary)

    # A flat CSV is convenient for spreadsheets and scripts.
    import csv

    with (out / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case",
                "group",
                "test",
                "prefill_tok_s_median",
                "decode_output_tok_s_median",
                "decode_engine_tok_s_median",
                "acceptance_rate",
                "acceptance_length",
                "load_seconds",
                "upload_seconds",
                "quality_prefill_kl",
                "quality_prefill_top1",
                "quality_decode_agreement",
                "quality_decode_regret",
            ]
        )
        for name, case in sorted(cases.items()):
            q_pre = case.get("quality_prefill") or {}
            q_dec = case.get("quality_decode") or {}
            load = case.get("load") or {}
            for label, test in sorted(case.get("tests", {}).items()):
                writer.writerow(
                    [
                        name,
                        case.get("group") or "",
                        label,
                        test.get("prefill_tok_s_median"),
                        test.get("decode_output_tok_s_median"),
                        test.get("decode_engine_tok_s_median"),
                        test.get("acceptance_rate"),
                        test.get("acceptance_length"),
                        load.get("load_seconds"),
                        load.get("upload_seconds"),
                        (q_pre.get("kl") or {}).get("mean_kl"),
                        (q_pre.get("kl") or {}).get("top1_agreement"),
                        q_dec.get("agreement"),
                        q_dec.get("mean_regret"),
                    ]
                )

    # Markdown summary: quality-complete leaders first, then per-case evidence.
    lines: list[str] = []
    lines.append("# Qwen4 workflow summary")
    lines.append("")
    lines.append(f"- run: `{out}`")
    lines.append(f"- git: `{summary['git'].get('head')}` (dirty: {summary['git'].get('dirty')})")
    lines.append(f"- quality tier: `{summary.get('quality_tier')}`")
    if gate is None:
        lines.append("- functionality gate: not run")
    else:
        lines.append(f"- functionality gate: {'PASS' if gate_ok else 'FAIL'} ({gate.get('level')})")
    lines.append("")
    if leaders_quality:
        lines.append("## Best prefill / decode (quality-complete cases)")
        lines.append("")
        for kind in ("prefill", "decode"):
            for label, ranked in sorted(leaders_quality.get(kind, {}).items()):
                lines.append(f"- **{kind} {label}**: " + ", ".join(
                    f"`{item['case']}` {item['value']:.1f}" for item in ranked[:3]
                ))
        lines.append("")
    else:
        lines.append("> No quality-complete leaderboard yet: run `quality` for both prefill and decode.")
        lines.append("")
    lines.append("## Cases")
    lines.append("")
    lines.append("| case | group | prefill 8K tok/s | decode 8K tok/s | KL prefill | top-1 | decode agree | decode regret | load s |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, case in sorted(cases.items()):
        tests = case.get("tests", {})
        pp = pick_test(tests, ("pp8192", "pp8192+tg128")) or {}
        pg = pick_test(tests, ("pp8192+tg128", "pp8192+tg64", "tg128")) or {}
        prefill = pp.get("prefill_tok_s_median")
        decode = pg.get("decode_output_tok_s_median")
        kl = (case.get("quality_prefill") or {}).get("kl") or {}
        qd = case.get("quality_decode") or {}
        load = case.get("load") or {}
        lines.append(
            "| {name} | {group} | {prefill} | {decode} | {kl} | {top1} | {agree} | {regret} | {load} |".format(
                name=name,
                group=case.get("group") or "",
                prefill=f"{prefill:.1f}" if isinstance(prefill, (int, float)) else "",
                decode=f"{decode:.1f}" if isinstance(decode, (int, float)) else "",
                kl=f"{kl['mean_kl']:.5g}" if isinstance(kl.get("mean_kl"), (int, float)) else "",
                top1=f"{kl['top1_agreement']:.4f}" if isinstance(kl.get("top1_agreement"), (int, float)) else "",
                agree=f"{qd['agreement']:.4f}" if isinstance(qd.get("agreement"), (int, float)) else "",
                regret=f"{qd['mean_regret']:.5f}" if isinstance(qd.get("mean_regret"), (int, float)) else "",
                load=f"{load['load_seconds']:.3f}" if isinstance(load.get("load_seconds"), (int, float)) else "",
            )
        )
    lines.append("")
    load_rows = [(name, case.get("load_probe")) for name, case in sorted(cases.items()) if case.get("load_probe")]
    if load_rows:
        lines.append("## Load")
        lines.append("")
        lines.append("| case | cold load s | cold upload s | warm load s | warm upload s | artifact bytes read |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, probe in load_rows:
            cold = probe.get("cold") or {}
            warm = probe.get("warm") or {}
            artifact_bytes = ""
            samples = probe.get("samples") or []
            if samples:
                artifact_bytes = samples[0].get("artifact_bytes_read") or ""
            lines.append(
                f"| {name} | "
                f"{cold.get('load_seconds_median', '')} | {cold.get('upload_seconds_median', '')} | "
                f"{warm.get('load_seconds_median', '')} | {warm.get('upload_seconds_median', '')} | "
                f"{artifact_bytes} |"
            )
        lines.append("")
    lines.append("## Workloads")
    lines.append("")
    for label in labels:
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| case | prefill tok/s | decode tok/s | accept | AL |")
        lines.append("|---|---:|---:|---:|---:|")
        for name, case in sorted(cases.items()):
            test = case.get("tests", {}).get(label)
            if not test:
                continue
            def fmt(value: Any, digits: int) -> str:
                return f"{value:.{digits}f}" if isinstance(value, (int, float)) else ""

            lines.append(
                f"| {name} | {fmt(test.get('prefill_tok_s_median'), 1)} | "
                f"{fmt(test.get('decode_output_tok_s_median'), 1)} | "
                f"{fmt(test.get('acceptance_rate'), 3)} | {fmt(test.get('acceptance_length'), 2)} |"
            )
        lines.append("")
    write_text(out / "summary.md", "\n".join(lines) + "\n")
    print(f"wrote {out / 'summary.json'} and {out / 'summary.md'}")
    return 0


# ------------------------------------------------------------------------------------- CLI


def add_manifest_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the performance matrix (prefill + decode + load metrics)")
    add_manifest_args(run)
    run.add_argument("--tier", choices=("smoke", "screen", "full"), default="screen")
    run.add_argument("--corpus", type=Path, default=None)
    run.add_argument("--repetitions", type=int, default=None)
    run.add_argument("--warmup", type=int, default=None)
    run.add_argument("--resume", action="store_true")
    run.set_defaults(func=command_run)

    quality = sub.add_parser("quality", help="run prefill KL and greedy decode-quality screens")
    add_manifest_args(quality)
    quality.add_argument("--tier", choices=("screen", "full"), default="screen")
    quality.add_argument("--prefill-only", action="store_true")
    quality.add_argument("--decode-only", action="store_true")
    quality.add_argument("--resume", action="store_true")
    quality.set_defaults(func=command_quality)

    load = sub.add_parser("load", help="measure weight load/upload time with fresh processes")
    add_manifest_args(load)
    load.add_argument("--corpus", type=Path, default=None)
    load.add_argument("--samples", type=int, default=3)
    load.add_argument("--cache", choices=("cold", "warm", "both"), default="both")
    load.set_defaults(func=command_load)

    gate = sub.add_parser("gate", help="run the functionality regression gate")
    gate.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    gate.add_argument("--build-dir", type=Path, default=Path("build-native"))
    gate.add_argument("--out", type=Path, default=None)
    gate.add_argument("--level", choices=("quick", "full"), default="quick")
    gate.add_argument("--jobs", type=int, default=8)
    gate.add_argument("--dry-run", action="store_true")
    gate.set_defaults(func=command_gate)

    report = sub.add_parser("report", help="aggregate a run directory into summary.json/md/csv")
    report.add_argument("--out", type=Path, required=True)
    report.set_defaults(func=command_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
