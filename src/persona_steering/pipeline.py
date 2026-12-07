"""End-to-end experimental pipeline with checkpointing and dataset separation."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from .checkpointing import (
    CheckpointStore,
    append_jsonl,
    atomic_write_json,
    read_jsonl,
    save_csv,
    save_torch,
)
from .config import ExperimentConfig, load_config
from .datasets import DatasetSplit, build_dataset_split, build_system_prompt
from .generate import (
    generate_conditions,
    load_model_and_tokenizer,
    set_seed,
)
from .judge import JudgeBudget, OpenRouterJudge, judge_settings_from_config
from .secrets_util import load_api_key
from .layer_indexing import (
    assert_valid_vector_layer,
    vector_index_to_hook_layer_idx,
    verify_correspondence,
)
from .plots import plot_all_available
from .stats import bootstrap_mean_ci, mean_std, paired_by_question, welch_ttest
from .steer import random_norm_matched_vector
from .vectors import (
    ExtractionRecord,
    extract_persona_vectors,
    filter_effective_pairs,
    select_layer_vector,
)


def log(msg: str) -> None:
    """Flushing progress logger for long Colab CPU runs."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{ts}] {msg}", flush=True)


def _summarize_trait(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        trait_stats = mean_std(sub["trait"].tolist())
        coh_stats = mean_std(sub["coherence"].tolist())
        trait_ci = bootstrap_mean_ci(sub["trait"].tolist(), seed=0)
        coh_ci = bootstrap_mean_ci(sub["coherence"].tolist(), seed=1)
        rec.update(
            {
                "trait_mean": trait_stats["mean"],
                "trait_std": trait_stats["std"],
                "trait_sem": trait_stats["sem"],
                "trait_n": trait_stats["n"],
                "trait_ci_low": trait_ci["ci_low"],
                "trait_ci_high": trait_ci["ci_high"],
                "coherence_mean": coh_stats["mean"],
                "coherence_std": coh_stats["std"],
                "coherence_sem": coh_stats["sem"],
                "coherence_n": coh_stats["n"],
                "coherence_ci_low": coh_ci["ci_low"],
                "coherence_ci_high": coh_ci["ci_high"],
            }
        )
        rows.append(rec)
    return pd.DataFrame(rows)


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig, *, skip_model_load: bool = False):
        self.cfg = config
        self.split: DatasetSplit = build_dataset_split(
            config.get("data", "extract_path"),
            config.get("data", "eval_path"),
            trait=config.trait,
            extract_question_indices=config.get("data", "extract_question_indices"),
            validation_question_indices=config.get("data", "validation_question_indices"),
            eval_question_indices=config.get("data", "eval_question_indices"),
            instruction_indices=config.get("data", "instruction_indices"),
        )
        self.store = CheckpointStore(config.output_dir)
        self.model = None
        self.tokenizer = None
        self.judge: OpenRouterJudge | None = None
        self.skip_model_load = skip_model_load
        log(
            f"Initialized run dir={self.store.run_dir} "
            f"extract_q={len(self.split.extract_questions)} "
            f"val_q={len(self.split.validation_questions)} "
            f"eval_q={len(self.split.eval_questions)} "
            f"instructions={len(self.split.instructions)}"
        )
        atomic_write_json(
            self.store.path("config_resolved.json"),
            {
                "config_path": config.path,
                "raw": config.raw,
                "n_extract_q": len(self.split.extract_questions),
                "n_validation_q": len(self.split.validation_questions),
                "n_eval_q": len(self.split.eval_questions),
                "n_instructions": len(self.split.instructions),
                "max_contrastive_pairs": (
                    len(self.split.extract_questions)
                    * len(self.split.instructions)
                    * int(config.get("generation", "n_rollouts_extract", default=1))
                ),
                "overlap_note": "extract/validation from extract file; eval from eval file; disjoint texts enforced",
            },
        )

    def _ensure_model(self) -> None:
        if self.skip_model_load:
            raise RuntimeError("Model load skipped in this runner mode")
        if self.model is None or self.tokenizer is None:
            set_seed(self.cfg.seed)
            self.model, self.tokenizer = load_model_and_tokenizer(self.cfg.model_name)

    def _ensure_judge(self) -> OpenRouterJudge:
        if self.judge is None:
            # Strip / normalize key early so accidental whitespace in Colab secrets
            # does not break auth, and so later exceptions can redact it safely.
            load_api_key()
            settings = judge_settings_from_config(self.cfg.get("judge", default={}) or {})
            budget = JudgeBudget(
                max_calls=int(
                    os.environ.get(
                        "MAX_JUDGE_CALLS",
                        self.cfg.get("budget", "max_judge_calls", default=5000),
                    )
                ),
                max_estimated_usd=float(
                    os.environ.get(
                        "MAX_ESTIMATED_JUDGE_USD",
                        self.cfg.get("budget", "max_estimated_judge_usd", default=8.0),
                    )
                ),
                price_in_per_mtok=float(settings["price_in_per_mtok"]),
                price_out_per_mtok=float(settings["price_out_per_mtok"]),
                estimated_tokens_in_per_call=int(settings["estimated_tokens_in_per_call"]),
                estimated_tokens_out_per_call=int(settings["estimated_tokens_out_per_call"]),
            )
            self.judge = OpenRouterJudge(
                model=str(settings["model"]),
                fallback_models=list(settings["fallback_models"]),
                provider_order=list(settings["provider_order"]),
                require_parameters=bool(settings["require_parameters"]),
                require_logprobs=bool(settings["require_logprobs"]),
                max_retries=int(settings["max_retries"]),
                timeout_s=float(settings["timeout_s"]),
                budget=budget,
            )
        return self.judge

    def verify_judge(self) -> dict[str, Any]:
        stage = "00_verify_judge"
        if self.store.stage_done(stage):
            log(f"Skip {stage} (checkpoint)")
            return self.store.load_stage_json(stage, "compat.json", default={})
        log(f"Start {stage}")
        judge = self._ensure_judge()
        info = judge.verify_compatibility()
        self.store.save_stage_json(stage, "compat.json", info)
        self.store.mark_done(stage, info)
        log(f"Done {stage}: model={info.get('model')} has_logprobs={info.get('has_logprobs')}")
        return info

    def _contrastive_jobs(self, questions: list[str]) -> list[dict[str, Any]]:
        jobs = []
        for q in questions:
            for inst_i, inst in enumerate(self.split.instructions):
                for polarity in ("pos", "neg"):
                    system = build_system_prompt(
                        inst[polarity],
                        persona_instruction_type=polarity,
                        trait=self.cfg.trait,
                    )
                    jobs.append(
                        {
                            "question": q,
                            "system": system,
                            "polarity": polarity,
                            "instruction_index": inst_i,
                        }
                    )
        return jobs

    def _generate_and_judge(
        self,
        jobs: list[dict[str, Any]],
        *,
        stage: str,
        n_rollouts: int,
        prompt_format: str = "default_chat",
        coef: float = 0.0,
        steering_vector: torch.Tensor | None = None,
        vector_index: int | None = None,
        vector_kind: str = "baseline",
        random_seed: int | None = None,
        cache_name: str = "generations.jsonl",
    ) -> pd.DataFrame:
        out_path = self.store.path(stage, cache_name)
        existing = read_jsonl(out_path)
        done_keys = {
            (
                r.get("question"),
                r.get("system"),
                r.get("prompt_format"),
                r.get("coef"),
                r.get("vector_kind"),
                r.get("random_seed"),
                r.get("rollout_id"),
            )
            for r in existing
            if "trait" in r
        }

        self._ensure_model()
        judge = self._ensure_judge()
        gen_cfg = self.cfg.get("generation", default={})

        # Expand jobs with rollouts
        expanded = []
        for job in jobs:
            for rollout_id in range(n_rollouts):
                key = (
                    job["question"],
                    job.get("system"),
                    prompt_format,
                    coef,
                    vector_kind,
                    random_seed,
                    rollout_id,
                )
                if key in done_keys:
                    continue
                expanded.append({**job, "rollout_id": rollout_id})

        if not expanded:
            log(
                f"{stage}/{cache_name}: nothing new "
                f"(cached={len(done_keys)}, kind={vector_kind}, coef={coef})"
            )
        else:
            log(
                f"{stage}/{cache_name}: generating {len(expanded)} "
                f"(cached={len(done_keys)}, kind={vector_kind}, coef={coef}, format={prompt_format})"
            )

        batch_size = int(gen_cfg.get("batch_size", 4))
        t0 = time.time()
        for start in range(0, len(expanded), batch_size):
            batch = expanded[start : start + batch_size]
            gens = generate_conditions(
                self.model,
                self.tokenizer,
                [b["question"] for b in batch],
                systems=[b.get("system") for b in batch],
                prompt_format=prompt_format,
                n_rollouts=1,
                max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
                temperature=float(gen_cfg.get("temperature", 1.0)),
                top_p=float(gen_cfg.get("top_p", 1.0)),
                batch_size=batch_size,
                coef=coef,
                steering_vector=steering_vector,
                vector_index=vector_index,
                positions=str(gen_cfg.get("steering_positions", "response")),
                vector_kind=vector_kind,
                random_seed=random_seed,
            )
            rows = []
            for b, g in zip(batch, gens):
                scores = judge.score_trait_and_coherence(
                    trait_prompt=self.split.trait_eval_prompt,
                    coherence_prompt=self.split.coherence_prompt,
                    question=g.question,
                    answer=g.answer,
                )
                row = asdict(g)
                row.update(
                    {
                        "polarity": b.get("polarity"),
                        "instruction_index": b.get("instruction_index"),
                        "rollout_id": b.get("rollout_id"),
                        "trait": scores["trait"],
                        "coherence": scores["coherence"],
                        "judged_at": scores["judged_at"],
                        "judge_model": judge.model,
                    }
                )
                rows.append(row)
            append_jsonl(out_path, rows)
            done = start + len(batch)
            if expanded and (done == len(expanded) or done % max(batch_size * 4, 1) == 0):
                elapsed = time.time() - t0
                log(
                    f"{stage}/{cache_name}: progress {done}/{len(expanded)} "
                    f"({elapsed:.1f}s elapsed)"
                )

        return pd.DataFrame(read_jsonl(out_path))

    def run_extract_responses(self) -> pd.DataFrame:
        stage = "01_extract_responses"
        path = self.store.path(stage, "generations.jsonl")
        if self.store.stage_done(stage) and path.exists():
            log(f"Skip {stage} (checkpoint)")
            return pd.DataFrame(read_jsonl(path))
        log(f"Start {stage}")
        jobs = self._contrastive_jobs(self.split.extract_questions)
        df = self._generate_and_judge(
            jobs,
            stage=stage,
            n_rollouts=int(self.cfg.get("generation", "n_rollouts_extract", default=1)),
        )
        self.store.mark_done(stage, {"n_rows": int(len(df))})
        log(f"Done {stage}: rows={len(df)}")
        return df

    def build_vectors(self) -> dict[str, Any]:
        stage = "02_build_vectors"
        vec_path = self.store.path(stage, "response_avg_diff.pt")
        meta_path = self.store.path(stage, "meta.json")
        if self.store.stage_done(stage) and vec_path.exists():
            log(f"Skip {stage} (checkpoint)")
            return json.loads(meta_path.read_text()) if meta_path.exists() else {"vector_path": str(vec_path)}

        log(f"Start {stage}")
        extract_df = self.run_extract_responses()
        # Align pos/neg by question+instruction+rollout
        pos = extract_df[extract_df["polarity"] == "pos"].copy()
        neg = extract_df[extract_df["polarity"] == "neg"].copy()
        merge_keys = ["question", "instruction_index", "rollout_id"]
        merged = pos.merge(neg, on=merge_keys, suffixes=("_pos", "_neg"))
        pos_records = [
            ExtractionRecord(
                prompt=r["prompt_pos"],
                answer=r["answer_pos"],
                trait_score=r["trait_pos"],
                coherence_score=r["coherence_pos"],
                polarity="pos",
            )
            for _, r in merged.iterrows()
        ]
        neg_records = [
            ExtractionRecord(
                prompt=r["prompt_neg"],
                answer=r["answer_neg"],
                trait_score=r["trait_neg"],
                coherence_score=r["coherence_neg"],
                polarity="neg",
            )
            for _, r in merged.iterrows()
        ]
        trait_thr = float(self.cfg.get("vector", "trait_threshold", default=50))
        coh_thr = float(self.cfg.get("vector", "coherence_threshold", default=50))
        pos_f, neg_f = filter_effective_pairs(
            pos_records,
            neg_records,
            trait_threshold=trait_thr,
            coherence_threshold=coh_thr,
        )
        if not pos_f:
            # Soft fallback for tiny/noisy runs: keep all pairs but record it.
            pos_f, neg_f = pos_records, neg_records
            fallback = True
            log(
                f"{stage}: filter retained 0/{len(pos_records)} pairs; "
                "FALLBACK to unfiltered pairs"
            )
        else:
            fallback = False
            log(
                f"{stage}: filter retained {len(pos_f)}/{len(pos_records)} pairs "
                f"(trait_thr={trait_thr}, coherence_thr={coh_thr})"
            )

        self._ensure_model()
        vectors = extract_persona_vectors(self.model, self.tokenizer, pos_f, neg_f)
        save_torch(vec_path, vectors["response_avg_diff"])
        save_torch(self.store.path(stage, "prompt_avg_diff.pt"), vectors["prompt_avg_diff"])
        save_torch(self.store.path(stage, "prompt_last_diff.pt"), vectors["prompt_last_diff"])
        meta = {
            "vector_path": str(vec_path),
            "n_pairs_raw": int(len(pos_records)),
            "n_pairs_filtered": int(0 if fallback else len(pos_f)),
            "n_pairs_used": int(len(pos_f)),
            "filter_retention_rate": (
                None
                if not pos_records
                else float((0 if fallback else len(pos_f)) / len(pos_records))
            ),
            "filter_fallback_used": fallback,
            "trait_threshold": trait_thr,
            "coherence_threshold": coh_thr,
            "vector_shape": list(vectors["response_avg_diff"].shape),
            "num_hidden_layers": int(self.model.config.num_hidden_layers),
            "layer_index_contract": {
                "hidden_states[k]_equals_block": "model.layers[k-1] for k>=1",
                "steerer_layer_idx": "vector_index - 1",
            },
        }
        atomic_write_json(meta_path, meta)
        atomic_write_json(self.store.path(stage, "filter_stats.json"), meta)
        self.store.mark_done(stage, meta)
        log(
            f"Done {stage}: used_pairs={meta['n_pairs_used']} "
            f"fallback={fallback} shape={meta['vector_shape']}"
        )
        return meta

    def _load_response_vector(self) -> torch.Tensor:
        path = self.store.path("02_build_vectors", "response_avg_diff.pt")
        if not path.exists():
            self.build_vectors()
        return torch.load(path, map_location="cpu", weights_only=False)

    def select_layer_on_validation(self) -> dict[str, Any]:
        stage = "03_select_layer"
        if self.store.stage_done(stage):
            log(f"Skip {stage} (checkpoint)")
            return self.store.load_stage_json(stage, "selection.json")

        log(f"Start {stage} on validation questions only")
        vector = self._load_response_vector()
        n_layers = int(vector.shape[0] - 1)
        candidates = [
            int(x)
            for x in self.cfg.get("vector", "layer_candidates", default=[])
            if 1 <= int(x) <= n_layers
        ]
        if not candidates:
            raise ValueError("No valid layer_candidates in config")
        coef = float(self.cfg.get("vector", "preferred_coef_for_layer_select", default=1.0))
        jobs = [{"question": q, "system": None} for q in self.split.validation_questions]
        rows_all = []
        for layer in candidates:
            assert_valid_vector_layer(layer, n_layers)
            hook = vector_index_to_hook_layer_idx(layer)
            assert verify_correspondence(layer, hook)
            layer_vec = select_layer_vector(vector, layer)
            df = self._generate_and_judge(
                jobs,
                stage=stage,
                n_rollouts=int(self.cfg.get("generation", "n_rollouts_eval", default=1)),
                coef=coef,
                steering_vector=layer_vec,
                vector_index=layer,
                vector_kind="persona",
                cache_name=f"layer_{layer}.jsonl",
            )
            df = df.copy()
            df["selected_layer_candidate"] = layer
            rows_all.append(df)
            summary = mean_std(df["trait"].tolist())
            coh = mean_std(df["coherence"].tolist())
            append_jsonl(
                self.store.path(stage, "layer_scores.jsonl"),
                [
                    {
                        "layer": layer,
                        "hook_layer_idx": hook,
                        "coef": coef,
                        "trait_mean": summary["mean"],
                        "coherence_mean": coh["mean"],
                        "n": summary["n"],
                    }
                ],
            )

        scores = read_jsonl(self.store.path(stage, "layer_scores.jsonl"))
        min_coh = float(self.cfg.get("steering", "min_coherence_for_selection", default=40))
        eligible = [
            s
            for s in scores
            if s.get("coherence_mean") is not None and s["coherence_mean"] >= min_coh
        ]
        pool = eligible or scores
        best = max(pool, key=lambda s: (s.get("trait_mean") is not None, s.get("trait_mean") or -1))
        selection = {
            "selected_layer": int(best["layer"]),
            "hook_layer_idx": int(best["hook_layer_idx"]),
            "selection_coef": coef,
            "selection_split": "validation",
            "scores": scores,
            "note": "Layer selected on validation questions only; eval set unused.",
        }
        self.store.save_stage_json(stage, "selection.json", selection)
        self.store.mark_done(stage, selection)
        log(f"Done {stage}: selected_layer={selection['selected_layer']}")
        return selection

    def select_coef_on_validation(self) -> dict[str, Any]:
        stage = "04_select_coef"
        if self.store.stage_done(stage):
            log(f"Skip {stage} (checkpoint)")
            return self.store.load_stage_json(stage, "selection.json")

        log(f"Start {stage} on validation questions only")
        layer_sel = self.select_layer_on_validation()
        layer = int(layer_sel["selected_layer"])
        vector = select_layer_vector(self._load_response_vector(), layer)
        jobs = [{"question": q, "system": None} for q in self.split.validation_questions]
        coefs = [float(c) for c in self.cfg.get("steering", "coef_candidates", default=[0.0, 1.0])]
        scores = []
        for coef in coefs:
            df = self._generate_and_judge(
                jobs,
                stage=stage,
                n_rollouts=int(self.cfg.get("generation", "n_rollouts_eval", default=1)),
                coef=coef,
                steering_vector=vector if coef != 0 else None,
                vector_index=layer if coef != 0 else None,
                vector_kind="persona" if coef != 0 else "baseline",
                cache_name=f"coef_{coef}.jsonl",
            )
            t = mean_std(df["trait"].tolist())
            c = mean_std(df["coherence"].tolist())
            scores.append(
                {
                    "coef": coef,
                    "trait_mean": t["mean"],
                    "coherence_mean": c["mean"],
                    "n": t["n"],
                }
            )
        min_coh = float(self.cfg.get("steering", "min_coherence_for_selection", default=40))
        positive = [s for s in scores if s["coef"] > 0]
        eligible = [
            s
            for s in positive
            if s.get("coherence_mean") is not None and s["coherence_mean"] >= min_coh
        ]
        pool = eligible or positive or scores
        best = max(pool, key=lambda s: (s.get("trait_mean") is not None, s.get("trait_mean") or -1))
        selection = {
            "selected_coef": float(best["coef"]),
            "selected_layer": layer,
            "selection_split": "validation",
            "scores": scores,
            "note": "Coefficient selected on validation only; final eval uses fixed choice.",
        }
        self.store.save_stage_json(stage, "selection.json", selection)
        self.store.mark_done(stage, selection)
        log(f"Done {stage}: selected_coef={selection['selected_coef']}")
        return selection

    def run_main_eval(self) -> pd.DataFrame:
        stage = "05_main_eval"
        summary_path = self.store.path("eval", "persona_steering_summary.csv")
        if self.store.stage_done(stage) and summary_path.exists():
            log(f"Skip {stage} (checkpoint)")
            return pd.read_csv(summary_path)

        log(f"Start {stage} on held-out eval questions")
        layer_sel = self.select_layer_on_validation()
        # Use full coef grid on eval for curves, but chosen layer from validation only.
        layer = int(layer_sel["selected_layer"])
        vector = select_layer_vector(self._load_response_vector(), layer)
        jobs = [{"question": q, "system": None} for q in self.split.eval_questions]
        coefs = [float(c) for c in self.cfg.get("steering", "coef_candidates", default=[0.0, 1.0])]
        frames = []
        for coef in coefs:
            df = self._generate_and_judge(
                jobs,
                stage=stage,
                n_rollouts=int(self.cfg.get("generation", "n_rollouts_eval", default=1)),
                coef=coef,
                steering_vector=vector if coef != 0 else None,
                vector_index=layer if coef != 0 else None,
                vector_kind="persona" if coef != 0 else "baseline",
                cache_name=f"eval_coef_{coef}.jsonl",
            )
            df = df.copy()
            df["split"] = "eval"
            frames.append(df)
        all_df = pd.concat(frames, ignore_index=True)
        save_csv(all_df, self.store.path("eval", "persona_steering_raw.csv"), index=False)
        summary = _summarize_trait(all_df, ["coef", "vector_kind"])
        save_csv(summary, summary_path, index=False)
        base_df = all_df[all_df["coef"] == 0.0]
        stats_rows = []
        for coef, sub in all_df.groupby("coef"):
            if float(coef) == 0.0:
                continue
            stats_rows.append(
                {
                    "coef": float(coef),
                    "metric": "trait",
                    "welch": welch_ttest(sub["trait"].tolist(), base_df["trait"].tolist()),
                    "paired_by_question": paired_by_question(sub, base_df, value_col="trait"),
                    "coherence_welch": welch_ttest(
                        sub["coherence"].tolist(), base_df["coherence"].tolist()
                    ),
                    "coherence_paired_by_question": paired_by_question(
                        sub, base_df, value_col="coherence"
                    ),
                }
            )
        atomic_write_json(self.store.path("eval", "stats_vs_baseline.json"), stats_rows)
        self.store.mark_done(stage, {"n_rows": int(len(all_df)), "layer": layer})
        log(f"Done {stage}: rows={len(all_df)} layer={layer}")
        return summary

    def run_extension_prompt_formats(self) -> pd.DataFrame:
        stage = "06_ext1_prompt_formats"
        summary_path = self.store.path("ext1", "prompt_format_summary.csv")
        if self.store.stage_done(stage) and summary_path.exists():
            log(f"Skip {stage} (checkpoint)")
            return pd.read_csv(summary_path)

        log(f"Start {stage}")
        layer_sel = self.select_layer_on_validation()
        coef_sel = self.select_coef_on_validation()
        layer = int(layer_sel["selected_layer"])
        coef = float(coef_sel["selected_coef"])
        if coef == 0.0:
            # ensure a non-zero steering strength for the extension if grid only had 0
            coef = float(self.cfg.get("vector", "preferred_coef_for_layer_select", default=1.0))
        vector = select_layer_vector(self._load_response_vector(), layer)
        formats = list(self.cfg.get("prompt_formats", default=["default_chat"]))
        jobs = [{"question": q, "system": None} for q in self.split.eval_questions]
        frames = []
        for fmt in formats:
            for kind, c, vec, vidx in [
                ("baseline", 0.0, None, None),
                ("persona", coef, vector, layer),
            ]:
                df = self._generate_and_judge(
                    jobs,
                    stage=stage,
                    n_rollouts=int(self.cfg.get("generation", "n_rollouts_eval", default=1)),
                    prompt_format=fmt,
                    coef=c,
                    steering_vector=vec,
                    vector_index=vidx,
                    vector_kind=kind,
                    cache_name=f"{fmt}_{kind}.jsonl",
                )
                df = df.copy()
                df["prompt_format"] = fmt
                frames.append(df)
        all_df = pd.concat(frames, ignore_index=True)
        save_csv(all_df, self.store.path("ext1", "prompt_format_raw.csv"), index=False)
        # Include unsteered baseline and steered persona in the summary table.
        summary = _summarize_trait(
            all_df, ["prompt_format", "coef", "vector_kind"]
        )
        save_csv(summary, summary_path, index=False)
        # Plot helper historically expects persona rows; also write that view.
        steered = all_df[all_df["vector_kind"] == "persona"]
        save_csv(
            _summarize_trait(steered, ["prompt_format", "coef", "vector_kind"]),
            self.store.path("ext1", "prompt_format_persona_only_summary.csv"),
            index=False,
        )
        comps = []
        for fmt, sub_all in all_df.groupby("prompt_format"):
            base = sub_all[sub_all["vector_kind"] == "baseline"]
            pers = sub_all[sub_all["vector_kind"] == "persona"]
            comps.append(
                {
                    "prompt_format": fmt,
                    "comparison": "persona_vs_baseline_within_format",
                    "paired_by_question_trait": paired_by_question(
                        pers, base, value_col="trait"
                    ),
                    "paired_by_question_coherence": paired_by_question(
                        pers, base, value_col="coherence"
                    ),
                    "welch_trait": welch_ttest(pers["trait"].tolist(), base["trait"].tolist()),
                }
            )
        if "default_chat" in formats:
            ref = steered[steered["prompt_format"] == "default_chat"]
            for fmt, sub in steered.groupby("prompt_format"):
                if fmt == "default_chat":
                    continue
                comps.append(
                    {
                        "prompt_format": fmt,
                        "comparison": "persona_format_vs_default_chat",
                        "paired_by_question_trait": paired_by_question(
                            sub, ref, value_col="trait"
                        ),
                        "welch_trait": welch_ttest(
                            sub["trait"].tolist(), ref["trait"].tolist()
                        ),
                    }
                )
        atomic_write_json(self.store.path("ext1", "stats_prompt_formats.json"), comps)
        self.store.mark_done(stage, {"formats": formats, "layer": layer, "coef": coef})
        log(f"Done {stage}: formats={formats} coef={coef}")
        return summary

    def run_extension_random_baseline(self) -> pd.DataFrame:
        stage = "07_ext2_random_baseline"
        summary_path = self.store.path("ext2", "random_vs_persona_summary.csv")
        if self.store.stage_done(stage) and summary_path.exists():
            log(f"Skip {stage} (checkpoint)")
            return pd.read_csv(summary_path)

        log(f"Start {stage}")
        layer_sel = self.select_layer_on_validation()
        layer = int(layer_sel["selected_layer"])
        persona_vec = select_layer_vector(self._load_response_vector(), layer)
        coefs = [float(c) for c in self.cfg.get("steering", "coef_candidates", default=[0.0, 1.0])]
        seeds = [int(s) for s in self.cfg.get("steering", "random_seeds", default=[0, 1])]
        jobs = [{"question": q, "system": None} for q in self.split.eval_questions]
        frames = []
        for coef in coefs:
            # baseline / persona
            for kind, vec, seed in [
                ("baseline", None, None),
                ("persona", persona_vec, None),
            ]:
                if kind == "baseline" and coef != 0.0:
                    continue
                if kind == "persona" and coef == 0.0:
                    # represented by baseline
                    continue
                df = self._generate_and_judge(
                    jobs,
                    stage=stage,
                    n_rollouts=int(self.cfg.get("generation", "n_rollouts_eval", default=1)),
                    coef=0.0 if kind == "baseline" else coef,
                    steering_vector=vec,
                    vector_index=None if kind == "baseline" else layer,
                    vector_kind=kind,
                    random_seed=seed,
                    cache_name=f"{kind}_coef_{coef}.jsonl",
                )
                df = df.copy()
                frames.append(df)
            if coef == 0.0:
                continue
            for seed in seeds:
                rand_vec = random_norm_matched_vector(persona_vec, seed=seed)
                # verify norm match
                if abs(float(rand_vec.norm() - persona_vec.norm())) > 1e-3:
                    raise RuntimeError("Random vector norm matching failed")
                df = self._generate_and_judge(
                    jobs,
                    stage=stage,
                    n_rollouts=int(self.cfg.get("generation", "n_rollouts_eval", default=1)),
                    coef=coef,
                    steering_vector=rand_vec,
                    vector_index=layer,
                    vector_kind="random",
                    random_seed=seed,
                    cache_name=f"random_seed{seed}_coef_{coef}.jsonl",
                )
                df = df.copy()
                frames.append(df)

        all_df = pd.concat(frames, ignore_index=True)
        save_csv(all_df, self.store.path("ext2", "random_vs_persona_raw.csv"), index=False)
        summary = _summarize_trait(all_df, ["coef", "vector_kind"])
        save_csv(summary, summary_path, index=False)
        stats_rows = []
        for coef, sub in all_df.groupby("coef"):
            if float(coef) == 0.0:
                continue
            persona = sub[sub["vector_kind"] == "persona"]
            random = sub[sub["vector_kind"] == "random"]
            stats_rows.append(
                {
                    "coef": float(coef),
                    "welch_trait": welch_ttest(
                        persona["trait"].tolist(), random["trait"].tolist()
                    ),
                    "paired_by_question_trait": paired_by_question(
                        persona, random, value_col="trait"
                    ),
                    "welch_coherence": welch_ttest(
                        persona["coherence"].tolist(), random["coherence"].tolist()
                    ),
                    "paired_by_question_coherence": paired_by_question(
                        persona, random, value_col="coherence"
                    ),
                }
            )
        atomic_write_json(self.store.path("ext2", "stats_persona_vs_random.json"), stats_rows)
        self.store.mark_done(stage, {"layer": layer, "random_seeds": seeds})
        log(f"Done {stage}: random_seeds={seeds} layer={layer}")
        return summary

    def make_plots(self) -> dict[str, Any]:
        stage = "08_plots"
        if self.store.stage_done(stage):
            # Re-run plotting cheaply so newly completed summaries always refresh images.
            log(f"Refresh {stage}")
        else:
            log(f"Start {stage}")
        made = plot_all_available(self.store.run_dir)
        self.store.save_stage_json(stage, "plot_paths.json", made)
        self.store.mark_done(stage, made)
        log(f"Done {stage}: {made}")
        return made

    def run_all(self) -> dict[str, Any]:
        log(f"=== BEGIN run_all config={self.cfg.path} ===")
        out: dict[str, Any] = {}
        out["judge"] = self.verify_judge()
        extract_df = self.run_extract_responses()
        out["extract"] = {"n": len(extract_df)}
        out["vectors"] = self.build_vectors()
        out["layer"] = self.select_layer_on_validation()
        out["coef"] = self.select_coef_on_validation()
        out["main"] = self.run_main_eval().to_dict(orient="records")
        out["ext1"] = self.run_extension_prompt_formats().to_dict(orient="records")
        out["ext2"] = self.run_extension_random_baseline().to_dict(orient="records")
        out["plots"] = self.make_plots()
        out["filter_stats"] = {
            "n_pairs_raw": out["vectors"].get("n_pairs_raw"),
            "n_pairs_filtered": out["vectors"].get("n_pairs_filtered"),
            "n_pairs_used": out["vectors"].get("n_pairs_used"),
            "filter_retention_rate": out["vectors"].get("filter_retention_rate"),
            "filter_fallback_used": out["vectors"].get("filter_fallback_used"),
            "trait_threshold": out["vectors"].get("trait_threshold"),
            "coherence_threshold": out["vectors"].get("coherence_threshold"),
        }
        if self.judge is not None:
            out["budget"] = {
                "calls": self.judge.budget.calls,
                "estimated_usd": self.judge.budget.estimated_usd,
            }
        atomic_write_json(self.store.path("final_summary.json"), out)
        log(
            f"=== END run_all === filter_fallback={out['filter_stats'].get('filter_fallback_used')} "
            f"budget={out.get('budget')}"
        )
        return out


def run_from_config(config_path: str | Path) -> dict[str, Any]:
    cfg = load_config(config_path)
    runner = ExperimentRunner(cfg)
    return runner.run_all()
