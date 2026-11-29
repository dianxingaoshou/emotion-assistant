"""Fit directional reviews with matched whole-clip and split-audio evidence."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_corroborated_guard as corroborated
from scripts import chsims_teacher_cmma_desktop_neutral as previous
from scripts import chsims_teacher_cmma_dynamic_guard as dynamic
from scripts import chsims_teacher_cmma_segment_review as segment
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file
from scripts.chsims_teacher_data import LABELS


N, U, P = dynamic.N, dynamic.U, dynamic.P
ARM = "cmma_segment_acoustic_review"
WITHOUT_LOCAL = "cmma_segment_acoustic_without_local"
MODES = (ARM, WITHOUT_LOCAL)
ACOUSTIC_FIELDS = ("cue_scores", "emotion2vec_scores")


def read_score(mapping):
    if mapping is None or set(mapping) != set(LABELS):
        return np.full(3, np.nan)
    scores = np.array([mapping[label] for label in LABELS], dtype=float)
    if not np.isfinite(scores).all() or (scores < 0.).any() or scores.sum() <= 0.:
        return np.full(3, np.nan)
    return scores / scores.sum()


def sound_arrays(records):
    posterior = np.full((len(records), 2, 2, 3), np.nan)
    reliability = np.zeros((len(records), 2))
    coverage = np.zeros_like(reliability)
    voiced = np.zeros_like(reliability)
    for i, record in enumerate(records):
        if record is None or len(record["windows"]) != 2:
            continue
        for j, window in enumerate(record["windows"]):
            quality = float(window.get("quality") or 0.)
            cover = float(window.get("coverage") or 0.)
            voice = float(window.get("voiced") or 0.)
            if not (.0 < quality <= 1. and .0 < cover <= 1. and voice > .0):
                continue
            posterior[i, j] = [read_score(window.get(field)) for field in ACOUSTIC_FIELDS]
            reliability[i, j] = np.sqrt(quality * cover)
            coverage[i, j] = cover
            voiced[i, j] = voice
    return {"scores": posterior, "reliability": reliability, "coverage": coverage, "voiced": voiced}


def rewind(item, scores):
    return {**item, "prior": scores, "old": previous.choices(scores), "visual_predecessor": item["prior"]}


def replay_repair(groups, policy):
    # Reconstruct the predecessor on the original out-of-source folds before training a second head.
    current = {key: value["prior"] for key, value in groups.items()}
    for stage in policy:
        target, source, desktop = stage["target"], stage["from_class"], stage["desktop"]
        original = {key: dynamic.evidence(value, target, desktop, source) for key, value in groups.items()}
        folded = next((p for c, _, p in dynamic.trained(groups, original, target) if c == stage["c"]), None)
        if folded is None:
            raise ValueError("Could not reconstruct the repair anchor's original source-fold scores")
        for name, item in groups.items():
            view = corroborated.evidence(item, target, source, desktop, stage["slack"], stage["refit"])
            probability = folded[name] if name == "cmma_train" else None
            current[name], _ = corroborated.action(item, current[name], view, stage, probability)
    return {name: rewind(item, current[name]) for name, item in groups.items()}


def sound_evidence(item, target, source):
    acoustic = item["acoustic"]
    scores = acoustic["scores"]
    valid = np.isfinite(scores).all(3)
    # Both predictors observe the same audio. Their average is a single acoustic stream.
    count = valid.sum(2)
    mixed = np.divide(np.nan_to_num(scores).sum(2), count[..., None],
                      out=np.zeros_like(scores[:, :, 0]), where=count[..., None] > 0)
    present = count > 0
    relative = mixed[..., target] - mixed[..., source]
    absolute = mixed[..., target] - np.delete(mixed, target, axis=2).max(2)
    target_margin = np.minimum(relative, absolute)
    voice = acoustic["voiced"]
    reliability = np.where(present, acoustic["reliability"], 0.)
    strength = np.minimum(reliability * 1.5, 1.)
    support = np.maximum(target_margin, 0.) * strength
    oppose = np.maximum(-relative, 0.) * strength
    pair = present.all(1)
    weak = pair * support.min(1)
    adverse = pair * oppose.min(1)
    weighted = relative * strength
    # A single strong half can help only when the other measured half does not oppose it.
    one_clear = pair * np.maximum(support.max(1) - oppose.max(1), 0.)
    design = np.column_stack((np.nan_to_num(scores[..., target]).reshape(len(scores), -1),
                              np.nan_to_num(scores[..., target] - scores[..., source]).reshape(len(scores), -1),
                              valid.reshape(len(scores), -1), reliability, acoustic["coverage"],
                              np.minimum(voice, 4.) / 4., weighted, weak, adverse, one_clear))
    return {"design": design, "both": pair, "support": weak, "one_clear": one_clear, "opposition": adverse,
            "coverage": reliability.min(1)}


def build_view(item, target, source, use_audio):
    view = corroborated.evidence(item, target, source, True, slack=0., refit=True)
    modal = item["modal"]
    original = item["visual_predecessor"]
    text = corroborated.target_margins(modal[:, 0], np.full(len(modal), source), target, 0.)
    visual = corroborated.target_margins(item["windows"], np.full((len(modal), 1), source), target, 0.)
    text = np.maximum(np.nan_to_num(text), 0.)
    consistent_visual = np.maximum(np.nan_to_num(visual.min(1)), 0.) * item["coverage"]
    independent = np.maximum(text, consistent_visual)
    features = [view["design"], original, text, consistent_visual]
    if use_audio:
        sound = sound_evidence(item, target, source)
        features.append(sound["design"])
    else:
        zero = np.zeros(len(modal))
        sound = {"support": zero, "one_clear": zero, "opposition": zero, "coverage": zero}
    view["design"] = np.column_stack(features)
    view["independent"] = independent
    view["audio"] = sound
    acoustic_whole = corroborated.target_margins(modal[:, 1], np.full(len(modal), source), target, 0.)
    view["whole_acoustic_support"] = np.maximum(np.nan_to_num(acoustic_whole), 0.)
    view["use_local_audio"] = use_audio
    return view


def guard(view, rule):
    listen = view["audio"]
    # Local audio has one contribution, even when both acoustic predictors are valid.
    voice = np.maximum(listen["support"], rule["one_half_share"] * listen["one_clear"])
    counter = np.maximum(view["opposition"], listen["opposition"])
    both_modalities = np.minimum(voice, view["independent"])
    support = np.maximum(view["support"] * view["coverage"], voice)
    support = np.where(view["blocked_expansion"], both_modalities, support)
    cap = np.minimum(1., rule["gap"] + rule["widen"] * support * (1. - counter))
    needed = np.clip(rule["threshold"] + rule["slope"] * counter - rule["discount"] * both_modalities, .51, .99)
    veto = counter >= rule["preserve"]
    required = rule.get("cross_modal_floor", 0.)
    if required:
        acoustic = voice if view["use_local_audio"] else view["whole_acoustic_support"]
        veto |= np.minimum(acoustic, view["independent"]) < required
    return cap, needed, veto


def action(item, current, view, policy, probability=None):
    if probability is None:
        probability = segment.probe_probability(view["design"], policy["classifier"])
    cap, needed, veto = guard(view, policy)
    selected = (view["scope"] & (item["old"] == previous.choices(current))
                & (view["gap"] <= cap) & (probability >= needed) & ~veto)
    return previous.override(current, selected, policy["target"], probability), selected


def infer(streams, arm_policy, repair_policy):
    anchor = corroborated.infer(streams, repair_policy)
    item = rewind(dynamic.adapt(streams), anchor)
    if any(rule["segment_audio"] for rule in arm_policy):
        item["acoustic"] = sound_arrays(streams["acoustic_window_records"])
    current = anchor
    for rule in arm_policy:
        view = build_view(item, rule["target"], rule["from_class"], rule["segment_audio"])
        current, _ = action(item, current, view, rule)
    return current


def probes(groups, views, target, source, pairwise):
    train, view = groups["cmma_train"], views["cmma_train"]
    mask = view["scope"] & np.isfinite(view["design"]).all(1)
    if pairwise:
        mask &= np.isin(train["truth"], (source, target))
    active = np.flatnonzero(mask)
    sources, gold = train["sources"][active], (train["truth"][active] == target).astype(int)
    if len(np.unique(sources)) < 8:
        return
    design = view["design"]
    folds = GroupKFold(n_splits=4).split(active, groups=sources)
    folds = tuple(folds)
    for c in (.025, .15, .75):
        classifier = segment.fit_probe(design[active], gold, sources, c)
        if classifier is None:
            continue
        out = np.full(len(design), np.nan)
        # Evaluate all examples in the held sources, including true third-class clips.
        groups_all = train["sources"]
        split_sources = set(sources)
        for learn, held in folds:
            inner = segment.fit_probe(design[active[learn]], gold[learn], sources[learn], c)
            if inner is not None:
                selected = view["scope"] & np.isin(groups_all, np.unique(sources[held]))
                out[selected] = segment.probe_probability(design[selected], inner)
        excluded = view["scope"] & ~np.isin(groups_all, list(split_sources))
        out[excluded] = segment.probe_probability(design[excluded], classifier)
        if np.isfinite(out[active]).all():
            yield c, classifier, {name: out if name == "cmma_train" else segment.probe_probability(
                values["design"], classifier) for name, values in views.items()}


def thresholds(target, source, use_audio):
    for gap, level, (widen, slope, discount), preserve, share, floor in product(
            (.18, .35, .55) if target == U else (.25, .50, .72),
            (.52, .60, .68, .76, .84, .91, .96),
            ((.35, .45, 0.), (.85, .40, .10), (1.45, .30, .20)),
            (.36, .52, .72), (0., .5) if use_audio else (0.,), (0., .06, .14)):
        yield {"target": target, "from_class": source, "segment_audio": use_audio,
               "gap": gap, "threshold": level, "widen": widen, "slope": slope, "discount": discount,
               "preserve": preserve, "one_half_share": share, "cross_modal_floor": floor}


def select(groups, current, target, source, use_audio):
    views = {name: build_view(item, target, source, use_audio) for name, item in groups.items()}
    before = {name: previous.compact(item, current[name]) for name, item in groups.items()}
    ch = groups["chsims_valid"]
    unseen = ~ch["base_seen_source"]
    before_unseen = previous.compact(ch, current["chsims_valid"], mask=unseen)
    counts = {"screened": 0, "cmma_target_gain": 0, "held_development_protected": 0, "all_protected": 0}
    best, final, policy, final_stats, final_unseen = None, current, None, before, before_unseen
    for pairwise in (False, True):
        for c, classifier, probability in probes(groups, views, target, source, pairwise):
            for rule in thresholds(target, source, use_audio):
                candidate = {**rule, "c": c, "classifier": classifier, "pairwise": pairwise}
                counts["screened"] += 1
                result = {name: action(item, current[name], views[name], candidate, probability[name])
                          for name, item in groups.items()}
                if not any(change.any() for _, change in result.values()):
                    continue
                stats = {name: previous.compact(groups[name], *value) for name, value in result.items()}
                cmma, train = stats["cmma_valid"], stats["cmma_train"]
                delta = cmma["recall_hits"][target] - before["cmma_valid"]["recall_hits"][target]
                counts["cmma_target_gain"] += int(delta > 0)
                strict = previous.compact(ch, *result["chsims_valid"], mask=unseen)
                if not (previous.protects(cmma, before["cmma_valid"])
                        and previous.protects(stats["chsims_valid"], before["chsims_valid"])
                        and previous.protects(strict, before_unseen)):
                    continue
                counts["held_development_protected"] += 1
                if not previous.protects(train, before["cmma_train"]):
                    continue
                novelty = strict["recall_hits"][target] - before_unseen["recall_hits"][target]
                train_delta = train["recall_hits"][target] - before["cmma_train"]["recall_hits"][target]
                if max(delta, novelty, train_delta) <= 0:
                    continue
                counts["all_protected"] += 1
                rank = (delta, novelty, cmma["source_accuracy"], cmma["macro_f1"], train_delta,
                        -cmma["changed"] - stats["chsims_valid"]["changed"])
                if best is None or rank > best:
                    best, policy, final_stats, final_unseen = rank, candidate, stats, strict
                    final = {name: v[0] for name, v in result.items()}
    return policy, final, {"from": LABELS[source], "target": LABELS[target], "tested": counts,
                            "before": before, "after": final_stats,
                            "desktop_source_disjoint": {"before": before_unseen, "after": final_unseen}}


def fit(args):
    from scripts import prepare_chsims_teacher_segment_acoustics as acoustics

    previous_model = read_json(args.previous_corroborated_model)
    expected = {"implementation": sha_file(Path(corroborated.__file__)), "prior_model_sha256": sha_file(args.visual_model),
                "previous_dynamic_model_sha256": sha_file(args.previous_dynamic_model),
                "development_sha256": sha_file(args.development),
                "supplemental_development_sha256": sha_file(args.supplemental)}
    if any(previous_model[key] != value for key, value in expected.items()):
        raise ValueError("Training requires the exact repair anchor and its development provenance")
    groups = dynamic.load_development(args.development, args.visual_model, args.supplemental)
    acoustic_jobs = args.acoustic_development.with_name("development-acoustic-jobs.json")
    acoustics.attach_development(groups, args.development, acoustic_jobs, args.acoustic_development)
    identity = read_json(args.acoustic_development)["model_identity"]
    groups = replay_repair(groups, previous_model["arms"][corroborated.REPAIR]["policy"])
    for item in groups.values():
        item["acoustic"] = sound_arrays(item["acoustic_window_records"])
    arms = {}
    for arm, use_audio in ((ARM, True), (WITHOUT_LOCAL, False)):
        current = {name: item["prior"] for name, item in groups.items()}
        policies, diagnostics = [], []
        for target, source in dynamic.STAGES:
            rule, current, result = select(groups, current, target, source, use_audio)
            diagnostics.append(result)
            if rule is not None:
                policies.append(rule)
        arms[arm] = {"policy": policies, "development": diagnostics}
        print(arm, [(s["from"], s["target"], s["tested"], [m["correct"] for m in s["after"].values()])
                    for s in diagnostics], flush=True)
    anchor = {k: previous.compact(v, v["prior"]) for k, v in groups.items()}
    coverage = {k: {"n": len(v["truth"]), "complete": int(v["eligible"].sum()),
                    "audio_pairs": int(np.isfinite(v["acoustic"]["scores"]).all(3).any(2).all(1).sum()),
                    "embedding_pairs": int(np.isfinite(v["acoustic"]["scores"][:, :, 1]).all((1, 2)).sum())}
                 for k, v in groups.items()}
    save_json(args.output, {**expected, "implementation": sha_file(Path(__file__)), "anchor_development": anchor,
                           "previous_corroborated_model_sha256": sha_file(args.previous_corroborated_model),
                           "acoustic_development_sha256": sha_file(args.acoustic_development),
                           "acoustic_development_jobs_sha256": sha_file(acoustic_jobs),
                           "acoustic_model_identity": identity, "acoustic_coverage": coverage, "arms": arms})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("development", "visual-model", "previous-dynamic-model", "previous-corroborated-model",
                "supplemental", "acoustic-development", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    with threadpool_limits(limits=4, user_api="blas"):
        fit(parser.parse_args())


if __name__ == "__main__":
    main()
