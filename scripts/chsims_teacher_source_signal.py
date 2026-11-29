"""Learn clip-level sentiment directly from transcription embeddings, speech and prosodic trajectories."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import chsims_teacher_cmma_transition_review as previous
from scripts.chsims_teacher_cmma_review import read_json, save_json, sha_file

ARM = "cmma_source_signal"
WITHOUT_PROSODY = "cmma_source_signal_without_prosody"
WITHOUT_TEXT = "cmma_source_signal_without_qwen_text"
MODES = (ARM, WITHOUT_PROSODY, WITHOUT_TEXT)
BRANCHES = {ARM: ("text", "speech", "prosody"), WITHOUT_PROSODY: ("text", "speech"),
            WITHOUT_TEXT: ("speech", "prosody")}
CLASS_NAMES = ("negative", "neutral", "positive")


def prosodic_trajectory(pcm):
    """Describe energy, periodicity, estimated F0 and spectrum in three actual waveform thirds."""
    pcm = np.asarray(pcm, dtype=np.float32)
    if pcm.ndim != 1 or not np.isfinite(pcm).all():
        raise ValueError("Expected finite mono 16 kHz audio")
    # The three quarters of each Hann window overlap. Decimation averages sample pairs.
    paired = pcm[:len(pcm) // 2 * 2].reshape(-1, 2).mean(1)
    if len(paired) < 512:
        paired = np.pad(paired, (0, 512 - len(paired)))
    frames = np.lib.stride_tricks.sliding_window_view(paired, 512)[::128]
    frames = frames - frames.mean(1, keepdims=True)
    energy = 10 * np.log10(np.maximum(np.mean(frames ** 2, axis=1), 1e-10))
    tapered = frames * np.hanning(512).astype(np.float32)
    power = abs(np.fft.rfft(tapered, n=1024)) ** 2
    spectrum = power / np.maximum(power.sum(1, keepdims=True), 1e-12)
    # Normalize autocorrelation for both endpoint energies to suppress octave errors.
    autocorr = np.fft.irfft(abs(np.fft.rfft(frames, n=1024)) ** 2, n=1024)
    lag = np.arange(18, 124)
    summed = np.column_stack((np.zeros(len(frames)), (frames ** 2).cumsum(1)))
    norm = np.sqrt(np.maximum(summed[:, 512 - lag] * (summed[:, -1:] - summed[:, lag]), 1e-12))
    corr = np.clip(autocorr[:, lag] / norm, -1., 1.)
    peaks = (corr[:, 1:-1] >= corr[:, :-2]) & (corr[:, 1:-1] >= corr[:, 2:])
    admissible = peaks & (corr[:, 1:-1] >= .90 * corr.max(1, keepdims=True))
    peak = np.where(admissible.any(1), 1 + admissible.argmax(1), corr.argmax(1))
    harmonic = corr[np.arange(len(peak)), peak]
    # Semitones relative to 100 Hz. Unvoiced frames carry no pitch value.
    pitch = 12. * np.log2(80. / lag[peak])
    active = energy > max(-65., np.percentile(energy, 90) - 32.)
    voiced = active & (harmonic >= .52)
    flux = np.r_[0., np.abs(np.diff(np.sqrt(spectrum), axis=0)).sum(1)]
    zcr = np.mean(np.signbit(frames[:, :-1]) != np.signbit(frames[:, 1:]), axis=1)
    descriptors = (energy, harmonic, pitch, spectrum[:, :64].sum(1), spectrum[:, 64:192].sum(1),
                   spectrum[:, 192:].sum(1), flux, zcr)
    def summarize(indices):
        self_present = len(indices) > 0
        result = [np.mean(active[indices]) if self_present else 0., np.mean(voiced[indices]) if self_present else 0.]
        for value in descriptors:
            used = indices[voiced[indices]] if value is pitch else indices[active[indices]]
            quantiles = np.percentile(value[used], [15, 50, 85]) if len(used) else np.zeros(3)
            result.extend((quantiles[1], quantiles[2] - quantiles[0]))
        return np.array(result)
    indices = np.arange(len(frames))
    thirds = [summarize(span) for span in np.array_split(indices, 3)]
    return np.concatenate(([np.log1p(len(pcm) / 16000)], summarize(indices), *thirds, thirds[2] - thirds[0])).astype(np.float32)


def load_features(rows, roots):
    """Read only frozen encoders' ASR-text, speech vector and PCM. IDs locate media only."""
    if isinstance(roots, (str, Path)):
        roots = [roots]
    roots = tuple(map(Path, roots))
    result = {name: [] for name in ("text", "speech", "prosody", "valid")}
    for row in rows:
        key = row if isinstance(row, (str, np.str_)) else row["id"]
        if not key or Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError("Invalid media cache key")
        rel = key + ".npz"
        root = next((base for base in roots if (base / "media" / rel).is_file()
                     and (base / "representations" / rel).is_file()), None)
        if root is None:
            raise FileNotFoundError(f"Missing registered upstream evidence for {key}")
        with np.load(root / "representations" / rel, allow_pickle=False) as latent:
            text = np.asarray(latent["text_context"], dtype=np.float32) if "text_context" in latent else np.empty(0)
        with np.load(root / "media" / rel, allow_pickle=False) as media:
            speech = media["speech"] if "speech" in media else np.empty(0)
            pcm = media["pcm"] if "pcm" in media else np.empty(0)
            import json
            has_text = bool(json.loads(str(media["info"]))["text"].strip())
        valid = bool(len(pcm) >= 1600 and has_text and speech.shape == (768,) and text.shape == (2048,)
                     and np.isfinite(text).all() and np.isfinite(speech).all()
                     and np.linalg.norm(speech) > 1e-6 and np.linalg.norm(text) > 1e-6)
        result["valid"].append(valid)
        result["text"].append(text if valid else np.zeros(2048, dtype=np.float32))
        result["speech"].append(speech if valid else np.zeros(768, dtype=np.float32))
        result["prosody"].append(prosodic_trajectory(pcm))
    return {name: np.asarray(values) for name, values in result.items()}


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-8)


def fit_scaler(x, use):
    center = x[use].mean(0)
    scale = x[use].std(0)
    return {"center": center.tolist(), "scale": np.maximum(scale, max(1e-5, .20 * np.median(scale))).tolist()}


def design(features, scalers, blocks):
    vectors = []
    for block in blocks:
        cfg = scalers[block]
        x = np.asarray(features[block], dtype=float)
        centered = (x - cfg["center"]) / cfg["scale"]
        # Use bounded channel normalization so a single recording artifact cannot set the scale.
        vectors.append(normalized(np.clip(centered, -4., 4.)))
    return np.column_stack(vectors) / np.sqrt(len(blocks))


def train_head(x, gold, sources, c):
    _, source, sizes = np.unique(sources, return_inverse=True, return_counts=True)
    counts = np.bincount(gold, minlength=3)
    weight = (sizes[source] ** -.65) * (counts[gold] ** -.45)
    learner = LogisticRegression(C=c, max_iter=450, tol=1.e-5)
    learner.fit(x, gold, sample_weight=weight / weight.mean())
    if learner.classes_.tolist() != [0, 1, 2]:
        raise ValueError("The development training batch must contain all three classes")
    return {"coefficient": learner.coef_.tolist(), "intercept": learner.intercept_.tolist()}


def head_scores(x, head):
    return softmax(x @ np.asarray(head["coefficient"]).T + head["intercept"], axis=1)


def infer(policy, streams, base_probabilities, feature_rows):
    x = design(feature_rows, policy["scalers"], policy["blocks"])
    raw = head_scores(x, policy["head"])
    return combine(policy["route"], raw, base_probabilities,
                   feature_rows["valid"] & np.asarray(streams["eligible"], dtype=bool), x, policy["domain"])


def domain_score(x, domain):
    """Source-domain recording proximity is computed from observed signals only."""
    return x @ np.asarray(domain["direction"]) + domain["intercept"]


def combine(route, raw, base, valid, x, domain):
    if route is None:
        return base.copy()
    region = domain_score(x, domain) >= route["domain_floor"]
    best = np.argmax(raw, axis=1)
    blend = (1. - route["mix"]) * base + route["mix"] * raw
    support = raw.max(1)
    accepted = valid & region & (support >= route["confidence"]) & np.isin(best, route["targets"])
    return np.where(accepted[:, None], blend, base)


def compact(gold, scores, sources):
    # Retain abstentions in denominators; masked scores have no correct class.
    answer = np.where(np.isfinite(scores).all(1), np.argmax(np.nan_to_num(scores), axis=1), -1)
    matrix = np.zeros((3, 4), int)
    np.add.at(matrix, (gold, np.where(answer < 0, 3, answer)), 1)
    hit = np.diag(matrix[:, :3])
    denom = matrix.sum(1) + matrix[:, :3].sum(0)
    _, i, n = np.unique(sources, return_inverse=True, return_counts=True)
    source_acc = np.bincount(i, weights=(answer == gold), minlength=len(n)) / n
    return {"n": len(gold), "correct": int(hit.sum()), "recall_counts": hit.tolist(),
            "macro_f1": float(np.mean(np.divide(2. * hit, denom, out=np.zeros(3), where=denom > 0))),
            "source_accuracy": float(source_acc.mean()), "confusion": matrix.tolist()}

def load_development(runtime, cache_directory):
    from scripts import prepare_chsims_teacher_segment_acoustics as sound
    from scripts import prepare_cmma_temporal_sources as supplement

    paths = {"development": runtime / "cmma-desktop-visual-development/development.json",
             "visual": runtime / "cmma-window-vision/visual-confirmation.json",
             "added_visual": runtime / "cmma-dynamic-neutral-development/development-visual-evidence.json",
             "acoustic": runtime / "cmma-segment-acoustic-development/development-acoustic-evidence.json",
             "additional": runtime / "cmma-temporal-development/temporal-development.json",
             "repair": runtime / "cmma-corroborated-guard/corroborated-policy.json",
             "temporal": runtime / "cmma-temporal-head/temporal-head-policy.json",
             "polarity": runtime / "cmma-temporal-polarity/temporal-polarity-policy.json",
             "transition": runtime / "cmma-transition-review/transition-policy.json"}
    old = previous.temporal.dynamic.load_development(paths["development"], paths["visual"], paths["added_visual"])
    sound.attach_development(old, paths["development"], paths["acoustic"].with_name("development-acoustic-jobs.json"), paths["acoustic"])
    added, _ = supplement.read_temporal_development(paths["additional"])
    former = read_json(paths["transition"])["arms"][previous.ARM]["policy"]
    repair = read_json(paths["repair"])["arms"][previous.temporal.repair.REPAIR]["policy"]
    temporal = read_json(paths["temporal"])["arms"][previous.temporal.ORDERED]["policy"]
    polarity = read_json(paths["polarity"])["arms"][previous.polarity.ARM]["policy"]
    groups = {}
    for name, chunks in {"cmma_train": [old["cmma_train"], added["train"]],
                         "cmma_valid": [old["cmma_valid"]], "cmma_valid_extra": [added["valid"]],
                         "chsims_valid": [old["chsims_valid"]]}.items():
        keys = ("ids", "truth", "sources", "eligible", "base_seen_source")
        groups[name] = {k: np.concatenate([np.asarray(item[k]) for item in chunks]) for k in keys}
        if name != "cmma_train":
            groups[name]["previous"] = np.concatenate([previous.infer(item, former, repair, temporal, polarity)
                                                      for item in chunks])
        ids = groups[name]["ids"]
        phase = "train" if name == "cmma_train" else "valid"
        roots = [runtime / "full"] if name == "chsims_valid" else sorted(runtime.glob("cmma-*development*/" + phase))
        data = load_features(ids, roots)
        groups[name]["features"] = data
        print("Extracted physical and latent development inputs", name, len(ids), int(data["valid"].sum()), flush=True)
    all_sets = [set(item["sources"]) for item in groups.values()]
    if any(a & b for i, a in enumerate(all_sets) for b in all_sets[i+1:]):
        raise ValueError("Source leakage across development groups")
    return groups, {key: sha_file(path) for key, path in paths.items()}


def train_domain(x, sources, ch, calibration):
    if not calibration.any():
        raise ValueError("No legacy development sources usable for domain calibration")
    labeled = np.r_[np.ones(len(x), dtype=int), np.zeros(int(calibration.sum()), dtype=int)]
    domain = LogisticRegression(C=10., max_iter=350, class_weight="balanced")
    domain.fit(np.concatenate((x, ch[calibration])), labeled)
    return {"direction": domain.coef_[0].tolist(), "intercept": float(domain.intercept_[0])}


def valid_views(groups):
    ch = groups["chsims_valid"]
    if not len(set(ch["sources"][~ch["base_seen_source"]])):
        raise ValueError("No source-held CH-SIMS validation available")
    calibration = np.isin(ch["sources"], sorted(previous.polarity.calibration_groups(ch)))
    # The only CH recordings used to estimate corpus proximity do not enter tuning scores.
    views = {key: np.ones(len(item["truth"]), dtype=bool) for key, item in groups.items() if key != "cmma_train"}
    views["chsims_valid"] &= ~calibration
    views["chsims_unseen"] = ~ch["base_seen_source"]
    return calibration, views


def tune(name, groups, development_predictions):
    blocks = BRANCHES[name]
    train = groups["cmma_train"]
    used = train["features"]["valid"] & train["eligible"]
    scalers = {b: fit_scaler(train["features"][b], used) for b in blocks}
    matrices = {k: design(group["features"], scalers, blocks) for k, group in groups.items()}
    calibration, views = valid_views(groups)
    ch = groups["chsims_valid"]
    domain = train_domain(matrices["cmma_train"][used], train["sources"][used], matrices["chsims_valid"],
                          calibration & ch["features"]["valid"])
    baseline = {k: compact(groups["chsims_valid" if k == "chsims_unseen" else k]["truth"][mask],
                           groups["chsims_valid" if k == "chsims_unseen" else k]["previous"][mask],
                           groups["chsims_valid" if k == "chsims_unseen" else k]["sources"][mask]) for k, mask in views.items()}
    stats = {"tested": 0, "protected": 0}
    selected = None
    top = None
    valid_names = [k for k in groups if k != "cmma_train"]
    for c in (2., 12., 64.):
        head = train_head(matrices["cmma_train"][used], train["truth"][used], train["sources"][used], c)
        raw = {k: head_scores(matrices[k], head) for k in valid_names}
        for mix, confidence, floor, targets in product((.45, .65, .85, 1.), (.45, .55, .65, .75, .85),
                                                       (-100., 0., 1.5, 3., 5.),
                                                       ((0, 1, 2), (1,), (0, 2))):
            route = {"mix": mix, "confidence": confidence, "domain_floor": floor, "targets": list(targets)}
            pred = {k: combine(route, raw[k], groups[k]["previous"], groups[k]["features"]["valid"] & groups[k]["eligible"],
                               matrices[k], domain) for k in valid_names}
            metrics = {}
            for k, mask in views.items():
                source = "chsims_valid" if k == "chsims_unseen" else k
                item = groups[source]
                metrics[k] = compact(item["truth"][mask], pred[source][mask], item["sources"][mask])
            stats["tested"] += 1
            if any(metrics[k]["correct"] < baseline[k]["correct"] or metrics[k]["macro_f1"] + 1.e-12 < baseline[k]["macro_f1"]
                   for k in views):
                continue
            if any(np.any(np.array(metrics[k]["recall_counts"]) < baseline[k]["recall_counts"])
                   for k in ("chsims_valid", "chsims_unseen")):
                continue
            cmma = ("cmma_valid", "cmma_valid_extra")
            totals = sum(np.subtract(metrics[k]["recall_counts"], baseline[k]["recall_counts"]) for k in cmma)
            if np.any(totals < 0):
                continue
            stats["protected"] += 1
            rank = (sum(metrics[k]["source_accuracy"] - baseline[k]["source_accuracy"] for k in valid_names),
                    sum(metrics[k]["macro_f1"] - baseline[k]["macro_f1"] for k in valid_names),
                    sum(metrics[k]["correct"] - baseline[k]["correct"] for k in valid_names))
            if rank[0] > 0. and (top is None or rank > top):
                top = rank
                selected = (route, metrics, head, raw, pred, c)
        if selected is None:
            fallback = (None, baseline, head, raw, {k: groups[k]["previous"] for k in valid_names}, c)
    route, measured, head, raw, pred, c = selected if selected else fallback
    standalone = {}
    for k in valid_names:
        group = groups[k]
        allowed = group["eligible"] & group["features"]["valid"]
        standalone[k] = compact(group["truth"][allowed], raw[k][allowed], group["sources"][allowed])
        previous_labels, labels = [np.where(np.isfinite(matrix).all(1), matrix.argmax(1), -1)
                                   for matrix in (group["previous"], pred[k])]
        development_predictions[k][name] = {"previous": previous_labels.tolist(), "candidate": labels.tolist(),
                                            "raw": np.where(allowed, raw[k].argmax(1), -1).tolist(),
                                            "eligible": allowed.tolist()}
    return {"policy": {"blocks": list(blocks), "scalers": scalers, "head": head, "domain": domain, "route": route},
            "development": {"train_rows": int(used.sum()), "train_sources": len(set(train["sources"][used])),
                            "train_labels": np.bincount(train["truth"][used], minlength=3).tolist(),
                            "ch_unlabeled_domain_rows": int((calibration & ch["features"]["valid"]).sum()),
                            "ch_unlabeled_domain_sources": len(set(ch["sources"][calibration & ch["features"]["valid"]])),
                            "c": c, "counts": stats, "before": baseline, "after": measured, "upstream_standalone": standalone}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        previous.temporal.torch.set_num_threads(2)
        groups, hashes = load_development(args.runtime, args.output.parent)
        records = {name: {"ids": data["ids"].tolist(), "truth": data["truth"].tolist()}
                   for name, data in groups.items() if name != "cmma_train"}
        arms = {}
        for name in MODES:
            arms[name] = tune(name, groups, records)
            arm = arms[name]
            print("Trained", name, arm["policy"]["route"], arm["development"]["counts"],
                  {k: v["correct"] for k,v in arm["development"]["after"].items()}, flush=True)
        save_json(args.output.parent / "development-predictions.json", records)
        save_json(args.output, {"implementation": sha_file(Path(__file__)), "development_inputs": hashes,
                                "development_predictions_sha256": sha_file(args.output.parent / "development-predictions.json"),
                                "scope": "complete_input_only", "arms": arms})
        print("Frozen", args.output, sha_file(args.output), flush=True)


if __name__ == "__main__":
    main()


