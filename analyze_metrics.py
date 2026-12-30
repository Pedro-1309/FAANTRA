import argparse
import csv
import json
import os
import numpy as np
import matplotlib.pyplot as plt


def load_raw_data(base_path):
    if base_path.endswith(".npz"):
        base_path = base_path[:-4]
    data = np.load(f"{base_path}.npz")
    with open(f"{base_path}_meta.json", "r") as f:
        meta = json.load(f)
    return data, meta


def extract_clip_events(scores_clip, target_clip, vis_clip, action_id_set, pad_index, conf_thresh, vis_filter):
    gt_events = []
    for t in range(target_clip.shape[0]):
        c_g = int(target_clip[t])
        if c_g == pad_index or c_g not in action_id_set:
            continue
        v = int(vis_clip[t])
        if vis_filter == "visible" and v != 1:
            continue
        if vis_filter == "unshown" and v != -1:
            continue
        gt_events.append((t, c_g))

    pr_events = []
    for t in range(scores_clip.shape[0]):
        vec = scores_clip[t]
        if vec.sum() <= 0:
            continue
        c_p = int(np.argmax(vec))
        conf_p = float(vec[c_p])
        if c_p in action_id_set and conf_p >= conf_thresh:
            pr_events.append((t, c_p, conf_p))

    return gt_events, pr_events


def match_clip_two_stage(gt_events, pr_events, max_dist_frames):
    matched_gt = set()
    matched_pr = set()
    pairs_same = []

    # Fase 1: stessa classe (priorità alla confidenza più alta, poi GT più vicino)
    pr_order = sorted(range(len(pr_events)), key=lambda i: pr_events[i][2], reverse=True)
    for pi in pr_order:
        t_p, c_p, _ = pr_events[pi]
        best_gi = None
        best_dist = None
        for gi, (t_g, c_g) in enumerate(gt_events):
            if gi in matched_gt or c_g != c_p:
                continue
            dist = abs(t_p - t_g)
            if dist <= max_dist_frames + 1e-9:
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_gi = gi
        if best_gi is not None:
            matched_gt.add(best_gi)
            matched_pr.add(pi)
            pairs_same.append((c_p, c_p))

    # Fase 2: classi diverse sugli eventi rimasti (priorità alla distanza minima)
    candidates = []
    for pi, (t_p, c_p, conf_p) in enumerate(pr_events):
        if pi in matched_pr:
            continue
        for gi, (t_g, c_g) in enumerate(gt_events):
            if gi in matched_gt:
                continue
            dist = abs(t_p - t_g)
            if dist <= max_dist_frames + 1e-9:
                candidates.append((dist, -conf_p, pi, gi, c_g, c_p))
    candidates.sort()

    pairs_cross = []
    for _, _, pi, gi, c_g, c_p in candidates:
        if pi in matched_pr or gi in matched_gt:
            continue
        matched_pr.add(pi)
        matched_gt.add(gi)
        pairs_cross.append((c_g, c_p))

    unmatched_gt = [gt_events[gi][1] for gi in range(len(gt_events)) if gi not in matched_gt]
    unmatched_pr = [pr_events[pi][1] for pi in range(len(pr_events)) if pi not in matched_pr]

    return pairs_same, pairs_cross, unmatched_gt, unmatched_pr


def evaluate_for_delta(data, meta, delta_sec, delta_mode, conf_thresh, vis_filter):
    effective_fps = float(meta["effective_fps"])
    pad_index = int(meta["pad_index"])
    classes_dict = meta["classes_dict"]
    excluded = set(meta.get("excluded_classes", []))

    action_ids = sorted(i for i in classes_dict.values() if i != 0 and i != pad_index and i not in excluded)
    action_id_set = set(action_ids)
    id_to_name = {v: k for k, v in classes_dict.items()}
    id_to_idx = {cid: k for k, cid in enumerate(action_ids)}
    n_act = len(action_ids)
    bg_idx = n_act
    names = [id_to_name[i] for i in action_ids] + ["BG/None"]

    max_dist_sec = (delta_sec / 2.0) if delta_mode == "soccernet" else delta_sec
    max_dist_frames = max_dist_sec * effective_fps

    # Righe = True, Colonne = Predicted
    cm = np.zeros((n_act + 1, n_act + 1), dtype=np.int64)
    videos = data["videos"]

    for idx in range(len(videos)):
        scores = data[f"pred_{idx}"]
        target = data[f"target_{idx}"]
        vis = data[f"vis_{idx}"]
        for clip_idx in range(scores.shape[0]):
            gt_events, pr_events = extract_clip_events(
                scores[clip_idx], target[clip_idx], vis[clip_idx],
                action_id_set, pad_index, conf_thresh, vis_filter
            )
            pairs_same, pairs_cross, unmatched_gt, unmatched_pr = match_clip_two_stage(
                gt_events, pr_events, max_dist_frames
            )
            for cg, cp in pairs_same:
                cm[id_to_idx[cg], id_to_idx[cp]] += 1
            for cg, cp in pairs_cross:
                cm[id_to_idx[cg], id_to_idx[cp]] += 1
            for cg in unmatched_gt:
                cm[id_to_idx[cg], bg_idx] += 1
            for cp in unmatched_pr:
                cm[bg_idx, id_to_idx[cp]] += 1

    rows = []
    total_tp = total_fp = total_fn = 0
    for k, cid in enumerate(action_ids):
        tp = int(cm[k, k])
        fn = int(cm[k, :].sum() - tp)
        fp = int(cm[:, k].sum() - tp)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append({
            "class": id_to_name[cid],
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
        })
        total_tp += tp
        total_fp += fp
        total_fn += fn

    total_support = total_tp + total_fn
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    macro_p = float(np.mean([r["precision"] for r in rows])) if rows else 0.0
    macro_r = float(np.mean([r["recall"] for r in rows])) if rows else 0.0
    macro_f1 = float(np.mean([r["f1"] for r in rows])) if rows else 0.0

    weighted_p = sum(r["precision"] * r["support"] for r in rows) / total_support if total_support > 0 else 0.0
    weighted_r = sum(r["recall"] * r["support"] for r in rows) / total_support if total_support > 0 else 0.0
    weighted_f1 = sum(r["f1"] * r["support"] for r in rows) / total_support if total_support > 0 else 0.0

    cross_class_confusions = int(cm[:n_act, :n_act].sum() - np.trace(cm[:n_act, :n_act]))

    summary = {
        "delta_sec": delta_sec,
        "delta_mode": delta_mode,
        "max_dist_sec": max_dist_sec,
        "max_dist_frames": max_dist_frames,
        "conf_thresh": conf_thresh,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "cross_class_confusions": cross_class_confusions,
    }
    return rows, summary, cm, names


def plot_confusion_matrix(cm, names, title, out_path):
    n = cm.shape[0]
    bg_idx = n - 1
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    # Maschera visiva per (BG/None, BG/None)
    masked = np.ma.array(cm_norm, mask=np.zeros_like(cm_norm, dtype=bool))
    masked.mask[bg_idx, bg_idx] = True

    cmap = plt.cm.Blues.copy()
    cmap.set_bad(color="#e6e6e6")

    fig, ax = plt.subplots(figsize=(max(9, n * 0.9), max(7.5, n * 0.78)))
    im = ax.imshow(masked, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Quota per riga (0–1)")

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=names,
        yticklabels=names,
        xlabel="Predicted",
        ylabel="True",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for r in range(n):
        for c in range(n):
            if r == bg_idx and c == bg_idx:
                ax.text(c, r, "—", ha="center", va="center", color="#666666", fontsize=10)
                continue
            val = cm[r, c]
            pct = cm_norm[r, c] * 100.0
            color = "white" if cm_norm[r, c] > 0.5 else "black"
            label = f"{val}\n({pct:.0f}%)" if r < bg_idx else f"{val}"
            ax.text(c, r, label, ha="center", va="center", color=color, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def print_report(rows, summary):
    print(
        f"\n=== Delta = {summary['delta_sec']:g}s "
        f"(mode={summary['delta_mode']}, tolleranza ±{summary['max_dist_sec']:.2f}s / ±{summary['max_dist_frames']:.2f} frame, "
        f"conf>={summary['conf_thresh']}) ==="
    )
    header = f"{'Classe':<22} {'Prec':>7} {'Rec':>7} {'F1':>7} {'TP':>6} {'FP':>6} {'FN':>6} {'Supp':>6}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['class']:<22} {r['precision']*100:6.2f}% {r['recall']*100:6.2f}% {r['f1']*100:6.2f}% "
            f"{r['tp']:>6} {r['fp']:>6} {r['fn']:>6} {r['support']:>6}"
        )
    print("-" * len(header))
    print(
        f"{'MICRO':<22} {summary['micro_precision']*100:6.2f}% {summary['micro_recall']*100:6.2f}% "
        f"{summary['micro_f1']*100:6.2f}% {summary['total_tp']:>6} {summary['total_fp']:>6} {summary['total_fn']:>6}"
    )
    print(
        f"{'MACRO':<22} {summary['macro_precision']*100:6.2f}% {summary['macro_recall']*100:6.2f}% "
        f"{summary['macro_f1']*100:6.2f}%"
    )
    print(
        f"{'WEIGHTED':<22} {summary['weighted_precision']*100:6.2f}% {summary['weighted_recall']*100:6.2f}% "
        f"{summary['weighted_f1']*100:6.2f}%"
    )
    print(f"Confusioni tra classi diverse (entro tolleranza): {summary['cross_class_confusions']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_base", type=str, help="Path base del file salvato (con o senza .npz)")
    parser.add_argument("--deltas", type=float, nargs="+", default=[1.0], help="Valori di delta in secondi")
    parser.add_argument(
        "--delta-mode",
        choices=["soccernet", "radius"],
        default="soccernet",
        help="'soccernet': |tp-tg| <= delta/2; 'radius': |tp-tg| <= delta",
    )
    parser.add_argument("--conf-thresh", type=float, default=0.0, help="Soglia minima di confidenza per le predizioni")
    parser.add_argument("--visibility", choices=["all", "visible", "unshown"], default="all")
    parser.add_argument("--out-dir", type=str, default="./analysis_out")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data, meta = load_raw_data(args.raw_base)
    summaries = []

    for d in args.deltas:
        delta_tag = f"{d:g}".replace(".", "p")
        rows, summary, cm, names = evaluate_for_delta(
            data, meta, d, args.delta_mode, args.conf_thresh, args.visibility
        )
        print_report(rows, summary)
        summaries.append(summary)

        # Salva CSV metriche per classe
        metrics_csv = os.path.join(args.out_dir, f"metrics_delta{delta_tag}.csv")
        with open(metrics_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        # Salva CSV confusion matrix grezza
        cm_csv = os.path.join(args.out_dir, f"cm_delta{delta_tag}.csv")
        with open(cm_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["true\\pred"] + names)
            for r_idx, r_name in enumerate(names):
                writer.writerow([r_name] + cm[r_idx].tolist())

        # Salva PNG confusion matrix
        cm_png = os.path.join(args.out_dir, f"cm_delta{delta_tag}.png")
        title = (
            f"Confusion Matrix ({meta['split']}) — delta={d:g}s "
            f"(±{summary['max_dist_sec']:.2f}s, conf≥{args.conf_thresh})"
        )
        plot_confusion_matrix(cm, names, title, cm_png)

    # Riepilogo tra tutti i delta
    summary_csv = os.path.join(args.out_dir, "summary_by_delta.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print(f"\nFile salvati in: {args.out_dir}")


if __name__ == "__main__":
    main()