import argparse
import csv
import fnmatch
import json
import os
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt


def collect_json_files(input_path, pattern):
    if os.path.isfile(input_path):
        return [input_path]
    if os.path.isdir(input_path):
        matched = []
        for root, _, files in os.walk(input_path):
            for fname in sorted(files):
                if fnmatch.fnmatch(fname.lower(), pattern.lower()):
                    matched.append(os.path.join(root, fname))
        if not matched:
            raise ValueError(
                f"Nessun file trovato in '{input_path}' con pattern '{pattern}'. "
                f"Prova a specificare --pattern '*.json' o il percorso esatto del file."
            )
        return sorted(matched)
    raise FileNotFoundError(f"Percorso non trovato: {input_path}")


def load_class_txt(class_txt_path):
    """Restituisce dizionario {nome_classe: id} (id 1..N; esclude eventuale 0=background)."""
    class_to_id = {}
    with open(class_txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    if not lines:
        return class_to_id

    first_parts = lines[0].split(maxsplit=1)
    has_ids = len(first_parts) == 2 and first_parts[0].isdigit()

    for idx, line in enumerate(lines, start=1):
        if has_ids:
            cid_str, name = line.split(maxsplit=1)
            cid = int(cid_str)
            if cid == 0:
                continue
            class_to_id[name.strip()] = cid
        else:
            class_to_id[line] = idx
    return class_to_id


def count_annotations(files):
    stats = defaultdict(lambda: {
        "obs": 0, "ant": 0,
        "obs_vis": 0, "obs_unsh": 0, "obs_other": 0,
        "ant_vis": 0, "ant_unsh": 0, "ant_other": 0,
    })
    total_files_used = 0
    total_clips = 0
    empty_obs_clips = 0
    empty_ant_clips = 0

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "videos" not in data:
            print(f"[Skip] Formato non riconosciuto (manca 'videos'): {fpath}")
            continue
        total_files_used += 1

        for clip in data["videos"]:
            total_clips += 1
            anns = clip.get("annotations", {})
            obs_list = anns.get("observation", [])
            ant_list = anns.get("anticipation", [])

            if len(obs_list) == 0:
                empty_obs_clips += 1
            if len(ant_list) == 0:
                empty_ant_clips += 1

            for sec_key, ann_list in (("obs", obs_list), ("ant", ant_list)):
                for ann in ann_list:
                    label = ann["label"].strip()
                    vis = (ann.get("visibility") or "unknown").strip().lower()
                    stats[label][sec_key] += 1
                    if vis == "visible":
                        stats[label][f"{sec_key}_vis"] += 1
                    elif vis in ("not shown", "unshown"):
                        stats[label][f"{sec_key}_unsh"] += 1
                    else:
                        stats[label][f"{sec_key}_other"] += 1

    return stats, total_files_used, total_clips, empty_obs_clips, empty_ant_clips


def get_section_counts(entry, section):
    if section == "anticipation":
        return entry["ant"], entry["ant_vis"], entry["ant_unsh"], entry["ant_other"]
    if section == "observation":
        return entry["obs"], entry["obs_vis"], entry["obs_unsh"], entry["obs_other"]
    return (
        entry["obs"] + entry["ant"],
        entry["obs_vis"] + entry["ant_vis"],
        entry["obs_unsh"] + entry["ant_unsh"],
        entry["obs_other"] + entry["ant_other"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=str, help="Singolo file JSON/TXT oppure cartella con i JSON")
    parser.add_argument("--pattern", type=str, default="labels-ball*.json",
                        help="Pattern file se input_path è una cartella (default: labels-ball*.json)")
    parser.add_argument("--section", choices=["anticipation", "observation", "both"], default="anticipation",
                        help="Quale blocco di annotazioni plottare (default: anticipation)")
    parser.add_argument("--class-txt", type=str, default=None,
                        help="Opzionale: data/soccernetballanticipation/class.txt per includere gli ID")
    parser.add_argument("--config", type=str, default=None,
                        help="Opzionale: config JSON per affiancare class_weights (richiede --class-txt)")
    parser.add_argument("--log", action="store_true", help="Usa scala logaritmica sull'asse Y")
    parser.add_argument("--out-dir", type=str, default="./analysis_gt")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = collect_json_files(args.input_path, args.pattern)
    stats, n_files, n_clips, empty_obs, empty_ant = count_annotations(files)

    if n_files == 0:
        raise RuntimeError("Nessun file JSON valido con chiave 'videos' trovato.")

    class_to_id = load_class_txt(args.class_txt) if args.class_txt else {}
    class_to_id_upper = {k.upper(): v for k, v in class_to_id.items()}

    class_weights = None
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            class_weights = json.load(f).get("class_weights")
        if not args.class_txt:
            print("[Nota] --config specificato senza --class-txt: class_weights non verrà associato per evitare errori d'indice.")
        elif class_weights is not None and len(class_weights) != len(class_to_id) + 1:
            print(
                f"[Attenzione] len(class_weights)={len(class_weights)} vs "
                f"len(class.txt)+1={len(class_to_id)+1}: verifica manualmente gli indici."
            )

    # Unisce le classi presenti nel GT con quelle eventualmente a 0 in class.txt
    all_labels = sorted(set(stats.keys()) | set(class_to_id.keys()))
    rows = []
    for label in all_labels:
        entry = stats[label]
        active, vis, unsh, oth = get_section_counts(entry, args.section)
        cid = class_to_id.get(label, class_to_id_upper.get(label.upper()))
        weight = ""
        if class_weights is not None and cid is not None and cid < len(class_weights):
            weight = class_weights[cid]
        rows.append({
            "class": label,
            "id": cid if cid is not None else "",
            "count": active,
            "obs": entry["obs"],
            "ant": entry["ant"],
            "visible": vis,
            "not_shown": unsh,
            "other_vis": oth,
            "config_weight": weight,
        })

    # Ordina per occorrenze decrescenti nella sezione scelta
    rows.sort(key=lambda r: r["count"], reverse=True)
    total_active = sum(r["count"] for r in rows)
    max_count = max((r["count"] for r in rows), default=0)

    for r in rows:
        r["pct"] = round((r["count"] / total_active * 100.0) if total_active > 0 else 0.0, 4)
        r["ratio_to_max"] = round((max_count / r["count"]), 3) if r["count"] > 0 else ""

    # Stampa report a terminale
    print(f"\n=== Ground Truth Class Distribution ({args.section}) ===")
    print(
        f"File letti: {n_files} | Clip totali: {n_clips} | "
        f"Clip con observation vuota: {empty_obs} ({(empty_obs / n_clips * 100) if n_clips else 0:.1f}%) | "
        f"Clip con anticipation vuota: {empty_ant} ({(empty_ant / n_clips * 100) if n_clips else 0:.1f}%)"
    )
    print(f"Eventi totali ({args.section}): {total_active}")

    show_id = bool(class_to_id)
    show_w = show_id and (class_weights is not None)
    header = f"{'Classe':<26}"
    if show_id:
        header += f" {'ID':>3}"
    header += f" {'Count':>7} {'%':>7} {'Ratio':>8} {'Obs':>7} {'Ant':>7} {'Vis':>7} {'Unsh':>7}"
    if show_w:
        header += f" {'Weight':>7}"
    print("\n" + header)
    print("-" * len(header))

    for r in rows:
        ratio_str = f"{r['ratio_to_max']:.1f}x" if r["ratio_to_max"] != "" else "inf"
        line = f"{r['class']:<26}"
        if show_id:
            line += f" {str(r['id']):>3}"
        line += (
            f" {r['count']:>7} {r['pct']:6.2f}% {ratio_str:>8} "
            f"{r['obs']:>7} {r['ant']:>7} {r['visible']:>7} {r['not_shown']:>7}"
        )
        if show_w:
            line += f" {str(r['config_weight']):>7}"
        print(line)

    # Salva CSV
    csv_path = os.path.join(args.out_dir, f"gt_class_dist_{args.section}.csv")
    if rows:
        fieldnames = ["class", "id", "count", "pct", "ratio_to_max", "obs", "ant", "visible", "not_shown", "other_vis", "config_weight"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Crea grafico a barre
    names = [r["class"] for r in rows]
    vals = [r["count"] for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(10.5, len(names) * 1.1), 6.4))

    if args.section == "both":
        obs_vals = np.array([r["obs"] for r in rows])
        ant_vals = np.array([r["ant"] for r in rows])
        ax.bar(x, obs_vals, label="Observation", color="#2b6cb0")
        ax.bar(x, ant_vals, bottom=obs_vals, label="Anticipation", color="#ed8936")
        ax.legend()
    else:
        vis_vals = np.array([r["visible"] for r in rows])
        unsh_vals = np.array([r["not_shown"] for r in rows])
        oth_vals = np.array([r["other_vis"] for r in rows])
        ax.bar(x, vis_vals, label="Visible", color="#2b6cb0")
        ax.bar(x, unsh_vals, bottom=vis_vals, label="Not shown / Unshown", color="#ed8936")
        if oth_vals.sum() > 0:
            ax.bar(x, oth_vals, bottom=vis_vals + unsh_vals, label="Altra visibilità", color="#a0aec0")
        ax.legend()

    if args.log:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8, top=max(max_count * 2.2, 10))
    else:
        ax.set_ylim(0, max_count * 1.18 if max_count > 0 else 1)

    for i, r in enumerate(rows):
        count = r["count"]
        if args.log and count <= 0:
            continue
        y_pos = count * 1.09 if args.log else count + max_count * 0.015
        ax.text(i, y_pos, f"{count}\n({r['pct']:.1f}%)", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Eventi unici (scala log)" if args.log else "Eventi unici")
    ax.set_title(
        f"Distribuzione classi Ground Truth — {args.section}\n"
        f"File: {n_files} | Clip: {n_clips} | Eventi totali: {total_active}"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    png_suffix = "_log" if args.log else ""
    png_path = os.path.join(args.out_dir, f"gt_class_hist_{args.section}{png_suffix}.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    print(f"\nSalvati:\n- {png_path}\n- {csv_path}")


if __name__ == "__main__":
    main()