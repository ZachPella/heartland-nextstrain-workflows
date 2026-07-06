# CELL 1 — Install dependencies
!pip install baltic -q
# CELL 2 — Upload files for all three segments
from google.colab import files

SEGMENTS = {}

for seg in ["S", "M", "L"]:
    print(f"\nUpload {seg}_heartland.json from the auspice/ folder")
    up_json = files.upload()
    json_file = list(up_json.keys())[0]

    print(f"Upload {seg} metadata TSV")
    up_meta = files.upload()
    meta_file = list(up_meta.keys())[0]

    SEGMENTS[seg] = {
        "json": json_file,
        "metadata": meta_file,
        "title": f"Heartland Virus — {seg} Segment Timetree",
        "prefix": f"HRTV_{seg}_segment_timetree",
    }

print("\nFiles loaded:")
for seg, paths in SEGMENTS.items():
    print(seg, paths)
# CELL 3 — Imports, helpers, and color maps
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from google.colab import files as colab_files

# Colors copied from your Nextstrain-style colors.tsv
COUNTRY_COLORS = {
    "USA": "#1f77b4",
    "CHN": "#ff7f0e",
}

STATE_COLORS_FULL = {
    "USA/Massachusetts": "#240046",
    "USA/Rhode-Island": "#240046",
    "USA/Maryland": "#5a189a",
    "USA/Michigan": "#9d4edd",
    "USA/Wisconsin": "#0d47a1",
    "USA/Minnesota": "#2196f3",
    "USA/Iowa": "#bbdefb",
    "USA/South-Dakota": "#006400",
    "USA/Nebraska": "#95d5b2",
    "USA/Kansas": "#ffba08",
    "USA/Oklahoma": "#f08080",
    "USA/Tennessee": "#40916c",
    "USA/South-Carolina": "#03071e",
    "USA/Florida": "#6a040f",
    "USA/North-Carolina": "#9d0208",
    "USA/Virginia": "#d00000",
    "USA/Alabama": "#e85d04",
    "USA/Texas": "#f48c06",
    "USA/Missouri": "#5a189a",
    "USA/Georgia": "#e85d04",
    "USA/New-York": "#2196f3",
    "USA/Kentucky": "#9d0208",
    "Other": "#808080",
}

DEFAULT_COLOR = STATE_COLORS_FULL["Other"]
CI_COLOR = "#2ca02c"

# For prettier labels on plotted tips / legends.
def pretty_location(value):
    value = str(value)
    if value.startswith("USA/"):
        return value.replace("USA/", "").replace("-", " ")
    return value.replace("-", " ")

# Handles metadata that may be tab-delimited or whitespace-delimited.
def read_metadata(path):
    try:
        meta = pd.read_csv(path, sep="	")
        if meta.shape[1] == 1:
            meta = pd.read_csv(path, sep=r"\s+", engine="python")
    except Exception:
        meta = pd.read_csv(path, sep=r"\s+", engine="python")
    return meta

# Expected metadata columns are strain, date, country, state.
def get_strain_column(meta):
    for col in ["strain", "name", "accession", "id"]:
        if col in meta.columns:
            return col
    return meta.columns[0]

# Use the full Nextstrain-style state path when available, e.g. USA/Nebraska.
def parse_location(row):
    country = str(row.get("country", "")).strip()
    state = str(row.get("state", "")).strip()

    if state and state.lower() != "nan":
        if state in STATE_COLORS_FULL:
            return state
        if country and "/" not in state:
            candidate = f"{country}/{state}"
            if candidate in STATE_COLORS_FULL:
                return candidate
        return state

    if country in COUNTRY_COLORS:
        return country

    return "Other"

# Optional display-name cleanup.
NAME_REMAP = {
    "NC_024495_NE": "UNMC024495",
}

print("Helpers and colors loaded.")
# CELL 4 — Core plotting function
# This version keeps the ORIGINAL CI behavior:
#   - plot all confidence/date bars from 2009 onward
#   - additionally plot ONLY the immediate Nebraska split CI
#   - do NOT plot extra rootward/before-Nebraska CIs

def load_tree_layout(auspice_file, meta_file):
    meta = read_metadata(meta_file)
    strain_col = get_strain_column(meta)
    meta["plot_location"] = meta.apply(parse_location, axis=1)

    strain_location = dict(zip(meta[strain_col], meta["plot_location"]))
    metadata_tips = set(meta[strain_col])

    with open(auspice_file) as f:
        auspice = json.load(f)

    node_dates = {}
    node_confidence = {}

    def extract_dates(node):
        name = node.get("name")
        num_date = node.get("node_attrs", {}).get("num_date", {})

        if name and isinstance(num_date, dict) and "value" in num_date:
            node_dates[name] = num_date["value"]

        if name and isinstance(num_date, dict) and "confidence" in num_date:
            conf = num_date["confidence"]
            if isinstance(conf, list) and len(conf) == 2:
                node_confidence[name] = conf

        for child in node.get("children", []):
            extract_dates(child)

    extract_dates(auspice["tree"])

    y_positions = {}
    tip_counter = [0]

    def assign_y(node):
        children = node.get("children", [])

        if not children:
            y_positions[node["name"]] = tip_counter[0]
            tip_counter[0] += 1
        else:
            for child in children:
                assign_y(child)

            child_ys = [y_positions[c["name"]] for c in children]
            y_positions[node["name"]] = (min(child_ys) + max(child_ys)) / 2.0

    assign_y(auspice["tree"])

    parent_map = {}
    children_map = {}

    def build_maps(node, parent_name=None):
        name = node["name"]
        children = node.get("children", [])

        parent_map[name] = parent_name
        children_map[name] = [c["name"] for c in children]

        for child in children:
            build_maps(child, name)

    build_maps(auspice["tree"])

    # Rename selected labels everywhere after parsing.
    metadata_tips = {NAME_REMAP.get(n, n) for n in metadata_tips}
    strain_location = {NAME_REMAP.get(k, k): v for k, v in strain_location.items()}
    node_dates = {NAME_REMAP.get(k, k): v for k, v in node_dates.items()}
    node_confidence = {NAME_REMAP.get(k, k): v for k, v in node_confidence.items()}
    y_positions = {NAME_REMAP.get(k, k): v for k, v in y_positions.items()}

    parent_map = {
        NAME_REMAP.get(k, k): NAME_REMAP.get(v, v) if v else None
        for k, v in parent_map.items()
    }

    children_map = {
        NAME_REMAP.get(k, k): [NAME_REMAP.get(c, c) for c in kids]
        for k, kids in children_map.items()
    }

    final_tips = {name for name, kids in children_map.items() if not kids}
    tip_names = metadata_tips & final_tips
    internal_names = [name for name, kids in children_map.items() if kids]

    missing_from_tree = sorted(metadata_tips - final_tips)
    missing_from_metadata = sorted(final_tips - metadata_tips)

    return {
        "meta": meta,
        "strain_col": strain_col,
        "strain_location": strain_location,
        "metadata_tips": metadata_tips,
        "final_tips": final_tips,
        "tip_names": tip_names,
        "internal_names": internal_names,
        "node_dates": node_dates,
        "node_confidence": node_confidence,
        "y_positions": y_positions,
        "parent_map": parent_map,
        "children_map": children_map,
        "missing_from_tree": missing_from_tree,
        "missing_from_metadata": missing_from_metadata,
    }


def find_nebraska_split_nodes(tip_names, parent_map, strain_location, node_dates):
    """
    Finds Nebraska tip(s), then gets their immediate parent node.
    That immediate parent is the Nebraska split node we want to force-plot.
    """

    nebraska_tips = []
    nebraska_split_nodes = []

    for tip in tip_names:
        location = strain_location.get(tip, "Other")
        pretty = pretty_location(location)

        if location == "USA/Nebraska" or pretty == "Nebraska" or "Nebraska" in pretty:
            nebraska_tips.append(tip)

            parent = parent_map.get(tip)
            if parent is not None:
                nebraska_split_nodes.append(parent)

    # Remove duplicates.
    nebraska_split_nodes = list(dict.fromkeys(nebraska_split_nodes))

    return nebraska_tips, nebraska_split_nodes


def plot_segment(seg, auspice_file, meta_file, title, prefix):
    layout = load_tree_layout(auspice_file, meta_file)

    tip_names = layout["tip_names"]
    node_dates = layout["node_dates"]
    node_confidence = layout["node_confidence"]
    y_positions = layout["y_positions"]
    parent_map = layout["parent_map"]
    children_map = layout["children_map"]
    internal_names = layout["internal_names"]
    strain_location = layout["strain_location"]

    print(f"\n===== {seg} segment =====")
    print("Metadata rows:", len(layout["metadata_tips"]))
    print("Final Auspice tips:", len(layout["final_tips"]))
    print("Plotted metadata-matched tips:", len(tip_names))
    print("Nodes with dates:", len(node_dates))
    print("Nodes with date confidence:", len(node_confidence))

    if layout["missing_from_tree"]:
        print("WARNING — in metadata but not final tree:")
        for x in layout["missing_from_tree"]:
            print("  ", x)

    if layout["missing_from_metadata"]:
        print("WARNING — in final tree but not metadata:")
        for x in layout["missing_from_metadata"]:
            print("  ", x)

    if not tip_names:
        raise ValueError(f"No matched metadata/final-tree tips for segment {seg}.")

    nebraska_tips, nebraska_split_nodes = find_nebraska_split_nodes(
        tip_names=tip_names,
        parent_map=parent_map,
        strain_location=strain_location,
        node_dates=node_dates,
    )

    print("Nebraska tips found:", nebraska_tips)
    print("Nebraska split nodes forced to plot:", nebraska_split_nodes)
    print("CI rule: plot node CIs from 2009 onward + immediate Nebraska split CI only")

    fig_height = max(8, 0.28 * len(tip_names) + 2)
    fig, ax = plt.subplots(figsize=(14, fig_height), facecolor="white")

    # --------------------------------------------------------
    # Decide which confidence intervals to plot.
    # --------------------------------------------------------
    ci_to_plot = []

    for name in internal_names:
        if parent_map.get(name) is None:
            continue

        if name not in node_confidence:
            continue

        x = node_dates.get(name)
        y = y_positions.get(name)
        low, high = node_confidence[name]

        if None in (x, y, low, high):
            continue

        # ORIGINAL LOGIC:
        # keep all CI bars from 2009 onward.
        # NEW ADDITION:
        # also keep the immediate Nebraska split CI, even if before 2009.
        if x < 2009 and name not in nebraska_split_nodes:
            continue

        ci_to_plot.append((name, x, y, low, high))

    # X-axis includes all node dates plus plotted CI bounds.
    # This prevents Nebraska CI from being cut off.
    all_times = [v for v in node_dates.values() if v is not None]

    for name, x, y, low, high in ci_to_plot:
        all_times.extend([low, high])

    tip_times = [node_dates[n] for n in tip_names if n in node_dates]

    x_min = min(all_times)
    x_max = max(tip_times)
    y_span = max(y_positions.values())

    # Alternating vertical grey bands.
    for yr in range(int(x_min) - 1, int(x_max) + 2, 2):
        ax.axvspan(yr, yr + 1, color="#f0f0f0", zorder=0)

    # --------------------------------------------------------
    # Branches
    # --------------------------------------------------------
    for name, parent_name in parent_map.items():
        if parent_name is None:
            continue

        x = node_dates.get(name)
        x_parent = node_dates.get(parent_name)
        y = y_positions.get(name)

        if None in (x, x_parent, y):
            continue

        ax.plot(
            [x_parent, x],
            [y, y],
            color="black",
            lw=1.8,
            zorder=5,
        )

        siblings = children_map.get(parent_name, [])

        if len(siblings) > 1:
            sib_ys = [y_positions[s] for s in siblings if s in y_positions]

            if len(sib_ys) > 1:
                ax.plot(
                    [x_parent, x_parent],
                    [min(sib_ys), max(sib_ys)],
                    color="black",
                    lw=1.8,
                    zorder=4,
                )

    # --------------------------------------------------------
    # Confidence interval bars
    # --------------------------------------------------------
    confidence_count_plotted = 0
    nebraska_split_ci_count = 0

    for name, x, y, low, high in ci_to_plot:
        if name in nebraska_split_nodes:
            nebraska_split_ci_count += 1

        ax.barh(
            y,
            width=high - low,
            left=low,
            height=0.45,
            color=CI_COLOR,
            alpha=0.40,
            zorder=6,
            edgecolor="none",
        )

        confidence_count_plotted += 1

    # --------------------------------------------------------
    # Tips
    # --------------------------------------------------------
    label_pad = max((x_max - x_min) * 0.012, 0.04)
    plotted_locations = set()

    for name in sorted(tip_names, key=lambda n: y_positions.get(n, 0)):
        x = node_dates.get(name)
        y = y_positions.get(name)

        if x is None or y is None:
            continue

        location = strain_location.get(name, "Other")

        color = STATE_COLORS_FULL.get(
            location,
            COUNTRY_COLORS.get(location, DEFAULT_COLOR)
        )

        plotted_locations.add(
            location if location in STATE_COLORS_FULL or location in COUNTRY_COLORS else "Other"
        )

        ax.scatter(
            x,
            y,
            marker="o",
            s=90,
            c=color,
            edgecolors="black",
            linewidths=0.8,
            zorder=15,
            alpha=0.95,
        )

        label = f"{name} ({pretty_location(location)})" if location != "Other" else name

        ax.text(
            x + label_pad,
            y,
            label,
            fontsize=8,
            va="center",
            ha="left",
            zorder=20,
            color="#222222",
        )

    # --------------------------------------------------------
    # Axes and legend
    # --------------------------------------------------------
    pad_x = max((x_max - x_min) * 0.04, 0.4)

    ax.set_xlim(x_min - pad_x, x_max + 2.5)
    ax.set_ylim(-1, y_span + 1)

    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)

    ax.spines["bottom"].set_linewidth(1.2)
    ax.set_yticks([])
    ax.set_xlabel("Year", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    legend_handles = []

    for loc, color in STATE_COLORS_FULL.items():
        if loc in plotted_locations:
            legend_handles.append(
                mpatches.Patch(color=color, label=pretty_location(loc))
            )

    for loc, color in COUNTRY_COLORS.items():
        if loc in plotted_locations:
            legend_handles.append(
                mpatches.Patch(color=color, label=loc)
            )

    if confidence_count_plotted:
        legend_handles.append(
            mpatches.Patch(
                color=CI_COLOR,
                alpha=0.40,
                label="95% CI / date confidence",
            )
        )

    ax.legend(
        handles=legend_handles,
        loc="upper left",
        fontsize=8,
        frameon=True,
        framealpha=0.9,
        edgecolor="#cccccc",
    )

    plt.tight_layout()

    png = f"{prefix}.png"
    pdf = f"{prefix}.pdf"

    plt.savefig(pdf, dpi=300, bbox_inches="tight")
    plt.savefig(png, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved {pdf}")
    print(f"Saved {png}")
    print("Total CIs plotted:", confidence_count_plotted)
    print("Nebraska split CIs plotted:", nebraska_split_ci_count)

    for tip in nebraska_tips:
        parent = parent_map.get(tip)

        print()
        print("Nebraska tip:", tip)
        print("Nebraska split/internal parent node:", parent)
        print("Node date:", node_dates.get(parent))
        print("95% date confidence interval:", node_confidence.get(parent))
        print("Children at that split:", children_map.get(parent))

    return {
        "png": png,
        "pdf": pdf,
        "layout": layout,
        "nebraska_tips": nebraska_tips,
        "nebraska_split_nodes": nebraska_split_nodes,
        "ci_to_plot": ci_to_plot,
    }


print("Plotting function loaded.")

outputs = {}

for seg in ["S", "M", "L"]:
    cfg = SEGMENTS[seg]
    outputs[seg] = plot_segment(
        seg=seg,
        auspice_file=cfg["json"],
        meta_file=cfg["metadata"],
        title=cfg["title"],
        prefix=cfg["prefix"],
    )

print("\nDone plotting all segments.")
