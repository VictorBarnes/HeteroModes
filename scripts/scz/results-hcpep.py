#%%

import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from heteromodes.utils import get_project_root

PROJ_DIR = get_project_root()
RESULTS_DIR = PROJ_DIR / "results" / "model_rest" / "human" / "hcp-ep"
NSUBJ_MAPPING = {"hc": 45, "scz": 74}
ID = 5
level = "individual"  # "group" or "individual"

# myelinmap = "myelinmap-bc" if level == "individual" else "myelinmap"
# hmap_config = PROJ_DIR / "data" / "heteromaps" / "human" / "heteromaps_config.json"
cohorts = ["hc", "scz"]

#%% Load results into dataframe

r_edge_data = {cohort: {hmap_label: [] for hmap_label in ["None", "myelinmap-bc"]} for cohort in cohorts}
r_node_data = {cohort: {hmap_label: [] for hmap_label in ["None", "myelinmap-bc"]} for cohort in cohorts}
alpha_data = {cohort: {hmap_label: [] for hmap_label in ["None", "myelinmap-bc"]} for cohort in cohorts}
r_data = {cohort: {hmap_label: [] for hmap_label in ["None", "myelinmap-bc"]} for cohort in cohorts}
for cohort in cohorts:
    for hmap_label in r_edge_data[cohort].keys():
        nsubj = NSUBJ_MAPPING[cohort]
        subj_ids_file = PROJ_DIR / "data" / "empirical" / "human" / f"hcp-ep-{cohort}_run-1-2_nsubj-{nsubj}_desc-subjects.txt"
        subj_ids = np.loadtxt(subj_ids_file, dtype=str)

        if level == "group":
            r_edge_data[cohort][hmap_label] = {}
            alpha_data[cohort][hmap_label] = {}
            r_data[cohort][hmap_label] = {}
            if hmap_label != "None":
                hmap = f"hcpep-{cohort}-{hmap_label}"
            else:
                hmap = hmap_label
            best_json = f"{RESULTS_DIR}/{cohort}/group/{ID}/hetero-{hmap}_aniso-None/best.json"
            with open(best_json) as f:
                best = json.load(f)
            r_edge_data[cohort][hmap_label] = best["edge_fc_corr"]
            r_node_data[cohort][hmap_label] = best["node_fc_corr"]
            alpha_data[cohort][hmap_label] = best["alpha"]
            r_data[cohort][hmap_label] = best["r"]
        elif level == "individual":
            r_edge_data[cohort][hmap_label] = []
            alpha_data[cohort][hmap_label] = []
            r_data[cohort][hmap_label] = []
            for subj_id in subj_ids:
                best_json = f"{RESULTS_DIR}/{cohort}/sub-{subj_id}/{ID}/hetero-{hmap_label}_aniso-None/best.json"
                with open(best_json) as f:
                    best = json.load(f)
                r_edge_data[cohort][hmap_label].append(best["edge_fc_corr"])
                r_node_data[cohort][hmap_label].append(best["node_fc_corr"])
                alpha_data[cohort][hmap_label].append(best["alpha"])
                r_data[cohort][hmap_label].append(best["r"])

# Construct dataframe for plotting
rows = []
for hmap_label in r_edge_data[cohort].keys():
    for cohort in cohorts:

        if level == "group":
            rows.append({
                "hmap": hmap_label,
                "cohort": cohort,
                "edge_fc_corr": r_edge_data[cohort][hmap_label],
                "node_fc_corr": r_node_data[cohort][hmap_label],
                "alpha": alpha_data[cohort][hmap_label],
                "r": r_data[cohort][hmap_label],
            })

        elif level == "individual":
            for edge, node, alpha, r in zip(
                r_edge_data[cohort][hmap_label],
                r_node_data[cohort][hmap_label],
                alpha_data[cohort][hmap_label],
                r_data[cohort][hmap_label],
            ):
                rows.append({
                    "hmap": hmap_label,
                    "cohort": cohort,
                    "edge_fc_corr": edge,
                    "node_fc_corr": node,
                    "alpha": alpha,
                    "r": r,
                })

df = pd.DataFrame(rows)


#%% Plot results (grouped by cohort)
import seaborn as sns

sns.set_style("whitegrid")
fig, axs = plt.subplots(1, 4, figsize=(10, 5))
sns.barplot(x="hmap", y="edge_fc_corr", hue="cohort", data=df, ax=axs[0], errorbar="sd")
axs[0].set_title("Edge FC correlation")
axs[0].set_xlabel("Heteromap")
axs[0].set_ylabel("r_edge")
axs[0].legend(title="Cohort", loc="lower right")

sns.barplot(x="hmap", y="node_fc_corr", hue="cohort", data=df, ax=axs[1], errorbar="sd")
axs[1].set_title("Node FC correlation")
axs[1].set_xlabel("Heteromap")
axs[1].set_ylabel("r_node")
axs[1].legend(title="Cohort", loc="lower right")

sns.barplot(x="hmap", y="alpha", hue="cohort", data=df, ax=axs[2], errorbar="sd")
axs[2].set_title("Alpha")
axs[2].set_xlabel("Heteromap")
axs[2].set_ylabel("Alpha")
axs[2].legend(title="Cohort", loc="lower right")   

sns.barplot(x="hmap", y="r", hue="cohort", data=df, ax=axs[3], errorbar="sd")
axs[3].set_title("r")
axs[3].set_xlabel("Heteromap")
axs[3].set_ylabel("r")
axs[3].legend(title="Cohort", loc="lower right")

plt.tight_layout()

plt.show()
