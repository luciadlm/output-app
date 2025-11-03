import os
import zipfile
import tempfile
import glob
import pandas as pd
import script
import matplotlib.pyplot as plt

def process_treatment_folder(treatment_path, wt_seq, mut_seq):
    """Process a single CRISPResso output folder and extracts key editing metrics."""

    # Define the expected CRISPResso output files paths
    map_stat_path = os.path.join(treatment_path, "CRISPResso_mapping_statistics.txt")
    quant_edit_path = os.path.join(treatment_path, "CRISPResso_quantification_of_editing_frequency.txt")
    frameshift_path = os.path.join(treatment_path, "Frameshift_analysis.txt")
    amplicon_path = os.path.join(treatment_path, "CRISPResso_RUNNING_LOG.txt")

    # Look for the allele frequency table (filename may vary by sgRNA sequence)
    pattern = os.path.join(treatment_path, "Alleles_frequency_table_around_sgRNA_*.txt")
    matches = glob.glob(pattern)
    if not matches:
        return None # Allele file not found
    alleles_path = matches[0]

    # Verify that all required files exist before processing
    if not all(os.path.exists(p) for p in [map_stat_path, quant_edit_path, frameshift_path, alleles_path]):
        return None

    # Use the functions to extract the relevant data
    total_reads = script.get_total_reads(map_stat_path)
    modif_data = script.get_modif_reads(quant_edit_path, total_reads)
    frame_data = script.get_frame_reads(frameshift_path, total_reads)
    amplicon_data = script.get_input_run(amplicon_path)
    mut_wt_data = script.get_mut_wt_reads(
        alleles_path, 
        wt_seq, 
        mut_seq, 
        amplicon_data["amplicon_seq"], 
        total_reads
    )

    # Return all the processed information in a dictionary
    return {
        "Treatment": os.path.basename(treatment_path),
        "WT/Unmodified%": modif_data["wt_unmodified_percent"],
        "Reads (WT/Unmodified)": modif_data["unmodified_reads"],
        "MUT%": mut_wt_data["mut_percent"],
        "Reads (MUT)": mut_wt_data["mut_reads"],
        "WT*%": mut_wt_data["wt_percent"],
        "Reads (WT*)": mut_wt_data["wt_reads"],
        "Frameshift%": frame_data["frameshift_percent"],
        "Reads (Frameshift)": frame_data["frameshift_reads"],
        "In-frame%": frame_data["inframe_percent"],
        "Reads (In-frame)": frame_data["inframe_reads"],
        "Indel%": modif_data["indel_percent"],
        "Reads (Modified)": modif_data["modified_reads"],
        "MUT/WT*%": mut_wt_data["mut_wt_percent"],
        "Total Reads": total_reads,
    }

def calculate_sensitivity(df, column="MUT/WT*%"):
    if df.empty or column not in df.columns:
        return pd.Series(dtype=float)

    base_value = df[column].iloc[0]
    if base_value == 0:
        return pd.Series([None] * len(df))
    
    return round(df[column].astype(float) / base_value * 100, 2)

def extract_zip_to_tmp(zip_path: str):
    """Extrae el ZIP a un directorio temporal y devuelve el objeto TemporaryDirectory."""
    tmp_dir = tempfile.TemporaryDirectory()
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(tmp_dir.name)
    return tmp_dir

def find_root_folder(tmp_dir_path: str):
    """Devuelve la primera carpeta dentro del tmp dir (raíz del ZIP)."""
    roots = [
        f for f in os.listdir(tmp_dir_path)
        if os.path.isdir(os.path.join(tmp_dir_path, f))
    ]
    if not roots:
        return None
    return os.path.join(tmp_dir_path, roots[0])

def list_replicas(root_path: str):
    """Lista las subcarpetas (réplicas) dentro de la carpeta raíz."""
    return [
        f for f in os.listdir(root_path)
        if os.path.isdir(os.path.join(root_path, f))
    ]

def build_dfs_by_replicate(root_path, replicas, wt_seq, mut_seq):
    """Procesa cada réplica y devuelve un dict {nombre_replica: DataFrame}."""
    dfs = {}
    for rep in replicas:
        rep_path = os.path.join(root_path, rep)
        results = []
        for treatment in os.listdir(rep_path):
            treatment_path = os.path.join(rep_path, treatment)
            if os.path.isdir(treatment_path):
                data = process_treatment_folder(treatment_path, wt_seq, mut_seq)
                if data:
                    results.append(data)
        df = pd.DataFrame(results)
        if not df.empty:
            df["Sensitivity"] = calculate_sensitivity(df, "MUT/WT*%")
            df["Replicate"] = rep
            # Reordenar columnas para que 'Replicate' sea la primera
            cols = ["Replicate"] + [c for c in df.columns if c != "Replicate"]
            df = df.loc[:, cols]
        dfs[rep] = df
    return dfs

def concat_selected(dfs_by_replicate, selected):
    """Concatena DataFrames de las réplicas seleccionadas."""
    frames = []
    for r in selected:
        if r in dfs_by_replicate and not dfs_by_replicate[r].empty:
            frames.append(dfs_by_replicate[r])
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)

import numpy as np
import matplotlib.pyplot as plt

def _grouped_barplot(df, value_col, title, ylabel):
    # Requeridos: columnas "Treatment", "Replicate", y la métrica (value_col)
    required = {"Treatment", "Replicate", value_col}
    if df.empty or not required.issubset(df.columns):
        return None

    # Agregar por Treatment x Replicate (por si hay varias filas por combinación)
    agg = (
        df.groupby(["Treatment", "Replicate"], as_index=False)[value_col]
          .mean()  # o .sum() según tu lógica
    )

    treatments = agg["Treatment"].unique().tolist()
    replicates = agg["Replicate"].unique().tolist()
    n_treat = len(treatments)
    n_rep = len(replicates)

    x = np.arange(n_treat)
    width = 0.8 / max(1, n_rep)

    fig, ax = plt.subplots(figsize=(max(6, n_treat*0.6), 3.5))

    # Plot: una barra por réplica, desplazada dentro del grupo
    for i, rep in enumerate(replicates):
        y = []
        for t in treatments:
            m = agg.loc[(agg["Treatment"] == t) & (agg["Replicate"] == rep), value_col]
            y.append(float(m.iloc[0]) if len(m) else np.nan)
        # offset centrado
        offset = (i - (n_rep - 1) / 2) * width
        ax.bar(x + offset, y, width, label=str(rep))

    ax.set_xticks(x)
    ax.set_xticklabels(treatments, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if n_rep > 1:
        ax.legend(title="Replicate", ncols=min(n_rep, 3), frameon=False)
    fig.tight_layout()
    return fig

def make_frameshift_plot(df):
    # Un único plot con las réplicas seleccionadas (barras agrupadas)
    return _grouped_barplot(df, value_col="Frameshift%", title="Frame shift % per Treatment", ylabel="Frame shift %")

def make_sensitivity_plot(df):
    # Un único plot con las réplicas seleccionadas (barras agrupadas)
    return _grouped_barplot(df, value_col="Sensitivity", title="Sensitivity per Treatment", ylabel="Sensitivity")
