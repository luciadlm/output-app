import os
import pandas as pd
import extra
import matplotlib.pyplot as plt
from shiny import App, render, ui, reactive

#######################################################

app_ui = ui.page_fluid(
    ui.input_file("zip_file", "Upload your zipped CRISPResso folders (.zip)", accept=[".zip"]),
    # Inputs: MUT and WT* sequences (text area)
    ui.input_text_area("mut_seq", "Enter the MUT sequence:", rows=3,
                       placeholder="Paste the MUT sequence here..."),
    ui.input_text_area("wt_seq", "Enter the WT* sequence:", rows=3,
                       placeholder="Paste the WT* sequence here..."),
    # Input: select replicates (checkbox group)
    ui.input_checkbox_group("sel_replicas", "Select replicates:", choices=[]),
    
    ui.layout_columns(
        ui.card(
            ui.card_header("Results table"),
            ui.output_data_frame("tabla_dataframe"),
        ),
        col_widths=[12]
    ),

    ui.layout_columns(
        ui.card(
            ui.card_header("Frame shift %"),
            ui.output_plot("plot_frameshift"),
        ),
        ui.card(
            ui.card_header("Sensitivity"),
            ui.output_plot("plot_sensitivity"),
        ),
        col_widths=[6, 6]
    ),
)

def server(input, output, session):
    # Holders
    tmp_dir_holder   = reactive.Value(None)   # keep temp dir alive
    root_path_holder = reactive.Value(None)   # remember extracted root path
    replicas_holder  = reactive.Value([])     # remember replica names
    dfs_by_replicate = reactive.Value({})     # {rep: df}

    def _clean(seq):
        return (seq or "").replace("\n", "").replace(" ", "").upper().strip()

    def _valid(seq):
        if not seq:
            return False
        allowed = set("ACGTN")  # añade más si quieres permitir otros símbolos
        return set(seq).issubset(allowed)
    
    # ---- Reactive: cleaned sequences (uppercase, no spaces/newlines) ----
    @reactive.calc
    def seqs():
        mut = _clean(input.mut_seq())
        wt  = _clean(input.wt_seq())
        return mut, wt
    
    @reactive.effect
    @reactive.event(input.zip_file)
    def _on_zip_uploaded():
        fileinfo = input.zip_file()
        if not fileinfo:
            dfs_by_replicate.set({})
            root_path_holder.set(None)
            replicas_holder.set([])
            ui.update_checkbox_group("sel_replicas", choices=[], selected=[])
            return

        zip_path = fileinfo[0]["datapath"]
        tmp_dir = extra.extract_zip_to_tmp(zip_path)
        tmp_dir_holder.set(tmp_dir)

        root_path = extra.find_root_folder(tmp_dir.name)
        if not root_path:
            dfs_by_replicate.set({})
            root_path_holder.set(None)
            replicas_holder.set([])
            ui.update_checkbox_group("sel_replicas", choices=[], selected=[])
            return

        root_path_holder.set(root_path)
        replicas = extra.list_replicas(root_path)
        replicas_holder.set(replicas)
        ui.update_checkbox_group("sel_replicas", choices=replicas, selected=replicas)

        mut, wt = seqs()
        if not (_valid(mut) and _valid(wt)):
            dfs_by_replicate.set({})
            ui.notification_show("ZIP uploaded. Enter valid MUT and WT* sequences to process.",
                                 type="warning", duration=4)

    # ---- Effect 2: when MUT/WT change, rebuild dfs using the already extracted data ----
    @reactive.calc
    def ready_to_build():
        root_path = root_path_holder.get()
        reps = replicas_holder.get()
        mut, wt = seqs()
        return bool(root_path) and bool(reps) and _valid(mut) and _valid(wt)

    # ---- Único efecto de construcción: corre solo cuando ready_to_build == True ----
    @reactive.effect
    def _build_data():
        if not ready_to_build():
            return
        root_path = root_path_holder.get()
        reps = replicas_holder.get()
        mut, wt = seqs()
        dfs = extra.build_dfs_by_replicate(root_path, reps, wt, mut)
        dfs_by_replicate.set(dfs)

    @reactive.calc
    def df_selected():
        selected = input.sel_replicas() or []
        dfs = dfs_by_replicate.get() or {}
        frames = [dfs[r] for r in selected if r in dfs and not dfs[r].empty]
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        # (opcional) asegurar 'Replicate' como primera columna
        if "Replicate" in out.columns:
            out = out.loc[:, ["Replicate"] + [c for c in out.columns if c != "Replicate"]]
        return out
    
    @output
    @render.data_frame
    def tabla_dataframe():
        d = df_selected()
        if d.empty:
            # muestra una tabla vacía simpática en lugar de nada
            return render.DataGrid(pd.DataFrame({"No data": []}))
        return render.DataGrid(d)
    
    @output
    @render.plot
    def plot_frameshift():
        d = df_selected()
        if d.empty:
            return None
        return extra.make_frameshift_plot(d)

    @output
    @render.plot
    def plot_sensitivity():
        d = df_selected()
        if d.empty:
            return None
        return extra.make_sensitivity_plot(d)
        

app = App(app_ui, server)
