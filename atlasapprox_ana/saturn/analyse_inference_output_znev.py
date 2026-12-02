"""Analyse the output of SATURN

This script requires anndata and scanpy. One way to do that is to use the SATURN conda environment:

source ~/miniconda3/bin/activate && conda activate saturn

"""

import os
import sys
import pathlib
import numpy as np
import pandas as pd
import torch
import anndata
import scanpy as sc
from matplotlib.colors import to_rgba
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

full_name_dict = {
    "a_queenslandica": "Amphimedon queenslandica",
    "h_sapiens": "Homo sapiens",
    "m_musculus": "Mus musculus",
    "m_murinus": "Microcebus murinus",
    "d_rerio": "Danio rerio",
    "x_laevis": "Xenopus laevis",
    "t_adhaerens": "Trichoplax adhaerens",
    "s_lacustris": "Spongilla lacustris",
    "d_melanogaster": "Drosophila melanogaster",
    "l_minuta": "Lemna minuts",
    "a_thaliana": "Arabidopsis thaliana",
    "z_mays": "Zea mays",
    "f_vesca": "Fragaria vesca",
    "o_sativa": "Oryza sativa",
    "c_elegans": "Caenorhabditis elegans",
    "s_purpuratus": "Strongylocentrotus purpuratus",
    "s_pistillata": "Stylophora pistillata",
    "i_pulchra": "Isodiametra pulchra",
    "c_gigas": "Crassostrea gigas",
    "c_hemisphaerica": "Clytia hemisphaerica",
    "h_miamia": "Hofstenia miamia",
    "m_leidyi": "Mnemiopsis leidyi",
    "n_vectensis": "Nematostella vectensis",
    "p_crozieri": "Pseudoceros crozieri",
    "p_dumerilii": "Platynereis dumerilii",
    "s_mansoni": "Schistosoma mansoni",
    "s_mediterranea": "Schmidtea mediterranea",
    "t_aestivum": "Triticum aestivum",
}
termite_dict = {
    "dmel": ["d_melanogaster.h5ad", "d_melanogaster_gene_all_esm1b.pt"],
    "znev": ["znev_prepared_for_SATURN-xfer_king_queen.h5ad", "Znev_gene_all_esm1b.pt"],
}
termite_full_names_dict = {
    "znev": "Zootermopsis nevadensis",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyse the output of SATURN-xfer onto Zootermopsis termite."
    )
    parser.add_argument(
        "--n-macrogenes",
        default=2000,
        help="Number of macrogenes (only used to find the model)",
    )
    parser.add_argument(
        "--n-hvg",
        default=8000,
        help="Number of highly variable genes (only used to find the model)",
    )
    parser.add_argument(
        "--n-epochs",
        default=50,
        help="Number of epochs in metric learning (only used to find the model)",
    )
    parser.add_argument(
        "--n-pretrain-epochs",
        default=100,
        help="Number of epochs in pretraining (only used to find the model)",
    )
    parser.add_argument(
        "--species",
        type=str,
        default="znev",
        help="Species that was inferred",
    )
    parser.add_argument(
        "--basemodel-kind",
        default="final",
        type=str,
        help="Which SATURN trained model was used as base for the transfer learning: pretrain, final, or the epoch number of the metric learning (e.g. 50)",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=30,
        help="How many epochs of fine tuning (used to find the SATURN-xfer output files)",
    )
    parser.add_argument(
        "--savefig",
        action="store_true",
        help="Whether to save the figures",
    )
    args = parser.parse_args()

    output_fdn = pathlib.Path(
        f"/home/fabio/projects/compressed_atlas/cell_atlas_approximations_analysis/data/reference_atlases/saturn_outputs_full_runs/output_nmacro{args.n_macrogenes}_nhvg{args.n_hvg}_epochs_p{args.n_pretrain_epochs}_m{args.n_epochs}"
    )
    if not output_fdn.exists():
        sys.exit(f"Output folder {output_fdn} does not exist")

    saturn_csv_fn = output_fdn / "in_csv.csv"
    df = pd.read_csv(saturn_csv_fn, index_col="species")

    if args.basemodel_kind == "pretrain":
        saturn_h5ad = output_fdn / "saturn_results" / "adata_pretrain.h5ad"
    elif args.basemodel_kind != "final":
        saturn_h5ad = (
            output_fdn / "saturn_results" / f"adata_ep_{args.basemodel_kind}.h5ad"
        )
    else:
        saturn_h5ad = output_fdn / "saturn_results" / "final_adata.h5ad"

    print("Read trained h5ad")
    adata_train = anndata.read_h5ad(saturn_h5ad)
    adata_train.obs["train_inf"] = "train"

    print("Read inference h5ad")
    termite_embeddings_summary_fdn = pathlib.Path(
        "/home/fabio/projects/compressed_atlas/cell_atlas_approximations_analysis/data/znev/esm1b_embeddings_summaries/"
    )
    termite_h5ad_fdn = pathlib.Path(
        "/home/fabio/projects/compressed_atlas/cell_atlas_approximations_analysis/data/znev/h5ads/"
    )
    inf_fdn = termite_embeddings_summary_fdn.parent / f"inference_output_{args.species}"
    for fn in inf_fdn.iterdir():
        if str(fn).endswith(f"_epoch_{args.finetune_epochs}_finetuned.h5ad"):
            inf_h5ad = fn
            break
    else:
        raise IOError(
            f"No SATURN-xfer inference h5ad for species {args.species} found in {inf_fdn}"
        )
    species_guide = "_".join(inf_h5ad.stem.split("_")[2:4])
    species_inf = species_guide + "-inf"
    adata_inf = anndata.read_h5ad(inf_h5ad)
    adata_inf.obs["train_inf"] = "inference"

    print("Limit training data to the guide/closest species")
    adata_train = adata_train[
        adata_train.obs["species"] == adata_inf.uns["guide_species"]
    ]

    print("Concatenate training and inference anndata")
    adata = anndata.concat([adata_train, adata_inf])

    print("Add tissue information")
    adata.obs["organ"] = ""
    separate_h5ad_fdn = output_fdn.parent / "h5ads"
    for species, datum in df.iterrows():
        if species not in adata_train.obs["species"].cat.categories:
            continue
        print(species)
        h5ad_fn = pathlib.Path(datum["path"])
        if str(h5ad_fn).startswith("/srv/scratch"):
            h5ad_fn = pathlib.Path(
                f"/mnt/data/projects/cell_atlas_approximations/reference_atlases/data/saturn/h5ads/{species}.h5ad"
            )
        if not h5ad_fn.exists():
            species_orig = species.split("-")[0]
            h5ad_fn = pathlib.Path(
                f"/mnt/data/projects/cell_atlas_approximations/reference_atlases/data/saturn/h5ads/{species_orig}.h5ad"
            )
        if not h5ad_fn.exists():
            print(f"File {h5ad_fn} does not exist, skipping")
            continue
        adatas = anndata.read_h5ad(h5ad_fn)
        cell_ids_species = adata.obs_names[adata.obs["species"] == species]
        organ_species = adatas.obs.loc[cell_ids_species, "organ"]
        adata.obs.loc[cell_ids_species, "organ"] = organ_species
        del adatas
    adata.obs["organ"] = pd.Categorical(adata.obs["organ"])
    __import__("gc").collect()

    print("Now we can make obs unique")
    adata.obs_names_make_unique()

    print("PCA")
    sc.pp.pca(adata)

    print("KNN")
    sc.pp.neighbors(adata)

    print("UMAP")
    sc.tl.umap(adata)

    print("Standardise some cell type names")

    def mapfun(ct):
        return {
            "filament": "filamentous",
            "glia": "glial",
            "parenchyma": "parenchymal",
        }.get(ct, ct)

    adata.obs["cell_type"] = pd.Categorical(
        adata.obs["ref_labels"].astype(str).map(mapfun)
    )

    print("Visualise")
    plt.ion()
    plt.close("all")

    if False:
        print("Plot UMAP with cell types in guide and inferred species")
        sc.pl.umap(adata, color="species", title="Species", add_outline=True, size=20)
        fig = plt.gcf()
        fig.set_size_inches(9, 5)
        fig.tight_layout()
        # fig.savefig("../figures/combined_umap_saturn_atlasapprox_species.png", dpi=300)

        # Same but only for guide and inf species
        palette = {key: "grey" for key in adata.obs["species"].cat.categories}
        palette[species_inf] = "tomato"
        palette[species_guide] = "steelblue"
        sc.pl.umap(
            adata,
            color="species",
            title="Species",
            groups=[species_inf, species_guide],
            palette=palette,
            add_outline=True,
            size=20,
        )
        fig = plt.gcf()
        fig.set_size_inches(8, 5)
        fig.tight_layout()

        sc.pl.umap(adata, color="organ", title="Organ", add_outline=True, size=20)
        fig2 = plt.gcf()
        fig2.set_size_inches(10, 5)
        fig2.tight_layout()
        # fig2.savefig("../figures/combined_umap_saturn_atlasapprox_organ.png", dpi=300)

        cell_types = np.sort(adata.obs["cell_type"].unique())
        colors = sns.color_palette("husl", n_colors=len(cell_types))
        palette = dict(zip(cell_types, colors))
        sc.pl.umap(
            adata,
            color="cell_type",
            title="Cell Type",
            add_outline=True,
            size=15,
            palette=dict(zip(cell_types, colors)),
        )
        fig3 = plt.gcf()
        fig3.set_size_inches(17, 9.8)
        fig3.axes[0].legend(
            ncol=5,
            fontsize=6,
            bbox_to_anchor=(1, 1),
            bbox_transform=fig3.axes[0].transAxes,
        )
        fig3.tight_layout()
        # fig3.savefig("../figures/combined_umap_saturn_atlasapprox_celltype.png", dpi=300)
        #

    if True:
        print("Plot UMAP with the two species harmonised")
        palette = {
            full_name_dict[adata_inf.uns["guide_species"]].replace(" ", "\n"): (
                0.9,
                0.9,
                0.9,
            ),
            termite_full_names_dict[args.species].replace(" ", "\n"): "tomato",
        }
        adata.obs["species_full"] = adata.obs["species"].map(
            {
                adata_inf.uns["guide_species"]: full_name_dict[
                    adata_inf.uns["guide_species"]
                ].replace(" ", "\n"),
                f"{args.species}-inf": termite_full_names_dict[args.species].replace(
                    " ", "\n"
                ),
            }
        )

        fig, ax = plt.subplots(figsize=(4.5, 3))
        sc.pl.umap(
            adata,
            color="species_full",
            palette=palette,
            add_outline=True,
            size=20,
            ax=ax,
            title="",
            frameon=False,
        )
        ax.get_children()[-2].set_title("Organism:")
        fig.tight_layout()
        if args.savefig:
            fig.savefig(
                f"../figures/umap_roach_drosophila_species.svg",
            )
            fig.savefig(
                f"../figures/umap_roach_drosophila_species.png",
                dpi=300,
            )

    if True:
        print("Plot with only a few cell types at a time")
        fig3, axs = plt.subplots(2, 3, figsize=(16.5, 11), sharex=True, sharey=True)
        axs = axs.ravel()
        sc.pl.umap(
            adata,
            color="species",
            title="Species",
            add_outline=True,
            size=20,
            ax=axs[0],
        )
        axs[0].legend(ncol=1, fontsize=6, loc="best")
        for i, species in enumerate(
            [
                adata_inf.uns["guide_species"],
                adata_inf.uns["guide_species"],
                adata_inf.uns["guide_species"],
                adata_inf.uns["guide_species"],
                f"{args.species}-inf",
            ]
        ):
            ax = axs[i + 1]
            adata.obs["cell_type_tmp"] = adata.obs["cell_type"].astype(str)
            adata.obs.loc[adata.obs["species"] != species, "cell_type_tmp"] = (
                "other species"
            )
            cell_types = list(sorted(adata.obs["cell_type_tmp"].unique()))
            cell_types.remove("other species")
            colors = sns.color_palette("husl", n_colors=len(cell_types))
            palette = dict(zip(cell_types, colors))
            palette["other species"] = (0.5, 0.5, 0.5)
            if i < 4:
                groups = cell_types[i::4] + ["other_species"]
            else:
                groups = cell_types
            sc.pl.umap(
                adata,
                color="cell_type_tmp",
                title=f"Cell Type ({species})",
                add_outline=True,
                size=15,
                palette=palette,
                ax=ax,
                groups=groups,
                na_color=palette["other species"],
            )
            ax.legend(ncol=2, fontsize=6, loc="best")
        for ax in axs:
            ax.set(xlabel=None, ylabel=None, xticks=[], yticks=[])
        fig3.tight_layout()
        if args.savefig:
            fig3.savefig(
                f"../figures/umap_znev_drosophila.svg",
            )
            fig3.savefig(
                f"../figures/umap_znev_drosophila.png",
                dpi=300,
            )

    if False:
        cell_types = np.sort(adata.obs["cell_type"].unique())
        colors = sns.color_palette("husl", n_colors=len(cell_types))
        palette = dict(zip(cell_types, colors))
        for i, ct in enumerate(cell_types):
            print(i + 1, ct)
            sc.pl.umap(
                adata,
                color="cell_type",
                title="Cell Type",
                groups=[ct],
                add_outline=True,
                size=18,
                palette=palette,
            )
            fig4 = plt.gcf()
            fig4.set_size_inches(8, 5)
            fig4.axes[0].legend(
                ncol=1,
                fontsize=6,
                bbox_to_anchor=(1, 1),
                bbox_transform=fig4.axes[0].transAxes,
            )
            # fig4.savefig(f"../figures/single_cell_types/{ct}.png", dpi=300)
            plt.close(fig4)

    # fig3, axs = plt.subplots(3, 4, figsize=(12, 9))
    # axs = axs.ravel()
    # palette = {
    #    1: 'tomato',
    #    0: (0.9, 0.9, 0.9, 0.001),
    # }
    # for species, ax in zip(species_full_dict.keys(), axs):
    #    adata.obs['is_focal'] = pd.Categorical((adata.obs['species'] == species).astype(int))
    #    sc.pl.umap(adata, color="is_focal", title=species_full_dict[species], add_outline=True, size=20, ax=ax, legend_loc=None, palette=palette, groups=[1], na_color=palette[0])
    # fig3.tight_layout()
    # fig3.savefig("../figures/combined_umap_saturn_all_species_first_try.png", dpi=600)

    # palette = {
    #    "soldier": "darkgrey",
    #    "worker": "purple",
    #    "king": "steelblue",
    #    "queen": "deeppink",
    #    "roach": "seagreen",
    # }
    # sc.pl.umap(adata, color="caste", title="Caste", add_outline=True, size=20, palette=palette)
    # fig4 = plt.gcf()
    # fig4.set_size_inches(6.5, 5)
    # fig4.tight_layout()
    # fig4.savefig("../figures/combined_umap_saturn_all_species_first_try_caste.png", dpi=600)

    print("Get closest annotations by cell type")
    from collections import Counter

    cdis = torch.cdist(
        torch.tensor(adata_inf.X).to("cuda"),
        torch.tensor(adata_train.X).to("cuda"),
    )
    closest = cdis.min(axis=1)
    close_dic = Counter()
    for i_inf, i_train in enumerate(closest.indices.cpu().numpy()):
        close_dic[
            (
                adata_inf.obs["ref_labels"].values[i_inf],
                adata_train.obs["ref_labels"].values[i_train],
            )
        ] += 1
    close_dic = pd.Series(close_dic)
    close_dic = close_dic.unstack(fill_value=0)
    close_dic_frac = (1.0 * close_dic.T / close_dic.sum(axis=1)).T
    for idx, row in close_dic.iterrows():
        print(idx)
        for ct, count in row.nlargest(3).items():
            if count == 0:
                break
            pct = int((100 * close_dic_frac.loc[idx, ct]).round(0))
            print(f"  {ct}: {count} ({pct}%)")

    tmp = close_dic_frac.stack()
    annotations = pd.DataFrame(
        {
            "annotation": close_dic_frac.idxmax(axis=1),
            "fraction": close_dic_frac.max(axis=1),
        }
    ).sort_values("fraction", ascending=False)

    print("Find how many annotations are clear")
    fr_clear = (annotations["fraction"] > 0.5).mean()
    print(f"% of clear (>50%) annotations: {fr_clear:.0%}")
    clear_clusters = annotations.index[annotations["fraction"] > 0.5]
    fr_cell_clear = adata_inf.obs["ref_labels"].isin(clear_clusters).mean()
    print(f"% of cells clearly annotated: {fr_cell_clear:.0%}")

    print("Find markers for neurons and muscle, to prove the point")
    __import__("os").environ["ATLASAPPROX_HIDECREDITS"] = "yes"
    import atlasapprox

    genes_to_macrogenes_fn = output_fdn / "saturn_results" / "genes_to_macrogenes.pkl"
    # FIXME: these do not include the inferred species, but we barely know anything about it anyway so we'll use the guide species genes for interpretation
    genes_to_macrogenes = pd.read_pickle(genes_to_macrogenes_fn)
    cell_types_verify = ["muscle", "epithelial"]
    # NOTE: neuron is bad in terms of assignment, but one can still see some neuronal genes there.
    fracs_by_cluster = pd.DataFrame(
        {
            ct: (
                adata_inf[adata_inf.obs["ref_labels"] == ct].obsm["macrogenes"] > 0
            ).mean(axis=0)
            for ct in annotations.index
        }
    )
    # NOTE: use human for interretation of macrogenes
    species_bait = "h_sapiens"
    var_names_bait = np.array(
        [
            x[len(species_bait) + 1 :]
            for x in genes_to_macrogenes
            if x.startswith(species_bait)
        ]
    )
    genes_to_macrogenes_bait_matrix = np.vstack(
        [genes_to_macrogenes[f"{species_bait}_{g}"] for g in var_names_bait],
    )
    clear_bets = ["TTN", "MYL1", "MYH11", "SYN3", "TTL", "CHIT1", "APOE"]
    # For TTL evidence for neurons: https://www.pnas.org/doi/10.1073/pnas.0409626102
    # NOTE: high expression of CHIT1 in roach epithelial cells, which is chitinase and degrades chitin
    if species_bait == "m_musculus":
        clear_bets = [x.capitalize() for x in clear_bets] + ["Slc1a1"]
    api = atlasapprox.API()
    for cell_type in cell_types_verify:
        print(cell_type)
        cluster = (
            annotations.loc[annotations["annotation"] == cell_type]
            .sort_values("fraction", ascending=False)
            .index[0]
        )
        # Find markers
        fracs_focal = fracs_by_cluster[cluster]
        fracs_other_max = fracs_by_cluster.drop(cluster, axis=1).max(axis=1)
        deltafr = fracs_focal - fracs_other_max
        markers_mg_fr = deltafr.nlargest(10)
        markers_mg_fr = markers_mg_fr[markers_mg_fr > 0]
        markers_mg = markers_mg_fr.index

        # Find what human genes correspond to these macrogenes
        genes_to_marker_mg = var_names_bait[
            genes_to_macrogenes_bait_matrix[:, markers_mg].argmax(axis=0)
        ]
        bait_genes = list(sorted(set(genes_to_marker_mg)))
        print(
            f"  {species_bait} genes influential for the marker macrogenes in this cell type group: ",
            ", ".join(bait_genes),
        )
        for gene in clear_bets:
            if gene in bait_genes:
                res = api.highest_measurement(
                    organism=species_bait,
                    number=5,
                    feature=gene,
                ).reset_index()
                res_hit = res.loc[res["celltype"].str.contains(cell_type)]
                print(gene)
                if len(res_hit) > 0:
                    print(res_hit)
                else:
                    print(res)

    if False:
        print("Load and plot UMAP with original cell annotations")
        termite_h5ad_fdn = pathlib.Path(
            "/mnt/data/projects/termites/data/sc_termite_data/saturn_data/h5ad_by_species"
        )
        h5ad_fn = termite_h5ad_fdn / termite_dict[args.species][0]
        adata_orig = anndata.read_h5ad(h5ad_fn)

        fig, ax = plt.subplots(figsize=(4.5, 3))
        sc.pl.umap(
            adata_orig,
            color="cell_type",
            title="Clusters",
            ax=ax,
            add_outline=True,
            size=20,
        )
        fig.tight_layout()
        if args.savefig:
            fig.savefig(
                f"../figures/umap_roach_original.svg",
            )
            fig.savefig(
                f"../figures/umap_roach_original.png",
                dpi=300,
            )

    if False:
        print("Plot UMAP with one cluster annotated and the guide assigned annotation")
        cell_types_verify = [
            "fat cell",
            "muscle cell",
            "neuron",
            "epithelial",
            "glial cell",
            "female reproductive system",
            "crystal cell",
            "stem cell",
            "T1",
            "T2",
            "T3",
            "T4",
        ]
        fig, axs = plt.subplots(3, 4, figsize=(24, 21), sharex=True, sharey=True)
        for ax, cell_type in zip(axs.ravel(), cell_types_verify):
            groups = [
                "znev-inf_" + cell_type,
                "d_melanogaster_" + annotations.at[cell_type, "annotation"],
            ]
            palette = {
                key: (0.9, 0.9, 0.9, 0.001)
                for key in adata.obs["labels"].cat.categories
            }
            palette["other"] = (0.9, 0.9, 0.9, 0.001)
            palette[groups[0]] = tuple(list(to_rgba("goldenrod")[:3]) + [0.1])
            palette[groups[1]] = tuple(list(to_rgba("tomato")[:3]) + [0.1])

            sc.pl.umap(
                adata,
                color="labels",
                ax=ax,
                add_outline=True,
                size=35,
                groups=groups,
                palette=palette,
                na_color=palette["other"],
                legend_loc="lower right",
                frameon=False,
                zorder=4,
            )
            # Curate legend
            legend_handles, legend_labels = ax.get_legend_handles_labels()
            # Remove NA
            legend_handles = legend_handles[:-1]
            legend_labels = legend_labels[:-1]
            # Increase opacity
            for lh in legend_handles:
                lh.set_alpha(1.0)
            ax.legend(
                legend_handles,
                legend_labels,
                loc="best",
                fontsize=12,
                frameon=False,
            )

            ax.set_title("")
        fig.tight_layout()
        if args.savefig:
            fig.savefig(
                f"../figures/umap_znev_drosophila_matching_annotations.svg",
            )
            fig.savefig(
                f"../figures/umap_znev_drosophila_matching_annotations.png",
                dpi=300,
            )

    if True:
        print("Establish ground truth on Zootermopsis cell types")
        # Load original Znev counts and normalize to cptt
        original_znev_h5ad = (
            termite_h5ad_fdn / "znev_prepared_for_SATURN-xfer_king_queen.h5ad"
        )
        adata_znev_orig = anndata.read_h5ad(original_znev_h5ad)
        sc.pp.normalize_total(adata_znev_orig, target_sum=1e4)
        sc.pp.log1p(adata_znev_orig)

        znev_marker_dict = {
            "muscle cell": ["Znev00001420"],
            "fat cell": ["Znev00012632"],
            "oenocyte": ["Znev00011328"],
            "hemocyte": ["Znev00008859"],
            "crystal cell": ["Znev00006915"],
            "glial cell": ["Znev00010154"],
            "cardiac cell": ["Znev00003479"],
            "epithelial": ["Znev00012349"],
            "excretory": ["Znev00007841"],
            "intestinal progenitor like": ["Znev00007834"],
            "stem cell": ["Znev00010248"],
            "female reproductive system": ["Znev00000977"],
            "Malpighian tubule stellate": ["Znev00002897"],
            "sensory neuron": ["Znev00003589"],
            "neuron": ["Znev00007487"],
            "CNS neuron": ["Znev00011721"],
            "gustatory neuron": ["Znev00012231"],
        }

        znev_marker_dict_new = {
            "T1": ["Znev00002920", "Znev00006597"],
            "T2": ["Znev00005235", "Znev00009086"],
            "T3": ["Znev00003605", "Znev00009320"],
            "T4": ["Znev00005948", "Znev00003605"],
            "T5": ["Znev00010585", "Znev00000856"],
            "T6": ["Znev00003866", "Znev00000008"],
        }

        znev_marker_dict_all = {**znev_marker_dict, **znev_marker_dict_new}
        cell_type_order = [
            "muscle cell",
            "fat cell",
            "neuron",
            "CNS neuron",
            "sensory neuron",
            "gustatory neuron",
            "cardiac cell",
            "glial cell",
            "hemocyte",
            "crystal cell",
            "epithelial",
            "antimicrobial",
            "oenocyte",
            "stem cell",
            "intestinal progenitor like",
            "excretory",
            "Malpighian tubule stellate",
            "female reproductive system",
            "T1",
            "T2",
            "T3",
            "T4",
            "T5",
            "T6",
        ]
        znev_marker_genes = sum(
            (znev_marker_dict_all.get(x, []) for x in cell_type_order), []
        )
        fig = (
            sc.pl.dotplot(
                adata_znev_orig,
                var_names=znev_marker_genes,
                groupby="cellType",
                return_fig=True,
                categories_order=cell_type_order,
            )
            .get_axes()["mainplot_ax"]
            .figure
        )

        if args.savefig:
            fig.savefig(
                f"../../figures/znev/znev_dotplot_cell_type_markers.svg",
            )
            fig.savefig(
                f"../../figures/znev/znev_dotplot_cell_type_markers.png",
                dpi=300,
            )

        print("Show that T1 in only found in the king")
        n_cell_types = {
            "king": adata_znev_orig.obs.query("caste == 'king'")[
                "cellType"
            ].value_counts(),
            "queen": adata_znev_orig.obs.query("caste == 'queen'")[
                "cellType"
            ].value_counts(),
        }
        n_cell_types_df = pd.DataFrame(n_cell_types).fillna(0)
        frac_cell_types = {
            key: 1.0 * n_cell_types[key] / n_cell_types[key].sum()
            for key in n_cell_types
        }
        frac_cell_types_df = pd.DataFrame(frac_cell_types).fillna(0)

        caste_palette = {
            "king": "darkgrey",
            "queen": "lightgrey",
        }
        fig, ax = plt.subplots(figsize=(7, 6))
        for j, caste in enumerate(["king", "queen"]):
            ax.barh(
                y=np.arange(len(cell_type_order)) - 0.2 + 0.4 * j,
                width=100 * frac_cell_types_df.loc[cell_type_order, caste],
                height=0.4,
                facecolor=caste_palette[caste],
                label=caste,
            )
        for i, ct in enumerate(cell_type_order):
            if i != 0:
                ax.axhline(i - 0.5, color="black", lw=0.5, alpha=0.5)
        ax.set_yticks(range(len(cell_type_order)))
        ax.set_yticklabels(cell_type_order)
        ax.set_xlim(0, 20)
        ax.set_xlabel("% of all nuclei")
        ax.set_ylim(len(cell_type_order) - 0.5, -0.5)
        ax.legend(loc="best", fontsize=12, frameon=True)
        fig.tight_layout()

        if args.savefig:
            fig.savefig(
                f"../../figures/znev/znev_cell_type_abundance_caste.svg",
            )
            fig.savefig(
                f"../../figures/znev/znev_cell_type_abundance_caste.png",
                dpi=300,
            )

    if True:
        print("Plot evidence of conserved and new cell types")
        # Load homology table
        termite_homolog_table_fn = (
            termite_h5ad_fdn.parent / "termite_dmel_gene_orthos_cell_type_transfer.ods"
        )
        termite_homolog_table = pd.read_excel(termite_homolog_table_fn, engine="odf")
        termite_homolog_table.query(
            "znev_cell_type in ['T1', 'oenocyte']",
            inplace=True,
        )
        termite_homolog_table.query(
            "znev_gene_id in ['Znev00002920', 'Znev00008233']",
            inplace=True,
        )
        termite_homolog_table = termite_homolog_table.drop_duplicates(
            subset=["znev_gene_id"]
        )

        # Load original Znev counts and normalize to cptt
        original_znev_h5ad = (
            termite_h5ad_fdn / "znev_prepared_for_SATURN-xfer_king_queen.h5ad"
        )
        adata_znev_orig = anndata.read_h5ad(original_znev_h5ad)
        sc.pp.normalize_total(adata_znev_orig, target_sum=1e4)
        sc.pp.log1p(adata_znev_orig)

        # Load cptt dmel counts
        original_dmel_h5ad = (
            termite_h5ad_fdn.parent.parent / "dmel" / "dmel_cptt_for_znev_figure.h5ad"
        )
        adata_dmel_orig = anndata.read_h5ad(original_dmel_h5ad)
        sc.pp.log1p(adata_dmel_orig)
        # Rename cells to match the SATTURN-xfer output
        adata_dmel_orig.obs_names = (
            "d_melanogaster-"
            + adata_dmel_orig.obs_names
            + "-"
            + adata_dmel_orig.obs["tissue"]
        )
        # Restrict drosophila to the cells that were used in the SATURN training
        adata_dmel_orig = adata_dmel_orig[
            adata_dmel_orig.obs_names.isin(adata.obs_names), :
        ]

        print("Plot conserved cell types")
        fig, axs = plt.subplots(1, 3, figsize=(16, 5.4), sharex=True, sharey=True)
        cell_types = ["muscle cell", "fat cell", "neuron"]
        for ax, cell_type_znev in zip(axs, cell_types):
            cell_type_dmel = annotations.at[cell_type_znev, "annotation"]
            groups = [
                "znev-inf_" + cell_type_znev,
                "d_melanogaster_" + cell_type_dmel,
            ]
            palette = {
                key: (0.9, 0.9, 0.9, 0.001)
                for key in adata.obs["labels"].cat.categories
            }
            palette["other"] = (0.9, 0.9, 0.9, 0.001)
            palette[groups[0]] = tuple(list(to_rgba("goldenrod")[:3]) + [0.01])
            palette[groups[1]] = tuple(list(to_rgba("tomato")[:3]) + [0.01])
            # palette[groups[2]] = tuple(list(to_rgba("steelblue")[:3]) + [0.1])
            # palette[groups[3]] = tuple(list(to_rgba("deeppink")[:3]) + [0.1])
            # palette[groups[4]] = tuple(list(to_rgba("purple")[:3]) + [0.1])

            sc.pl.umap(
                adata,
                color="labels",
                ax=ax,
                add_outline=True,
                size=35,
                groups=groups,
                palette=palette,
                na_color=palette["other"],
                legend_loc="lower right",
                frameon=False,
                zorder=4,
            )
            # Curate legend
            legend_handles, legend_labels = ax.get_legend_handles_labels()
            # Remove NA
            legend_handles = legend_handles[:-1]
            legend_labels = legend_labels[:-1]
            new_labels = []
            for label in legend_labels:
                if "znev-inf" in label:
                    new_labels.append("Zootermopsis: " + label.split("_")[1])
                else:
                    new_labels.append("Drosophila: " + label.split("_")[2])
            legend_labels = new_labels
            # Increase opacity
            for lh in legend_handles:
                lh.set_alpha(1.0)
            ax.legend(
                legend_handles,
                legend_labels,
                loc="best",
                fontsize=12,
                frameon=True,
            )
            ax.set_title("")
        fig.tight_layout()
        if args.savefig:
            fig.savefig(
                f"../../figures/znev/umap_znev_drosophila_with_homologs_conserved.svg",
            )
            fig.savefig(
                f"../../figures/znev/umap_znev_drosophila_with_homologs_conserved.png",
                dpi=300,
            )

        print("Plot evidence of T1 vs oenocytes")
        fig, axs = plt.subplots(2, 3, figsize=(13.5, 9), sharex=True, sharey=True)

        # Species
        ax = axs[0, 0]
        sc.pl.umap(
            adata,
            color="species",
            ax=ax,
            add_outline=True,
            size=35,
            palette={
                "d_melanogaster": "lightgrey",
                "znev-inf": "tomato",
            },
            alpha=0.35,
            legend_loc="lower right",
            frameon=False,
            zorder=4,
        )
        legend_handles, legend_labels = ax.get_legend_handles_labels()
        species_conv = {
            "znev-inf": "Zn",
            "d_melanogaster": "Dm",
        }
        legend_labels = [species_conv[x] for x in legend_labels]
        ax.legend(
            legend_handles,
            legend_labels,
        )

        # Cell types
        cell_type_znev = "T1"
        cell_type_dmel = annotations.at[cell_type_znev, "annotation"]
        ax = axs[1, 0]
        groups = [
            "znev-inf_" + cell_type_znev,
            # "znev-inf_oenocyte",
            "d_melanogaster_oenocyte",
            "d_melanogaster_epithelial",
            "d_melanogaster_epidermal",
        ]
        palette = {
            key: (0.9, 0.9, 0.9, 0.001) for key in adata.obs["labels"].cat.categories
        }
        palette["other"] = (0.9, 0.9, 0.9, 0.001)
        palette[groups[0]] = tuple(list(to_rgba("goldenrod")[:3]) + [0.1])
        palette[groups[1]] = tuple(list(to_rgba("lightgreen")[:3]) + [0.1])
        palette[groups[2]] = tuple(list(to_rgba("steelblue")[:3]) + [0.1])
        palette[groups[3]] = tuple(list(to_rgba("deeppink")[:3]) + [0.1])
        # palette[groups[4]] = tuple(list(to_rgba("purple")[:3]) + [0.1])

        sc.pl.umap(
            adata,
            color="labels",
            ax=ax,
            add_outline=True,
            size=35,
            groups=groups,
            palette=palette,
            na_color=palette["other"],
            legend_loc="lower right",
            frameon=False,
            zorder=4,
        )
        # Curate legend
        legend_handles, legend_labels = ax.get_legend_handles_labels()
        # Remove NA
        legend_handles = legend_handles[:-1]
        legend_labels = legend_labels[:-1]
        celltype_conv = {
            "d_melanogaster_oenocyte": "D: oenocyte",
            "d_melanogaster_epidermal": "D: epidermal",
            "d_melanogaster_epithelial": "D: epithelial",
            # "znev-inf_oenocyte": "Z: oenocyte",
            "znev-inf_T1": "Z: T1",
        }
        legend_labels = [celltype_conv[x] for x in legend_labels]
        # Increase opacity
        for lh in legend_handles:
            lh.set_alpha(1.0)
        legend_handles = [
            legend_handles[3],
            legend_handles[2],
            legend_handles[1],
            legend_handles[0],
        ]
        legend_labels = [
            legend_labels[3],
            legend_labels[2],
            legend_labels[1],
            legend_labels[0],
        ]
        ax.legend(
            legend_handles,
            legend_labels,
            loc="best",
            fontsize=9,
            frameon=True,
        )
        ax.set_title("Cell type")

        for ax_col, (_, homology_row) in zip(
            axs.T[1:], termite_homolog_table.iterrows()
        ):
            znev_gene = homology_row["znev_gene_id"]
            dmel_homolog = homology_row["dmel_gene_symbol"]

            # znev gene expression
            adata.obs["tmp_znev"] = np.nan
            adata.obs.loc[adata_znev_orig.obs_names, "tmp_znev"] = (
                adata_znev_orig[:, znev_gene].X.toarray().flatten()
            )
            sc.pl.umap(
                adata,
                color="tmp_znev",
                ax=ax_col[0],
                add_outline=True,
                size=35,
                cmap="viridis",
                title=f"Zootermopsis: {znev_gene}",
                frameon=False,
            )

            # dmel homolog expression
            adata.obs["tmp_dmel"] = np.nan
            adata.obs.loc[adata_dmel_orig.obs_names, "tmp_dmel"] = (
                adata_dmel_orig[:, dmel_homolog].X.toarray().flatten()
            )
            sc.pl.umap(
                adata,
                color="tmp_dmel",
                ax=ax_col[1],
                add_outline=True,
                size=35,
                cmap="viridis",
                title=f"Drosophila: {dmel_homolog}",
                frameon=False,
            )

        del adata.obs["tmp_znev"], adata.obs["tmp_dmel"]
        fig.tight_layout()

        if args.savefig:
            fig.savefig(
                f"../../figures/znev/umap_znev_drosophila_with_homologs_{cell_type_znev}.svg",
            )
            fig.savefig(
                f"../../figures/znev/umap_znev_drosophila_with_homologs_{cell_type_znev}.png",
                dpi=300,
            )

        print(
            "Show that those two genes are coexpressed in T1 but not in any Drosophila cell type"
        )
        for _, homology_row in termite_homolog_table.iterrows():
            gene_znev = homology_row["znev_gene_id"]
            gene_dmel = homology_row["dmel_gene_symbol"]
            adata_znev_orig.obs["tmp_znev"] = (
                adata_znev_orig[:, gene_znev].X.toarray().flatten()
            )
            adata_dmel_orig.obs["tmp_dmel"] = (
                adata_dmel_orig[:, gene_dmel].X.toarray().flatten()
            )
            avg_znev = (
                adata_znev_orig.obs[["cellType", "tmp_znev"]]
                .groupby("cellType")["tmp_znev"]
                .mean()
                .sort_values(ascending=False)
            )
            avg_dmel = (
                adata_dmel_orig.obs[["cell_type_curated", "tmp_dmel"]]
                .groupby("cell_type_curated")["tmp_dmel"]
                .mean()
                .sort_values(ascending=False)
            )
            ncts = 4
            cts_znev = avg_znev.index[:ncts]
            cts_dmel = avg_dmel.index[:ncts]
            fig, ax = plt.subplots(figsize=(6, 2))
            ax.barh(
                y=np.arange(ncts),
                width=avg_znev.loc[cts_znev],
                color="tomato",
                alpha=0.8,
            )
            ax.barh(
                y=np.arange(ncts),
                width=-avg_dmel.loc[cts_dmel],
                color="grey",
                alpha=0.8,
            )
            for ict, (ct, val) in enumerate(zip(cts_znev, avg_znev.loc[cts_znev])):
                ax.text(val + 0.1, ict, ct, fontsize=10, ha="left", va="center")
            for ict, (ct, val) in enumerate(zip(cts_dmel, avg_dmel.loc[cts_dmel])):
                ax.text(-val - 0.1, ict, ct, fontsize=10, ha="right", va="center")
            ax.axvline(0, color="black", lw=1)
            ax.text(
                0.5,
                -1,
                f"Zootermopsis: {gene_znev}",
                fontsize=10,
                ha="left",
                clip_on=False,
            )
            ax.text(
                -0.5,
                -1,
                f"Drosophila: {gene_dmel}",
                fontsize=10,
                ha="right",
                clip_on=False,
            )
            ax.invert_yaxis()
            ax.set_yticks([])
            ax.set_yticklabels([])
            ax.spines["left"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
            ax.set_xlabel("Average expression (log1p cptt)")
            fig.tight_layout()

            if True:  # args.savefig:
                fig.savefig(
                    f"../../figures/znev/barplot_comparative_T1_{gene_dmel}.svg",
                )
                fig.savefig(
                    f"../../figures/znev/barplot_comparative_T1_{gene_dmel}.png",
                    dpi=300,
                )

        print("Show genes expressedby T1 that are and are not homologous to fly genes")
        # NOTE: The table says evalue_lt_10 but it's just the raw evalue from BLAST, no log
        znev_T1_gene_homology_table = pd.read_excel(
            "../../data/znev/T1_markers_king_queen_blast.ods",
        )
        genes_no_homology = (
            znev_T1_gene_homology_table.loc[
                ~znev_T1_gene_homology_table["homolog_supported_eval_lt_0.00001"]
            ]
            .query("(logfc > 2) & (wilcoxon_score > 6)")["znev_gene_id"]
            .values.tolist()
        )
        genes_with_homology = (
            znev_T1_gene_homology_table.loc[
                znev_T1_gene_homology_table["homolog_supported_eval_lt_0.00001"]
            ]
            .query("(logfc > 2) & (wilcoxon_score > 6)")["znev_gene_id"]
            .values.tolist()[:10]
        )
        cell_type_order = [
            "muscle cell",
            "fat cell",
            "neuron",
            "CNS neuron",
            "sensory neuron",
            "gustatory neuron",
            "cardiac cell",
            "glial cell",
            "hemocyte",
            "crystal cell",
            "epithelial",
            "antimicrobial",
            "oenocyte",
            "stem cell",
            "intestinal progenitor like",
            "excretory",
            "Malpighian tubule stellate",
            "female reproductive system",
            "T1",
            "T2",
            "T3",
            "T4",
            "T5",
            "T6",
        ]
        fig = (
            sc.pl.dotplot(
                adata_znev_orig,
                var_names=genes_with_homology + genes_no_homology,
                groupby="cellType",
                return_fig=True,
                categories_order=cell_type_order,
                figsize=(15, 10),
            )
            .get_axes()["mainplot_ax"]
            .figure
        )
        fig.axes[0].axvline(
            x=len(genes_with_homology),
            color="black",
            lw=1,
            ls="--",
        )
        ax_homology = fig.add_axes(rect=(0.125, 0.89, 0.68, 0.08))
        # TODO: check evalue default
        homology_for_plot = znev_T1_gene_homology_table.set_index("znev_gene_id").loc[
            genes_with_homology + genes_no_homology, "blast_evalue_lt_10"
        ]
        homology_for_plot = (-np.log10(np.clip(homology_for_plot, 1e-100, 10))).fillna(
            0
        )
        ax_homology.bar(
            x=0.5 + np.arange(len(homology_for_plot)),
            height=homology_for_plot.values,
            color="tomato",
        )
        ax_homology.axvline(
            x=len(genes_with_homology),
            color="black",
            lw=1,
            ls="--",
        )
        ax_homology.set_ylabel("-log10[E]\n(BLAST)")
        ax_homology.set_xticks(
            0.5 + np.arange(len(genes_with_homology + genes_no_homology))
        )
        ax_homology.set_xticklabels([])
        ax_homology.set_xlim(fig.axes[0].get_xlim())
        fig.text(0.25, 0.98, "Homologous to fly", fontsize=10)
        fig.text(0.62, 0.98, "No fly homolog", fontsize=10)

        if args.savefig:
            fig.savefig(
                f"../../figures/znev/znev_dotplot_T1_markers.svg",
            )
            fig.savefig(
                f"../../figures/znev/znev_dotplot_T1_markers.png",
                dpi=300,
            )
