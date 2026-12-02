"""Test SATURN-xfer on a termite species, Zootermopsis nevadensis.

This must be run inside the Python 3.10 saturn conda environment: source ~/miniconda3/bin/activate && conda activate saturn

"""

import os
import pathlib
import pandas as pd
import subprocess as sp
import argparse


training_species_list = [
    "a_queenslandica",
    "a_thaliana",
    "c_elegans",
    "c_gigas",
    "c_hemisphaerica",
    "d_melanogaster",
    "d_rerio",
    "h_miamia",
    "h_sapiens",
    "i_pulchra",
    "l_minuta",
    "m_leidyi",
    "m_murinus",
    "m_musculus",
    "n_vectensis",
    "p_crozieri",
    "p_dumerilii",
    "s_lacustris",
    "s_mansoni",
    "s_mediterranea",
    "s_pistillata",
    "t_adhaerens",
    "t_aestivum",
    "x_laevis",
    "z_mays",
]
training_species_dict = {key: i + 1 for i, key in enumerate(training_species_list)}

xfer_species_dict = {
    "dmel": ["d_melanogaster.h5ad", "d_melanogaster_gene_all_esm1b.pt"],
    "znev": [
        "znev_prepared_for_SATURN-xfer_king_queen.h5ad",
        "Znev_gene_all_esm1b.pt",
    ],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SATURN-xfer on the termite data.")
    parser.add_argument("--dry", action="store_true", help="Dry run")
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
        help="Infer embedding for data of this species",
        choices=list(xfer_species_dict.keys()),
        default="znev",
    )
    parser.add_argument(
        "--train", action="store_true", help="Whether to fine-tune the transfer model"
    )
    parser.add_argument(
        "--secondary-analysis", action="store_true", help="Perform secondary analysis"
    )
    parser.add_argument(
        "--random-weights",
        action="store_true",
        help="Initialise the top layer with random weights.",
    )
    parser.add_argument(
        "--encoder",
        choices=["pretrain", "metric"],
        default="metric",
        help="Which encoder to use",
    )
    parser.add_argument(
        "--n-finetune-epochs", default=30, help="Number of epochs in finetuning"
    )
    parser.add_argument(
        "--guide-species",
        type=str,
        default="d_melanogaster",
        help="Guide species for inference",
    )
    args = parser.parse_args()

    fasta_root_folder = pathlib.Path(
        "/home/fabio/projects/compressed_atlas/cell_atlas_approximations_analysis/data/reference_atlases/peptide_sequences/"
    )
    embedding_root_fdn = fasta_root_folder.parent / "esm_embeddings"
    embeddings_summary_fdn = embedding_root_fdn.parent / "esm_embeddings_summaries/"
    h5ad_fdn = embeddings_summary_fdn.parent / "h5ads"
    training_output_fdn = (
        embeddings_summary_fdn.parent
        / f"output_nmacro{args.n_macrogenes}_nhvg{args.n_hvg}_epochs_p{args.n_pretrain_epochs}_m{args.n_epochs}"
    )
    # There is a "from_kdm" folder that contains the big models, just to make sure I don't delete them by mistake
    if not training_output_fdn.exists():
        training_output_fdn = (
            embeddings_summary_fdn.parent
            / "saturn_outputs_full_runs"
            / f"output_nmacro{args.n_macrogenes}_nhvg{args.n_hvg}_epochs_p{args.n_pretrain_epochs}_m{args.n_epochs}"
        )
    centroids_fn = (
        training_output_fdn / "centroids.pkl"
    )  # This is temp output to speed up later iterations (kmeans is costly, apparently)
    pretrain_model_fn = training_output_fdn / "pretrain_model.model"
    metric_model_fn = training_output_fdn / "metric_model.model"
    training_csv_fn = training_output_fdn / "in_csv.csv"
    trained_adata_path = training_output_fdn / "saturn_results" / "final_adata.h5ad"
    for fn in [pretrain_model_fn, metric_model_fn, training_csv_fn, trained_adata_path]:
        if not fn.exists():
            raise IOError(f"Missing training file: {fn}")

    termite_embeddings_summary_fdn = pathlib.Path(
        "/home/fabio/projects/compressed_atlas/cell_atlas_approximations_analysis/data/znev/esm1b_embeddings_summaries/"
    )
    termite_h5ad_fdn = pathlib.Path(
        "/home/fabio/projects/compressed_atlas/cell_atlas_approximations_analysis/data/znev/h5ads/"
    )

    output_fdn = (
        termite_embeddings_summary_fdn.parent / f"inference_output_{args.species}"
    )
    os.makedirs(output_fdn, exist_ok=True)

    # Build the CSV used by SATURN to connect the species
    species = args.species
    h5ad_fn = termite_h5ad_fdn / xfer_species_dict[species][0]
    embedding_summary_fn = (
        termite_embeddings_summary_fdn / xfer_species_dict[species][1]
    )
    if not h5ad_fn.exists():
        raise IOError("adata file not found")
    if not embedding_summary_fn.exists():
        raise IOError("embedding summary file not found")

    # Sanity check: verify all features used in the h5ad var_names have a corresponding embedding
    row = {"species": species, "path": h5ad_fn, "embedding_path": embedding_summary_fn}
    print("Checking", row["species"])
    adata = __import__("anndata").read_h5ad(row["path"])
    embedding = __import__("torch").load(row["embedding_path"])
    features_h5ad = adata.var_names
    features_emb = pd.Index(embedding.keys())
    features_xor = set(features_h5ad) ^ set(features_emb)
    if len(features_xor) > 0:
        if len(features_xor) < 10:
            nfea = len(features_xor)
            print(
                f"Features in h5ad but not in embedding ({nfea}), correcting h5ad file:",
                features_xor,
            )
            adata = adata[:, features_emb]
            adata.write_h5ad(row["path"])
        else:
            assert features_h5ad.isin(features_emb).all()
    del adata, embedding
    __import__("gc").collect()

    # Run SATURN-xfer inference: This script is renamed saturn-xfer.py in the new codebase
    script_fn = (
        pathlib.Path("/home/fabio/projects/termites")
        / "software"
        / "SATURN"
        / "inference.py"
    )
    call = [
        "python",
        str(script_fn),
        f"--in_adata_path={h5ad_fn}",
        f"--in_embeddings_path={embedding_summary_fn}",
        "--in_label_col=cellType",
        "--ref_label_col=cellType",
        f"--centroids_init_path={centroids_fn}",
        f"--pretrain_model_path={pretrain_model_fn}",
        f"--metric_model_path={metric_model_fn}",
        f"--work_dir={output_fdn}",  # This is general output
        f"--hv_genes={args.n_hvg}",
        "--seed=42",
        f"--species={args.species}-inf",
        f"--training_csv_path={training_csv_fn}",
        f"--encoder={args.encoder}",
    ]
    if args.train:
        call += [
            "--train",
            f"--trained_adata_path={trained_adata_path}",
            f"--epochs={args.n_finetune_epochs}",
        ]
    if args.random_weights:
        call += [
            "--random_weights",
        ]
    if args.guide_species is not None:
        call += [
            f"--guide_species={args.guide_species}",
        ]

    print(" ".join(call))
    if not args.dry:
        import time

        t0 = time.time()
        sp.run(" ".join(call), shell=True, check=True)
        t1 = time.time()
        dt = t1 - t0
        print(f"Runtime for inference: {dt:.1f} seconds.")

        print("Add runtime info to h5ad")
        import anndata

        for result_h5ad in output_fdn.iterdir():
            if args.species not in result_h5ad.stem:
                continue
            if f"guide_{args.guide_species}" not in result_h5ad.stem:
                continue
            if args.train and str(result_h5ad).endswith("finetuned.h5ad"):
                break
            elif (not args.train) and str(result_h5ad).endswith("zeroshot.h5ad"):
                break
        else:
            raise IOError("Inference output h5ad file not found")

        adata_inf = anndata.read_h5ad(result_h5ad)
        adata_inf.uns["runtime [seconds]"] = dt
        adata_inf.write(result_h5ad)

        if args.secondary_analysis:
            print("Begin secondary analysis")
            import numpy as np
            import scanpy as sc
            import matplotlib.pyplot as plt
            import seaborn as sns

            print("Load h5ad for inference and training")
            adata_inf = anndata.read_h5ad(result_h5ad)
            adata_train = anndata.read_h5ad(trained_adata_path)

            print("Limit training data to the guide/closest species")
            adata_train = adata_train[
                adata_train.obs["species"] == adata_inf.uns["guide_species"]
            ]
            adata = anndata.concat([adata_inf, adata_train])

            print("Now we can make obs unique")
            adata.obs_names_make_unique()

            print("PCA")
            sc.pp.pca(adata)

            print("KNN")
            sc.pp.neighbors(adata)

            print("UMAP")
            sc.tl.umap(adata, n_components=2)

            print("Standardise some cell type names and set new column")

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
                if species in xfer_species_dict:
                    cell_types = sorted(cell_types, key=int)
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

            print("Closest cell type matches")
            print("10 absolute closest")
            import torch

            cdis = torch.cdist(
                torch.tensor(adata_inf.X).to("cuda"),
                torch.tensor(adata_train.X).to("cuda"),
            )
            closest = torch.topk(cdis.ravel(), 10, largest=False)
            close_idx = np.unravel_index(closest.indices.cpu().numpy(), cdis.shape)
            for i_inf, i_train in zip(*close_idx):
                print(
                    f"{adata_inf.obs['ref_labels'].values[i_inf]} -> {adata_train.obs['ref_labels'].values[i_train]}"
                )

            print("10 absolute closest in UMAP space")
            import torch

            umap_inf = adata[adata.obs["species"] == f"{args.species}-inf"].obsm[
                "X_umap"
            ]
            umap_train = adata[adata.obs["species"] != f"{args.species}-inf"].obsm[
                "X_umap"
            ]
            cdis = torch.cdist(
                torch.tensor(umap_inf).to("cuda"),
                torch.tensor(umap_train).to("cuda"),
            )
            closest_umap = torch.topk(cdis.ravel(), 10, largest=False)
            close_idx = np.unravel_index(closest_umap.indices.cpu().numpy(), cdis.shape)
            for i_inf, i_train in zip(*close_idx):
                print(
                    f"{adata_inf.obs['ref_labels'].values[i_inf]} -> {adata_train.obs['ref_labels'].values[i_train]}"
                )

            print("By cell type, not in UMAP space")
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

            print(
                "Get percentages of correct predictions, whenever the correct cell type is found in the guide species"
            )
            # NOTE: this is somewhat unfair towards rare cell types because they can fall into the attraction basin of much bigger types
            # TODO: set up a statistically fairER test below
            from collections import defaultdict

            cell_types_guide = adata_train.obs["ref_labels"].cat.categories
            score = defaultdict(list)
            for idx, row in close_dic.iterrows():
                if idx not in cell_types_guide:
                    score["missing_from_guide"].append(idx)
                else:
                    best_match = row.idxmax()
                    if best_match == idx:
                        score["correct"].append(idx)
                    else:
                        score["incorrect"].append((idx, best_match))
            print(score)
            print(
                f"Correct: {len(score['correct'])}, incorrect: {len(score['incorrect'])}, missing from guide: {len(score['missing_from_guide'])}"
            )
