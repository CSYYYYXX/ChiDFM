#!/usr/bin/env python
"""
Ablation experiment chirality control evaluation script

Select enantiomer pairs from the test set, generate molecules with c_R and c_S conditions,
and compute R@c_R, S@c_S, Pref, Flip and other metrics.

Usage:
    python scripts/eval_ablation_chirality.py \
        --ckpt_path <checkpoint_path> \
        --model_name full \
        --n_pairs 10 \
        --n_gen_per_cond 10 \
        --gpu 0

Metric descriptions (corresponding to paper Table 2):
    R@c_R:  Proportion of R configuration generated under R condition (among chiral molecules)
    S@c_S:  Proportion of S configuration generated under S condition (among chiral molecules)
    Pref:   Average preference rate = (R@c_R + S@c_S) / 2
    Flip:   Flip consistency = proportion of enantiomer pairs where c_R dominates R and c_S dominates S
"""

import os
import sys
import argparse
import json
import pickle
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import torch
import numpy as np
from rdkit import Chem, RDLogger
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

# Add src to path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))
os.chdir(PROJECT_ROOT)


def parse_args():
    parser = argparse.ArgumentParser(description="Ablation experiment chirality control evaluation")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--model_name", type=str, default="unknown", help="Model name (used for result naming)")
    parser.add_argument("--n_pairs", type=int, default=10, help="Number of enantiomer pairs to use")
    parser.add_argument("--n_gen_per_cond", type=int, default=100, help="Number of molecules to generate per condition")
    parser.add_argument("--batch_size", type=int, default=100, help="Number of molecules per batch")
    parser.add_argument("--sample_steps", type=int, default=500, help="Sampling steps")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default="eval_results/ablation_chirality",
                        help="Output directory")
    return parser.parse_args()


def get_molecule_chirality(smiles):
    """Get chirality information of a molecule, returns (type, R_count, S_count)"""
    if smiles is None:
        return "invalid", 0, 0
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return "invalid", 0, 0
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    n_R = n_S = 0
    for atom in mol.GetAtoms():
        if atom.HasProp("_CIPCode"):
            cip = atom.GetProp("_CIPCode")
            if cip == "R":
                n_R += 1
            elif cip == "S":
                n_S += 1
    if n_R == 0 and n_S == 0:
        return "achiral", 0, 0
    elif n_R > 0 and n_S == 0:
        return "pure_R", n_R, 0
    elif n_S > 0 and n_R == 0:
        return "pure_S", 0, n_S
    else:
        return "mixed", n_R, n_S


def find_enantiomer_pairs(data_dir):
    """
    Find all enantiomer pairs (R-S pairs) from the test set.
    Returns [(r_idx, s_idx, r_smiles, s_smiles), ...]
    """
    test_npz = np.load(os.path.join(data_dir, "test.npz"), allow_pickle=True)
    test_smiles = test_npz["smiles"]

    # Use SMILES with stereo info removed as key, group by scaffold
    canonical_map = defaultdict(list)
    for i, s in enumerate(test_smiles):
        mol = Chem.MolFromSmiles(str(s))
        if mol:
            Chem.RemoveStereochemistry(mol)
            flat_smi = Chem.MolToSmiles(mol)
            canonical_map[flat_smi].append(i)

    # Find R-S enantiomer pairs
    pairs = []
    for flat_smi, indices in canonical_map.items():
        if len(indices) < 2:
            continue
        chiralities = {}
        for idx in indices:
            mol = Chem.MolFromSmiles(str(test_smiles[idx]))
            if mol:
                Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
                r, s = 0, 0
                for a in mol.GetAtoms():
                    if a.HasProp("_CIPCode"):
                        c = a.GetProp("_CIPCode")
                        if c == "R": r += 1
                        elif c == "S": s += 1
                if r > 0 and s == 0:
                    chiralities[idx] = "R"
                elif s > 0 and r == 0:
                    chiralities[idx] = "S"

        r_idx = [k for k, v in chiralities.items() if v == "R"]
        s_idx = [k for k, v in chiralities.items() if v == "S"]
        if r_idx and s_idx:
            pairs.append((r_idx[0], s_idx[0], str(test_smiles[r_idx[0]]), str(test_smiles[s_idx[0]])))

    return pairs


def load_model(ckpt_path, device):
    """Load model and dataset information"""
    from omegaconf import OmegaConf
    from chiral_discrete_flow_model import ChiralDiscreteFlowModel
    from datasets import cmcds_dataset
    from models.extra_features import ExtraFeatures
    from models.extra_features_molecular import ExtraMolecularFeatures
    from metrics.molecular_metrics import SamplingMolecularMetrics
    from metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
    from analysis.visualization import MolecularVisualization

    # Find hydra config from checkpoint directory
    ckpt_dir = Path(ckpt_path).parent
    # Search upward for .hydra/config.yaml
    for parent in [ckpt_dir.parent.parent, ckpt_dir.parent.parent.parent]:
        hydra_path = parent / ".hydra" / "config.yaml"
        if hydra_path.exists():
            break
    else:
        raise FileNotFoundError(f"Cannot find hydra config, search paths: {ckpt_dir}")

    print(f"  Config file: {hydra_path}")
    cfg = OmegaConf.load(hydra_path)

    # Create dataset
    datamodule = cmcds_dataset.CMCDSDataModule(cfg)
    dataset_infos = cmcds_dataset.CMCDSInfos(datamodule=datamodule, cfg=cfg)
    dataset_smiles = cmcds_dataset.get_cmcds_smiles(
        cfg=cfg, datamodule=datamodule, dataset_infos=dataset_infos, evaluate_datasets=False
    )

    extra_features = ExtraFeatures(cfg.model.extra_features, cfg.model.rrwp_steps, dataset_info=dataset_infos)
    domain_features = ExtraMolecularFeatures(dataset_infos=dataset_infos)
    dataset_infos.compute_input_output_dims(
        datamodule=datamodule, extra_features=extra_features, domain_features=domain_features
    )

    train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)
    add_virtual_states = "absorbing" == cfg.model.transition
    sampling_metrics = SamplingMolecularMetrics(
        dataset_infos, dataset_smiles, cfg, add_virtual_states=add_virtual_states
    )
    visualization_tools = MolecularVisualization(cfg.dataset.remove_h, dataset_infos=dataset_infos)

    # Load model
    model = ChiralDiscreteFlowModel.load_from_checkpoint(
        ckpt_path, cfg=cfg,
        dataset_infos=dataset_infos, train_metrics=train_metrics,
        sampling_metrics=sampling_metrics, visualization_tools=visualization_tools,
        extra_features=extra_features, domain_features=domain_features,
        map_location=device
    )
    model = model.to(device)
    model.eval()

    return model, cfg, dataset_infos, datamodule


def generate_with_condition(model, cond_vec, n_gen, dataset_infos, device, sample_steps=500, batch_size=100):
    """
    Generate n_gen molecules with a given condition vector, return SMILES list.
    Supports batch generation to control GPU memory usage.
    
    Args:
        cond_vec: numpy array, 128-dim condition vector (enantiomer discriminative features)
        n_gen: total number to generate
        batch_size: number per batch
    """
    from analysis.rdkit_functions import build_molecule, mol2smiles

    model.sample_T = sample_steps

    original_test_labels = model.test_labels
    smiles_list = []

    try:
        n_remaining = n_gen
        batch_id = 0
        while n_remaining > 0:
            cur_batch = min(batch_size, n_remaining)

            # Build condition tensor: (cur_batch, 128)
            cond_tensor = torch.tensor(cond_vec, dtype=torch.float32).unsqueeze(0).expand(cur_batch, -1).to(device)
            model.test_labels = cond_tensor

            with torch.no_grad():
                result = model.sample_batch(
                    batch_id=batch_id, batch_size=cur_batch,
                    keep_chain=0, number_chain_steps=1,
                    save_final=0, save_visualization=False
                )
                molecule_list = result[0]
                for mol_data in molecule_list:
                    atom_types, edge_types, stereo_types = mol_data
                    mol = build_molecule(
                        atom_types, edge_types, dataset_infos.atom_decoder,
                        stereo_types=stereo_types
                    )
                    smi = mol2smiles(mol)
                    smiles_list.append(smi)

            n_remaining -= cur_batch
            batch_id += 1
    finally:
        model.test_labels = original_test_labels

    return smiles_list


def compute_metrics(pair_results):
    """
    Compute chirality control metrics as defined in the paper.
    
    Metric definitions:
    - R@c_R (accuracy): Mean of R/valid_molecules under R condition (averaged across pairs)
    - S@c_S (accuracy): Mean of S/valid_molecules under S condition (averaged across pairs)
    - Pref  (preference rate): Proportion of conditions where a chiral config is >1/3 of valid and >60% of chiral molecules
    - Flip  (flip rate): Using chiral molecules as denominator, proportion of pairs where dominant config (>60%) flips between conditions
    
    Args:
        pair_results: list of dict
    Returns:
        metrics: dict
    """
    VALID_THRESHOLD = 1.0 / 3   # Threshold for proportion among valid molecules
    CHIRAL_THRESHOLD = 0.6      # Threshold for proportion among chiral molecules

    n_pairs = len(pair_results)

    # Accuracy: collect R/valid and S/valid per pair
    r_acc_list = []   # Per pair: R/valid_molecules under R condition
    s_acc_list = []   # Per pair: S/valid_molecules under S condition

    pref_count = 0        # Number of conditions meeting preference criteria (denominator=2*n_pairs)
    flip_consistent = 0   # Number of flip-consistent pairs

    # Overall statistics
    total_valid = 0
    total_invalid = 0
    total_achiral = 0
    total_generated = 0

    per_pair_details = []

    for pr in pair_results:
        pair_detail = {"pair_id": pr["pair_id"]}

        # Count generation results under c_R condition
        r_under_cR = 0
        s_under_cR = 0
        achiral_cR = 0
        invalid_cR = 0
        for smi in pr["gen_under_cR"]:
            total_generated += 1
            chir_type, _, _ = get_molecule_chirality(smi)
            if chir_type == "pure_R":
                r_under_cR += 1
                total_valid += 1
            elif chir_type == "pure_S":
                s_under_cR += 1
                total_valid += 1
            elif chir_type == "achiral":
                achiral_cR += 1
                total_valid += 1
                total_achiral += 1
            elif chir_type == "mixed":
                total_valid += 1
            else:
                invalid_cR += 1
                total_invalid += 1

        # Count generation results under c_S condition
        r_under_cS = 0
        s_under_cS = 0
        achiral_cS = 0
        invalid_cS = 0
        for smi in pr["gen_under_cS"]:
            total_generated += 1
            chir_type, _, _ = get_molecule_chirality(smi)
            if chir_type == "pure_R":
                r_under_cS += 1
                total_valid += 1
            elif chir_type == "pure_S":
                s_under_cS += 1
                total_valid += 1
            elif chir_type == "achiral":
                achiral_cS += 1
                total_valid += 1
                total_achiral += 1
            elif chir_type == "mixed":
                total_valid += 1
            else:
                invalid_cS += 1
                total_invalid += 1

        # --- Compute metrics ---
        valid_cR = r_under_cR + s_under_cR + achiral_cR
        valid_cS = r_under_cS + s_under_cS + achiral_cS
        chiral_cR = r_under_cR + s_under_cR
        chiral_cS = r_under_cS + s_under_cS

        # 1. Accuracy: R/valid_molecules under R condition, S/valid_molecules under S condition
        r_acc = r_under_cR / valid_cR if valid_cR > 0 else 0.0
        s_acc = s_under_cS / valid_cS if valid_cS > 0 else 0.0
        r_acc_list.append(r_acc)
        s_acc_list.append(s_acc)

        # 2. Preference rate: a chiral config is >1/3 of valid and >60% of chiral molecules
        # c_R condition
        if valid_cR > 0 and chiral_cR > 0:
            for count in [r_under_cR, s_under_cR]:
                valid_ratio = count / valid_cR
                chiral_ratio = count / chiral_cR
                if valid_ratio > VALID_THRESHOLD and chiral_ratio > CHIRAL_THRESHOLD:
                    pref_count += 1
                    break  # Count at most once per condition
        # c_S condition
        if valid_cS > 0 and chiral_cS > 0:
            for count in [r_under_cS, s_under_cS]:
                valid_ratio = count / valid_cS
                chiral_ratio = count / chiral_cS
                if valid_ratio > VALID_THRESHOLD and chiral_ratio > CHIRAL_THRESHOLD:
                    pref_count += 1
                    break

        # 3. Flip rate: using chiral molecules as denominator, >60% is dominant, dominant config flips between conditions
        dominant_cR = "tie"
        if chiral_cR > 0:
            if r_under_cR / chiral_cR > CHIRAL_THRESHOLD:
                dominant_cR = "R"
            elif s_under_cR / chiral_cR > CHIRAL_THRESHOLD:
                dominant_cR = "S"

        dominant_cS = "tie"
        if chiral_cS > 0:
            if r_under_cS / chiral_cS > CHIRAL_THRESHOLD:
                dominant_cS = "R"
            elif s_under_cS / chiral_cS > CHIRAL_THRESHOLD:
                dominant_cS = "S"

        is_flip = (dominant_cR != "tie" and dominant_cS != "tie" and dominant_cR != dominant_cS)
        if is_flip:
            flip_consistent += 1

        pair_detail.update({
            "cR": {"R": r_under_cR, "S": s_under_cR, "achiral": achiral_cR, "invalid": invalid_cR,
                    "valid": valid_cR, "chiral": chiral_cR, "dominant": dominant_cR},
            "cS": {"R": r_under_cS, "S": s_under_cS, "achiral": achiral_cS, "invalid": invalid_cS,
                    "valid": valid_cS, "chiral": chiral_cS, "dominant": dominant_cS},
            "r_acc": round(r_acc, 4),
            "s_acc": round(s_acc, 4),
            "flip_consistent": is_flip,
        })
        per_pair_details.append(pair_detail)

    # Compute global metrics
    import numpy as _np
    R_acc = _np.mean(r_acc_list) if r_acc_list else 0.0
    R_std = _np.std(r_acc_list) if r_acc_list else 0.0
    S_acc = _np.mean(s_acc_list) if s_acc_list else 0.0
    S_std = _np.std(s_acc_list) if s_acc_list else 0.0
    total_conditions = 2 * n_pairs
    Pref = pref_count / total_conditions if total_conditions > 0 else 0.0
    Flip = flip_consistent / n_pairs if n_pairs > 0 else 0.0

    metrics = {
        "R@c_R acc (%)": round(R_acc * 100, 2),
        "R@c_R std (%)": round(R_std * 100, 2),
        "S@c_S acc (%)": round(S_acc * 100, 2),
        "S@c_S std (%)": round(S_std * 100, 2),
        "Pref (%)": round(Pref * 100, 2),
        "Flip (%)": round(Flip * 100, 2),
        "n_pairs": n_pairs,
        "total_generated": total_generated,
        "total_valid": total_valid,
        "total_invalid": total_invalid,
        "total_achiral": total_achiral,
        "validity (%)": round(total_valid / total_generated * 100, 2) if total_generated > 0 else 0,
        "pref_count": pref_count,
        "flip_consistent": flip_consistent,
        "per_pair_details": per_pair_details,
    }
    return metrics


def main():
    args = parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 70)
    print(f"Ablation Experiment Chirality Control Evaluation")
    print(f"=" * 70)
    print(f"  Model: {args.model_name}")
    print(f"  Checkpoint: {args.ckpt_path}")
    print(f"  Number of enantiomer pairs: {args.n_pairs}")
    print(f"  Generations per condition: {args.n_gen_per_cond}")
    print(f"  Sampling steps: {args.sample_steps}")
    print(f"  GPU: {args.gpu}")
    print(f"  Device: {device}")
    print()

    # 1. Load model
    print("[1/4] Loading model...")
    model, cfg, dataset_infos, datamodule = load_model(args.ckpt_path, device)
    print(f"  Model loaded successfully")

    # 2. Find enantiomer pairs from test set
    print("\n[2/4] Finding enantiomer pairs in test set...")
    data_dir = datamodule.datadir
    all_pairs = find_enantiomer_pairs(data_dir)
    print(f"  Test set contains {len(all_pairs)} enantiomer pairs")

    # Randomly select n_pairs pairs
    np.random.seed(args.seed)
    selected_indices = np.random.choice(len(all_pairs), size=min(args.n_pairs, len(all_pairs)), replace=False)
    selected_pairs = [all_pairs[i] for i in selected_indices]
    print(f"  Randomly selected {len(selected_pairs)} enantiomer pairs")

    # Load condition vectors
    cond_path = os.path.join(data_dir, "cmcds_cond_final.bin")
    with open(cond_path, "rb") as f:
        cond_data = pickle.load(f)
    cond_vars = cond_data[-1] if isinstance(cond_data, list) else cond_data
    test_cond = cond_vars["test"]

    # 3. Generate molecules for each enantiomer pair
    print(f"\n[3/4] Starting generation... ({len(selected_pairs)} pairs x {args.n_gen_per_cond * 2} molecules/pair = {len(selected_pairs) * args.n_gen_per_cond * 2} molecules)")
    pair_results = []

    for i, (r_idx, s_idx, r_smi, s_smi) in enumerate(selected_pairs):
        print(f"\n  --- Pair {i+1}/{len(selected_pairs)} ---")
        print(f"  R: {r_smi[:60]}...")
        print(f"  S: {s_smi[:60]}...")

        # Take last 128 dims as condition
        cond_R = np.array(test_cond[r_idx])[96:]
        cond_S = np.array(test_cond[s_idx])[96:]

        # Generate under c_R condition
        print(f"  Generating {args.n_gen_per_cond} molecules under c_R condition...")
        gen_cR = generate_with_condition(
            model, cond_R, args.n_gen_per_cond, dataset_infos, device,
            args.sample_steps, args.batch_size
        )

        # Generate under c_S condition
        print(f"  Generating {args.n_gen_per_cond} molecules under c_S condition...")
        gen_cS = generate_with_condition(
            model, cond_S, args.n_gen_per_cond, dataset_infos, device,
            args.sample_steps, args.batch_size
        )

        # Print quick stats for current pair
        r_in_cR = sum(1 for s in gen_cR if get_molecule_chirality(s)[0] == "pure_R")
        s_in_cS = sum(1 for s in gen_cS if get_molecule_chirality(s)[0] == "pure_S")
        print(f"  Result: R={r_in_cR}/{args.n_gen_per_cond} under c_R, S={s_in_cS}/{args.n_gen_per_cond} under c_S")

        pair_results.append({
            "pair_id": i,
            "r_idx": int(r_idx),
            "s_idx": int(s_idx),
            "r_smiles_ref": r_smi,
            "s_smiles_ref": s_smi,
            "gen_under_cR": gen_cR,
            "gen_under_cS": gen_cS,
        })

    # 4. Compute metrics
    print(f"\n[4/4] Computing metrics...")
    metrics = compute_metrics(pair_results)

    # Print results
    print("\n" + "=" * 70)
    print(f"  Model: {args.model_name}")
    print(f"=" * 70)
    print(f"\n  [Chirality Control Metrics]")
    print(f"  R@c_R:  {metrics['R@c_R acc (%)']:6.2f}% ± {metrics['R@c_R std (%)']:5.2f}%")
    print(f"  S@c_S:  {metrics['S@c_S acc (%)']:6.2f}% ± {metrics['S@c_S std (%)']:5.2f}%")
    print(f"  Pref:   {metrics['Pref (%)']:6.2f}%")
    print(f"  Flip:   {metrics['Flip (%)']:6.2f}%")
    print(f"\n  [Basic Statistics]")
    print(f"  Total generated:   {metrics['total_generated']}")
    print(f"  Validity:   {metrics['validity (%)']:.2f}%")
    print(f"  Achiral:   {metrics['total_achiral']}")

    print(f"\n  [Per-Pair Details]")
    for pd_item in metrics["per_pair_details"]:
        cR = pd_item["cR"]
        cS = pd_item["cS"]
        flip_str = "✓" if pd_item["flip_consistent"] else "✗"
        print(f"  Pair{pd_item['pair_id']:2d}: c_R→R={cR['R']},S={cR['S']},ach={cR['achiral']},inv={cR['invalid']} | "
              f"c_S→R={cS['R']},S={cS['S']},ach={cS['achiral']},inv={cS['invalid']} | Flip={flip_str}")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_file = output_dir / f"{args.model_name}_{timestamp}.json"

    # Remove SMILES lists from per_pair_details (too large), save separately
    save_metrics = {k: v for k, v in metrics.items() if k != "per_pair_details"}
    save_metrics["per_pair_details"] = metrics["per_pair_details"]

    save_data = {
        "model_name": args.model_name,
        "ckpt_path": args.ckpt_path,
        "n_pairs": args.n_pairs,
        "n_gen_per_cond": args.n_gen_per_cond,
        "sample_steps": args.sample_steps,
        "seed": args.seed,
        "metrics": save_metrics,
        "timestamp": timestamp,
    }

    # Save all generated SMILES
    smiles_data = {}
    for pr in pair_results:
        pid = pr["pair_id"]
        smiles_data[f"pair_{pid}_ref_R"] = pr["r_smiles_ref"]
        smiles_data[f"pair_{pid}_ref_S"] = pr["s_smiles_ref"]
        smiles_data[f"pair_{pid}_gen_cR"] = pr["gen_under_cR"]
        smiles_data[f"pair_{pid}_gen_cS"] = pr["gen_under_cS"]
    save_data["generated_smiles"] = smiles_data

    with open(result_file, "w") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {result_file}")

    # Also save a concise summary
    summary_file = output_dir / f"{args.model_name}_summary.txt"
    with open(summary_file, "w") as f:
        f.write(f"Model: {args.model_name}\n")
        f.write(f"Checkpoint: {args.ckpt_path}\n")
        f.write(f"Pairs: {args.n_pairs}, Gen/cond: {args.n_gen_per_cond}\n")
        f.write(f"---\n")
        f.write(f"R@c_R_acc:  {metrics['R@c_R acc (%)']:.2f}%\n")
        f.write(f"R@c_R_std:  {metrics['R@c_R std (%)']:.2f}%\n")
        f.write(f"S@c_S_acc:  {metrics['S@c_S acc (%)']:.2f}%\n")
        f.write(f"S@c_S_std:  {metrics['S@c_S std (%)']:.2f}%\n")
        f.write(f"Pref:   {metrics['Pref (%)']:.2f}%\n")
        f.write(f"Flip:   {metrics['Flip (%)']:.2f}%\n")
        f.write(f"Valid:  {metrics['validity (%)']:.2f}%\n")
    print(f"  Summary saved: {summary_file}")


if __name__ == "__main__":
    main()
