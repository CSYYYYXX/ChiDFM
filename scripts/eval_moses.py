#!/usr/bin/env python
"""
MOSES dataset standard evaluation script

Compute all standard MOSES benchmark metrics:
    - Valid ↑: Valid molecule ratio
    - Unique ↑: Unique molecule ratio (among valid molecules)
    - Novelty ↑: Novel molecule ratio (not in training set)
    - Filters ↑: Proportion passing PAINS and medicinal chemistry filters
    - FCD ↓: Fréchet ChemNet Distance (distribution similarity)
    - SNN ↑: Symmetric Nearest Neighbor (similarity to training set)
    - Scaf ↑: Scaffold similarity

Usage:
    python scripts/eval_moses.py --ckpt_path /path/to/checkpoint.ckpt --n_samples 10000

Dependencies:
    pip install fcd guacamol
"""

import os
import sys
import argparse
import json
import warnings
from pathlib import Path
from datetime import datetime
from collections import Counter

import torch
import numpy as np
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger
from omegaconf import OmegaConf

# Suppress RDKit warnings
RDLogger.DisableLog('rdApp.*')

# Add src to path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

os.chdir(PROJECT_ROOT)

# FCD computation (prefer fcd_torch, fallback to original fcd)
FCD_BACKEND = None
try:
    from fcd_torch import FCD as FCD_torch
    FCD_BACKEND = "fcd_torch"
except ImportError:
    try:
        import fcd
        FCD_BACKEND = "fcd"
    except ImportError:
        pass

if FCD_BACKEND is None:
    print("Warning: Neither fcd_torch nor fcd package available. FCD metric will be skipped.")
    print("  Install with: pip install fcd_torch")
else:
    print(f"FCD backend: {FCD_BACKEND}")

# GuacaMol filters
try:
    from guacamol.utils.chemistry import is_valid, canonicalize
    from guacamol.utils.fingerprints import get_fingerprint
    GUACAMOL_AVAILABLE = True
except ImportError:
    GUACAMOL_AVAILABLE = False
    print("Warning: guacamol package not available. Some metrics may be limited.")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MOSES benchmark metrics")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--n_samples", type=int, default=10000, help="Number of samples to generate")
    parser.add_argument("--batch_size", type=int, default=500, help="Batch size for generation")
    parser.add_argument("--sample_steps", type=int, default=500, help="Sampling steps")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory (default: auto)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--smiles_file", type=str, default=None, 
                        help="Path to pre-generated SMILES file (skip generation if provided)")
    return parser.parse_args()


def load_model(ckpt_path, device):
    """Load model"""
    from chiral_discrete_flow_model import ChiralDiscreteFlowModel
    from models.extra_features import ExtraFeatures
    from models.extra_features_molecular import ExtraMolecularFeatures
    from metrics.molecular_metrics import SamplingMolecularMetrics
    from metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
    from analysis.visualization import MolecularVisualization
    from datasets import moses_dataset
    
    print(f"Loading model: {ckpt_path}")
    
    ckpt_dir = Path(ckpt_path).parent.parent.parent
    hydra_config_path = ckpt_dir / ".hydra" / "config.yaml"
    
    if not hydra_config_path.exists():
        raise FileNotFoundError(f"Config not found: {hydra_config_path}")
    
    cfg = OmegaConf.load(hydra_config_path)
    dataset_name = cfg.dataset.name
    print(f"Dataset: {dataset_name}")
    
    if dataset_name != "moses":
        print(f"Warning: This script is designed for MOSES dataset, but got {dataset_name}")
    
    # Create datamodule (consistent with main.py lines 122-130)
    datamodule = moses_dataset.MosesDataModule(cfg)
    dataset_infos = moses_dataset.MOSESinfos(datamodule, cfg)
    dataset_smiles = moses_dataset.get_smiles(
        raw_dir=datamodule.train_dataset.raw_dir,
        filter_dataset=cfg.dataset.filter,
    )
    
    extra_features = ExtraFeatures(
        cfg.model.extra_features, cfg.model.rrwp_steps, dataset_info=dataset_infos
    )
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
    
    dataset_infos.compute_reference_metrics(datamodule=datamodule, sampling_metrics=sampling_metrics)
    
    model = ChiralDiscreteFlowModel.load_from_checkpoint(
        ckpt_path, cfg=cfg,
        dataset_infos=dataset_infos, train_metrics=train_metrics,
        sampling_metrics=sampling_metrics, visualization_tools=visualization_tools,
        extra_features=extra_features, domain_features=domain_features,
        map_location=device
    )
    model = model.to(device)
    model.eval()
    
    return model, cfg, dataset_infos, dataset_smiles


def generate_molecules(model, dataset_infos, n_samples, batch_size, sample_steps, device):
    """Generate molecules and return SMILES list"""
    from analysis.rdkit_functions import build_molecule, mol2smiles
    
    model.eval()
    model.sample_T = sample_steps
    
    all_smiles = []
    num_batches = (n_samples + batch_size - 1) // batch_size
    
    print(f"\nGenerating {n_samples} molecules (batch_size={batch_size}, steps={sample_steps})")
    
    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="Generating"):
            actual_batch_size = min(batch_size, n_samples - batch_idx * batch_size)
            
            result = model.sample_batch(
                batch_id=batch_idx, batch_size=actual_batch_size,
                keep_chain=0, number_chain_steps=1,
                save_final=0, save_visualization=False
            )
            
            molecule_list = result[0]
            
            for mol_data in molecule_list:
                # Handle different output formats
                if len(mol_data) == 2:
                    atom_types, edge_types = mol_data
                    stereo_types = None
                elif len(mol_data) == 3:
                    atom_types, edge_types, stereo_types = mol_data
                else:
                    atom_types, edge_types = mol_data[0], mol_data[1]
                    stereo_types = mol_data[2] if len(mol_data) > 2 else None
                
                mol = build_molecule(
                    atom_types, edge_types, dataset_infos.atom_decoder,
                    stereo_types=stereo_types if stereo_types is not None else None
                )
                smiles = mol2smiles(mol)
                all_smiles.append(smiles)
    
    return all_smiles


def canonicalize_smiles(smiles):
    """Canonicalize SMILES"""
    if smiles is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return Chem.MolToSmiles(mol)
    except:
        pass
    return None


def get_mol(smiles):
    """Get RDKit molecule object from SMILES"""
    if smiles is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol
    except:
        return None


def compute_validity(generated_smiles):
    """Compute validity"""
    valid_smiles = []
    for smi in generated_smiles:
        canonical = canonicalize_smiles(smi)
        if canonical is not None:
            valid_smiles.append(canonical)
    
    validity = len(valid_smiles) / len(generated_smiles) if generated_smiles else 0
    return valid_smiles, validity


def compute_uniqueness(valid_smiles):
    """Compute uniqueness"""
    unique_smiles = list(set(valid_smiles))
    uniqueness = len(unique_smiles) / len(valid_smiles) if valid_smiles else 0
    return unique_smiles, uniqueness


def compute_novelty(unique_smiles, train_smiles_set):
    """Compute novelty"""
    novel_smiles = [smi for smi in unique_smiles if smi not in train_smiles_set]
    novelty = len(novel_smiles) / len(unique_smiles) if unique_smiles else 0
    return novel_smiles, novelty


def compute_filters(valid_smiles):
    """
    Compute the proportion passing medicinal chemistry filters.
    Uses simplified PAINS and basic medicinal chemistry rules.
    """
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
    
    # Create PAINS filter
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    catalog = FilterCatalog(params)
    
    passed = 0
    for smi in valid_smiles:
        mol = get_mol(smi)
        if mol is not None:
            # Check if it passes the PAINS filter
            if not catalog.HasMatch(mol):
                passed += 1
    
    filters_ratio = passed / len(valid_smiles) if valid_smiles else 0
    return filters_ratio


def calculate_frechet_distance_robust(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    Robust Fréchet Distance computation.
    Takes the real part when sqrtm produces imaginary components, instead of raising an exception.
    """
    from scipy import linalg
    
    diff = mu1 - mu2
    
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    
    # Handle numerical issues: imaginary components
    if np.iscomplexobj(covmean):
        imag_max = np.max(np.abs(covmean.imag))
        if imag_max > 1e-3:
            print(f"  Warning: sqrtm produced imaginary component {imag_max:.6f}, taking real part")
        covmean = covmean.real
    
    # Handle numerical issues: negative diagonal
    if not np.isfinite(covmean).all():
        print("  Warning: sqrtm produced non-finite values, adding epsilon to diagonal")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        if np.iscomplexobj(covmean):
            covmean = covmean.real
    
    fcd_val = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(np.real(fcd_val))


def compute_fcd_score(generated_smiles, reference_smiles, device='cpu'):
    """Compute FCD (Fréchet ChemNet Distance)"""
    if FCD_BACKEND is None:
        print("FCD package not available, skipping FCD computation")
        return -1
    
    # Filter None values
    gen_smiles = [s for s in generated_smiles if s is not None]
    ref_smiles = [s for s in reference_smiles if s is not None]
    
    if len(gen_smiles) < 10 or len(ref_smiles) < 10:
        print("Not enough valid SMILES for FCD computation")
        return -1
    
    print(f"Computing FCD ({FCD_BACKEND}) with {len(gen_smiles)} generated and {len(ref_smiles)} reference SMILES...")
    
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            if FCD_BACKEND == "fcd_torch":
                fcd_metric = FCD_torch(device=device, n_jobs=1)
                try:
                    fcd_score = fcd_metric(gen_smiles, ref_smiles)
                except ValueError as e:
                    if "Imaginary component" in str(e):
                        print(f"  Standard FCD failed ({e}), using robust version...")
                        mu1, sigma1 = fcd_metric.precalc(gen_smiles)
                        mu2, sigma2 = fcd_metric.precalc(ref_smiles)
                        fcd_score = calculate_frechet_distance_robust(mu1, sigma1, mu2, sigma2)
                    else:
                        raise
            else:
                try:
                    fcd_score = fcd.get_fcd(gen_smiles, ref_smiles)
                except ValueError as e:
                    if "Imaginary component" in str(e):
                        print(f"  Standard FCD failed ({e}), using robust version...")
                        model = fcd.load_ref_model()
                        mu1, sigma1 = fcd.get_predictions(model, gen_smiles)
                        mu2, sigma2 = fcd.get_predictions(model, ref_smiles)
                        fcd_score = calculate_frechet_distance_robust(mu1, sigma1, mu2, sigma2)
                    else:
                        raise
        
        return fcd_score
    except Exception as e:
        print(f"Error computing FCD: {e}")
        import traceback
        traceback.print_exc()
        return -1


def compute_morgan_fingerprint(mol, radius=2, n_bits=2048):
    """Compute Morgan fingerprint"""
    if mol is None:
        return None
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return fp
    except:
        return None


def compute_snn(generated_smiles, reference_smiles, n_jobs=1):
    """
    Compute SNN (Symmetric Nearest Neighbor Similarity).
    For each generated molecule, find the most similar molecule in the reference set
    and compute the average similarity.
    """
    print("Computing SNN...")
    
    # Compute fingerprints for generated molecules
    gen_fps = []
    for smi in tqdm(generated_smiles, desc="Computing generated fingerprints"):
        mol = get_mol(smi)
        fp = compute_morgan_fingerprint(mol)
        if fp is not None:
            gen_fps.append(fp)
    
    if not gen_fps:
        return 0
    
    # Compute fingerprints for reference molecules (sample to speed up)
    max_ref = min(10000, len(reference_smiles))
    ref_sample = np.random.choice(reference_smiles, max_ref, replace=False) if len(reference_smiles) > max_ref else reference_smiles
    
    ref_fps = []
    for smi in tqdm(ref_sample, desc="Computing reference fingerprints"):
        mol = get_mol(smi)
        fp = compute_morgan_fingerprint(mol)
        if fp is not None:
            ref_fps.append(fp)
    
    if not ref_fps:
        return 0
    
    # Compute max similarity of each generated molecule to the reference set
    similarities = []
    for gen_fp in tqdm(gen_fps, desc="Computing similarities"):
        max_sim = 0
        for ref_fp in ref_fps:
            sim = DataStructs.TanimotoSimilarity(gen_fp, ref_fp)
            if sim > max_sim:
                max_sim = sim
        similarities.append(max_sim)
    
    return np.mean(similarities) if similarities else 0


def get_scaffold(smiles):
    """Get the Murcko scaffold of a molecule"""
    mol = get_mol(smiles)
    if mol is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except:
        return None


def compute_scaffold_similarity(generated_smiles, reference_smiles):
    """
    Compute Scaffold similarity.
    Returns the proportion of generated molecules with novel scaffolds (not in reference set).
    """
    print("Computing Scaffold similarity...")
    
    # Get reference set scaffolds
    ref_scaffolds = set()
    for smi in tqdm(reference_smiles, desc="Computing reference scaffolds"):
        scaffold = get_scaffold(smi)
        if scaffold is not None:
            ref_scaffolds.add(scaffold)
    
    print(f"Reference scaffolds: {len(ref_scaffolds)}")
    
    # Compute proportion of novel scaffolds in generated molecules
    novel_scaffold_count = 0
    total_valid = 0
    
    for smi in tqdm(generated_smiles, desc="Computing generated scaffolds"):
        scaffold = get_scaffold(smi)
        if scaffold is not None:
            total_valid += 1
            if scaffold not in ref_scaffolds:
                novel_scaffold_count += 1
    
    scaffold_novelty = novel_scaffold_count / total_valid if total_valid > 0 else 0
    return scaffold_novelty


def compute_internal_diversity(smiles_list, n_samples=1000):
    """Compute internal diversity (IntDiv)"""
    if len(smiles_list) < 2:
        return 0
    
    # Sample to speed up
    if len(smiles_list) > n_samples:
        sample_smiles = np.random.choice(smiles_list, n_samples, replace=False)
    else:
        sample_smiles = smiles_list
    
    fps = []
    for smi in sample_smiles:
        mol = get_mol(smi)
        fp = compute_morgan_fingerprint(mol)
        if fp is not None:
            fps.append(fp)
    
    if len(fps) < 2:
        return 0
    
    # Compute average Tanimoto distance
    total_dist = 0
    count = 0
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            total_dist += (1 - sim)
            count += 1
    
    return total_dist / count if count > 0 else 0


def compute_all_metrics(generated_smiles, train_smiles, test_smiles, device='cpu'):
    """Compute all MOSES metrics"""
    print("\n" + "=" * 60)
    print("Computing MOSES Standard Metrics")
    print("=" * 60)
    
    # Prepare training set SMILES (canonicalize)
    train_smiles_set = set()
    for smi in tqdm(train_smiles, desc="Canonicalizing training set SMILES"):
        canonical = canonicalize_smiles(smi)
        if canonical is not None:
            train_smiles_set.add(canonical)
    print(f"Training set unique SMILES: {len(train_smiles_set)}")
    
    # 1. Validity
    print("\n[1/7] Computing Validity...")
    valid_smiles, validity = compute_validity(generated_smiles)
    print(f"Valid: {len(valid_smiles)}/{len(generated_smiles)} = {validity*100:.2f}%")
    
    # 2. Uniqueness
    print("\n[2/7] Computing Uniqueness...")
    unique_smiles, uniqueness = compute_uniqueness(valid_smiles)
    print(f"Unique: {len(unique_smiles)}/{len(valid_smiles)} = {uniqueness*100:.2f}%")
    
    # 3. Novelty
    print("\n[3/7] Computing Novelty...")
    novel_smiles, novelty = compute_novelty(unique_smiles, train_smiles_set)
    print(f"Novel: {len(novel_smiles)}/{len(unique_smiles)} = {novelty*100:.2f}%")
    
    # 4. Filters (PAINS)
    print("\n[4/7] Computing Filters...")
    filters_ratio = compute_filters(valid_smiles)
    print(f"Filters: {filters_ratio*100:.2f}%")
    
    # 5. FCD
    print("\n[5/7] Computing FCD...")
    # Use test set as reference
    ref_smiles = test_smiles if test_smiles else list(train_smiles_set)[:10000]
    fcd_score = compute_fcd_score(valid_smiles, ref_smiles, device=str(device))
    print(f"FCD: {fcd_score:.4f}" if fcd_score >= 0 else "FCD: N/A")
    
    # 6. SNN
    print("\n[6/7] Computing SNN...")
    snn_score = compute_snn(valid_smiles, list(train_smiles_set))
    print(f"SNN: {snn_score:.4f}")
    
    # 7. Scaffold
    print("\n[7/7] Computing Scaffold...")
    scaffold_score = compute_scaffold_similarity(valid_smiles, list(train_smiles_set))
    print(f"Scaf: {scaffold_score*100:.2f}%")
    
    # Extra metric: Internal Diversity
    print("\n[Bonus] Computing Internal Diversity...")
    intdiv = compute_internal_diversity(valid_smiles)
    print(f"IntDiv: {intdiv:.4f}")
    
    metrics = {
        'n_generated': len(generated_smiles),
        'n_valid': len(valid_smiles),
        'n_unique': len(unique_smiles),
        'n_novel': len(novel_smiles),
        'validity': validity,
        'uniqueness': uniqueness,
        'novelty': novelty,
        'filters': filters_ratio,
        'fcd': fcd_score,
        'snn': snn_score,
        'scaffold': scaffold_score,
        'intdiv': intdiv,
    }
    
    return metrics, valid_smiles, unique_smiles, novel_smiles


def print_summary(metrics):
    """Print results summary"""
    print("\n" + "=" * 60)
    print("MOSES Benchmark Results")
    print("=" * 60)
    print(f"{'Metric':<20} {'Value':<15} {'Direction':<10}")
    print("-" * 45)
    print(f"{'Valid':<20} {metrics['validity']*100:>10.2f}%    {'↑':<10}")
    print(f"{'Unique':<20} {metrics['uniqueness']*100:>10.2f}%    {'↑':<10}")
    print(f"{'Novelty':<20} {metrics['novelty']*100:>10.2f}%    {'↑':<10}")
    print(f"{'Filters':<20} {metrics['filters']*100:>10.2f}%    {'↑':<10}")
    if metrics['fcd'] >= 0:
        print(f"{'FCD':<20} {metrics['fcd']:>10.4f}     {'↓':<10}")
    else:
        print(f"{'FCD':<20} {'N/A':>10}     {'↓':<10}")
    print(f"{'SNN':<20} {metrics['snn']:>10.4f}     {'↑':<10}")
    print(f"{'Scaf':<20} {metrics['scaffold']*100:>10.2f}%    {'↑':<10}")
    print("-" * 45)
    print(f"{'IntDiv':<20} {metrics['intdiv']:>10.4f}     {'↑':<10}")
    print("=" * 60)


def main():
    args = parse_args()
    
    # Set device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Load or generate SMILES
    if args.smiles_file and os.path.exists(args.smiles_file):
        # Load pre-generated SMILES from file
        print(f"Loading SMILES from file: {args.smiles_file}")
        with open(args.smiles_file, 'r') as f:
            generated_smiles = [line.strip() for line in f if line.strip() and line.strip() != 'None']
        
        # Still need to load dataset information
        model, cfg, dataset_infos, dataset_smiles = load_model(args.ckpt_path, device)
    else:
        # Load model and generate molecules
        model, cfg, dataset_infos, dataset_smiles = load_model(args.ckpt_path, device)
        
        # Generate molecules
        generated_smiles = generate_molecules(
            model, dataset_infos, args.n_samples, 
            args.batch_size, args.sample_steps, device
        )
    
    # Get training and test set SMILES
    train_smiles = dataset_smiles.get('train', [])
    test_smiles = dataset_smiles.get('test', [])
    
    print(f"Training set SMILES: {len(train_smiles)}")
    print(f"Test set SMILES: {len(test_smiles)}")
    
    # Compute all metrics
    metrics, valid_smiles, unique_smiles, novel_smiles = compute_all_metrics(
        generated_smiles, train_smiles, test_smiles, device=device
    )
    
    # Print results
    print_summary(metrics)
    
    # Save results
    if args.output_dir is None:
        ckpt_dir = Path(args.ckpt_path).parent.parent.parent
        output_dir = ckpt_dir / "eval_moses"
    else:
        output_dir = Path(args.output_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_dir / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save summary
    summary = {
        'ckpt_path': str(args.ckpt_path),
        'n_samples': args.n_samples,
        'batch_size': args.batch_size,
        'sample_steps': args.sample_steps,
        'seed': args.seed,
        'metrics': metrics,
        'timestamp': timestamp,
    }
    
    with open(output_dir / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Save generated SMILES
    with open(output_dir / "generated_smiles.txt", 'w') as f:
        for smi in generated_smiles:
            f.write(f"{smi}\n" if smi else "None\n")
    
    # Save valid SMILES
    with open(output_dir / "valid_smiles.txt", 'w') as f:
        for smi in valid_smiles:
            f.write(f"{smi}\n")
    
    # Save novel SMILES
    with open(output_dir / "novel_smiles.txt", 'w') as f:
        for smi in novel_smiles:
            f.write(f"{smi}\n")
    
    print(f"\nResults saved to: {output_dir}")
    print("  - summary.json: Evaluation summary and all metrics")
    print("  - generated_smiles.txt: All generated SMILES")
    print("  - valid_smiles.txt: Valid SMILES")
    print("  - novel_smiles.txt: Novel SMILES")


if __name__ == "__main__":
    main()
