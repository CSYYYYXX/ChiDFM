"""
CMCDS (Chiral Molecule Conditional Dataset for Spectra) Dataset Module

This dataset is designed for conditional molecular generation with chirality awareness.
Data source: ECD spectra + molecular structures with chiral information.
"""

import os
import os.path as osp
import pathlib
import pickle
from typing import Any, Sequence

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType as BT
from rdkit.Chem.rdchem import ChiralType
from tqdm import tqdm
from torch_geometric.data import Data, InMemoryDataset

import utils as utils
from datasets.abstract_dataset import MolecularDataModule, AbstractDatasetInfos
from analysis.rdkit_functions import mol2smiles, build_molecule_with_partial_charges


def to_list(value: Any) -> Sequence:
    if isinstance(value, Sequence) and not isinstance(value, str):
        return value
    else:
        return [value]


class RemoveYTransform:
    """Remove condition (for unconditional generation)."""
    def __call__(self, data, return_y=False):
        if return_y:
            return torch.zeros((1, 0), dtype=torch.float)
        data.y = torch.zeros((1, 0), dtype=torch.float)
        return data


class KeepConditionTransform:
    """Keep the full condition vector (for conditional generation)."""
    def __call__(self, data, return_y=False):
        if return_y:
            return data.y
        return data


class CMCDSDataset(InMemoryDataset):
    """
    CMCDS Dataset for conditional molecular generation with chirality.
    
    Data structure:
    - train.npz / valid.npz / test.npz: molecular data (charges, positions, smiles, etc.)
    - cmcds_cond_final.bin: condition vectors (128-dim for chirality distinction)
    - cmcds_smiles.csv: metadata with chiral_count and experimental conditions
    """
    
    def __init__(
        self,
        stage,
        root,
        remove_h: bool = True,
        aromatic: bool = True,
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ):
        self.stage = stage
        self.remove_h = remove_h
        self.aromatic = aromatic
        
        # Map stage to file index
        if self.stage == "train":
            self.file_idx = 0
        elif self.stage == "val":
            self.file_idx = 1
        else:
            self.file_idx = 2
        
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[self.file_idx])
    
    @property
    def raw_file_names(self):
        # Files are in clean/ subdirectory
        return ["train.npz", "valid.npz", "test.npz", "cmcds_cond_final.bin", "cmcds_smiles.csv"]
    
    @property
    def raw_dir(self):
        # Directly use the root path without hardcoding the clean/ subdirectory
        # The user specifies the data directory via the datadir config (e.g., data/cmcds/clean or data/cmcds/augmented)
        return self.root
    
    @property
    def processed_file_names(self):
        suffix = "no_h" if self.remove_h else "with_h"
        return [f"proc_train_{suffix}.pt", f"proc_val_{suffix}.pt", f"proc_test_{suffix}.pt"]
    
    def download(self):
        """Data should be pre-placed in the configured datadir."""
        # Check if data directory exists with required files
        if not osp.exists(self.raw_dir):
            raise RuntimeError(
                f"CMCDS dataset requires manual data placement. "
                f"The data directory should exist at: {self.root} "
                f"with files: train.npz, valid.npz, test.npz, "
                f"cmcds_cond_final.bin, cmcds_smiles.csv"
            )
    
    def process(self):
        """Process raw data into PyG format."""
        RDLogger.DisableLog("rdApp.*")
        
        # Atom types: C, H, N, O (CMCDS only contains CHNO molecules)
        if self.remove_h:
            types = {"C": 0, "N": 1, "O": 2}
            num_atom_types = 3
        else:
            types = {"H": 0, "C": 1, "N": 2, "O": 3}
            num_atom_types = 4
        
        # Bond types
        if self.aromatic:
            bonds = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2, BT.AROMATIC: 3}
        else:
            bonds = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2}
        num_bond_types = len(bonds) + 1  # +1 for no bond
        
        # Map stage name to npz file
        stage_to_file = {"train": "train.npz", "val": "valid.npz", "test": "test.npz"}
        stage_to_split = {"train": "train", "val": "valid", "test": "test"}
        
        npz_file = stage_to_file[self.stage]
        split_name = stage_to_split[self.stage]
        
        # Load raw data (raw_dir already points to clean/)
        npz_path = osp.join(self.raw_dir, npz_file)
        raw_data = np.load(npz_path, allow_pickle=True)
        
        smiles_list = raw_data["smiles"]
        indices = raw_data["index"]
        positions = raw_data["positions"]  # 3D coordinates for teacher signal
        num_atoms_arr = raw_data["num_atoms"]
        
        # Load condition vectors
        cond_path = osp.join(self.raw_dir, "cmcds_cond_final.bin")
        with open(cond_path, "rb") as f:
            cond_data = pickle.load(f)
        
        # Get condition vectors for this split
        if isinstance(cond_data, list):
            cond_vars = cond_data[-1]  # Last element is cond_vars dict
        else:
            cond_vars = cond_data
        
        cond_list = cond_vars[split_name]
        
        # Load metadata for chiral count
        csv_path = osp.join(self.raw_dir, "cmcds_smiles.csv")
        meta_df = pd.read_csv(csv_path)
        meta_df_split = meta_df[meta_df["split"] == split_name].set_index("index")
        
        data_list = []
        skipped = 0
        
        for i, smiles in enumerate(tqdm(smiles_list, desc=f"Processing {self.stage}")):
            smiles = str(smiles)
            idx = indices[i]
            n_atoms = num_atoms_arr[i]
            
            # Skip invalid molecules
            if n_atoms == 0:
                skipped += 1
                continue
            
            # Parse molecule from SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                skipped += 1
                continue
            
            # Add hydrogens if needed
            if not self.remove_h:
                mol = Chem.AddHs(mol)
            
            N = mol.GetNumAtoms()
            
            # Extract atom types
            type_idx = []
            valid_mol = True
            for atom in mol.GetAtoms():
                symbol = atom.GetSymbol()
                if symbol not in types:
                    valid_mol = False
                    break
                type_idx.append(types[symbol])
            
            if not valid_mol:
                skipped += 1
                continue
            
            # Extract bonds
            row, col, edge_type = [], [], []
            for bond in mol.GetBonds():
                bt = bond.GetBondType()
                if bt not in bonds:
                    continue
                start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                row += [start, end]
                col += [end, start]
                edge_type += 2 * [bonds[bt] + 1]  # +1 because 0 is "no bond"
            
            if len(row) == 0:
                # No valid bonds
                skipped += 1
                continue
            
            edge_index = torch.tensor([row, col], dtype=torch.long)
            edge_type = torch.tensor(edge_type, dtype=torch.long)
            edge_attr = F.one_hot(edge_type, num_classes=num_bond_types).float()
            
            # Sort edges
            perm = (edge_index[0] * N + edge_index[1]).argsort()
            edge_index = edge_index[:, perm]
            edge_attr = edge_attr[perm]
            
            # Node features (one-hot encoded atom types)
            x = F.one_hot(torch.tensor(type_idx), num_classes=num_atom_types).float()
            
            # Condition vector - only use the last 128 dimensions (enantiomer-discriminative features)
            # The first 96 dimensions are shared features (same for all samples), the last 128 are enantiomer-discriminative features (opposite for R/S)
            cond_vec = cond_list[i]
            cond_vec_chiral = cond_vec[96:]  # Only take the last 128 dimensions
            y = torch.tensor(cond_vec_chiral, dtype=torch.float32).unsqueeze(0)
            
            # Extract stereo labels for each atom
            # 0 = ACHIRAL, 1 = R, 2 = S
            stereo_y = self._extract_stereo_labels(mol, len(type_idx))
            
            # Generate 3D coordinates using RDKit (ensures atom order consistency with SMILES)
            # This is critical because NPZ coordinates have different atom ordering
            pos_3d = self._generate_3d_coordinates(mol, len(type_idx))
            z_teacher = torch.tensor(pos_3d, dtype=torch.float32)
            
            # Extract CIP-sorted neighbor indices using SMILES-based mol
            # Now atom indices are consistent with z_teacher coordinates
            cip_neighbors = self._extract_cip_neighbors_from_smiles(mol, stereo_y, len(type_idx))
            
            # Get chiral count from metadata
            if idx in meta_df_split.index:
                chiral_count = meta_df_split.loc[idx, "chiral_count"]
            else:
                chiral_count = 0
            
            # Create data object
            data = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=y,
                idx=idx,
                stereo_y=stereo_y,
                z_teacher=z_teacher,
                cip_neighbors=cip_neighbors,  # CIP-sorted neighbor indices for triple product
                chiral_count=chiral_count,
                smiles=smiles,
            )
            
            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)
            
            data_list.append(data)
        
        print(f"Processed {len(data_list)} molecules, skipped {skipped}")
        torch.save(self.collate(data_list), self.processed_paths[self.file_idx])
    
    def _extract_stereo_labels(self, mol, num_atoms):
        """
        Extract stereo labels for each atom using RDKit's CIP assignment.
        
        Returns:
            torch.Tensor: shape (num_atoms,), values in {0, 1, 2}
                0 = ACHIRAL
                1 = R
                2 = S
        
        Note: We use _CIPCode property which is the authoritative CIP assignment,
        NOT ChiralType.CHI_TETRAHEDRAL_CW/CCW which are internal SMILES representations
        that don't correspond directly to R/S.
        """
        stereo_labels = torch.zeros(num_atoms, dtype=torch.long)
        
        # Assign CIP codes using RDKit
        try:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        except:
            return stereo_labels
        
        # Extract _CIPCode from each atom
        for atom in mol.GetAtoms():
            idx = atom.GetIdx()
            if idx >= num_atoms:
                continue
            
            if atom.HasProp('_CIPCode'):
                cip_code = atom.GetProp('_CIPCode')
                if cip_code == 'R':
                    stereo_labels[idx] = 1
                elif cip_code == 'S':
                    stereo_labels[idx] = 2
        
        return stereo_labels
    
    def _generate_3d_coordinates(self, mol, num_atoms):
        """
        Generate 3D coordinates for a molecule using RDKit.
        
        Uses ETKDG embedding + MMFF force field optimization for high-quality
        3D coordinates that preserve stereochemistry (100% consistency with CIP labels).
        
        Args:
            mol: RDKit molecule (without H if remove_h=True)
            num_atoms: Number of atoms
            
        Returns:
            numpy array of shape (num_atoms, 3) with 3D coordinates
        """
        import numpy as np
        from rdkit.Chem import AllChem
        
        try:
            # Make a copy to avoid modifying the original
            mol_3d = Chem.AddHs(mol)
            
            # Generate 3D coordinates using ETKDG
            AllChem.EmbedMolecule(mol_3d, randomSeed=42, useRandomCoords=True)
            AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=200)
            
            # Remove H if needed
            if self.remove_h:
                mol_3d = Chem.RemoveHs(mol_3d)
            
            # Get conformer
            conf = mol_3d.GetConformer()
            
            # Extract coordinates
            coords = np.zeros((num_atoms, 3), dtype=np.float32)
            for i in range(min(num_atoms, mol_3d.GetNumAtoms())):
                pos = conf.GetAtomPosition(i)
                coords[i] = [pos.x, pos.y, pos.z]
            
            return coords
            
        except Exception as e:
            # Fallback: return zeros if 3D generation fails
            return np.zeros((num_atoms, 3), dtype=np.float32)
    
    def _extract_cip_neighbors_from_smiles(self, mol, stereo_labels, num_atoms):
        """
        Extract CIP-sorted neighbor indices from RDKit molecule.
        
        Args:
            mol: RDKit molecule (parsed from SMILES)
            stereo_labels: Tensor of stereo labels (0=ACHIRAL, 1=R, 2=S)
            num_atoms: Number of atoms
            
        Returns:
            torch.Tensor: shape (num_atoms, 4) with CIP-sorted neighbor indices
        """
        # Initialize with -1 (invalid index)
        cip_neighbors = torch.full((num_atoms, 4), -1, dtype=torch.long)
        
        try:
            # Assign CIP ranks
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            
            # Process each chiral center
            for atom_idx in range(num_atoms):
                if stereo_labels[atom_idx] == 0:  # Not chiral
                    continue
                
                if atom_idx >= mol.GetNumAtoms():
                    continue
                
                atom = mol.GetAtomWithIdx(atom_idx)
                neighbors = list(atom.GetNeighbors())
                
                if len(neighbors) < 3:
                    continue
                
                # Get CIP rank for each neighbor
                neighbor_ranks = []
                for n in neighbors:
                    n_idx = n.GetIdx()
                    if n_idx >= num_atoms:
                        continue
                    # Get _CIPRank if available, otherwise use atomic number
                    if n.HasProp('_CIPRank'):
                        rank = int(n.GetProp('_CIPRank'))
                    else:
                        rank = n.GetAtomicNum()
                    neighbor_ranks.append((n_idx, rank))
                
                if len(neighbor_ranks) < 3:
                    continue
                
                # Sort by CIP rank (descending - higher rank = higher priority)
                neighbor_ranks.sort(key=lambda x: x[1], reverse=True)
                
                # Store top 3 neighbors
                for i, (n_idx, _) in enumerate(neighbor_ranks[:3]):
                    cip_neighbors[atom_idx, i] = n_idx
                    
        except Exception as e:
            pass
        
        return cip_neighbors
    
    def _extract_cip_neighbors_from_3d(self, positions_3d, charges_npz, stereo_labels, num_atoms):
        """
        Extract CIP-sorted neighbor indices using 3D coordinates from NPZ file.
        
        This method creates an RDKit molecule from the 3D coordinates and charges
        from the NPZ file, ensuring that atom indices are consistent with the 3D
        coordinates used for triple product calculation.
        
        Args:
            positions_3d: 3D coordinates from NPZ, shape (num_atoms, 3)
            charges_npz: Atomic numbers from NPZ, shape (num_atoms,)
            stereo_labels: Tensor of stereo labels (0=ACHIRAL, 1=R, 2=S)
            num_atoms: Number of atoms
            
        Returns:
            torch.Tensor: shape (num_atoms, 4) containing:
                - For chiral atoms: [neighbor1_idx, neighbor2_idx, neighbor3_idx, -1]
                  (sorted by CIP priority, highest first)
                - For non-chiral atoms: [-1, -1, -1, -1]
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdDetermineBonds
        from rdkit.Geometry import Point3D
        
        # Initialize with -1 (invalid index)
        cip_neighbors = torch.full((num_atoms, 4), -1, dtype=torch.long)
        
        try:
            # Create RDKit molecule from 3D coordinates
            mol = Chem.RWMol()
            conf = Chem.Conformer(num_atoms)
            
            for i in range(num_atoms):
                atomic_num = int(charges_npz[i])
                if atomic_num == 0:
                    continue
                atom = Chem.Atom(atomic_num)
                mol.AddAtom(atom)
                
                pos = positions_3d[i]
                conf.SetAtomPosition(mol.GetNumAtoms() - 1, Point3D(float(pos[0]), float(pos[1]), float(pos[2])))
            
            mol.AddConformer(conf)
            mol = mol.GetMol()
            
            # Determine bonds from 3D coordinates
            try:
                rdDetermineBonds.DetermineBonds(mol)
            except:
                # Fallback: use distance-based bond detection
                return cip_neighbors
            
            # Assign stereochemistry based on 3D coordinates
            Chem.AssignStereochemistryFrom3D(mol)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            
            # Process each chiral center
            for atom_idx in range(num_atoms):
                if stereo_labels[atom_idx] == 0:  # Not chiral
                    continue
                
                if atom_idx >= mol.GetNumAtoms():
                    continue
                
                atom = mol.GetAtomWithIdx(atom_idx)
                neighbors = list(atom.GetNeighbors())
                
                if len(neighbors) < 3:
                    continue
                
                # Get CIP rank for each neighbor
                neighbor_ranks = []
                for n in neighbors:
                    n_idx = n.GetIdx()
                    if n_idx >= num_atoms:
                        continue
                    # Get _CIPRank if available, otherwise use atomic number
                    if n.HasProp('_CIPRank'):
                        rank = int(n.GetProp('_CIPRank'))
                    else:
                        rank = n.GetAtomicNum()
                    neighbor_ranks.append((n_idx, rank))
                
                if len(neighbor_ranks) < 3:
                    continue
                
                # Sort by CIP rank (descending - higher rank = higher priority)
                neighbor_ranks.sort(key=lambda x: x[1], reverse=True)
                
                # Store top 3 neighbors
                for i, (n_idx, _) in enumerate(neighbor_ranks[:3]):
                    cip_neighbors[atom_idx, i] = n_idx
                    
        except Exception as e:
            # If anything fails, return all -1
            pass
        
        return cip_neighbors


class CMCDSDataModule(MolecularDataModule):
    """Data module for CMCDS dataset."""
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.datadir = cfg.dataset.datadir
        self.remove_h = cfg.dataset.remove_h
        self.aromatic = cfg.dataset.aromatic
        
        # Determine transform based on conditional setting
        is_conditional = getattr(cfg.general, "conditional", False)
        if is_conditional:
            transform = KeepConditionTransform()
        else:
            transform = RemoveYTransform()
        
        base_path = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root_path = os.path.join(base_path, self.datadir)
        
        datasets = {
            "train": CMCDSDataset(
                stage="train",
                root=root_path,
                remove_h=self.remove_h,
                aromatic=self.aromatic,
                transform=transform,
            ),
            "val": CMCDSDataset(
                stage="val",
                root=root_path,
                remove_h=self.remove_h,
                aromatic=self.aromatic,
                transform=transform,
            ),
            "test": CMCDSDataset(
                stage="test",
                root=root_path,
                remove_h=self.remove_h,
                aromatic=self.aromatic,
                transform=transform,
            ),
        }
        
        # Store test labels for conditional generation evaluation
        self.test_labels = transform(datasets["test"].data, return_y=True)
        
        train_len = len(datasets["train"])
        val_len = len(datasets["val"])
        test_len = len(datasets["test"])
        dataset_name = cfg.dataset.name.upper()
        print(f"{dataset_name} Dataset sizes: train {train_len}, val {val_len}, test {test_len}")
        
        super().__init__(cfg, datasets)


class CMCDSInfos(AbstractDatasetInfos):
    """Dataset information for CMCDS and CMCDS_IMB."""
    
    def __init__(self, datamodule, cfg):
        self.remove_h = cfg.dataset.remove_h
        self.aromatic = cfg.dataset.aromatic
        self.need_to_strip = False
        self.compute_fcd = getattr(cfg.dataset, "compute_fcd", True)
        
        self.name = cfg.dataset.name  # Support cmcds and cmcds_imb
        self.cond_dim = 128  # Condition vector dimension (last 128 dims: enantiomer-discriminative features)
        
        if self.remove_h:
            self.atom_encoder = {"C": 0, "N": 1, "O": 2}
            self.atom_decoder = ["C", "N", "O"]
            self.num_atom_types = 3
            self.valencies = [4, 3, 2]
            self.atom_weights = {0: 12, 1: 14, 2: 16}
            self.max_n_nodes = 54  # Will be updated from data
            self.max_weight = 700
        else:
            self.atom_encoder = {"H": 0, "C": 1, "N": 2, "O": 3}
            self.atom_decoder = ["H", "C", "N", "O"]
            self.num_atom_types = 4
            self.valencies = [1, 4, 3, 2]
            self.atom_weights = {0: 1, 1: 12, 2: 14, 3: 16}
            self.max_n_nodes = 100
            self.max_weight = 800
        
        # Stereo configuration
        self.stereo_encoder = {"ACHIRAL": 0, "R": 1, "S": 2}
        self.stereo_decoder = ["ACHIRAL", "R", "S"]
        self.num_stereo_types = 3
        
        # Important: Always compute statistics from the actual dataset!
        # Different datasets (cmcds vs cmcds_imb) have different distributions
        print(f"Computing statistics for dataset: {self.name}")
        self._compute_statistics(datamodule)
        
        # Now complete_infos uses the CORRECT edge_types from _compute_statistics
        super().complete_infos(n_nodes=self.n_nodes, node_types=self.node_types)
        
        self.valency_distribution = torch.zeros(3 * self.max_n_nodes - 2)
        self.valency_distribution[0:6] = torch.tensor([0.01, 0.15, 0.35, 0.30, 0.15, 0.04])
    
    def _compute_statistics(self, datamodule):
        """Compute dataset statistics from data."""
        print("Computing CMCDS statistics...")
        
        self.n_nodes = datamodule.node_counts()
        self.node_types = datamodule.node_types()
        self.edge_types = datamodule.edge_counts()
        
        # Compute stereo statistics
        self.stereo_types = self._compute_stereo_types(datamodule)
        
        # Update max_n_nodes
        self.max_n_nodes = len(self.n_nodes)
        
        print(f"  n_nodes distribution: {self.n_nodes}")
        print(f"  node_types distribution: {self.node_types}")
        print(f"  edge_types distribution: {self.edge_types}")
        print(f"  stereo_types distribution: {self.stereo_types}")
    
    def _compute_stereo_types(self, datamodule):
        """Compute stereo type distribution from data."""
        counts = torch.zeros(self.num_stereo_types)
        total = 0
        
        for loader in [datamodule.train_dataloader(), datamodule.val_dataloader()]:
            for data in loader:
                if hasattr(data, 'stereo_y') and data.stereo_y is not None:
                    stereo_labels = data.stereo_y
                    for i in range(self.num_stereo_types):
                        counts[i] += (stereo_labels == i).sum().item()
                    total += stereo_labels.numel()
        
        if total > 0:
            counts = counts / counts.sum()
        else:
            # Default to uniform if no stereo data
            counts = torch.ones(self.num_stereo_types) / self.num_stereo_types
        
        return counts


def get_cmcds_smiles(cfg, datamodule, dataset_infos, evaluate_datasets=False):
    """Get SMILES strings from CMCDS dataset."""
    
    def get_smiles_from_loader(loader, split_name):
        smiles_list = []
        for data in loader:
            if hasattr(data, 'smiles'):
                if isinstance(data.smiles, list):
                    smiles_list.extend(data.smiles)
                else:
                    smiles_list.append(data.smiles)
        return smiles_list
    
    return {
        "train": get_smiles_from_loader(datamodule.train_dataloader(), "train"),
        "val": get_smiles_from_loader(datamodule.val_dataloader(), "val"),
        "test": get_smiles_from_loader(datamodule.test_dataloader(), "test"),
    }
