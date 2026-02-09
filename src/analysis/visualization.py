import os

from rdkit import Chem
from rdkit.Chem import Draw, AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point3D
from rdkit import RDLogger
import imageio
import networkx as nx
import numpy as np
import rdkit.Chem
import wandb
import matplotlib.pyplot as plt


from datasets.tls_dataset import CellGraph


def get_drawing_options_with_wedge():
    """Get drawing options with stereo annotations enabled for stereochemistry visualization.
    
    Note: RDKit draws wedge bonds by default. This function enables R/S text annotations.
    """
    opts = Draw.MolDrawOptions()
    # Enable R/S stereo annotations (wedge bonds are drawn by default)
    opts.addStereoAnnotation = True
    # Include chiral flag label if present
    opts.includeChiralFlagLabel = True
    return opts


def prepare_mol_for_stereo_drawing(mol):
    """Prepare molecule for stereochemistry visualization with wedge bonds."""
    if mol is None:
        return None
    try:
        # Sanitize molecule first to calculate implicit valence
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        
        # Assign stereochemistry from structure
        try:
            Chem.AssignStereochemistryFrom3D(mol)
        except Exception:
            pass
        
        # Also try to detect from 2D if 3D fails
        try:
            AllChem.AssignAtomChiralTagsFromStructure(mol)
        except Exception:
            pass
        
        # Assign CIP codes (R/S labels)
        try:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        except Exception:
            pass
        
        # Recompute 2D coords with wedge bonds
        try:
            AllChem.Compute2DCoords(mol)
        except Exception:
            pass
    except Exception:
        pass
    return mol


class MolecularVisualization:
    def __init__(self, remove_h, dataset_infos):
        self.remove_h = remove_h
        self.dataset_infos = dataset_infos
        # Check if stereo decoder is available
        self.has_stereo = hasattr(dataset_infos, 'stereo_decoder')

    def mol_from_graphs(self, node_list, adjacency_matrix, stereo_list=None):
        """
        Convert graphs to rdkit molecules
        node_list: the nodes of a batch of nodes (bs x n)
        adjacency_matrix: the adjacency_matrix of the molecule (bs x n x n)
        stereo_list: optional stereo labels for each atom (0=ACHIRAL, 1=R, 2=S)
        """
        # dictionary to map integer value to the char of atom
        atom_decoder = self.dataset_infos.atom_decoder

        # create empty editable mol object
        mol = Chem.RWMol()

        # add atoms to mol and keep track of index
        node_to_idx = {}
        for i in range(len(node_list)):
            if node_list[i] == -1:
                continue
            a = Chem.Atom(atom_decoder[int(node_list[i])])
            molIdx = mol.AddAtom(a)
            node_to_idx[i] = molIdx

        for ix, row in enumerate(adjacency_matrix):
            for iy, bond in enumerate(row):
                # only traverse half the symmetric matrix
                if iy <= ix:
                    continue
                if bond == 1:
                    bond_type = Chem.rdchem.BondType.SINGLE
                elif bond == 2:
                    bond_type = Chem.rdchem.BondType.DOUBLE
                elif bond == 3:
                    bond_type = Chem.rdchem.BondType.TRIPLE
                elif bond == 4:
                    bond_type = Chem.rdchem.BondType.AROMATIC
                else:
                    continue
                mol.AddBond(node_to_idx[ix], node_to_idx[iy], bond_type)

        try:
            mol = mol.GetMol()
            
            # Sanitize molecule first to calculate implicit valence
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass  # Continue even if sanitization fails
            
            # Set stereochemistry if stereo_list is provided
            # Note: ChiralTag (CW/CCW) is not the same as CIP R/S! Correct conversion is required
            # Important: Only true stereocenters should have ChiralTag set
            if stereo_list is not None and mol is not None:
                # Identify atoms that are truly potential stereocenters in the molecule
                try:
                    potential_stereo = Chem.FindPotentialStereo(mol)
                    potential_chiral_atoms = set()
                    for si in potential_stereo:
                        if si.type == Chem.StereoType.Atom_Tetrahedral:
                            potential_chiral_atoms.add(si.centeredOn)
                except:
                    potential_chiral_atoms = set()
                    for atom in mol.GetAtoms():
                        if atom.GetAtomicNum() == 6 and atom.GetHybridization() == Chem.HybridizationType.SP3:
                            if atom.GetDegree() >= 3:
                                potential_chiral_atoms.add(atom.GetIdx())
                
                # Collect atoms that need chirality assignment (only process true potential stereocenters)
                chiral_atoms = []
                for i in range(len(stereo_list)):
                    if i not in node_to_idx:
                        continue
                    mol_idx = node_to_idx[i]
                    stereo_label = int(stereo_list[i])
                    
                    if stereo_label in [1, 2] and mol_idx in potential_chiral_atoms:
                        target_cip = 'R' if stereo_label == 1 else 'S'
                        chiral_atoms.append((mol_idx, target_cip))
                
                # For each stereocenter, set the correct ChiralTag
                for mol_idx, target_cip in chiral_atoms:
                    atom = mol.GetAtomWithIdx(mol_idx)
                    
                    # First set to CW, then compute CIP
                    atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW)
                    try:
                        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
                        if atom.HasProp('_CIPCode'):
                            current_cip = atom.GetProp('_CIPCode')
                            # If it doesn't match, flip
                            if current_cip != target_cip:
                                atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW)
                        else:
                            atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
                    except Exception:
                        atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
                
                # Final stereochemistry assignment
                try:
                    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
                except Exception:
                    pass  # Continue even if stereo assignment fails
                
        except Exception as e:
            # Handle any molecule construction errors
            mol = None
        return mol

    def visualize(
        self, path: str, molecules: list, num_molecules_to_visualize: int, log="graph"
    ):
        # define path to save figures
        if not os.path.exists(path):
            os.makedirs(path)

        # visualize the final molecules
        print(f"Visualizing {num_molecules_to_visualize} of {len(molecules)}")
        if num_molecules_to_visualize > len(molecules):
            print(f"Shortening to {len(molecules)}")
            num_molecules_to_visualize = len(molecules)

        # Get drawing options with wedge bonds for stereochemistry
        draw_opts = get_drawing_options_with_wedge()

        for i in range(num_molecules_to_visualize):
            file_path = os.path.join(path, "molecule_{}.png".format(i))
            
            try:
                # Check if molecule has stereo information (triplet format)
                if len(molecules[i]) >= 3 and molecules[i][2] is not None:
                    mol = self.mol_from_graphs(
                        molecules[i][0].numpy(), 
                        molecules[i][1].numpy(),
                        molecules[i][2].numpy()  # stereo_list
                    )
                else:
                    mol = self.mol_from_graphs(molecules[i][0].numpy(), molecules[i][1].numpy())
                
                if mol is None:
                    continue
                    
                # Prepare molecule for stereo visualization
                mol = prepare_mol_for_stereo_drawing(mol)
                if mol is None:
                    continue
                    
                # Draw with wedge bonds
                Draw.MolToFile(mol, file_path, options=draw_opts)
                if wandb.run and log is not None:
                    print(f"Saving {file_path} to wandb")
                    wandb.log({log: wandb.Image(file_path)}, commit=True)
            except Exception as e:
                print(f"Can't visualize molecule {i}: {e}")

    def visualize_chain(self, path, nodes_list, adjacency_matrix, times, stereo_list=None, trainer=None):
        RDLogger.DisableLog("rdApp.*")
        
        # Get drawing options with wedge bonds for stereochemistry
        draw_opts = get_drawing_options_with_wedge()
        
        # convert graphs to the rdkit molecules
        mols = []
        for i in range(nodes_list.shape[0]):
            stereo = stereo_list[i] if stereo_list is not None else None
            mol = self.mol_from_graphs(nodes_list[i], adjacency_matrix[i], stereo)
            mols.append(mol)

        # find the coordinates of atoms in the final molecule
        final_molecule = mols[-1]
        if final_molecule is None:
            print("Warning: Final molecule is None, skipping chain visualization")
            return mols
            
        # Prepare for stereo visualization
        final_molecule = prepare_mol_for_stereo_drawing(final_molecule)
        if final_molecule is None:
            print("Warning: Could not prepare final molecule, skipping chain visualization")
            return mols
            
        try:
            AllChem.Compute2DCoords(final_molecule)
        except Exception as e:
            print(f"Warning: Could not compute 2D coords: {e}")
            return mols

        coords = []
        try:
            for i, atom in enumerate(final_molecule.GetAtoms()):
                positions = final_molecule.GetConformer().GetAtomPosition(i)
                coords.append((positions.x, positions.y, positions.z))
        except Exception as e:
            print(f"Warning: Could not get atom positions: {e}")
            return mols

        # align all the molecules and prepare for stereo drawing
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            mol = prepare_mol_for_stereo_drawing(mol)
            if mol is None:
                continue
            try:
                AllChem.Compute2DCoords(mol)
                conf = mol.GetConformer()
                for j, atom in enumerate(mol.GetAtoms()):
                    if j < len(coords):
                        x, y, z = coords[j]
                        conf.SetAtomPosition(j, Point3D(x, y, z))
                mols[i] = mol
            except Exception:
                pass  # Keep original mol if alignment fails

        # draw gif with wedge bonds
        save_paths = []
        num_frams = nodes_list.shape[0]

        for frame in range(num_frams):
            file_name = os.path.join(path, "fram_{}.png".format(frame))
            try:
                if mols[frame] is not None:
                    Draw.MolToFile(
                        mols[frame],
                        file_name,
                        size=(300, 300),
                        legend=f"t =  {times[frame]:.2f}",
                        options=draw_opts,
                    )
                    save_paths.append(file_name)
            except Exception as e:
                print(f"Warning: Could not draw frame {frame}: {e}")

        # Only create GIF if we have frames
        if len(save_paths) > 0:
            imgs = [imageio.imread(fn) for fn in save_paths]
            gif_path = os.path.join(
                os.path.dirname(path), "{}.gif".format(path.split("/")[-1])
            )
            imgs.extend([imgs[-1]] * 10)
            imageio.mimsave(gif_path, imgs, subrectangles=True, duration=200)

            if wandb.run:
                print(f"Saving {gif_path} to wandb")
                wandb.log(
                    {"chain": wandb.Video(gif_path, fps=5, format="gif")}, commit=True
                )

        # draw grid image with wedge bonds
        try:
            valid_mols = [m for m in mols if m is not None]
            if len(valid_mols) > 0:
                img = Draw.MolsToGridImage(valid_mols, molsPerRow=10, subImgSize=(200, 200), 
                                           drawOptions=draw_opts)
                img.save(
                    os.path.join(path, "{}_grid_image.png".format(path.split("/")[-1]))
                )
        except Exception as e:
            print(f"Can't create grid image: {e}")
        return mols


class NonMolecularVisualization:

    def __init__(self, dataset_name):
        self.is_tls = "tls" in dataset_name

    def to_networkx(self, node_list, adjacency_matrix):
        """
        Convert graphs to networkx graphs
        node_list: the nodes of a batch of nodes (bs x n)
        adjacency_matrix: the adjacency_matrix of the molecule (bs x n x n)
        """
        graph = nx.Graph()

        for i in range(len(node_list)):
            if node_list[i] == -1:
                continue
            graph.add_node(i, number=i, symbol=node_list[i], color_val=node_list[i])

        rows, cols = np.where(adjacency_matrix >= 1)
        edges = zip(rows.tolist(), cols.tolist())
        for edge in edges:
            edge_type = adjacency_matrix[edge[0]][edge[1]]
            graph.add_edge(
                edge[0], edge[1], color=float(edge_type), weight=3 * edge_type
            )

        return graph

    def visualize_non_molecule(
        self,
        graph,
        pos,
        path,
        iterations=100,
        node_size=100,
        largest_component=False,
        time=None,
    ):
        if largest_component:
            CGs = [graph.subgraph(c) for c in nx.connected_components(graph)]
            CGs = sorted(CGs, key=lambda x: x.number_of_nodes(), reverse=True)
            graph = CGs[0]

        # Plot the graph structure with colors
        if pos is None:
            pos = nx.spring_layout(graph, iterations=iterations)

        # Set node colors based on the eigenvectors
        w, U = np.linalg.eigh(nx.normalized_laplacian_matrix(graph).toarray())
        vmin, vmax = np.min(U[:, 1]), np.max(U[:, 1])
        m = max(np.abs(vmin), vmax)
        vmin, vmax = -m, m

        plt.figure()
        nx.draw(
            graph,
            pos,
            font_size=5,
            node_size=node_size,
            with_labels=False,
            node_color=U[:, 1],
            cmap=plt.cm.coolwarm,
            vmin=vmin,
            vmax=vmax,
            edge_color="grey",
        )
        if time is not None:
            plt.text(
                0.5,
                0.05,  # place below the graph
                f"t = {time:.2f}",
                ha="center",
                va="center",
                transform=plt.gcf().transFigure,
                fontsize=16,
            )

        plt.tight_layout()
        plt.savefig(path)
        plt.close("all")

    def visualize(
        self, path: str, graphs: list, num_graphs_to_visualize: int, log="graph"
    ):
        # define path to save figures
        if not os.path.exists(path):
            os.makedirs(path)

        # visualize the final molecules
        for i in range(num_graphs_to_visualize):
            file_path = os.path.join(path, "graph_{}.png".format(i))

            if self.is_tls:
                cg = CellGraph.from_dense_graph(graphs[i])
                cg.plot_graph(save_path=file_path, has_legend=True)
            else:
                graph = self.to_networkx(graphs[i][0].numpy(), graphs[i][1].numpy())
                self.visualize_non_molecule(graph=graph, pos=None, path=file_path)

            im = plt.imread(file_path)
            if wandb.run and log is not None:
                wandb.log({log: [wandb.Image(im, caption=file_path)]})

    def visualize_chain(self, path, nodes_list, adjacency_matrix, times):

        graphs = []
        for i in range(nodes_list.shape[0]):
            if self.is_tls:
                graphs.append(
                    CellGraph.from_dense_graph((nodes_list[i], adjacency_matrix[i]))
                )
            else:
                graphs.append(self.to_networkx(nodes_list[i], adjacency_matrix[i]))

        # find the coordinates of atoms in the final molecule
        final_graph = graphs[-1]
        final_pos = nx.spring_layout(final_graph, seed=0)

        # draw gif
        save_paths = []
        num_frams = nodes_list.shape[0]

        for frame in range(num_frams):
            file_name = os.path.join(path, "fram_{}.png".format(frame))
            if self.is_tls:
                if not graphs[frame].get_pos():  # The last one already has a pos
                    graphs[frame].set_pos(pos=final_pos)
                graphs[frame].plot_graph(
                    save_path=file_name,
                    has_legend=False,
                    verbose=False,
                    time=times[frame],
                )
            else:
                self.visualize_non_molecule(
                    graph=graphs[frame],
                    pos=final_pos,
                    path=file_name,
                    time=times[frame],
                )
            save_paths.append(file_name)

        imgs = [imageio.imread(fn) for fn in save_paths]
        gif_path = os.path.join(
            os.path.dirname(path), "{}.gif".format(path.split("/")[-1])
        )
        imgs.extend([imgs[-1]] * 10)
        imageio.mimsave(gif_path, imgs, subrectangles=True, duration=200)
        if wandb.run:
            wandb.log(
                {"chain": [wandb.Video(gif_path, caption=gif_path, format="gif")]}
            )
