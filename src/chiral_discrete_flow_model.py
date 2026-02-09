import time
import wandb
import os

import numpy as np
import pickle
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.distributions.categorical import Categorical

from models.transformer_model import GraphTransformer

from metrics.train_metrics import TrainLossDiscrete
from src import utils
from flow_matching.noise_distribution import NoiseDistribution
from flow_matching.time_distorter import TimeDistorter
from flow_matching.rate_matrix import RateMatrixDesigner
from flow_matching.utils import p_xt_g_x1
from flow_matching import flow_matching_utils


class ChiralDiscreteFlowModel(pl.LightningModule):
    def __init__(
        self,
        cfg,
        dataset_infos,
        train_metrics,
        sampling_metrics,
        visualization_tools,
        extra_features,
        domain_features,
        test_labels=None,
    ):
        super().__init__()

        self.cfg = cfg
        self.name = f"{cfg.dataset.name}_{cfg.general.name}"
        self.model_dtype = torch.float32
        self.conditional = cfg.general.conditional
        self.test_labels = test_labels

        # number of steps used for sampling
        self.sample_T = cfg.sample.sample_steps

        self.input_dims = dataset_infos.input_dims
        self.output_dims = dataset_infos.output_dims
        self.dataset_info = dataset_infos
        self.node_dist = dataset_infos.nodes_dist
        print("max num nodes: ", len(self.node_dist.prob) - 1)
        print("min num nodes: ", torch.where(self.node_dist.prob > 0)[0][0].item())

        self.train_metrics = train_metrics
        self.sampling_metrics = sampling_metrics

        self.visualization_tools = visualization_tools
        self.extra_features = extra_features
        self.domain_features = domain_features

        self.noise_dist = NoiseDistribution(cfg.model.transition, dataset_infos)
        self.limit_dist = self.noise_dist.get_limit_dist()

        # add virtual class when absorbing state refers to a new class
        self.noise_dist.update_input_output_dims(self.input_dims)
        self.noise_dist.update_dataset_infos(self.dataset_info)

        # Get lambda_stereo from config (default 1.0 for backward compatibility)
        lambda_stereo = getattr(cfg.model, 'lambda_stereo', 1.0)
        self.train_loss = TrainLossDiscrete(
            self.cfg.model.lambda_train,
            lambda_stereo=lambda_stereo,
        )

        # CLG configuration (Phase B)
        use_clg = getattr(cfg.model, 'use_clg', False)
        self.use_clg = use_clg
        clg_config = None
        self.z_dim = 4  # Default z_dim
        if use_clg and hasattr(cfg.model, 'clg'):
            self.z_dim = cfg.model.clg.get('z_dim', 4)
            clg_config = {
                'z_dim': self.z_dim,
                'z_embed_dim': cfg.model.clg.get('z_embed_dim', 32),
                'clg_hidden_dim': cfg.model.clg.get('clg_hidden_dim', 128),
                'time_embed_dim': cfg.model.clg.get('time_embed_dim', 32),
                'cond_embed_dim': cfg.model.clg.get('cond_embed_dim', 128),
                'raw_cond_dim': cfg.model.clg.get('raw_cond_dim', 128),  # Last 128-dim enantiomer-discriminating features
                'feedback_scale': cfg.model.clg.get('feedback_scale', 0.1),  # Feedback scaling coefficient
                'stereo_scale': cfg.model.clg.get('stereo_scale', 5.0),  # stereo_bias scaling, enhances chirality control
            }
        
        # Legacy Bidirectional Coupling configuration (legacy bidirectional coupling)
        # When use_feedback=True:
        #   1. CLG outputs feedback features to update node hidden states
        #   2. Current stereo state S_t is embedded and injected into encoder input
        use_feedback = getattr(cfg.model, 'use_feedback', False)
        self.use_feedback = use_feedback
        
        # NEW: Full XEyS Transformer (full S channel support)
        # When use_stereo_channel=True:
        #   1. S_t participates as an independent channel in Transformer self-attention
        #   2. S has its own update pathway in each Transformer layer (S->X and X->S bidirectional coupling)
        #   3. This is the recommended approach for chiral molecular generation
        use_stereo_channel = getattr(cfg.model, 'use_stereo_channel', False)
        self.use_stereo_channel = use_stereo_channel
        
        # Update hidden_dims
        hidden_dims = dict(cfg.model.hidden_dims)
        if use_feedback:
            stereo_embed_dim = getattr(cfg.model, 'stereo_embed_dim', 32)
            hidden_dims['stereo_embed_dim'] = stereo_embed_dim
        if use_stereo_channel:
            # S channel hidden dimension
            hidden_dims['ds'] = getattr(cfg.model, 'hidden_dim_S', 32)
            hidden_dims['dim_ffS'] = getattr(cfg.model, 'dim_ffS', 64)
        
        # S channel influence weight on X (lower = less influence, preserves previously learned topology quality)
        stereo_influence_scale = getattr(cfg.model, 'stereo_influence_scale', 0.1)
        
        # ChiralStereoHead configuration (architectural-level odd symmetry)
        # When use_chiral_head=True:
        #   - Uses ChiralStereoHead instead of mlp_out_S + CLG stereo_bias
        #   - Guarantees P(R|c) = P(S|-c) at the architectural level
        #   - No additional contrastive loss or supervision needed
        use_chiral_head = getattr(cfg.model, 'use_chiral_head', False)
        self.use_chiral_head = use_chiral_head
        chiral_head_config = None
        if use_chiral_head and hasattr(cfg.model, 'chiral_head'):
            chiral_head_config = {
                'cond_dim': cfg.model.chiral_head.get('cond_dim', 128),
                'inner_dim': cfg.model.chiral_head.get('inner_dim', 64),
                # Ablation experiment config (all disabled by default, backward compatible with existing checkpoints)
                'ablation_no_odd': cfg.model.chiral_head.get('ablation_no_odd', False),
                'ablation_no_tanh': cfg.model.chiral_head.get('ablation_no_tanh', False),
                'ablation_no_gamma': cfg.model.chiral_head.get('ablation_no_gamma', False),
                'ablation_standard_mlp': cfg.model.chiral_head.get('ablation_standard_mlp', False),
            }
        elif use_chiral_head:
            # Default configuration (no ablation)
            chiral_head_config = {
                'cond_dim': 128,
                'inner_dim': 64,
                'ablation_no_odd': False,
                'ablation_no_tanh': False,
                'ablation_no_gamma': False,
                'ablation_standard_mlp': False,
            }
        
        # Z Prior Network (Phase D)
        self.z_prior = None
        self.lambda_prior = getattr(cfg.model, 'lambda_prior', 0.1)  # Prior loss weight
        if use_clg:
            from models.clg_module import ZPriorNet
            # Use original condition dimension (not input_dims which includes extra features)
            cond_dim = getattr(dataset_infos, 'cond_dim', 128)
            self.z_prior = ZPriorNet(
                cond_dim=cond_dim,
                z_dim=self.z_dim,
                hidden_dim=128,
                max_nodes=100,
            )
        
        self.model = GraphTransformer(
            n_layers=cfg.model.n_layers,
            input_dims=self.input_dims,
            hidden_mlp_dims=cfg.model.hidden_mlp_dims,
            hidden_dims=hidden_dims,  # Use updated hidden_dims
            output_dims=self.output_dims,
            act_fn_in=nn.ReLU(),
            act_fn_out=nn.ReLU(),
            use_clg=use_clg,
            clg_config=clg_config,
            use_feedback=use_feedback,  # Legacy bidirectional coupling switch
            use_stereo_channel=use_stereo_channel,  # NEW: full S channel switch
            use_chiral_head=use_chiral_head,  # Pass ChiralStereoHead switch
            chiral_head_config=chiral_head_config,  # Pass ChiralStereoHead configuration
            stereo_influence_scale=stereo_influence_scale,  # S channel influence weight
        )

        self.save_hyperparameters(
            ignore=[
                "train_metrics",
                "sampling_metrics",
            ],
        )

        # logging
        self.start_epoch_time = None
        self.train_iterations = None
        self.val_iterations = None
        self.log_every_steps = cfg.general.log_every_steps
        self.number_chain_steps = cfg.general.number_chain_steps
        self.val_counter = 0
        self.adapt_counter = 0

        # time distortor for both training and sampling steps
        self.time_distorter = TimeDistorter(
            train_distortion=cfg.train.time_distortion,
            sample_distortion=cfg.sample.time_distortion,
            alpha=1,
            beta=1,
        )

        # rate matrix designer
        self.rate_matrix_designer = RateMatrixDesigner(
            rdb=self.cfg.sample.rdb,
            rdb_crit=self.cfg.sample.rdb_crit,
            eta=self.cfg.sample.eta,
            omega=self.cfg.sample.omega,
            limit_dist=self.limit_dist,
        )

    def training_step(self, data, i):
        if data.edge_index.numel() == 0:
            self.print("Found a batch with no edges. Skipping.")
            return

        # Condition dropout for classifier-free guidance (Phase E)
        # Use zeros as unconditional marker for high-dim continuous conditions
        cond_drop_prob = getattr(self.cfg.general, 'cond_drop_prob', 0.1)
        if self.conditional and torch.rand(1).item() < cond_drop_prob:
            data.y = torch.zeros_like(data.y, device=self.device)

        # Extract stereo labels if available (for chiral datasets like CMCDS)
        stereo_y = getattr(data, 'stereo_y', None)
        
        # Extract z_teacher (3D coordinates) for Phase C
        z_teacher_3d = getattr(data, 'z_teacher', None)
        
        # Extract CIP-sorted neighbor indices (precomputed during data processing)
        cip_neighbors = getattr(data, 'cip_neighbors', None)
        
        dense_data, node_mask = utils.to_dense(
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch,
            stereo_y=stereo_y,
            z_teacher=z_teacher_3d,
            cip_neighbors=cip_neighbors,
        )

        dense_data = dense_data.mask(node_mask)
        X, E, S = dense_data.X, dense_data.E, dense_data.S
        
        # Compute Z* from 3D coordinates (Phase C)
        z_chiral = None
        chiral_mask = None
        if hasattr(dense_data, 'z_teacher') and dense_data.z_teacher is not None and S is not None:
            from models.clg_module import compute_z_teacher_batched
            # Use precomputed CIP neighbors if available
            cip_neighbors_dense = getattr(dense_data, 'cip_neighbors', None)
            z_chiral = compute_z_teacher_batched(
                positions=dense_data.z_teacher,
                E=E,
                stereo_y=S,
                node_mask=node_mask,
                X=X,  # Fallback for CIP priority sorting
                cip_neighbors=cip_neighbors_dense,  # Precomputed CIP-sorted neighbors
            )
            # Chiral mask: nodes with non-zero z_chiral (i.e., actual chiral centers)
            chiral_mask = (S.argmax(dim=-1) > 0) & node_mask
        
        noisy_data = self.apply_noise(X, E, data.y, node_mask, S=S)
        extra_data = self.compute_extra_data(noisy_data)
        pred = self.forward(noisy_data, extra_data, node_mask, z_chiral=z_chiral)

        loss = self.train_loss(
            masked_pred_X=pred.X,
            masked_pred_E=pred.E,
            pred_y=pred.y,
            true_X=X,
            true_E=E,
            true_y=data.y,
            masked_pred_S=pred.S,
            true_S=S,
            log=i % self.log_every_steps == 0,
        )
        
        # Z Prior loss (Phase D)
        loss_prior = torch.tensor(0.0, device=self.device)
        if self.z_prior is not None and z_chiral is not None and chiral_mask is not None:
            # For unconditional generation, use zero condition vector
            # (when conditional=False, data.y has shape (bs, 0) instead of (bs, cond_dim))
            c_for_prior = data.y
            if c_for_prior.shape[-1] == 0:
                # Unconditional: use zero vector with correct dimension
                cond_dim = getattr(self.dataset_info, 'cond_dim', 128)
                c_for_prior = torch.zeros(c_for_prior.shape[0], cond_dim, device=self.device)
            
            # Compute prior loss: -log p_φ(Z*|c)
            loss_prior = self.z_prior.loss(z_chiral, c_for_prior, chiral_mask)
            loss = loss + self.lambda_prior * loss_prior
            
            if i % self.log_every_steps == 0 and wandb.run:
                wandb.log({"train_loss/prior": loss_prior.item()}, commit=False)

        self.train_metrics(
            masked_pred_X=pred.X,
            masked_pred_E=pred.E,
            true_X=X,
            true_E=E,
            masked_pred_S=pred.S,
            true_S=S,
            log=i % self.log_every_steps == 0,
        )

        return {"loss": loss}

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.cfg.train.lr,
            amsgrad=True,
            weight_decay=self.cfg.train.weight_decay,
        )

    def on_fit_start(self) -> None:
        self.train_iterations = len(self.trainer.datamodule.train_dataloader())
        self.print(
            "Size of the input features",
            self.input_dims["X"],
            self.input_dims["E"],
            self.input_dims["y"],
        )
        if self.local_rank == 0:
            utils.setup_wandb(self.cfg)

    def on_train_epoch_start(self) -> None:
        self.print("Starting train epoch...")
        self.start_epoch_time = time.time()
        self.train_loss.reset()
        self.train_metrics.reset()

    def on_train_epoch_end(self) -> None:
        to_log = self.train_loss.log_epoch_metrics()
        s_ce = to_log.get('train_epoch/S_CE', -1)
        s_ce_str = f" -- S_CE: {s_ce:.3f}" if s_ce != -1 else ""
        self.print(
            f"Epoch {self.current_epoch}: X_CE: {to_log['train_epoch/x_CE'] :.3f}"
            f" -- E_CE: {to_log['train_epoch/E_CE'] :.3f} --"
            f" y_CE: {to_log['train_epoch/y_CE'] :.3f}"
            f"{s_ce_str}"
            f" -- {time.time() - self.start_epoch_time:.1f}s "
        )
        epoch_at_metrics, epoch_bond_metrics = self.train_metrics.log_epoch_metrics()
        self.print(
            f"Epoch {self.current_epoch}: {epoch_at_metrics} -- {epoch_bond_metrics}"
        )
        if wandb.run:
            wandb.log({"epoch": self.current_epoch}, commit=False)

    def on_validation_epoch_start(self) -> None:
        print("Starting validation...")
        self.sampling_metrics.reset()

    def validation_step(self, data, i):
        return

    def on_validation_epoch_end(self) -> None:
        self.val_counter += 1
        if self.val_counter % self.cfg.general.sample_every_val == 0:
            print("Starting to sample")
            samples, labels = self.sample(
                is_test=False, save_samples=False, save_visualization=True
            )
            to_log = self.evaluate_samples(
                samples=samples, labels=labels, is_test=False
            )

            # Store results
            filename = os.path.join(
                os.getcwd(),
                f"val_epoch{self.current_epoch}_res_{self.cfg.sample.eta}_{self.cfg.sample.rdb}.txt",
            )
            with open(filename, "w") as file:
                for key, value in to_log.items():
                    file.write(f"{key}: {value}\n")

        self.print("Finished validation.")

    def on_test_epoch_start(self) -> None:
        self.print("Starting test...")
        self.sampling_metrics.reset()
        if self.local_rank == 0:
            utils.setup_wandb(self.cfg)

    def test_step(self, data, i):
        return

    def on_test_epoch_end(self) -> None:

        if self.cfg.sample.search:
            print("Starting sampling optimization...")
            self.search_hyperparameters()
        else:
            print("Starting to sample")
            samples, labels = self.sample(
                is_test=True,
                save_samples=self.cfg.general.save_samples,
                save_visualization=True,
            )
            to_log = self.evaluate_samples(samples=samples, labels=labels, is_test=True)

            # Store results
            filename = os.path.join(
                os.getcwd(),
                f"test_epoch{self.current_epoch}_res_{self.cfg.sample.eta}_{self.cfg.sample.rdb}.txt",
            )
            with open(filename, "w") as file:
                for key, value in to_log.items():
                    file.write(f"{key}: {value}\n")

            self.print("Finished testing.")

    def sample(self, is_test, save_samples, save_visualization):

        # Load generated samples if they exist
        if self.cfg.general.generated_path:
            self.print("Loading generated samples...")
            with open(self.cfg.general.generated_path, "rb") as f:
                samples = pickle.load(f)
            # Set labels to None
            labels = [None] * len(samples)
            return samples, labels

        # Otherwise, generate new samples
        if is_test:
            samples_to_generate = (
                self.cfg.general.final_model_samples_to_generate
                * self.cfg.general.num_sample_fold
            )
            samples_left_to_generate = (
                self.cfg.general.final_model_samples_to_generate
                * self.cfg.general.num_sample_fold
            )
            samples_left_to_save = self.cfg.general.final_model_samples_to_save
            chains_left_to_save = self.cfg.general.final_model_chains_to_save

        else:
            samples_to_generate = self.cfg.general.samples_to_generate
            samples_left_to_generate = self.cfg.general.samples_to_generate
            samples_left_to_save = self.cfg.general.samples_to_save
            chains_left_to_save = self.cfg.general.chains_to_save

        samples = []
        labels = []
        graph_id = 0
        while samples_left_to_generate > 0:
            print(
                f"Samples left to generate: {samples_left_to_generate}/"
                f"{samples_to_generate}",
                end="",
                flush=True,
            )
            bs = 2 * self.cfg.train.batch_size
            to_generate = min(samples_left_to_generate, bs)
            to_save = min(samples_left_to_save, bs)
            chains_save = min(chains_left_to_save, bs)
            num_chain_steps = min(self.number_chain_steps, self.sample_T)
            cur_samples, cur_labels = self.sample_batch(
                graph_id,
                to_generate,
                num_nodes=None,
                save_final=to_save,
                keep_chain=chains_save,
                number_chain_steps=num_chain_steps,
                save_visualization=save_visualization,
            )
            samples.extend(cur_samples)
            labels.extend(cur_labels)

            graph_id += to_generate
            samples_left_to_save -= to_save
            samples_left_to_generate -= to_generate
            chains_left_to_save -= chains_save

        if save_samples:
            self.print("Saving the generated graphs")

            # saving in txt version
            filename = "graphs.txt"
            with open(filename, "w") as f:
                for item in samples:
                    f.write(f"N={item[0].shape[0]}\n")
                    atoms = item[0].tolist()
                    f.write("X: \n")
                    for at in atoms:
                        f.write(f"{at} ")
                    f.write("\n")
                    f.write("E: \n")
                    for bond_list in item[1]:
                        for bond in bond_list:
                            f.write(f"{bond} ")
                        f.write("\n")
                    f.write("\n")

            # saving in pkl version
            with open(f"generated_samples_rank{self.local_rank}.pkl", "wb") as f:
                pickle.dump(samples, f)

            print("Generated graphs saved.")

        return samples, labels

    def evaluate_samples(
        self,
        samples,
        labels,
        is_test,
        save_filename="",
    ):
        print("Computing sampling metrics...")

        to_log = {}
        samples_to_evaluate = self.cfg.general.final_model_samples_to_generate
        if is_test:
            for i in range(self.cfg.general.num_sample_fold):
                cur_samples = samples[
                    i * samples_to_evaluate : (i + 1) * samples_to_evaluate
                ]
                cur_labels = labels[
                    i * samples_to_evaluate : (i + 1) * samples_to_evaluate
                ]

                cur_to_log = self.sampling_metrics.forward(
                    cur_samples,
                    ref_metrics=self.dataset_info.ref_metrics,
                    name=f"self.name_{i}",
                    current_epoch=self.current_epoch,
                    val_counter=-1,
                    test=is_test,
                    local_rank=self.local_rank,
                    labels=cur_labels if self.conditional else None,
                )

                if i == 0:
                    to_log = {i: [cur_to_log[i]] for i in cur_to_log}
                else:
                    to_log = {i: to_log[i] + [cur_to_log[i]] for i in cur_to_log}

                filename = os.path.join(
                    os.getcwd(),
                    f"epoch{self.current_epoch}_res_fold{i}_{save_filename}.txt",
                )
                with open(filename, "w") as file:
                    for key, value in cur_to_log.items():
                        file.write(f"{key}: {value}\n")

            to_log = {
                i: (np.array(to_log[i]).mean(), np.array(to_log[i]).std())
                for i in to_log
            }
        else:
            to_log = self.sampling_metrics.forward(
                samples,
                ref_metrics=self.dataset_info.ref_metrics,
                name=self.cfg.general.name,
                current_epoch=self.current_epoch,
                val_counter=-1,
                test=is_test,
                local_rank=self.local_rank,
                labels=labels if self.conditional else None,
            )

        return to_log

    def apply_noise(self, X, E, y, node_mask, t=None, S=None):
        """Sample noise and apply it to the data."""

        # Sample a timestep t.
        bs = X.size(0)
        if t is None:
            t_float = self.time_distorter.train_ft(bs, self.device)
        else:
            t_float = t

        # sample random step
        X_1_label = torch.argmax(X, dim=-1)
        E_1_label = torch.argmax(E, dim=-1)
        prob_X_t, prob_E_t = p_xt_g_x1(
            X1=X_1_label, E1=E_1_label, t=t_float, limit_dist=self.limit_dist
        )

        # Compute prob_S_t if stereo labels provided
        prob_S_t = None
        if S is not None and hasattr(self.limit_dist, 'S') and len(self.limit_dist.S) > 0:
            from flow_matching.utils import p_xt_g_x1_single
            S_1_label = torch.argmax(S, dim=-1)
            prob_S_t = p_xt_g_x1_single(S_1_label, t_float, self.limit_dist.S)

        # step 4 - sample noised data
        sampled_t = flow_matching_utils.sample_discrete_features(
            probX=prob_X_t, probE=prob_E_t, probS=prob_S_t, node_mask=node_mask
        )
        noise_dims = self.noise_dist.get_noise_dims()
        X_t = F.one_hot(sampled_t.X, num_classes=noise_dims["X"])
        E_t = F.one_hot(sampled_t.E, num_classes=noise_dims["E"])
        
        # Handle stereo if present
        S_t = None
        if sampled_t.S is not None:
            S_t = F.one_hot(sampled_t.S, num_classes=noise_dims.get("S", 3))

        # step 5 - create the PlaceHolder
        z_t = utils.PlaceHolder(X=X_t, E=E_t, y=y, S=S_t).type_as(X_t).mask(node_mask)

        noisy_data = {
            "t": t_float,
            "X_t": z_t.X,
            "E_t": z_t.E,
            "y_t": z_t.y,
            "S_t": z_t.S,
            "node_mask": node_mask,
        }

        return noisy_data

    def forward(self, noisy_data, extra_data, node_mask, z_chiral=None):
        X = torch.cat((noisy_data["X_t"], extra_data.X), dim=2).float()
        E = torch.cat((noisy_data["E_t"], extra_data.E), dim=3).float()
        y = torch.hstack((noisy_data["y_t"], extra_data.y)).float()
        
        # For CLG: pass original X_t and E_t (one-hot) for mask computation
        # Approach: m_t(v) = f_pot(G_t)[v], compute dynamic mask from current topology G_t at each step
        X_input = noisy_data["X_t"]
        E_input = noisy_data["E_t"]
        
        # Extract condition for CLG (approach: CLG requires condition embedding e_c)
        # For CMCDS, y_t contains the 128-dim ECD condition (last 128-dim enantiomer-discriminating features)
        cond = noisy_data["y_t"]
        
        # For bidirectional coupling: pass current stereo state S_t
        # Bidirectional coupling: when use_feedback=True, pass S_t to the model for injection into encoder input
        S_t = noisy_data.get("S_t", None)
        
        return self.model(X, E, y, node_mask, z_chiral=z_chiral, X_input=X_input, E_input=E_input, cond=cond, S_t=S_t)

    @torch.no_grad()
    def sample_batch(
        self,
        batch_id: int,
        batch_size: int,
        keep_chain: int,
        number_chain_steps: int,
        save_final: int,
        num_nodes=None,
        save_visualization: bool = True,
    ):
        """
        :param batch_id: int
        :param batch_size: int
        :param num_nodes: int, <int>tensor (batch_size) (optional) for specifying number of nodes
        :param save_final: int: number of predictions to save to file
        :param keep_chain: int: number of chains to save to file
        :param keep_chain_steps: number of timesteps to save for each chain
        :return: molecule_list. Each element of this list is a tuple (atom_types, charges, positions)
        """
        if num_nodes is None:
            n_nodes = self.node_dist.sample_n(batch_size, self.device)
        elif type(num_nodes) == int:
            n_nodes = num_nodes * torch.ones(
                batch_size, device=self.device, dtype=torch.int
            )
        else:
            assert isinstance(num_nodes, torch.Tensor)
            n_nodes = num_nodes
        n_max = torch.max(n_nodes).item()

        # Build the masks
        arange = (
            torch.arange(n_max, device=self.device).unsqueeze(0).expand(batch_size, -1)
        )
        node_mask = arange < n_nodes.unsqueeze(1)

        # Sample noise  -- z has size (n_samples, n_nodes, n_features)
        z_T = flow_matching_utils.sample_discrete_feature_noise(
            limit_dist=self.noise_dist.get_limit_dist(), node_mask=node_mask
        )
        if self.conditional:
            if "qm9" in self.cfg.dataset.name:
                y = self.test_labels
                perm = torch.randperm(y.size(0))
                idx = perm[:100]
                condition = y[idx]
                condition = condition.to(self.device)
                z_T.y = condition.repeat([10, 1])[:batch_size, :]
            elif "tls" in self.cfg.dataset.name:
                z_T.y = torch.zeros(batch_size, 1).to(self.device)
                z_T.y[: batch_size // 2] = 1
            elif "cmcds" in self.cfg.dataset.name:
                # CMCDS conditional generation (use test labels)
                if self.test_labels is not None:
                    z_T.y = self.test_labels[:batch_size].to(self.device)
                else:
                    # Use cond_dim from config (now 128-dim)
                    cond_dim = getattr(self.dataset_info, 'cond_dim', 128)
                    z_T.y = torch.zeros(batch_size, cond_dim).to(self.device)
            else:
                raise NotImplementedError
        X, E, y = z_T.X, z_T.E, z_T.y
        S = z_T.S  # Extract stereo if present
        
        # Sample Z from prior for CLG (Phase D)
        # Z is sampled once at t=0 and kept fixed throughout generation
        z_chiral_sample = None
        if self.z_prior is not None and self.use_clg:
            # Ensure condition is on the correct device
            # For unconditional generation, y has shape (bs, 0), need to convert to (bs, cond_dim)
            c_for_prior = y.to(self.device) if y is not None else None
            if c_for_prior is not None and c_for_prior.shape[-1] == 0:
                cond_dim = getattr(self.dataset_info, 'cond_dim', 128)
                c_for_prior = torch.zeros(c_for_prior.shape[0], cond_dim, device=self.device)
            z_chiral_sample = self.z_prior.sample(
                c=c_for_prior,
                n_nodes=n_max,
                node_mask=node_mask,
            )

        # Init chain storing variables
        assert (E == torch.transpose(E, 1, 2)).all()
        chain_X_size = torch.Size((number_chain_steps + 1, keep_chain, X.size(1)))
        chain_E_size = torch.Size(
            (number_chain_steps + 1, keep_chain, E.size(1), E.size(2))
        )
        chain_S_size = torch.Size((number_chain_steps + 1, keep_chain, X.size(1)))
        chain_X = torch.zeros(chain_X_size)
        chain_E = torch.zeros(chain_E_size)
        chain_S = torch.zeros(chain_S_size) if S is not None else None
        chain_times = torch.zeros((number_chain_steps + 1, keep_chain))
        chain_time_unit = 1 / number_chain_steps

        # Store initial graph
        if keep_chain > 0:
            sampled_initial = z_T.mask(node_mask, collapse=True)
            chain_X[0] = sampled_initial.X[:keep_chain]
            chain_E[0] = sampled_initial.E[:keep_chain]
            if S is not None and chain_S is not None:
                chain_S[0] = sampled_initial.S[:keep_chain]
            chain_times[0] = torch.zeros((keep_chain))

        for t_int in tqdm(range(0, self.cfg.sample.sample_steps)):
            # this state
            t_array = t_int * torch.ones((batch_size, 1)).type_as(y)
            t_norm = t_array / (self.cfg.sample.sample_steps)
            if ("absorb" in self.cfg.model.transition) and (t_int == 0):
                # to avoid failure mode of absorbing transition, add epsilon
                t_norm = t_norm + 1e-6
            # next state
            s_array = t_array + 1
            s_norm = s_array / (self.cfg.sample.sample_steps)

            # using round for precision
            write_index = int(np.ceil(np.round(s_norm[0].item() / chain_time_unit, 6)))

            # Distort time
            t_norm = self.time_distorter.sample_ft(
                t_norm, self.cfg.sample.time_distortion
            )
            s_norm = self.time_distorter.sample_ft(
                s_norm, self.cfg.sample.time_distortion
            )

            # Sample z_s
            sampled_s, discrete_sampled_s = self.sample_p_zs_given_zt(
                t_norm,
                s_norm,
                X,
                E,
                y,
                node_mask,
                S_t=S,  # Pass stereo state
                z_chiral=z_chiral_sample,  # Pass Z from prior (Phase D)
            )

            X, E, y = sampled_s.X, sampled_s.E, sampled_s.y
            S = sampled_s.S  # Update stereo state

            # Save the first keep_chain graphs
            chain_X[write_index] = discrete_sampled_s.X[:keep_chain]
            chain_E[write_index] = discrete_sampled_s.E[:keep_chain]
            if S is not None and chain_S is not None:
                chain_S[write_index] = discrete_sampled_s.S[:keep_chain]
            chain_times[write_index] = s_norm.flatten()[:keep_chain]

        # Sample
        sampled_s = sampled_s.mask(node_mask, collapse=True)
        X, E, y = sampled_s.X, sampled_s.E, sampled_s.y
        S = sampled_s.S  # Update S to collapsed (index) format for molecule_list

        # Prepare the chain for saving
        if keep_chain > 0:

            # Repeat last frame 10x to see final sample better
            chain_X = torch.cat([chain_X, chain_X[-1:].repeat(10, 1, 1)], dim=0)
            chain_E = torch.cat([chain_E, chain_E[-1:].repeat(10, 1, 1, 1)], dim=0)
            if chain_S is not None:
                chain_S = torch.cat([chain_S, chain_S[-1:].repeat(10, 1, 1)], dim=0)
            chain_times = torch.cat(
                [chain_times, chain_times[-1:].repeat(10, 1)], dim=0
            )
            assert chain_X.size(0) == (number_chain_steps + 1 + 10)

        X, E, y = self.noise_dist.ignore_virtual_classes(X, E, y)
        chain_X, chain_E, _ = self.noise_dist.ignore_virtual_classes(
            chain_X, chain_E, y
        )

        # Save generated graphs
        molecule_list = []
        label_list = []
        for i in range(batch_size):
            n = n_nodes[i]
            atom_types = X[i, :n].cpu()
            edge_types = E[i, :n, :n].cpu()
            # Include stereo types if available
            stereo_types = S[i, :n].cpu() if S is not None else None
            molecule_list.append([atom_types, edge_types, stereo_types])
            label_list.append(y[i].cpu())

        if self.visualization_tools is not None and save_visualization:
            # Visualize chains
            self.print("Visualizing chains...")
            current_path = os.getcwd()
            num_molecules = chain_X.size(1)  # number of molecules
            for i in range(num_molecules):
                result_path = os.path.join(
                    current_path,
                    f"chains/{self.cfg.general.name}/"
                    f"epoch{self.current_epoch}/"
                    f"chains/molecule_{batch_id + i}",
                )
                if not os.path.exists(result_path):
                    os.makedirs(result_path)
                    # Pass stereo chain if available for wedge bond visualization
                    stereo_chain = chain_S[:, i, :].numpy() if chain_S is not None else None
                    _ = self.visualization_tools.visualize_chain(
                        result_path,
                        chain_X[:, i, :].numpy(),
                        chain_E[:, i, :].numpy(),
                        chain_times[:, i].numpy(),
                        stereo_list=stereo_chain,
                    )
                print(
                    "\r{}/{} complete".format(i + 1, num_molecules), end="", flush=True
                )
            self.print("\nVisualizing graphs...")

            # Visualize the final molecules
            current_path = os.getcwd()
            result_path = os.path.join(
                current_path,
                f"graphs/{self.cfg.general.name}/epoch{self.current_epoch}_b{batch_id}/",
            )
            self.visualization_tools.visualize(result_path, molecule_list, save_final)
            self.print("Done.")

        return molecule_list, label_list

    def compute_step_probs(self, R_t_X, R_t_E, X_t, E_t, dt, limit_x, limit_e):
        step_probs_X = R_t_X * dt  # type: ignore # (B, D, S)
        step_probs_E = R_t_E * dt  # (B, D, S)

        # Calculate the on-diagnoal step probabilities
        # 1) Zero out the diagonal entries
        # assert (E_t.argmax(-1) < 4).all()
        step_probs_X.scatter_(-1, X_t.argmax(-1)[:, :, None], 0.0)
        step_probs_E.scatter_(-1, E_t.argmax(-1)[:, :, :, None], 0.0)

        # 2) Calculate the diagonal entries such that the probability row sums to 1
        step_probs_X.scatter_(
            -1,
            X_t.argmax(-1)[:, :, None],
            (1.0 - step_probs_X.sum(dim=-1, keepdim=True)).clamp(min=0.0),
        )
        step_probs_E.scatter_(
            -1,
            E_t.argmax(-1)[:, :, :, None],
            (1.0 - step_probs_E.sum(dim=-1, keepdim=True)).clamp(min=0.0),
        )

        # step 2 - merge to the original formulation
        prob_X = step_probs_X.clone()
        prob_E = step_probs_E.clone()

        return prob_X, prob_E

    def sample_p_zs_given_zt(
        self,
        t,
        s,
        X_t,
        E_t,
        y_t,
        node_mask,
        S_t=None,
        z_chiral=None,  # Phase D: Z from prior
    ):
        """Samples from zs ~ p(zs | zt). Only used during sampling.
        if last_step, return the graph prediction as well"""
        bs, n, dx = X_t.shape
        _, _, _, de = E_t.shape
        dt = (s - t)[0]

        # Neural net predictions
        noisy_data = {
            "X_t": X_t,
            "E_t": E_t,
            "y_t": y_t,
            "S_t": S_t,
            "t": t,
            "node_mask": node_mask,
        }

        extra_data = self.compute_extra_data(noisy_data)
        pred = self.forward(noisy_data, extra_data, node_mask, z_chiral=z_chiral)
        # Normalize predictions
        pred_X = F.softmax(pred.X, dim=-1)  # bs, n, d0
        pred_E = F.softmax(pred.E, dim=-1)  # bs, n, n, d0
        limit_x = self.limit_dist.X
        limit_e = self.limit_dist.E

        # Handle stereo if present
        if S_t is not None and pred.S is not None:
            pred_S = F.softmax(pred.S, dim=-1)  # bs, n, 3
            G_1_pred = pred_X, pred_E, pred_S
            G_t = X_t, E_t, S_t
        else:
            G_1_pred = pred_X, pred_E
            G_t = X_t, E_t

        rate_matrix_result = self.rate_matrix_designer.compute_graph_rate_matrix(
            t,
            node_mask,
            G_t,
            G_1_pred,
        )
        
        # Unpack rate matrices (may include R_t_S if stereo present)
        if len(rate_matrix_result) == 3:
            R_t_X, R_t_E, R_t_S = rate_matrix_result
        else:
            R_t_X, R_t_E = rate_matrix_result
            R_t_S = None

        # Classifier-Free Guidance (CFG) for conditional generation (Phase E)
        if self.conditional:
            # Use zeros as unconditional marker (suitable for high-dim continuous conditions)
            uncond_y = torch.zeros_like(y_t, device=self.device)
            noisy_data["y_t"] = uncond_y

            extra_data = self.compute_extra_data(noisy_data)
            pred_uncond = self.forward(noisy_data, extra_data, node_mask, z_chiral=z_chiral)

            pred_X_uncond = F.softmax(pred_uncond.X, dim=-1)  # bs, n, d0
            pred_E_uncond = F.softmax(pred_uncond.E, dim=-1)  # bs, n, n, d0

            # Build unconditional G_1_pred
            if S_t is not None and pred_uncond.S is not None:
                pred_S_uncond = F.softmax(pred_uncond.S, dim=-1)
                G_1_pred_uncond = pred_X_uncond, pred_E_uncond, pred_S_uncond
            else:
                G_1_pred_uncond = pred_X_uncond, pred_E_uncond

            # Compute unconditional rate matrices
            rate_matrix_result_uncond = self.rate_matrix_designer.compute_graph_rate_matrix(
                    t,
                    node_mask,
                    G_t,
                G_1_pred_uncond,
                )
            
            if len(rate_matrix_result_uncond) == 3:
                R_t_X_uncond, R_t_E_uncond, R_t_S_uncond = rate_matrix_result_uncond
            else:
                R_t_X_uncond, R_t_E_uncond = rate_matrix_result_uncond
                R_t_S_uncond = None

            # Apply CFG: interpolate in log-space
            guidance_weight = self.cfg.general.guidance_weight
            R_t_X = torch.exp(
                torch.log(R_t_X_uncond + 1e-6) * (1 - guidance_weight)
                + torch.log(R_t_X + 1e-6) * guidance_weight
            )
            R_t_E = torch.exp(
                torch.log(R_t_E_uncond + 1e-6) * (1 - guidance_weight)
                + torch.log(R_t_E + 1e-6) * guidance_weight
            )
            # Apply CFG to stereo if available
            if R_t_S is not None and R_t_S_uncond is not None:
                R_t_S = torch.exp(
                    torch.log(R_t_S_uncond + 1e-6) * (1 - guidance_weight)
                    + torch.log(R_t_S + 1e-6) * guidance_weight
            )

        prob_X, prob_E = self.compute_step_probs(
            R_t_X, R_t_E, X_t, E_t, dt, limit_x, limit_e
        )

        # Compute prob_S if stereo present
        prob_S = None
        if R_t_S is not None and S_t is not None:
            limit_s = self.limit_dist.S.to(self.device)
            # Simple step prob for stereo (similar to X/E)
            step_probs_S = R_t_S * dt
            prob_S = step_probs_S * S_t
            prob_S = prob_S + limit_s[None, None, :] * (1 - prob_S.sum(dim=-1, keepdim=True))
            prob_S = prob_S / prob_S.sum(dim=-1, keepdim=True)

        if s[0] == 1.0:
            prob_X, prob_E = pred_X, pred_E
            if R_t_S is not None:
                prob_S = pred_S

        sampled_s = flow_matching_utils.sample_discrete_features(
            prob_X, prob_E, prob_S, node_mask=node_mask
        )

        X_s = F.one_hot(sampled_s.X, num_classes=len(limit_x)).float()
        E_s = F.one_hot(sampled_s.E, num_classes=len(limit_e)).float()
        
        # Handle stereo if sampled
        S_s = None
        if sampled_s.S is not None:
            ds = self.noise_dist.get_noise_dims().get("S", 3)
            S_s = F.one_hot(sampled_s.S, num_classes=ds).float()

        assert (E_s == torch.transpose(E_s, 1, 2)).all()
        assert (X_t.shape == X_s.shape) and (E_t.shape == E_s.shape)
        if S_s is not None and S_t is not None:
            assert S_t.shape == S_s.shape

        if self.conditional:
            y_to_save = y_t
        else:
            y_to_save = torch.zeros([y_t.shape[0], 0], device=self.device)

        out_one_hot = utils.PlaceHolder(X=X_s, E=E_s, y=y_to_save, S=S_s)
        out_discrete = utils.PlaceHolder(X=X_s, E=E_s, y=y_to_save, S=S_s)

        out_one_hot = out_one_hot.mask(node_mask).type_as(y_t)
        out_discrete = out_discrete.mask(node_mask, collapse=True).type_as(y_t)

        return out_one_hot, out_discrete

    def compute_extra_data(self, noisy_data):
        """At every training step (after adding noise) and step in sampling, compute extra information and append to
        the network input."""

        extra_features = self.extra_features(noisy_data)

        # one additional category is added for the absorbing transition
        X, E, y = self.noise_dist.ignore_virtual_classes(
            noisy_data["X_t"], noisy_data["E_t"], noisy_data["y_t"]
        )
        noisy_data_to_mol_feat = noisy_data.copy()
        noisy_data_to_mol_feat["X_t"] = X
        noisy_data_to_mol_feat["E_t"] = E
        noisy_data_to_mol_feat["y_t"] = y
        extra_molecular_features = self.domain_features(noisy_data_to_mol_feat)

        extra_X = torch.cat((extra_features.X, extra_molecular_features.X), dim=-1)
        extra_E = torch.cat((extra_features.E, extra_molecular_features.E), dim=-1)
        extra_y = torch.cat((extra_features.y, extra_molecular_features.y), dim=-1)

        t = noisy_data["t"]
        extra_y = torch.cat((extra_y, t), dim=1)

        return utils.PlaceHolder(X=extra_X, E=extra_E, y=extra_y)

    def search_hyperparameters(self):
        """
        Grid search for sampling hypeparameters.
        The num_step_list is tunable based on requirements.
        """

        num_step_list = [5, 10, 50, 100, 1000]
        if self.cfg.dataset.name == "qm9":
            num_step_list = [1, 5, 10, 50, 100, 500]
        if self.cfg.dataset.name in ["guacamol", 'moses', 'zinc']:  # accelerate
            num_step_list = [50]

        if self.cfg.sample.search == "all":
            results_df = self.search_distortion(num_step_list)
            results_df = self.search_stochasticity(num_step_list)
            results_df = self.search_target_guidance(num_step_list)
        elif self.cfg.sample.search == "distortion":
            results_df = self.search_distortion(num_step_list)
        elif self.cfg.sample.search == "stochasticity":
            results_df = self.search_stochasticity(num_step_list)
        elif self.cfg.sample.search == "target_guidance":
            results_df = self.search_target_guidance(num_step_list)
        else:
            raise NotImplementedError(
                f"Search type {self.cfg.sample.search} not implemented."
            )

        print("Finished searching. Results saved to search_hyperparameters.csv")

    def search_distortion(self, num_step_list):
        """
        Grid search for sampling distortion.
        """
        results_df = pd.DataFrame()
        distortion_list = ["identity", "polydec", "cos", "revcos", "polyinc"]
        # distortion_list = ["identity", "polydec"]

        for num_step in num_step_list:
            for distortor in distortion_list:
                self.cfg.sample.sample_steps = num_step
                self.cfg.sample.time_distortion = distortor
                print(
                    f"############# Testing num steps: {num_step}, distortor: {distortor} #############"
                )
                samples, labels = self.sample(
                    is_test=True,
                    save_samples=self.cfg.general.save_samples,
                    save_visualization=False,
                )
                res = self.evaluate_samples(
                    samples=samples, labels=labels, is_test=True
                )
                mean_res = {f"{key}_mean": res[key][0] for key in res}
                std_res = {f"{key}_std": res[key][1] for key in res}
                mean_res.update(std_res)
                res_df = pd.DataFrame([mean_res])
                res_df["num_step"] = num_step
                res_df["distortor"] = distortor
                results_df = pd.concat([results_df, res_df], ignore_index=True)
                # save at each step as well
                results_df.to_csv(f"search_distortion.csv")

        # set back to default value
        self.cfg.sample.time_distortion = "identity"

        # save the final results
        results_df.reset_index(inplace=True)
        results_df.set_index(["num_step", "distortor"], inplace=True)
        results_df.to_csv(f"search_distortion.csv")

    def search_stochasticity(self, num_step_list):
        """
        Grid search for stochasticity level eta.
        The num_step_list is tunable based on requirements.
        """
        results_df = pd.DataFrame()
        eta_list = [0.0, 5, 10, 25, 50, 100, 200]
        # eta_list = [5, 10]
        for num_step in num_step_list:
            for eta in eta_list:
                self.cfg.sample.sample_steps = num_step
                self.cfg.sample.eta = eta
                self.rate_matrix_designer.eta = eta
                print(
                    f"############# Testing num steps: {num_step}, eta: {eta} #############"
                )
                samples, labels = self.sample(
                    is_test=True,
                    save_samples=self.cfg.general.save_samples,
                    save_visualization=False,
                )
                res = self.evaluate_samples(
                    samples=samples, labels=labels, is_test=True
                )
                mean_res = {f"{key}_mean": res[key][0] for key in res}
                std_res = {f"{key}_std": res[key][1] for key in res}
                mean_res.update(std_res)
                res_df = pd.DataFrame([mean_res])
                res_df["num_step"] = num_step
                res_df["eta"] = eta
                results_df = pd.concat([results_df, res_df], ignore_index=True)
                # save at each step as well
                results_df.to_csv(f"search_stochasticity.csv")

        # set back to default value
        self.cfg.sample.eta = 0.0

        # save the final results
        results_df.reset_index(inplace=True)
        results_df.set_index(["num_step", "eta"], inplace=True)
        results_df.to_csv(f"search_stochasticity.csv")

    def search_target_guidance(self, num_step_list):
        """
        Grid search for target guidance omega.
        The num_step_list is tunable based on requirements.
        """
        results_df = pd.DataFrame()
        omega_list = [
            0.0,
            0.01,
            0.02,
            0.05,
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            1.0,
            2.0,
        ]  # tunable based on requirements
        # omega_list = [0.5, 0.01]  # tunable based on requirements

        for num_step in num_step_list:
            for omega in omega_list:
                self.cfg.sample.sample_steps = num_step
                self.cfg.sample.omega = omega
                self.rate_matrix_designer.omega = omega
                print(
                    f"############# Testing num steps: {num_step}, omega: {omega} #############"
                )
                samples, labels = self.sample(
                    is_test=True,
                    save_samples=self.cfg.general.save_samples,
                    save_visualization=False,
                )
                res = self.evaluate_samples(
                    samples=samples, labels=labels, is_test=True
                )
                mean_res = {f"{key}_mean": res[key][0] for key in res}
                std_res = {f"{key}_std": res[key][1] for key in res}
                mean_res.update(std_res)
                res_df = pd.DataFrame([mean_res])
                res_df["num_step"] = num_step
                res_df["omega"] = omega
                results_df = pd.concat([results_df, res_df], ignore_index=True)
                # save at each step as well
                results_df.to_csv(f"search_target_guidance.csv")

        # set back to default value
        self.cfg.sample.omega = 0.0

        # save the final results
        results_df.reset_index(inplace=True)
        results_df.set_index(["num_step", "omega"], inplace=True)
        results_df.to_csv(f"search_target_guidance.csv")
