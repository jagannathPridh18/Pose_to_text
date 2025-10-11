#!/usr/bin/env python3
"""
S2T_train_SpatioTemporal.py

Fast training pipeline with:
- Simplified SpatioTemporalEncoder (joint-wise MLP, no graph convolution)
- Velocity & acceleration features
- Data augmentation (spatial jitter, temporal jitter, mirroring)
- Hybrid CTC + seq2seq loss
- T5 adapter layers
"""

import os
import re
import numpy as np
import pandas as pd
from typing import Optional, Tuple, List
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from transformers import T5Tokenizer, T5ForConditionalGeneration

# Visualization imports
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

# ---------------- CONFIG ----------------
POSE_JOINTS = (33 + 21 + 21) * 2  # 150 dims per frame (body + hands)
NUM_JOINTS = 75  # 33 body + 21 left hand + 21 right hand
BATCH_SIZE = 6
EFFECTIVE_BATCH = 24
ACCUM_STEPS = max(1, EFFECTIVE_BATCH // BATCH_SIZE)
EPOCHS = 100
MAX_TEXT_LEN = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_MANIFEST = "processed/train_manifest.csv"
VAL_MANIFEST = "processed/val_manifest.csv"

ENCODER_LR = 1e-4
DECODER_LR = 5e-5
WEIGHT_DECAY = 1e-2
CLIP_NORM = 1.0
CHECKPOINT_EVERY = 1
CHECKPOINT_DIR = "checkpoints_spatiotemporal"
LOG_DIR = "logs_spatiotemporal"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.join(LOG_DIR, "predictions"), exist_ok=True)

VIS_DIR = os.path.join(LOG_DIR, "visualizations")
os.makedirs(VIS_DIR, exist_ok=True)

FREEZE_DECODER_EPOCHS = 3
NUM_WORKERS = 2

# Augmentation config
USE_AUGMENTATION = True
SPATIAL_JITTER_PROB = 0.3
TEMPORAL_JITTER_PROB = 0.2
MIRROR_PROB = 0.2


# ---------------- DATA AUGMENTATION ----------------
class PoseAugmentation:
    """Augmentation utilities for pose sequences."""
    
    @staticmethod
    def spatial_jitter(pose: np.ndarray, noise_std: float = 0.01) -> np.ndarray:
        """Add Gaussian noise to joint positions."""
        noise = np.random.randn(*pose.shape) * noise_std
        return pose + noise
    
    @staticmethod
    def temporal_jitter(pose: np.ndarray, drop_prob: float = 0.1, dup_prob: float = 0.1) -> np.ndarray:
        """Randomly drop or duplicate frames."""
        T = pose.shape[0]
        indices = list(range(T))
        
        # Random drops
        if np.random.rand() < drop_prob and T > 5:
            n_drop = max(1, int(T * 0.1))
            drop_indices = np.random.choice(T, size=min(n_drop, T-3), replace=False)
            indices = [i for i in indices if i not in drop_indices]
        
        # Random duplications
        if np.random.rand() < dup_prob and T < 300:
            n_dup = max(1, int(T * 0.1))
            dup_indices = np.random.choice(T, size=n_dup, replace=True)
            indices.extend(dup_indices.tolist())
            indices.sort()
        
        return pose[indices]
    
    @staticmethod
    def mirror_pose(pose: np.ndarray) -> np.ndarray:
        """Mirror pose by swapping left and right joints."""
        pose = pose.copy()
        T, D = pose.shape
        pose_reshaped = pose.reshape(T, NUM_JOINTS, 2)
        
        # Swap x coordinates
        pose_reshaped[:, :, 0] = -pose_reshaped[:, :, 0]
        
        # Swap left-right joint pairs (simplified)
        swap_pairs = [
            (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
            (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)
        ]
        
        for left, right in swap_pairs:
            pose_reshaped[:, [left, right]] = pose_reshaped[:, [right, left]]
        
        # Swap hands (33-53 with 54-74)
        left_hand = pose_reshaped[:, 33:54].copy()
        right_hand = pose_reshaped[:, 54:75].copy()
        pose_reshaped[:, 33:54] = right_hand
        pose_reshaped[:, 54:75] = left_hand
        
        return pose_reshaped.reshape(T, D)


def compute_velocity_acceleration(pose: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute velocity (Δpose) and acceleration (Δ²pose).
    """
    velocity = np.zeros_like(pose)
    velocity[1:] = pose[1:] - pose[:-1]
    
    acceleration = np.zeros_like(pose)
    acceleration[1:] = velocity[1:] - velocity[:-1]
    
    return velocity, acceleration


# ---------------- DATASET ----------------
class SignDataset(Dataset):
    def __init__(self, manifest_csv: str, tokenizer: T5Tokenizer, 
                 max_len: int = MAX_TEXT_LEN, augment: bool = False):
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest not found: {manifest_csv}")
        self.df = pd.read_csv(manifest_csv)
        self.df = self.df[self.df["text"].notna()]
        self.df["text"] = self.df["text"].astype(str).str.strip()
        self.df = self.df[self.df["text"] != ""]
        self.df = self.df[self.df["path"].apply(lambda p: isinstance(p, str) and os.path.exists(p))]
        self.df = self.df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        npz = np.load(row["path"], allow_pickle=True)
        pose = npz["pose"] if "pose" in npz else npz[npz.files[0]]
        pose = np.nan_to_num(pose, nan=0.0, posinf=0.0, neginf=0.0)

        if pose.ndim == 3:
            T, J, C = pose.shape
            pose = pose.reshape(T, J * C)
        elif pose.ndim != 2:
            raise RuntimeError(f"Unexpected pose shape {pose.shape} in {row['path']}")

        # Data augmentation
        if self.augment:
            if np.random.rand() < SPATIAL_JITTER_PROB:
                pose = PoseAugmentation.spatial_jitter(pose)
            if np.random.rand() < TEMPORAL_JITTER_PROB:
                pose = PoseAugmentation.temporal_jitter(pose)
            if np.random.rand() < MIRROR_PROB:
                pose = PoseAugmentation.mirror_pose(pose)

        # Compute velocity and acceleration
        velocity, acceleration = compute_velocity_acceleration(pose)
        
        # Concatenate: [pose, velocity, acceleration]
        pose_augmented = np.concatenate([pose, velocity, acceleration], axis=-1)

        # Normalize
        mean = pose_augmented.mean(axis=0, keepdims=True)
        std = pose_augmented.std(axis=0, keepdims=True) + 1e-6
        pose_augmented = (pose_augmented - mean) / std
        pose_augmented = torch.tensor(pose_augmented, dtype=torch.float32)

        encoding = self.tokenizer(
            row["text"], truncation=True, max_length=self.max_len,
            padding=False, return_tensors=None
        )
        token_ids = torch.tensor(encoding["input_ids"], dtype=torch.long)
        return pose_augmented, token_ids, row["text"]


# ---------------- COLLATE ----------------
def collate_fn(batch):
    poses, token_ids_list, raw_texts = zip(*batch)
    pose_lens = [p.shape[0] for p in poses]

    max_T = max(p.shape[0] for p in poses)
    feat_dim = poses[0].shape[1]
    padded_poses = torch.zeros(len(poses), max_T, feat_dim, dtype=torch.float32)
    encoder_attention_mask = torch.zeros(len(poses), max_T, dtype=torch.long)
    for i, p in enumerate(poses):
        T = p.shape[0]
        padded_poses[i, :T, :] = p
        encoder_attention_mask[i, :T] = 1

    padded_tokens = pad_sequence(token_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id)
    labels = padded_tokens.clone()
    labels[labels == tokenizer.pad_token_id] = -100

    return padded_poses, torch.tensor(pose_lens, dtype=torch.long), padded_tokens, labels, list(raw_texts), encoder_attention_mask


# ---------------- SPATIOTEMPORAL ENCODER ----------------
class SpatioTemporalEncoder(nn.Module):
    """
    Fast encoder with joint-wise MLPs (no graph convolution):
    1. Spatial: Per-joint MLP encoding
    2. Temporal: Transformer across frames
    3. Adapter tokens for T5
    """
    
    def __init__(self, input_size: int, d_model: int = 512, 
                 joint_hidden: int = 128,
                 transformer_layers: int = 3, nhead: int = 8, 
                 dropout: float = 0.1, pose_adapter_len: int = 8):
        super().__init__()
        
        # Input: [pose, velocity, acceleration] = 3 * POSE_JOINTS
        self.num_joints = NUM_JOINTS
        self.d_model = d_model
        
        # Simple but fast: per-joint MLP
        self.joint_encoder = nn.Sequential(
            nn.Linear(6, joint_hidden),  # 6 = x,y for pose+vel+acc
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(joint_hidden, 64),
            nn.ReLU()
        )
        
        # Aggregate joints to frame level
        self.frame_proj = nn.Sequential(
            nn.Linear(self.num_joints * 64, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Temporal transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True, dropout=dropout,
            dim_feedforward=d_model * 4
        )
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        
        self.norm = nn.LayerNorm(d_model)
        
        # Pose adapter tokens
        self.pose_adapter_len = pose_adapter_len
        self.pose_adapter = nn.Parameter(torch.randn(pose_adapter_len, d_model) * 0.02)
    
    def forward(self, x: torch.Tensor, lengths: torch.Tensor, return_attn: bool = False):
        """
        Args:
            x: (B, T, input_size) - contains [pose, velocity, acceleration]
            lengths: (B,)
        Returns:
            features: (B, adapter_len + T, d_model)
            attention_mask: (B, adapter_len + T)
        """
        B, T, _ = x.shape
        device = x.device
        
        # Reshape: (B, T, NUM_JOINTS, 6)
        x = x.reshape(B, T, self.num_joints, 6)
        
        # Process all joints in parallel: (B*T*NUM_JOINTS, 6) -> (B*T*NUM_JOINTS, 64)
        x_flat = x.reshape(B * T * self.num_joints, 6)
        joint_features = self.joint_encoder(x_flat)
        
        # Reshape: (B, T, NUM_JOINTS*64)
        joint_features = joint_features.reshape(B, T, self.num_joints * 64)
        
        # Project to frame-level: (B, T, d_model)
        frame_features = self.frame_proj(joint_features)
        
        # Temporal transformer
        src_key_padding_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
        for i, l in enumerate(lengths):
            if l < T:
                src_key_padding_mask[i, l:] = True
        
        temporal_out = self.temporal_transformer(frame_features, src_key_padding_mask=src_key_padding_mask)
        temporal_out = self.norm(temporal_out)
        
        # Add adapter tokens
        adapter_tokens = self.pose_adapter.unsqueeze(0).expand(B, -1, -1)
        out = torch.cat([adapter_tokens, temporal_out], dim=1)
        
        att_mask = torch.cat([
            torch.ones(B, self.pose_adapter_len, device=device, dtype=torch.long),
            (~src_key_padding_mask).long()
        ], dim=1)
        
        if return_attn:
            return out, att_mask, []
        return out, att_mask


# ---------------- T5 ADAPTER LAYERS ----------------
class T5Adapter(nn.Module):
    """Lightweight adapter for T5 layers."""
    
    def __init__(self, d_model: int, bottleneck_dim: int = 64):
        super().__init__()
        self.down_proj = nn.Linear(d_model, bottleneck_dim)
        self.up_proj = nn.Linear(bottleneck_dim, d_model)
        self.activation = nn.ReLU()
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.down_proj(x)
        x = self.activation(x)
        x = self.up_proj(x)
        return x + residual


class T5BlockWithAdapter(nn.Module):
    """Wrapper for T5 block with adapter."""
    
    def __init__(self, original_block, d_model: int, bottleneck_dim: int = 64):
        super().__init__()
        self.original_block = original_block
        self.adapter = T5Adapter(d_model, bottleneck_dim)
    
    def forward(self, *args, **kwargs):
        output = self.original_block(*args, **kwargs)
        if isinstance(output, tuple):
            hidden_states = output[0]
            hidden_states = self.adapter(hidden_states)
            return (hidden_states,) + output[1:]
        return self.adapter(output)


def inject_adapters_into_t5(t5_model: T5ForConditionalGeneration, bottleneck_dim: int = 64):
    """Inject adapter layers into T5 encoder and decoder blocks."""
    d_model = t5_model.config.d_model
    
    # Wrap encoder blocks
    for i, block in enumerate(t5_model.encoder.block):
        t5_model.encoder.block[i] = T5BlockWithAdapter(block, d_model, bottleneck_dim)
    
    # Wrap decoder blocks
    for i, block in enumerate(t5_model.decoder.block):
        t5_model.decoder.block[i] = T5BlockWithAdapter(block, d_model, bottleneck_dim)


# ---------------- MODEL ----------------
class Sign2TextT5Adapter(nn.Module):
    def __init__(self, input_size: int, t5_model_name: str = "t5-small", pose_adapter_len: int = 8):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_model_name)
        d_model = self.t5.config.d_model
        
        # Inject adapters
        inject_adapters_into_t5(self.t5, bottleneck_dim=64)
        
        self.encoder = SpatioTemporalEncoder(
            input_size=input_size, 
            d_model=d_model,
            joint_hidden=128,
            transformer_layers=3, 
            nhead=8, 
            dropout=0.1,
            pose_adapter_len=pose_adapter_len
        )
        
        self.blank_id = self.t5.config.vocab_size
        self.ctc_head = nn.Linear(d_model, self.t5.config.vocab_size + 1)
        
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)

    def forward(self, poses: torch.Tensor, pose_lens: torch.Tensor,
                labels: Optional[torch.Tensor] = None, lambda_ctc: float = 0.05, 
                return_attn: bool = False):
        if return_attn:
            pose_features, att_mask, attn_weights = self.encoder(poses, pose_lens, return_attn=True)
        else:
            pose_features, att_mask = self.encoder(poses, pose_lens)

        # T5 Loss
        loss_t5, logits = None, None
        if labels is not None:
            labels_proc = labels.clone()
            labels_proc[labels_proc == self.t5.config.pad_token_id] = -100
            decoder_input_ids = self.t5._shift_right(labels_proc)
            
            outputs = self.t5(
                inputs_embeds=pose_features,
                attention_mask=att_mask,
                decoder_input_ids=decoder_input_ids,
                labels=labels_proc
            )
            loss_t5 = outputs.loss
            logits = outputs.logits
        else:
            outputs = self.t5(inputs_embeds=pose_features, attention_mask=att_mask)
            logits = outputs.logits

        # CTC Loss
        ctc_loss = 0.0
        if labels is not None:
            ctc_logits = self.ctc_head(pose_features)
            ctc_logits = ctc_logits.transpose(0, 1)
            input_lengths = torch.full((poses.size(0),), ctc_logits.size(0),
                                      dtype=torch.long, device=poses.device)
            target_lengths = (labels != -100).sum(dim=1).cpu()
            targets = labels.clone()
            targets = targets[targets != -100]

            with torch.cuda.amp.autocast(enabled=False):
                ctc_loss = F.ctc_loss(
                    ctc_logits.float(), targets,
                    input_lengths=input_lengths,
                    target_lengths=target_lengths,
                    blank=self.blank_id,
                    reduction="mean",
                    zero_infinity=True
                )

        total_loss = None
        if loss_t5 is not None:
            total_loss = loss_t5 + lambda_ctc * ctc_loss

        if return_attn:
            return total_loss, logits, loss_t5, ctc_loss, pose_features, attn_weights
        return total_loss, logits, loss_t5, ctc_loss

    def generate_from_poses(self, poses: torch.Tensor, pose_lens: torch.Tensor,
                           max_len: int = 128, num_beams: int = 4):
        self.eval()
        with torch.no_grad():
            pose_features, att_mask = self.encoder(poses, pose_lens)
            generated_ids = self.t5.generate(
                inputs_embeds=pose_features,
                attention_mask=att_mask,
                max_length=max_len,
                num_beams=num_beams,
                early_stopping=True,
                length_penalty=1.0,
                no_repeat_ngram_size=2
            )
            return generated_ids


# ---------------- TRAINING ----------------
def train_with_val(train_csv: str, val_csv: str):
    global tokenizer
    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})

    train_ds = SignDataset(train_csv, tokenizer, max_len=MAX_TEXT_LEN, augment=USE_AUGMENTATION)
    val_ds = SignDataset(val_csv, tokenizer, max_len=MAX_TEXT_LEN, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                             collate_fn=collate_fn, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                           collate_fn=collate_fn, num_workers=max(1, NUM_WORKERS//2), pin_memory=True)

    fixed_val_samples = [val_ds[i] for i in range(min(10, len(val_ds)))]
    fixed_val_loader = DataLoader(fixed_val_samples, batch_size=1, shuffle=False, collate_fn=collate_fn)

    # Input size = pose + velocity + acceleration = 3 * POSE_JOINTS
    model = Sign2TextT5Adapter(POSE_JOINTS * 3, t5_model_name="t5-small").to(DEVICE)

    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": ENCODER_LR, "weight_decay": WEIGHT_DECAY},
        {"params": model.t5.parameters(), "lr": DECODER_LR, "weight_decay": WEIGHT_DECAY},
    ])

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[ENCODER_LR, DECODER_LR],
        steps_per_epoch=max(1, len(train_loader)),
        epochs=EPOCHS,
        pct_start=0.1,
        anneal_strategy="cos",
        div_factor=25,
        final_div_factor=1000
    )

    scaler = torch.amp.GradScaler()

    # Resume checkpoint
    def get_latest_checkpoint(ckpt_dir):
        ckpts = [f for f in os.listdir(ckpt_dir) if f.startswith("checkpoint_epoch_") and f.endswith(".pth.tar")]
        if not ckpts:
            return None
        ckpts_with_epoch = []
        for f in ckpts:
            m = re.search(r"checkpoint_epoch_(\d+)\.pth\.tar", f)
            if m:
                ckpts_with_epoch.append((int(m.group(1)), f))
        if not ckpts_with_epoch:
            return None
        latest_epoch, latest_file = max(ckpts_with_epoch, key=lambda x: x[0])
        return os.path.join(ckpt_dir, latest_file), latest_epoch

    result = get_latest_checkpoint(CHECKPOINT_DIR)
    if result:
        latest_ckpt, latest_epoch = result
        print(f"Resuming training from checkpoint: {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        if ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
    else:
        start_epoch = 1
        print("Training from scratch with fast joint-wise encoder.")

    training_log_csv = os.path.join(LOG_DIR, "training_log.csv")
    if not os.path.exists(training_log_csv):
        with open(training_log_csv, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,loss_t5,loss_ctc,lr_enc,lr_dec\n")

    # Training loop
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        epoch_loss, epoch_t5_loss, epoch_ctc_loss, epoch_steps = 0.0, 0.0, 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        # Lambda CTC ramp-up (faster)
        lambda_ctc = min(0.05 + 0.003 * epoch, 0.15)
        
        # Freeze decoder for initial epochs
        if epoch <= FREEZE_DECODER_EPOCHS:
            for block in model.t5.encoder.block:
                if isinstance(block, T5BlockWithAdapter):
                    for param in block.original_block.parameters():
                        param.requires_grad = False
                    for param in block.adapter.parameters():
                        param.requires_grad = True
                else:
                    for param in block.parameters():
                        param.requires_grad = False
            
            for block in model.t5.decoder.block:
                if isinstance(block, T5BlockWithAdapter):
                    for param in block.original_block.parameters():
                        param.requires_grad = False
                    for param in block.adapter.parameters():
                        param.requires_grad = True
                else:
                    for param in block.parameters():
                        param.requires_grad = False
            
            for param in model.t5.shared.parameters():
                param.requires_grad = False
            if hasattr(model.t5, 'lm_head'):
                for param in model.t5.lm_head.parameters():
                    param.requires_grad = False
        else:
            for p in model.t5.parameters():
                p.requires_grad = True

        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{EPOCHS}")
        for batch_idx, (poses, pose_lens, input_ids, labels, raw_texts, _) in progress_bar:
            poses, pose_lens, labels = poses.to(DEVICE), pose_lens.to(DEVICE), labels.to(DEVICE)

            if labels.eq(-100).all():
                continue

            with torch.amp.autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu"):
                loss, logits, loss_t5, loss_ctc = model(
                    poses, pose_lens, labels=labels, lambda_ctc=lambda_ctc
                )

            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                continue

            scaler.scale(loss / ACCUM_STEPS).backward()

            epoch_loss += loss.item()
            epoch_t5_loss += loss_t5.item() if loss_t5 is not None else 0.0
            epoch_ctc_loss += loss_ctc.item() if isinstance(loss_ctc, torch.Tensor) else float(loss_ctc)
            epoch_steps += 1

            if (batch_idx + 1) % ACCUM_STEPS == 0 or (batch_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                for group in optimizer.param_groups:
                    torch.nn.utils.clip_grad_norm_(group["params"], CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                try:
                    scheduler.step()
                except Exception:
                    pass

            avg_loss = epoch_loss / max(1, epoch_steps)
            progress_bar.set_postfix({"Loss": f"{avg_loss:.4f}", "T5": f"{epoch_t5_loss/max(1,epoch_steps):.3f}", 
                                     "CTC": f"{epoch_ctc_loss/max(1,epoch_steps):.3f}"})

        avg_train_loss = epoch_loss / max(1, epoch_steps)
        avg_t5_loss = epoch_t5_loss / max(1, epoch_steps)
        avg_ctc_loss = epoch_ctc_loss / max(1, epoch_steps)
        print(f"\nEpoch {epoch}, Train Loss: {avg_train_loss:.6f} (T5 {avg_t5_loss:.4f}, CTC {avg_ctc_loss:.4f})")

        # Validation
        model.eval()
        val_loss_total, val_t5_total, val_ctc_total, val_steps = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            visualized = False
            for poses, pose_lens, input_ids, labels, raw_texts, _ in val_loader:
                poses, pose_lens, labels = poses.to(DEVICE), pose_lens.to(DEVICE), labels.to(DEVICE)
                if labels.eq(-100).all():
                    continue
                with torch.amp.autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu"):
                    if not visualized and epoch % 5 == 0:
                        loss, logits, loss_t5, loss_ctc, enc_feats, attn_weights = model(
                            poses, pose_lens, labels=labels, lambda_ctc=lambda_ctc, return_attn=True
                        )
                        
                        # Visualizations
                        try:
                            enc_feat_np = enc_feats[0].detach().cpu().numpy()
                            plt.figure(figsize=(12, 5))
                            sns.heatmap(enc_feat_np.T, cmap="viridis", cbar=True)
                            plt.title(f"Encoder Features (epoch {epoch})")
                            plt.xlabel("Time tokens (with adapters)")
                            plt.ylabel("Feature dimension")
                            plt.tight_layout()
                            plt.savefig(os.path.join(VIS_DIR, f"encoder_features_epoch{epoch}.png"), dpi=150)
                            plt.close()

                            # PCA projection
                            if enc_feat_np.shape[0] > 2:
                                pca = PCA(n_components=2)
                                pca_proj = pca.fit_transform(enc_feat_np)
                                plt.figure(figsize=(8, 6))
                                scatter = plt.scatter(pca_proj[:, 0], pca_proj[:, 1], 
                                                    c=range(len(pca_proj)), cmap="plasma", s=50, alpha=0.7)
                                plt.colorbar(scatter, label="Token index")
                                plt.title(f"Encoder Features PCA (epoch {epoch})")
                                plt.xlabel(f"PC1")
                                plt.ylabel(f"PC2")
                                plt.grid(alpha=0.3)
                                plt.tight_layout()
                                plt.savefig(os.path.join(VIS_DIR, f"encoder_pca_epoch{epoch}.png"), dpi=150)
                                plt.close()

                            # Feature statistics
                            feat_mean = enc_feat_np.mean(axis=1)
                            feat_std = enc_feat_np.std(axis=1)
                            plt.figure(figsize=(10, 4))
                            plt.subplot(1, 2, 1)
                            plt.plot(feat_mean, label='Mean', linewidth=2)
                            plt.xlabel('Token index')
                            plt.ylabel('Mean feature value')
                            plt.title(f'Feature Statistics (epoch {epoch})')
                            plt.grid(alpha=0.3)
                            plt.legend()
                            plt.subplot(1, 2, 2)
                            plt.plot(feat_std, label='Std', color='orange', linewidth=2)
                            plt.xlabel('Token index')
                            plt.ylabel('Feature std')
                            plt.grid(alpha=0.3)
                            plt.legend()
                            plt.tight_layout()
                            plt.savefig(os.path.join(VIS_DIR, f"feature_stats_epoch{epoch}.png"), dpi=150)
                            plt.close()
                            
                        except Exception as e:
                            print(f"Visualization error: {e}")
                        
                        visualized = True
                    else:
                        loss, logits, loss_t5, loss_ctc = model(
                            poses, pose_lens, labels=labels, lambda_ctc=lambda_ctc
                        )
                
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    continue
                val_loss_total += loss.item()
                val_t5_total += loss_t5.item() if loss_t5 is not None else 0.0
                val_ctc_total += loss_ctc.item() if isinstance(loss_ctc, torch.Tensor) else float(loss_ctc)
                val_steps += 1

        avg_val_loss = val_loss_total / max(1, val_steps)
        avg_val_t5 = val_t5_total / max(1, val_steps)
        avg_val_ctc = val_ctc_total / max(1, val_steps)
        print(f"Epoch {epoch}, Val Loss: {avg_val_loss:.6f} (T5 {avg_val_t5:.4f}, CTC {avg_val_ctc:.4f})")

        # Log training metrics
        try:
            lr_list = scheduler.get_last_lr()
        except Exception:
            lr_list = [g["lr"] for g in optimizer.param_groups]
        lr_enc = lr_list[0] if len(lr_list) > 0 else optimizer.param_groups[0]["lr"]
        lr_dec = lr_list[1] if len(lr_list) > 1 else optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else lr_enc

        with open(training_log_csv, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{avg_train_loss:.6f},{avg_val_loss:.6f},{avg_t5_loss:.6f},{avg_ctc_loss:.6f},{lr_enc:.8f},{lr_dec:.8f}\n")

        # Fixed validation predictions
        pred_out_path = os.path.join(LOG_DIR, "predictions", f"val_predictions_epoch_{epoch}.txt")
        with open(pred_out_path, "w", encoding="utf-8") as pf:
            pf.write(f"Epoch {epoch} - Fast Encoder Predictions\n")
            pf.write(f"λ_ctc={lambda_ctc:.4f}, Augmentation={'ON' if USE_AUGMENTATION else 'OFF'}\n\n")
            for poses, pose_lens, input_ids, labels, raw_texts, _ in fixed_val_loader:
                poses, pose_lens = poses.to(DEVICE), pose_lens.to(DEVICE)
                gen_ids = model.generate_from_poses(poses, pose_lens, max_len=MAX_TEXT_LEN, num_beams=4)
                preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for gt, pred in zip(raw_texts, preds):
                    pf.write("GT:   " + gt + "\n")
                    pf.write("Pred: " + pred + "\n")
                    pf.write("-" * 80 + "\n")
        print(f"Saved predictions to {pred_out_path}")

        # Checkpointing
        save_dict = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "scheduler_state": getattr(scheduler, "state_dict", lambda: None)(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_t5_loss": avg_val_t5,
            "val_ctc_loss": avg_val_ctc,
            "lambda_ctc": lambda_ctc
        }
        if epoch % CHECKPOINT_EVERY == 0 or epoch == EPOCHS:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pth.tar")
            torch.save(save_dict, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    # Final save
    final_path = os.path.join(CHECKPOINT_DIR, "sign2text_spatiotemporal_final.pth.tar")
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "scheduler_state": getattr(scheduler, "state_dict", lambda: None)(),
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss,
        "val_t5_loss": avg_val_t5,
        "val_ctc_loss": avg_val_ctc
    }, final_path)
    print(f"\n{'='*80}")
    print(f"Training complete! Final model saved: {final_path}")
    print(f"{'='*80}")


if __name__ == "__main__":
    print("="*80)
    print("SpatioTemporal Sign-to-Text Training (Fast Version)")
    print("="*80)
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE} (effective: {EFFECTIVE_BATCH})")
    print(f"Epochs: {EPOCHS}")
    print(f"Augmentation: {'ENABLED' if USE_AUGMENTATION else 'DISABLED'}")
    print(f"  - Spatial jitter prob: {SPATIAL_JITTER_PROB}")
    print(f"  - Temporal jitter prob: {TEMPORAL_JITTER_PROB}")
    print(f"  - Mirror prob: {MIRROR_PROB}")
    print(f"Encoder: Fast joint-wise MLP + Transformer temporal")
    print(f"  - Fully vectorized, no graph convolution loops")
    print(f"  - Velocity + acceleration features")
    print(f"Decoder: T5-small with adapters")
    print(f"Loss: Hybrid (seq2seq + λ_ctc * CTC)")
    print("="*80 + "\n")
    
    train_with_val(TRAIN_MANIFEST, VAL_MANIFEST)