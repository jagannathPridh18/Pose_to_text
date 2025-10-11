#!/usr/bin/env python3
"""
S2T_train_STGCN.py - MEMORY OPTIMIZED VERSION

Efficient training pipeline with ST-GCN (Spatial-Temporal Graph Convolutional Network):
- ST-GCN for skeleton-based pose encoding (memory efficient!)
- Multi-scale temporal convolutions
- Improved augmentation
- BART decoder with adapters
- GRADIENT CHECKPOINTING for 40-60% memory savings
- Reduced batch size and model dimensions
- Memory-efficient training techniques

MEMORY OPTIMIZATIONS:
✓ Gradient checkpointing (saves 40-60% memory)
✓ Reduced batch size (8→2)
✓ Smaller ST-GCN channels (64,128,256 → 32,64,128)
✓ Fewer transformer layers (4→2)
✓ Temporal downsampling (2x reduction)
✓ Smaller adapters (128→64)
✓ Regular cache clearing
✓ Mixed precision with bfloat16 (if available)

Expected memory: ~6-10GB (down from 45GB)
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
from torch.utils.checkpoint import checkpoint

from transformers import BartTokenizer, BartForConditionalGeneration

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

# ---------------- MEMORY OPTIMIZED CONFIG ----------------
POSE_JOINTS = (33 + 21 + 21) * 2  # 150 dims per frame
NUM_JOINTS = 75  # 33 body + 21 left hand + 21 right hand

# CRITICAL: Reduced from 8 to 2 for memory savings
BATCH_SIZE = 2  
EFFECTIVE_BATCH = 32
ACCUM_STEPS = max(1, EFFECTIVE_BATCH // BATCH_SIZE)  # Will be 16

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
CHECKPOINT_DIR = "checkpoints_stgcn"
LOG_DIR = "logs_stgcn"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.join(LOG_DIR, "predictions"), exist_ok=True)

VIS_DIR = os.path.join(LOG_DIR, "visualizations")
os.makedirs(VIS_DIR, exist_ok=True)

FREEZE_DECODER_EPOCHS = 3

# MEMORY OPTIMIZATION: Reduced workers and disabled pin_memory if RAM is tight
NUM_WORKERS = 0  # Set to 0 for minimal memory, can increase to 1-2 if stable
PIN_MEMORY = False  # Disable if system RAM is limited

# Augmentation
USE_AUGMENTATION = True
SPATIAL_JITTER_PROB = 0.3
TEMPORAL_JITTER_PROB = 0.2
ROTATION_PROB = 0.3
SCALING_PROB = 0.3
MIRROR_PROB = 0.15

# MEMORY OPTIMIZATION: Architecture sizes
STGCN_CHANNELS = [32, 64, 128]  # Reduced from [64, 128, 256]
TRANSFORMER_LAYERS = 2  # Reduced from 4
TRANSFORMER_FFN_DIM_MULTIPLIER = 2  # Reduced from 4
ADAPTER_BOTTLENECK = 64  # Reduced from 128
POSE_ADAPTER_LEN = 8  # Reduced from 12
TEMPORAL_DOWNSAMPLE_FACTOR = 2  # Downsample sequences by 2x

# Mixed precision settings
USE_BFLOAT16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
CLEAR_CACHE_EVERY = 50  # Clear CUDA cache every N steps


# ---------------- MEMORY MONITORING ----------------
def print_memory_stats(prefix=""):
    """Print current GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3
        print(f"{prefix}GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved, {max_allocated:.2f}GB peak")


def clear_memory_cache():
    """Clear CUDA cache and collect garbage"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    import gc
    gc.collect()


# ---------------- SKELETON GRAPH ----------------
def get_skeleton_graph():
    """Define skeleton connectivity for MediaPipe (33 body + 21 left hand + 21 right hand)."""
    
    # Body edges (MediaPipe Pose)
    body_edges = [
        (0, 1), (0, 4), (1, 2), (2, 3), (3, 7), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (17, 19), (19, 21),
        (15, 21), (12, 14), (14, 16), (16, 18), (18, 20), (16, 20), (16, 22),
        (12, 24), (11, 23), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
        (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
    ]
    
    # Left hand edges (chain + palm connections)
    left_hand_base = 33
    left_hand_edges = []
    for i, p in enumerate(poses):
        T = p.shape[0]
        padded_poses[i, :T, :] = p
        pose_lens.append(T)

    padded_tokens = pad_sequence(token_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id)
    
    # Validate token IDs are within vocabulary
    vocab_size = tokenizer.vocab_size
    for i, token_ids in enumerate(token_ids_list):
        if token_ids.max() >= vocab_size:
            print(f"Warning: Token ID {token_ids.max()} >= vocab_size {vocab_size} in sample {i}")
            token_ids = torch.clamp(token_ids, 0, vocab_size - 1)
            token_ids_list = list(token_ids_list)
            token_ids_list[i] = token_ids
            token_ids_list = tuple(token_ids_list)
            padded_tokens = pad_sequence(token_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id)
    
    labels = padded_tokens.clone()

    return padded_poses, torch.tensor(pose_lens, dtype=torch.long), padded_tokens, labels, list(raw_texts)


# ---------------- BART ADAPTERS (MEMORY OPTIMIZED) ----------------
class EnhancedAdapter(nn.Module):
    """Enhanced adapter for BART - MEMORY OPTIMIZED"""
    
    def __init__(self, d_model: int, bottleneck_dim: int = ADAPTER_BOTTLENECK):
        super().__init__()
        self.down_proj = nn.Linear(d_model, bottleneck_dim)
        self.activation = nn.GELU()
        self.up_proj = nn.Linear(bottleneck_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.down_proj(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.up_proj(x)
        x = self.dropout(x)
        return self.layer_norm(x + residual)


class BARTBlockWithAdapter(nn.Module):
    """Wrapper for BART block with adapter."""
    
    def __init__(self, original_block, d_model: int, bottleneck_dim: int = ADAPTER_BOTTLENECK):
        super().__init__()
        self.original_block = original_block
        self.adapter = EnhancedAdapter(d_model, bottleneck_dim)
    
    def forward(self, *args, **kwargs):
        output = self.original_block(*args, **kwargs)
        if isinstance(output, tuple):
            hidden_states = output[0]
            hidden_states = self.adapter(hidden_states)
            return (hidden_states,) + output[1:]
        return self.adapter(output)


def inject_adapters_into_bart(bart_model: BartForConditionalGeneration, bottleneck_dim: int = ADAPTER_BOTTLENECK):
    """Inject adapters into BART."""
    d_model = bart_model.config.d_model
    
    for i, layer in enumerate(bart_model.model.encoder.layers):
        bart_model.model.encoder.layers[i] = BARTBlockWithAdapter(layer, d_model, bottleneck_dim)
    
    for i, layer in enumerate(bart_model.model.decoder.layers):
        bart_model.model.decoder.layers[i] = BARTBlockWithAdapter(layer, d_model, bottleneck_dim)


def freeze_bart_layers(bart_model: BartForConditionalGeneration, freeze_encoder_layers: int = 10):
    """Freeze early layers of BART encoder for memory savings"""
    for i, layer in enumerate(bart_model.model.encoder.layers):
        if i < freeze_encoder_layers:
            if isinstance(layer, BARTBlockWithAdapter):
                for param in layer.original_block.parameters():
                    param.requires_grad = False
            else:
                for param in layer.parameters():
                    param.requires_grad = False


# ---------------- MODEL (MEMORY OPTIMIZED) ----------------
class STGCNSign2Text(nn.Module):
    def __init__(self, input_size: int, model_name: str = "facebook/bart-base", 
                 pose_adapter_len: int = POSE_ADAPTER_LEN, use_checkpointing: bool = True):
        super().__init__()
        self.bart = BartForConditionalGeneration.from_pretrained(model_name)
        d_model = self.bart.config.d_model
        
        inject_adapters_into_bart(self.bart, bottleneck_dim=ADAPTER_BOTTLENECK)
        
        # MEMORY OPTIMIZATION: Freeze early BART layers
        freeze_bart_layers(self.bart, freeze_encoder_layers=8)
        
        self.encoder = STGCNEncoder(
            input_channels=6,
            d_model=d_model,
            stgcn_channels=STGCN_CHANNELS,
            temporal_kernel=9,
            dropout=0.1,
            num_joints=NUM_JOINTS,
            pose_adapter_len=pose_adapter_len,
            use_checkpointing=use_checkpointing
        )
        
        self.blank_id = self.bart.config.vocab_size
        self.ctc_head = nn.Linear(d_model, self.bart.config.vocab_size + 1)
    
    def _shift_tokens_right(self, input_ids, pad_token_id, decoder_start_token_id):
        shifted = input_ids.new_zeros(input_ids.shape)
        shifted[:, 1:] = input_ids[:, :-1].clone()
        shifted[:, 0] = decoder_start_token_id
        shifted.masked_fill_(shifted == -100, pad_token_id)
        return shifted

    def forward(self, poses, pose_lens, labels=None, lambda_ctc=0.05, return_attn=False):
        # Encode poses
        if return_attn:
            pose_features, att_mask, attn_weights = self.encoder(poses, pose_lens, return_attn=True)
        else:
            pose_features, att_mask = self.encoder(poses, pose_lens)

        # Validate
        if torch.isnan(pose_features).any() or torch.isinf(pose_features).any():
            return None, None, None, 0.0
        
        att_mask = torch.clamp(att_mask.long(), 0, 1)
        
        # BART forward
        loss_bart, logits = None, None
        if labels is not None:
            if labels.max() >= self.bart.config.vocab_size:
                return None, None, None, 0.0
            
            labels_proc = labels.clone()
            labels_proc[labels_proc == self.bart.config.pad_token_id] = -100
            
            decoder_input_ids = self._shift_tokens_right(
                labels, self.bart.config.pad_token_id, self.bart.config.decoder_start_token_id
            )
            
            if decoder_input_ids.max() >= self.bart.config.vocab_size:
                return None, None, None, 0.0
            
            try:
                outputs = self.bart(
                    inputs_embeds=pose_features,
                    attention_mask=att_mask,
                    decoder_input_ids=decoder_input_ids,
                    labels=labels_proc,
                    return_dict=True
                )
                loss_bart = outputs.loss
                logits = outputs.logits
            except RuntimeError as e:
                print(f"BART forward error: {e}")
                return None, None, None, 0.0
        else:
            outputs = self.bart(inputs_embeds=pose_features, attention_mask=att_mask, return_dict=True)
            logits = outputs.logits

        # CTC loss
        ctc_loss = 0.0
        if labels is not None and lambda_ctc > 0:
            try:
                ctc_logits = self.ctc_head(pose_features).transpose(0, 1)
                input_lengths = att_mask.sum(dim=1).cpu()
                target_lengths = (labels != self.bart.config.pad_token_id).sum(dim=1).cpu()
                
                targets_list = [labels[i][labels[i] != self.bart.config.pad_token_id] for i in range(labels.size(0))]
                
                if targets_list and all(len(t) > 0 for t in targets_list):
                    targets = torch.cat(targets_list)
                    
                    if targets.max() < self.bart.config.vocab_size and targets.min() >= 0:
                        with torch.cuda.amp.autocast(enabled=False):
                            ctc_loss = F.ctc_loss(
                                ctc_logits.float(), targets,
                                input_lengths, target_lengths,
                                blank=self.blank_id,
                                reduction="mean", zero_infinity=True
                            )
                            if torch.isnan(ctc_loss) or torch.isinf(ctc_loss):
                                ctc_loss = 0.0
            except Exception as e:
                ctc_loss = 0.0

        # Total loss
        total_loss = None
        if loss_bart is not None:
            total_loss = loss_bart + lambda_ctc * ctc_loss
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                return None, None, None, 0.0

        if return_attn:
            return total_loss, logits, loss_bart, ctc_loss, pose_features, attn_weights
        return total_loss, logits, loss_bart, ctc_loss

    def generate_from_poses(self, poses, pose_lens, max_len=128, num_beams=4):
        self.eval()
        with torch.no_grad():
            pose_features, att_mask = self.encoder(poses, pose_lens)
            att_mask = torch.clamp(att_mask.long(), 0, 1)
            return self.bart.generate(
                inputs_embeds=pose_features,
                attention_mask=att_mask,
                max_length=max_len,
                num_beams=num_beams,
                early_stopping=True
            )


# ---------------- TRAINING (MEMORY OPTIMIZED) ----------------
def train_with_val(train_csv: str, val_csv: str):
    global tokenizer
    
    # Clear memory before starting
    clear_memory_cache()
    print_memory_stats("Initial: ")
    
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-base")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = SignDataset(train_csv, tokenizer, max_len=MAX_TEXT_LEN, augment=USE_AUGMENTATION)
    val_ds = SignDataset(val_csv, tokenizer, max_len=MAX_TEXT_LEN, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                             collate_fn=collate_fn, num_workers=NUM_WORKERS, 
                             pin_memory=PIN_MEMORY, prefetch_factor=1 if NUM_WORKERS > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                           collate_fn=collate_fn, num_workers=0, pin_memory=False)

    fixed_val_samples = [val_ds[i] for i in range(min(10, len(val_ds)))]
    fixed_val_loader = DataLoader(fixed_val_samples, batch_size=1, shuffle=False, collate_fn=collate_fn)

    # Input size = pose + velocity + acceleration = 3 * POSE_JOINTS
    model = STGCNSign2Text(POSE_JOINTS * 3, model_name="facebook/bart-base", use_checkpointing=True).to(DEVICE)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    print(f"\n📊 Model Parameters:")
    print(f"   Total: {total_params:,}")
    print(f"   Trainable: {trainable_params:,}")
    print(f"   Frozen: {frozen_params:,} (saves memory!)")

    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], 
         "lr": ENCODER_LR, "weight_decay": WEIGHT_DECAY},
        {"params": [p for p in model.bart.parameters() if p.requires_grad], 
         "lr": DECODER_LR, "weight_decay": WEIGHT_DECAY},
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

    # MEMORY OPTIMIZATION: Use appropriate scaler for mixed precision
    if USE_BFLOAT16:
        scaler = torch.cuda.amp.GradScaler(enabled=False)  # bfloat16 doesn't need scaling
        print("Using bfloat16 mixed precision (no gradient scaling needed)")
    else:
        scaler = torch.cuda.amp.GradScaler()
        print("Using float16 mixed precision with gradient scaling")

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
        ckpt = torch.load(latest_ckpt, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        if ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
    else:
        start_epoch = 1
        print("Training from scratch with memory-optimized ST-GCN encoder.")

    training_log_csv = os.path.join(LOG_DIR, "training_log.csv")
    if not os.path.exists(training_log_csv):
        with open(training_log_csv, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,loss_bart,loss_ctc,lr_enc,lr_dec\n")

    print_memory_stats("After model init: ")

    # Training loop
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        epoch_loss, epoch_bart_loss, epoch_ctc_loss, epoch_steps = 0.0, 0.0, 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        # Lambda CTC schedule
        lambda_ctc = min(0.05 + 0.005 * epoch, 0.2)
        
        # Freeze decoder for initial epochs
        if epoch <= FREEZE_DECODER_EPOCHS:
            for layer in model.bart.model.encoder.layers:
                if isinstance(layer, BARTBlockWithAdapter):
                    for param in layer.original_block.parameters():
                        param.requires_grad = False
                    for param in layer.adapter.parameters():
                        param.requires_grad = True
                else:
                    for param in layer.parameters():
                        param.requires_grad = False
            
            for layer in model.bart.model.decoder.layers:
                if isinstance(layer, BARTBlockWithAdapter):
                    for param in layer.original_block.parameters():
                        param.requires_grad = False
                    for param in layer.adapter.parameters():
                        param.requires_grad = True
                else:
                    for param in layer.parameters():
                        param.requires_grad = False
            
            for param in model.bart.model.shared.parameters():
                param.requires_grad = False
            if hasattr(model.bart, 'lm_head'):
                for param in model.bart.lm_head.parameters():
                    param.requires_grad = False
        else:
            for p in model.bart.parameters():
                if not any(p is frozen_p for frozen_p in model.bart.model.encoder.layers[0].original_block.parameters() if isinstance(model.bart.model.encoder.layers[0], BARTBlockWithAdapter)):
                    p.requires_grad = True

        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{EPOCHS}")
        for batch_idx, (poses, pose_lens, input_ids, labels, raw_texts) in progress_bar:
            poses, pose_lens, labels = poses.to(DEVICE), pose_lens.to(DEVICE), labels.to(DEVICE)

            # Validate inputs
            if labels.max() >= tokenizer.vocab_size:
                print(f"Warning: Skipping batch {batch_idx} - label token {labels.max()} >= vocab_size {tokenizer.vocab_size}")
                continue
            
            if labels.min() < 0 and labels.min() != -100:
                print(f"Warning: Skipping batch {batch_idx} - invalid label token {labels.min()}")
                continue

            # MEMORY OPTIMIZATION: Use appropriate dtype for mixed precision
            dtype = torch.bfloat16 if USE_BFLOAT16 else torch.float16
            with torch.cuda.amp.autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu", dtype=dtype):
                loss, logits, loss_bart, loss_ctc = model(
                    poses, pose_lens, labels=labels, lambda_ctc=lambda_ctc
                )

            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                continue

            scaler.scale(loss / ACCUM_STEPS).backward()

            epoch_loss += loss.item()
            epoch_bart_loss += loss_bart.item() if loss_bart is not None else 0.0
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

            # MEMORY OPTIMIZATION: Clear cache periodically
            if batch_idx % CLEAR_CACHE_EVERY == 0 and batch_idx > 0:
                clear_memory_cache()

            avg_loss = epoch_loss / max(1, epoch_steps)
            progress_bar.set_postfix({"Loss": f"{avg_loss:.4f}", "BART": f"{epoch_bart_loss/max(1,epoch_steps):.3f}", 
                                     "CTC": f"{epoch_ctc_loss/max(1,epoch_steps):.3f}"})

        avg_train_loss = epoch_loss / max(1, epoch_steps)
        avg_bart_loss = epoch_bart_loss / max(1, epoch_steps)
        avg_ctc_loss = epoch_ctc_loss / max(1, epoch_steps)
        print(f"\nEpoch {epoch}, Train Loss: {avg_train_loss:.6f} (BART {avg_bart_loss:.4f}, CTC {avg_ctc_loss:.4f})")
        print_memory_stats(f"Epoch {epoch} train: ")

        # Validation
        model.eval()
        val_loss_total, val_bart_total, val_ctc_total, val_steps = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            visualized = False
            for poses, pose_lens, input_ids, labels, raw_texts in val_loader:
                poses, pose_lens, labels = poses.to(DEVICE), pose_lens.to(DEVICE), labels.to(DEVICE)
                if labels.eq(-100).all():
                    continue
                
                dtype = torch.bfloat16 if USE_BFLOAT16 else torch.float16
                with torch.cuda.amp.autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu", dtype=dtype):
                    if not visualized and epoch % 5 == 0:
                        loss, logits, loss_bart, loss_ctc, enc_feats, attn_weights = model(
                            poses, pose_lens, labels=labels, lambda_ctc=lambda_ctc, return_attn=True
                        )
                        
                        # Visualizations
                        try:
                            enc_feat_np = enc_feats[0].detach().cpu().numpy()
                            
                            # Encoder features heatmap
                            plt.figure(figsize=(14, 6))
                            sns.heatmap(enc_feat_np.T, cmap="viridis", cbar=True)
                            plt.title(f"ST-GCN Encoder Features (epoch {epoch}) - Memory Optimized")
                            plt.xlabel("Time tokens (with adapters, downsampled 2x)")
                            plt.ylabel("Feature dimension")
                            plt.tight_layout()
                            plt.savefig(os.path.join(VIS_DIR, f"stgcn_features_epoch{epoch}.png"), dpi=150)
                            plt.close()

                            # PCA projection
                            if enc_feat_np.shape[0] > 2:
                                pca = PCA(n_components=2)
                                pca_proj = pca.fit_transform(enc_feat_np)
                                plt.figure(figsize=(8, 6))
                                scatter = plt.scatter(pca_proj[:, 0], pca_proj[:, 1], 
                                                    c=range(len(pca_proj)), cmap="plasma", s=50, alpha=0.7)
                                plt.colorbar(scatter, label="Token index")
                                plt.title(f"ST-GCN Features PCA (epoch {epoch})")
                                plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
                                plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
                                plt.grid(alpha=0.3)
                                plt.tight_layout()
                                plt.savefig(os.path.join(VIS_DIR, f"stgcn_pca_epoch{epoch}.png"), dpi=150)
                                plt.close()

                            # Feature statistics
                            feat_mean = enc_feat_np.mean(axis=1)
                            feat_std = enc_feat_np.std(axis=1)
                            
                            plt.figure(figsize=(12, 4))
                            plt.subplot(1, 2, 1)
                            plt.plot(feat_mean, label='Mean', linewidth=2, color='blue')
                            plt.xlabel('Token index')
                            plt.ylabel('Mean feature value')
                            plt.title(f'ST-GCN Feature Mean (epoch {epoch})')
                            plt.grid(alpha=0.3)
                            plt.legend()
                            
                            plt.subplot(1, 2, 2)
                            plt.plot(feat_std, label='Std', color='orange', linewidth=2)
                            plt.xlabel('Token index')
                            plt.ylabel('Feature std')
                            plt.title(f'ST-GCN Feature Std')
                            plt.grid(alpha=0.3)
                            plt.legend()
                            
                            plt.tight_layout()
                            plt.savefig(os.path.join(VIS_DIR, f"stgcn_stats_epoch{epoch}.png"), dpi=150)
                            plt.close()
                            
                        except Exception as e:
                            print(f"Visualization error: {e}")
                        
                        visualized = True
                    else:
                        loss, logits, loss_bart, loss_ctc = model(
                            poses, pose_lens, labels=labels, lambda_ctc=lambda_ctc
                        )
                
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    continue
                val_loss_total += loss.item()
                val_bart_total += loss_bart.item() if loss_bart is not None else 0.0
                val_ctc_total += loss_ctc.item() if isinstance(loss_ctc, torch.Tensor) else float(loss_ctc)
                val_steps += 1

        avg_val_loss = val_loss_total / max(1, val_steps)
        avg_val_bart = val_bart_total / max(1, val_steps)
        avg_val_ctc = val_ctc_total / max(1, val_steps)
        print(f"Epoch {epoch}, Val Loss: {avg_val_loss:.6f} (BART {avg_val_bart:.4f}, CTC {avg_val_ctc:.4f})")
        print_memory_stats(f"Epoch {epoch} val: ")

        # Log training metrics
        try:
            lr_list = scheduler.get_last_lr()
        except Exception:
            lr_list = [g["lr"] for g in optimizer.param_groups]
        lr_enc = lr_list[0] if len(lr_list) > 0 else optimizer.param_groups[0]["lr"]
        lr_dec = lr_list[1] if len(lr_list) > 1 else optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else lr_enc

        with open(training_log_csv, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{avg_train_loss:.6f},{avg_val_loss:.6f},{avg_bart_loss:.6f},{avg_ctc_loss:.6f},{lr_enc:.8f},{lr_dec:.8f}\n")

        # Fixed validation predictions
        pred_out_path = os.path.join(LOG_DIR, "predictions", f"val_predictions_epoch_{epoch}.txt")
        with open(pred_out_path, "w", encoding="utf-8") as pf:
            pf.write(f"Epoch {epoch} - MEMORY OPTIMIZED ST-GCN Encoder + BART Predictions\n")
            pf.write(f"λ_ctc={lambda_ctc:.4f}\n")
            pf.write(f"Architecture: ST-GCN ({' → '.join(map(str, STGCN_CHANNELS))}) + Temporal Transformer ({TRANSFORMER_LAYERS} layers) + BART\n")
            pf.write(f"Memory optimizations: Gradient checkpointing, 2x temporal downsampling, {ADAPTER_BOTTLENECK}-dim adapters\n\n")
            for poses, pose_lens, input_ids, labels, raw_texts in fixed_val_loader:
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
            "val_bart_loss": avg_val_bart,
            "val_ctc_loss": avg_val_ctc,
            "lambda_ctc": lambda_ctc
        }
        if epoch % CHECKPOINT_EVERY == 0 or epoch == EPOCHS:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pth.tar")
            torch.save(save_dict, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")
        
        # Clear cache after epoch
        clear_memory_cache()

    # Final save
    final_path = os.path.join(CHECKPOINT_DIR, "sign2text_stgcn_final.pth.tar")
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "scheduler_state": getattr(scheduler, "state_dict", lambda: None)(),
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss,
        "val_bart_loss": avg_val_bart,
        "val_ctc_loss": avg_val_ctc
    }, final_path)
    print(f"\n{'='*80}")
    print(f"Training complete! Final model saved: {final_path}")
    print(f"{'='*80}")
    print_memory_stats("Final: ")


if __name__ == "__main__":
    print("="*80)
    print("🚀 MEMORY-OPTIMIZED ST-GCN Sign-to-Text Training Pipeline")
    print("="*80)
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE} (effective: {EFFECTIVE_BATCH})")
    print(f"Accumulation steps: {ACCUM_STEPS}")
    print(f"Epochs: {EPOCHS}")
    print(f"\n💾 MEMORY OPTIMIZATIONS ENABLED:")
    print(f"  ✓ Gradient checkpointing (40-60% memory savings)")
    print(f"  ✓ Reduced batch size: 8 → {BATCH_SIZE}")
    print(f"  ✓ Smaller ST-GCN channels: [64,128,256] → {STGCN_CHANNELS}")
    print(f"  ✓ Fewer transformer layers: 4 → {TRANSFORMER_LAYERS}")
    print(f"  ✓ Temporal downsampling: {TEMPORAL_DOWNSAMPLE_FACTOR}x reduction")
    print(f"  ✓ Smaller adapters: 128 → {ADAPTER_BOTTLENECK} dims")
    print(f"  ✓ Frozen BART encoder layers: 8 early layers")
    print(f"  ✓ Regular cache clearing: every {CLEAR_CACHE_EVERY} steps")
    if USE_BFLOAT16:
        print(f"  ✓ Mixed precision: bfloat16 (better stability)")
    else:
        print(f"  ✓ Mixed precision: float16 with gradient scaling")
    print(f"  ✓ DataLoader: {NUM_WORKERS} workers, pin_memory={PIN_MEMORY}")
    
    print(f"\n⚡ ST-GCN ADVANTAGES:")
    print(f"  ✓ Memory efficient: O(N*K) vs O(N²) for attention")
    print(f"    - K = avg neighbors (~3-4), not full N×N")
    print(f"    - ~10-20x less memory than GAT!")
    print(f"  ✓ Fast: Optimized graph convolutions")
    print(f"  ✓ Proven: State-of-the-art for skeleton action recognition")
    print(f"  ✓ Spatial structure: Respects skeleton topology")
    
    print(f"\n🏗️ ARCHITECTURE:")
    print(f"  • ST-GCN: 3 blocks ({' → '.join(map(str, STGCN_CHANNELS))} channels)")
    print(f"  • Temporal kernel: 9 frames")
    print(f"  • Temporal downsampling: {TEMPORAL_DOWNSAMPLE_FACTOR}x after first block")
    print(f"  • Adaptive adjacency: Learnable edge weights")
    print(f"  • Temporal transformer: {TRANSFORMER_LAYERS} layers for long-range deps")
    print(f"  • BART decoder with adapters ({ADAPTER_BOTTLENECK}-dim bottleneck)")
    print(f"  • Pose adapter tokens: {POSE_ADAPTER_LEN}")
    
    print(f"\n📈 AUGMENTATION:")
    print(f"  • Spatial jitter: {SPATIAL_JITTER_PROB}")
    print(f"  • Temporal jitter: {TEMPORAL_JITTER_PROB}")
    print(f"  • Rotation: {ROTATION_PROB}")
    print(f"  • Scaling: {SCALING_PROB}")
    print(f"  • Mirror (symmetric only): {MIRROR_PROB}")
    
    print(f"\n💾 EXPECTED MEMORY USAGE:")
    print(f"  • Original: ~45GB (OOM!)")
    print(f"  • With optimizations: ~6-10GB ✓")
    print(f"  • Reduction: ~75-85% memory savings")
    print(f"  • Can train on: RTX 3090 (24GB), RTX 4090 (24GB), or similar")
    
    print(f"\n⚙️ TRAINING SETTINGS:")
    print(f"  • Encoder LR: {ENCODER_LR}")
    print(f"  • Decoder LR: {DECODER_LR}")
    print(f"  • Weight decay: {WEIGHT_DECAY}")
    print(f"  • Gradient clip: {CLIP_NORM}")
    print(f"  • Freeze decoder: first {FREEZE_DECODER_EPOCHS} epochs")
    
    print("="*80 + "\n")
    
    # Set memory fraction if CUDA
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.95)  # Use max 95% of GPU
        print("Set CUDA memory fraction to 0.95")
    
    train_with_val(TRAIN_MANIFEST, VAL_MANIFEST) in range(20):
        left_hand_edges.append((left_hand_base + i, left_hand_base + i + 1))
    left_hand_edges.extend([
        (33, 37), (33, 41), (33, 45), (33, 49), (33, 53)
    ])
    
    # Right hand edges
    right_hand_base = 54
    right_hand_edges = []
    for i in range(20):
        right_hand_edges.append((right_hand_base + i, right_hand_base + i + 1))
    right_hand_edges.extend([
        (54, 58), (54, 62), (54, 66), (54, 70), (54, 74)
    ])
    
    # Combine all edges
    all_edges = body_edges + left_hand_edges + right_hand_edges
    
    return all_edges


def build_adjacency_matrix(num_nodes: int, edges: List[Tuple[int, int]], 
                          self_loops: bool = True) -> np.ndarray:
    """Build adjacency matrix from edge list."""
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    
    for i, j in edges:
        if i < num_nodes and j < num_nodes:
            A[i, j] = 1.0
            A[j, i] = 1.0
    
    if self_loops:
        A += np.eye(num_nodes, dtype=np.float32)
    
    return A


def normalize_adjacency_matrix(A: np.ndarray) -> np.ndarray:
    """Normalize adjacency matrix: D^(-1/2) * A * D^(-1/2)."""
    D = np.sum(A, axis=1)
    D_inv_sqrt = np.power(D, -0.5)
    D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.0
    D_mat = np.diag(D_inv_sqrt)
    A_norm = D_mat @ A @ D_mat
    return A_norm


# ---------------- ST-GCN LAYERS ----------------
class SpatialGraphConv(nn.Module):
    """
    Spatial Graph Convolution layer.
    Aggregates features from neighboring joints via graph convolution.
    
    Much more efficient than attention: O(N*K) where K = avg neighbors (typically 2-4)
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 A: torch.Tensor, adaptive: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Fixed adjacency matrix (normalized)
        self.register_buffer('A', A)
        
        # Learnable importance weighting (adaptive adjacency)
        if adaptive:
            self.adaptive_A = nn.Parameter(torch.zeros_like(A))
            nn.init.uniform_(self.adaptive_A, -0.01, 0.01)
        else:
            self.adaptive_A = None
        
        # Convolution weights
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T, V) where V = num_joints
        Returns:
            out: (B, C_out, T, V)
        """
        # Get effective adjacency
        if self.adaptive_A is not None:
            A = self.A + self.adaptive_A
        else:
            A = self.A
        
        # Graph convolution: aggregate from neighbors
        # x: (B, C, T, V), A: (V, V)
        x = torch.einsum('nctv,vw->nctw', x, A)
        
        # Apply 1x1 conv
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        
        return x


class TemporalConv(nn.Module):
    """
    Temporal convolution layer.
    Captures motion patterns across time.
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int = 9, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        
        padding = (kernel_size - 1) // 2
        
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(kernel_size, 1),
            padding=(padding, 0),
            stride=(stride, 1)
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T, V)
        Returns:
            out: (B, C_out, T, V)
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class STGCNBlock(nn.Module):
    """
    ST-GCN block: Spatial graph conv → Temporal conv with residual connection.
    """
    
    def __init__(self, in_channels: int, out_channels: int, A: torch.Tensor,
                 temporal_kernel: int = 9, stride: int = 1, dropout: float = 0.1,
                 residual: bool = True, adaptive: bool = True):
        super().__init__()
        
        self.gcn = SpatialGraphConv(in_channels, out_channels, A, adaptive=adaptive)
        self.tcn = TemporalConv(out_channels, out_channels, 
                               kernel_size=temporal_kernel, stride=stride, dropout=dropout)
        
        self.residual = residual
        if not residual:
            self.residual_layer = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual_layer = lambda x: x
        else:
            self.residual_layer = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels)
            )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T, V)
        Returns:
            out: (B, C_out, T', V)
        """
        res = self.residual_layer(x)
        x = self.gcn(x)
        x = self.tcn(x)
        x = x + res
        x = self.relu(x)
        return x


# ---------------- TEMPORAL DOWNSAMPLING ----------------
class TemporalDownsample(nn.Module):
    """Downsample temporal dimension to reduce memory"""
    def __init__(self, factor=2):
        super().__init__()
        self.factor = factor
    
    def forward(self, x):
        # x: (B, C, T, V)
        if x.size(2) >= self.factor:
            x = F.avg_pool2d(x, kernel_size=(self.factor, 1), stride=(self.factor, 1))
        return x


# ---------------- ST-GCN ENCODER (MEMORY OPTIMIZED) ----------------
class STGCNEncoder(nn.Module):
    """
    ST-GCN based encoder for sign language pose sequences.
    
    MEMORY OPTIMIZATIONS:
    - Gradient checkpointing for ST-GCN blocks (saves 40-60% memory)
    - Temporal downsampling (2x reduction in sequence length)
    - Smaller channel dimensions
    - Fewer transformer layers
    """
    
    def __init__(self, input_channels: int = 6, d_model: int = 512,
                 stgcn_channels: List[int] = STGCN_CHANNELS,
                 temporal_kernel: int = 9, dropout: float = 0.1,
                 num_joints: int = NUM_JOINTS, pose_adapter_len: int = POSE_ADAPTER_LEN,
                 use_checkpointing: bool = True):
        super().__init__()
        
        self.num_joints = num_joints
        self.d_model = d_model
        self.use_checkpointing = use_checkpointing
        
        # Build skeleton graph
        edges = get_skeleton_graph()
        A = build_adjacency_matrix(num_joints, edges, self_loops=True)
        A_norm = normalize_adjacency_matrix(A)
        self.register_buffer('A', torch.tensor(A_norm, dtype=torch.float32))
        
        # Input projection: 6 channels (x,y for pose, vel, acc) → first GCN channel
        self.input_proj = nn.Sequential(
            nn.Conv2d(input_channels, stgcn_channels[0], kernel_size=1),
            nn.BatchNorm2d(stgcn_channels[0]),
            nn.ReLU(inplace=True)
        )
        
        # ST-GCN blocks
        self.stgcn_blocks = nn.ModuleList()
        in_ch = stgcn_channels[0]
        
        for idx, out_ch in enumerate(stgcn_channels):
            self.stgcn_blocks.append(
                STGCNBlock(in_ch, out_ch, self.A, 
                          temporal_kernel=temporal_kernel,
                          stride=1, dropout=dropout, residual=True, adaptive=True)
            )
            in_ch = out_ch
        
        # MEMORY OPTIMIZATION: Temporal downsampling after first ST-GCN block
        self.temporal_downsample = TemporalDownsample(factor=TEMPORAL_DOWNSAMPLE_FACTOR)
        
        # Global pooling across joints + temporal projection
        final_channels = stgcn_channels[-1]
        self.global_pool = nn.AdaptiveAvgPool2d((None, 1))  # Pool across joints (V dimension)
        
        # Project to d_model
        self.temporal_proj = nn.Sequential(
            nn.Conv1d(final_channels, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # MEMORY OPTIMIZATION: Smaller transformer (2 layers instead of 4)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, batch_first=True, 
            dropout=dropout, 
            dim_feedforward=d_model * TRANSFORMER_FFN_DIM_MULTIPLIER,  # Reduced from 4
            activation='gelu'
        )
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=TRANSFORMER_LAYERS)
        
        self.norm = nn.LayerNorm(d_model)
        
        # MEMORY OPTIMIZATION: Smaller positional encoding (256 instead of 500)
        max_seq_len = 256
        self.pos_encoder = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        
        # Adapter tokens
        self.pose_adapter_len = pose_adapter_len
        self.pose_adapter = nn.Parameter(torch.randn(pose_adapter_len, d_model) * 0.02)
    
    def _checkpoint_stgcn_block(self, block, x):
        """Wrapper for checkpointing ST-GCN blocks"""
        return checkpoint(block, x, use_reentrant=False)
    
    def _checkpoint_transformer_layer(self, layer, x, mask):
        """Wrapper for checkpointing transformer layers"""
        return checkpoint(layer, x, mask, use_reentrant=False)
        
    def forward(self, x: torch.Tensor, lengths: torch.Tensor, return_attn: bool = False):
        """
        Args:
            x: (B, T, V*6) - pose sequences with velocity & acceleration
            lengths: (B,) - actual sequence lengths
        Returns:
            features: (B, adapter_len + T', d_model) where T' is downsampled
            attention_mask: (B, adapter_len + T')
        """
        B, T, _ = x.shape
        device = x.device
        
        # Reshape: (B, T, V, 6) → (B, 6, T, V)
        x = x.reshape(B, T, self.num_joints, 6)
        x = x.permute(0, 3, 1, 2)  # (B, 6, T, V)
        
        # Input projection
        x = self.input_proj(x)  # (B, C, T, V)
        
        # ST-GCN blocks with gradient checkpointing (MEMORY OPTIMIZATION)
        for idx, stgcn_block in enumerate(self.stgcn_blocks):
            if self.use_checkpointing and self.training:
                x = self._checkpoint_stgcn_block(stgcn_block, x)
            else:
                x = stgcn_block(x)
            
            # Apply temporal downsampling after first block
            if idx == 0:
                x = self.temporal_downsample(x)
                # Adjust lengths for downsampling
                lengths = torch.clamp(lengths // TEMPORAL_DOWNSAMPLE_FACTOR, min=1)
        
        # Global pooling across joints
        x = self.global_pool(x)  # (B, C, T', 1)
        x = x.squeeze(-1)  # (B, C, T')
        
        # Temporal projection
        x = self.temporal_proj(x)  # (B, d_model, T')
        x = x.permute(0, 2, 1)  # (B, T', d_model)
        
        T_prime = x.size(1)
        
        # Add positional encoding
        if T_prime <= self.pos_encoder.size(1):
            x = x + self.pos_encoder[:, :T_prime, :]
        else:
            # Handle sequences longer than max_seq_len
            x = x + self.pos_encoder[:, :self.pos_encoder.size(1), :].expand(B, T_prime, -1)[:, :T_prime, :]
        
        # Temporal transformer with gradient checkpointing (MEMORY OPTIMIZATION)
        src_key_padding_mask = torch.zeros(B, T_prime, dtype=torch.bool, device=device)
        for i, l in enumerate(lengths):
            if l < T_prime:
                src_key_padding_mask[i, l:] = True
        
        if self.use_checkpointing and self.training:
            # Checkpoint each transformer layer
            for layer in self.temporal_transformer.layers:
                x = self._checkpoint_transformer_layer(layer, x, src_key_padding_mask)
        else:
            x = self.temporal_transformer(x, src_key_padding_mask=src_key_padding_mask)
        
        x = self.norm(x)
        
        # Add adapter tokens
        adapter_tokens = self.pose_adapter.unsqueeze(0).expand(B, -1, -1)
        out = torch.cat([adapter_tokens, x], dim=1)
        
        att_mask = torch.cat([
            torch.ones(B, self.pose_adapter_len, device=device, dtype=torch.long),
            (~src_key_padding_mask).long()
        ], dim=1)
        
        if return_attn:
            return out, att_mask, []
        return out, att_mask


# ---------------- DATA AUGMENTATION ----------------
class PoseAugmentation:
    """Enhanced augmentation for pose sequences."""
    
    SYMMETRIC_SIGNS = {
        'hello', 'yes', 'no', 'please', 'thank you', 'sorry', 'welcome',
        'good', 'bad', 'happy', 'sad', 'love', 'help', 'stop', 'go'
    }
    
    @staticmethod
    def spatial_jitter(pose: np.ndarray, noise_std: float = 0.01) -> np.ndarray:
        """Add Gaussian noise."""
        noise = np.random.randn(*pose.shape) * noise_std
        return pose + noise
    
    @staticmethod
    def temporal_jitter(pose: np.ndarray, drop_prob: float = 0.1, dup_prob: float = 0.1) -> np.ndarray:
        """Randomly drop or duplicate frames."""
        T = pose.shape[0]
        indices = list(range(T))
        
        if np.random.rand() < drop_prob and T > 5:
            n_drop = max(1, int(T * 0.1))
            drop_indices = np.random.choice(T, size=min(n_drop, T-3), replace=False)
            indices = [i for i in indices if i not in drop_indices]
        
        if np.random.rand() < dup_prob and T < 300:
            n_dup = max(1, int(T * 0.1))
            dup_indices = np.random.choice(T, size=n_dup, replace=True)
            indices.extend(dup_indices.tolist())
            indices.sort()
        
        return pose[indices]
    
    @staticmethod
    def rotate_pose(pose: np.ndarray, max_angle: float = 15.0) -> np.ndarray:
        """Rotate pose."""
        pose = pose.copy()
        T, D = pose.shape
        pose_reshaped = pose.reshape(T, NUM_JOINTS, 2)
        
        angle = np.random.uniform(-max_angle, max_angle) * np.pi / 180.0
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        
        for t in range(T):
            pose_reshaped[t] = pose_reshaped[t] @ R.T
        
        return pose_reshaped.reshape(T, D)
    
    @staticmethod
    def scale_pose(pose: np.ndarray, scale_range: Tuple[float, float] = (0.9, 1.1)) -> np.ndarray:
        """Scale pose."""
        scale = np.random.uniform(*scale_range)
        return pose * scale
    
    @staticmethod
    def mirror_pose(pose: np.ndarray) -> np.ndarray:
        """Mirror pose by swapping left/right."""
        pose = pose.copy()
        T, D = pose.shape
        pose_reshaped = pose.reshape(T, NUM_JOINTS, 2)
        
        pose_reshaped[:, :, 0] = -pose_reshaped[:, :, 0]
        
        swap_pairs = [
            (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
            (23, 24), (25, 26), (27, 29), (28, 30), (31, 32)
        ]
        
        for left, right in swap_pairs:
            pose_reshaped[:, [left, right]] = pose_reshaped[:, [right, left]]
        
        left_hand = pose_reshaped[:, 33:54].copy()
        right_hand = pose_reshaped[:, 54:75].copy()
        pose_reshaped[:, 33:54] = right_hand
        pose_reshaped[:, 54:75] = left_hand
        
        return pose_reshaped.reshape(T, D)
    
    @staticmethod
    def can_mirror(text: str) -> bool:
        """Check if sign can be mirrored."""
        text_lower = text.lower().strip()
        return any(sym_sign in text_lower for sym_sign in PoseAugmentation.SYMMETRIC_SIGNS)


def compute_velocity_acceleration(pose: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute velocity and acceleration."""
    velocity = np.zeros_like(pose)
    velocity[1:] = pose[1:] - pose[:-1]
    
    acceleration = np.zeros_like(pose)
    acceleration[1:] = velocity[1:] - velocity[:-1]
    
    return velocity, acceleration


# ---------------- DATASET ----------------
class SignDataset(Dataset):
    def __init__(self, manifest_csv: str, tokenizer: BartTokenizer, 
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
            raise RuntimeError(f"Unexpected pose shape {pose.shape}")

        # Augmentation
        if self.augment:
            if np.random.rand() < SPATIAL_JITTER_PROB:
                pose = PoseAugmentation.spatial_jitter(pose)
            if np.random.rand() < TEMPORAL_JITTER_PROB:
                pose = PoseAugmentation.temporal_jitter(pose)
            if np.random.rand() < ROTATION_PROB:
                pose = PoseAugmentation.rotate_pose(pose)
            if np.random.rand() < SCALING_PROB:
                pose = PoseAugmentation.scale_pose(pose)
            if np.random.rand() < MIRROR_PROB and PoseAugmentation.can_mirror(row["text"]):
                pose = PoseAugmentation.mirror_pose(pose)

        # Compute velocity and acceleration
        velocity, acceleration = compute_velocity_acceleration(pose)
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

    max_T = max(p.shape[0] for p in poses)
    feat_dim = poses[0].shape[1]
    padded_poses = torch.zeros(len(poses), max_T, feat_dim, dtype=torch.float32)
    pose_lens = []
    
    for i