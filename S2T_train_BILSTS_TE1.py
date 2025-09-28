#!/usr/bin/env python3
"""
S2T_train_final.py

Sign2Text training script with:
- BiLSTM + Transformer encoder (temporal + global attention)
- T5 decoder (t5-small by default)
- Warmup freeze of T5 for a few epochs
- AMP (torch.amp) with GradScaler
- Gradient accumulation to simulate larger batch size
- NaN checks, gradient clipping
- Logging: training_log.csv + fixed-val predictions per epoch
- Full checkpointing (model + optimizer + scaler + scheduler + epoch)
- Automatic resume from latest checkpoint in checkpoint dir
"""

import os
import glob
import math
import time 
import json
from typing import Optional, List

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

from transformers import T5Tokenizer, T5ForConditionalGeneration

# ---------------- CONFIG ----------------
POSE_JOINTS = (33 + 21 + 21) * 2           # 150 dims per frame
BATCH_SIZE = 4                             # micro-batch size
EFFECTIVE_BATCH = 16                         # desired effective batch size
ACCUM_STEPS = max(1, EFFECTIVE_BATCH // BATCH_SIZE)
EPOCHS = 125
MAX_TEXT_LEN = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_MANIFEST = "processed/train_manifest.csv"
VAL_MANIFEST = "processed/val_manifest.csv"

LR = 5e-5
CLIP_NORM = 1.0
FREEZE_T5_EPOCHS = 3
CHECKPOINT_EVERY = 1
CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "logs"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.join(LOG_DIR, "predictions"), exist_ok=True)

# Set to None to auto-resume from latest checkpoint found in CHECKPOINT_DIR
CHECKPOINT_TO_LOAD: Optional[str] = None

NUM_WORKERS = 2  # dataloader worker count

# ---------------- DATASET ----------------
class SignDataset(Dataset):
    def __init__(self, manifest_csv: str, tokenizer: T5Tokenizer, max_len: int = MAX_TEXT_LEN):
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest not found: {manifest_csv}")
        self.df = pd.read_csv(manifest_csv)
        # Basic cleaning
        self.df = self.df[self.df["text"].notna()]
        self.df["text"] = self.df["text"].astype(str).str.strip()
        self.df = self.df[self.df["text"] != ""]
        self.df = self.df[self.df["path"].apply(lambda p: isinstance(p, str) and os.path.exists(p))]
        self.df = self.df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        npz = np.load(row["path"], allow_pickle=True)
        # support both "pose" key and unnamed arr
        if "pose" in npz:
            pose = npz["pose"]
        else:
            pose = npz[npz.files[0]]

        # sanitize
        pose = np.nan_to_num(pose, nan=0.0, posinf=0.0, neginf=0.0)

        # accept (T, J, 2) or (T, D)
        if pose.ndim == 3:
            T, J, C = pose.shape
            pose = pose.reshape(T, J * C)
        elif pose.ndim == 2:
            pass
        else:
            raise RuntimeError(f"Unexpected pose shape {pose.shape} in {row['path']}")

        # normalize per sequence (z-score)
        mean = pose.mean(axis=0, keepdims=True)
        std = pose.std(axis=0, keepdims=True) + 1e-6
        pose = (pose - mean) / std
        pose = torch.tensor(pose, dtype=torch.float32)  # (T, D)

        # tokenize text (no padding here, pad in collate)
        encoding = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_len,
            padding=False,
            return_tensors=None
        )
        token_ids = torch.tensor(encoding["input_ids"], dtype=torch.long) # will return {input_ids:[31,72,56], attention_mask: [1,1,1]}
        return pose, token_ids, row["text"]


# ---------------- COLLATE ----------------
def collate_fn(batch):
    # batch: list of (pose (T,D) tensor, token_ids tensor, raw_text)
    poses, token_ids_list, raw_texts = zip(*batch)
    pose_lens = [p.shape[0] for p in poses]

    # pad poses to max T in batch
    max_T = max(p.shape[0] for p in poses)
    feat_dim = poses[0].shape[1]
    padded_poses = torch.zeros(len(poses), max_T, feat_dim, dtype=torch.float32)
    encoder_attention_mask = torch.zeros(len(poses), max_T, dtype=torch.long)
    for i, p in enumerate(poses):
        T = p.shape[0]
        padded_poses[i, :T, :] = p
        encoder_attention_mask[i, :T] = 1

    # pad token ids to max L in batch
    padded_tokens = pad_sequence(token_ids_list, batch_first=True, padding_value=tokenizer.pad_token_id)
    # labels: replace pad_token_id with -100 for loss
    labels = padded_tokens.clone()
    labels[labels == tokenizer.pad_token_id] = -100

    return padded_poses, torch.tensor(pose_lens, dtype=torch.long), padded_tokens, labels, list(raw_texts), encoder_attention_mask


# ---------------- ENCODER: BiLSTM + Transformer ----------------
# ---------------- UPDATED ENCODER: BiLSTM + Transformer + Pose Adapter ----------------
class TemporalPoseEncoder(nn.Module):
    def __init__(self, input_size: int, lstm_hidden: int = 256, lstm_layers: int = 2,
                 d_model: int = 512, transformer_layers: int = 2, nhead: int = 8, dropout: float = 0.1,
                 pose_adapter_len: int = 8):
        """
        pose_adapter_len: number of learnable 'prefix embeddings' injected into T5 encoder
        """
        super().__init__()
        self.lstm = nn.LSTM(input_size, lstm_hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=True)
        self.proj_lstm = nn.Linear(lstm_hidden * 2, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   batch_first=True, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.norm = nn.LayerNorm(d_model)

        # Learnable adapter tokens for T5 prefix
        self.pose_adapter_len = pose_adapter_len
        self.pose_adapter = nn.Parameter(torch.randn(pose_adapter_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        """
        x: (B, T, D)
        lengths: (B,)
        returns: (B, T+pose_adapter_len, d_model), attention_mask
        """
        # BiLSTM + transformer
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)
        out = self.proj_lstm(out)
        
        # Mask for transformer (True for padding)
        B, T, _ = out.shape
        device = out.device
        src_key_padding_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
        for i, l in enumerate(lengths):
            if l < T:
                src_key_padding_mask[i, l:] = True

        out = self.transformer(out, src_key_padding_mask=src_key_padding_mask)
        out = self.norm(out)

        # Expand pose adapter tokens for batch and prepend
        adapter_tokens = self.pose_adapter.unsqueeze(0).expand(B, -1, -1)  # (B, Lp, d_model)
        out = torch.cat([adapter_tokens, out], dim=1)  # (B, Lp+T, d_model)

        # Updated attention mask
        att_mask = torch.cat([torch.ones(B, self.pose_adapter_len, device=device, dtype=torch.long),
                              (~src_key_padding_mask).long()], dim=1)
        return out, att_mask


# ---------------- UPDATED MODEL ----------------
class Sign2TextT5Adapter(nn.Module):
    def __init__(self, input_size: int, t5_model_name: str = "t5-small", pose_adapter_len: int = 8):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_model_name)
        d_model = self.t5.config.d_model
        self.encoder = TemporalPoseEncoder(input_size=input_size, d_model=d_model,
                                           lstm_hidden=256, lstm_layers=2,
                                           transformer_layers=2, nhead=8, dropout=0.1,
                                           pose_adapter_len=pose_adapter_len)

    def forward(self, poses: torch.Tensor, pose_lens: torch.Tensor,
                labels: Optional[torch.Tensor] = None):
        """
        Returns loss, logits
        """
        pose_features, att_mask = self.encoder(poses, pose_lens)
        if labels is not None:
            labels = labels.clone()
            labels[labels == self.t5.config.pad_token_id] = -100
        outputs = self.t5(inputs_embeds=pose_features, attention_mask=att_mask, labels=labels)
        return outputs.loss, outputs.logits

    def generate_from_poses(self, poses: torch.Tensor, pose_lens: torch.Tensor,
                            max_len: int = 128, num_beams: int = 4):
        self.eval()
        with torch.no_grad():
            pose_features, att_mask = self.encoder(poses, pose_lens)
            generated_ids = self.t5.generate(inputs_embeds=pose_features,
                                            attention_mask=att_mask,
                                            max_length=max_len,
                                            num_beams=num_beams,
                                            early_stopping=True,
                                            length_penalty=1.0,
                                            no_repeat_ngram_size=2)
            return generated_ids


# ---------------- Checkpoint helpers ----------------
def save_checkpoint(state: dict, path: str):
    torch.save(state, path)


def find_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    files = glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch_*.pth.tar"))
    if not files:
        return None
    # extract epoch number
    def epoch_from_name(p):
        base = os.path.basename(p)
        try:
            return int(base.split("_")[-1].split(".")[0])
        except Exception:
            return -1
    files_sorted = sorted(files, key=epoch_from_name)
    return files_sorted[-1]


def load_checkpoint(path: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer], scaler: Optional[torch.amp.GradScaler],
                    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None):
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scaler is not None and "scaler_state" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state"])
    if scheduler is not None and "scheduler_state" in ckpt:
        try:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        except Exception:
            pass
    start_epoch = ckpt.get("epoch", 0) + 1
    print(f"Loaded checkpoint {path} (resuming from epoch {start_epoch})")
    return start_epoch, ckpt.get("train_loss", None), ckpt.get("val_loss", None)


# ---------------- TRAIN / EVAL ----------------
def train_with_val(train_csv: str, val_csv: str):
    global tokenizer
    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})

    train_ds = SignDataset(train_csv, tokenizer, max_len=MAX_TEXT_LEN)
    val_ds = SignDataset(val_csv, tokenizer, max_len=MAX_TEXT_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            collate_fn=collate_fn, num_workers=max(1, NUM_WORKERS//2), pin_memory=True)

    # fixed validation subset for human inspection
    fixed_val_samples = [val_ds[i] for i in range(min(10, len(val_ds)))]
    fixed_val_loader = DataLoader(fixed_val_samples, batch_size=1, shuffle=False, collate_fn=collate_fn)
            

    # ---------------- Model, optimizer, scheduler, scaler (RESUME-SAFE) ----------------
    model = Sign2TextT5Adapter(POSE_JOINTS, t5_model_name="t5-small").to(DEVICE)

    # LR split: encoder learns faster, decoder very slow
    ENCODER_LR = 3e-5
    DECODER_LR = 1e-6
    WEIGHT_DECAY = 1e-2

    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": ENCODER_LR, "weight_decay": WEIGHT_DECAY},
        {"params": model.t5.parameters(),     "lr": DECODER_LR, "weight_decay": WEIGHT_DECAY},
    ])

    # OneCycleLR instead of ReduceLROnPlateau
    # steps_per_epoch = len(train_loader), total_steps = steps_per_epoch * epochs
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[ENCODER_LR, DECODER_LR],
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        pct_start=0.1,   # warmup fraction
        anneal_strategy="cos", 
        div_factor=25,   # initial LR = max_lr/div_factor
        final_div_factor=1000
    )

    scaler = torch.amp.GradScaler()

    # ---------------- Checkpoint Loading ----------------
    ckpt_to_load = CHECKPOINT_TO_LOAD
    if ckpt_to_load is None:
        latest = find_latest_checkpoint(CHECKPOINT_DIR)
        if latest:
            ckpt_to_load = latest

    start_epoch = 1
    if ckpt_to_load is not None and os.path.exists(ckpt_to_load):
        ckpt = torch.load(ckpt_to_load, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed from {ckpt_to_load} at epoch {start_epoch}")
    else:
        print("No checkpoint loaded, training from scratch.")


    # ---------------- Freeze/Unfreeze schedule ----------------
    ADDITIONAL_FREEZE_T5_EPOCHS = 5  # ✅ freeze decoder for 5 epochs after resume
    if start_epoch <= ADDITIONAL_FREEZE_T5_EPOCHS:
        print(f"Freezing T5 until epoch {ADDITIONAL_FREEZE_T5_EPOCHS}")
        for p in model.t5.parameters():
            p.requires_grad = False
    else:
        for p in model.t5.parameters():
            p.requires_grad = True



    # prepare logging CSV
    training_log_csv = os.path.join(LOG_DIR, "training_log.csv")
    if not os.path.exists(training_log_csv):
        with open(training_log_csv, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,lr,notes\n")

    # ---------------- Main Training Loop ----------------
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0
        optimizer.zero_grad(set_to_none=True)

        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{EPOCHS}")
        for batch_idx, (poses, pose_lens, input_ids, labels, raw_texts, _) in progress_bar:
            poses = poses.to(DEVICE, non_blocking=True)
            pose_lens = pose_lens.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if labels.eq(-100).all():
                print("⚠️ Skipping batch where all labels are -100")
                continue

            with torch.amp.autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu"):
                loss, _ = model(poses, pose_lens, labels=labels)

            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                print(f"⚠️ Skipping unstable loss at iter {batch_idx} (loss={loss})")
                continue

            loss_scaled = loss / ACCUM_STEPS
            scaler.scale(loss_scaled).backward()

            epoch_loss += loss.item()
            epoch_steps += 1

            if (batch_idx + 1) % ACCUM_STEPS == 0 or (batch_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            avg_loss = epoch_loss / max(1, epoch_steps)
            progress_bar.set_postfix({"Iter": f"{batch_idx+1}/{len(train_loader)}", "Loss": f"{avg_loss:.4f}"})

        avg_train_loss = epoch_loss / max(1, epoch_steps)
        print(f"\nEpoch {epoch}, Train Loss: {avg_train_loss:.6f}")

        # previous logic: you had `if epoch == FREEZE_T5_EPOCHS: ...`
        # We'll also check our additional temporary freeze
        if epoch == FREEZE_T5_EPOCHS:
            print("Original unfreeze: Unfreezing T5 parameters now.")
            for p in model.t5.parameters():
                p.requires_grad = True

        # New: unfreeze if we set ADDITIONAL_FREEZE_T5_EPOCHS and reached it
        if 'ADDITIONAL_FREEZE_T5_EPOCHS' in globals() and epoch == ADDITIONAL_FREEZE_T5_EPOCHS:
            print(f"Reached ADDITIONAL_FREEZE_T5_EPOCHS ({ADDITIONAL_FREEZE_T5_EPOCHS}). Unfreezing T5 parameters now.")
            for p in model.t5.parameters():
                p.requires_grad = True
            # Optionally, you could reduce encoder LR or adjust optimizer here if needed.

        # ---------------- Validation ----------------
        model.eval()
        val_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            for batch_idx, (poses, pose_lens, input_ids, labels, raw_texts, _) in enumerate(tqdm(val_loader, desc="Validation")):
                poses = poses.to(DEVICE)
                pose_lens = pose_lens.to(DEVICE)
                labels = labels.to(DEVICE)

                with torch.amp.autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu"):
                    loss, _ = model(poses, pose_lens, labels=labels)
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    continue
                val_loss += loss.item()
                val_steps += 1

        avg_val_loss = val_loss / max(1, val_steps)
        print(f"Epoch {epoch}, Val Loss: {avg_val_loss:.6f}")

        try:
            scheduler.step(avg_val_loss)
        except Exception:
            pass

        # ---------------- Logging ----------------
        current_lr = optimizer.param_groups[0]["lr"]
        with open(training_log_csv, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{avg_train_loss:.6f},{avg_val_loss:.6f},{current_lr:.8f},\n")

        # ---------------- Fixed Validation Predictions ----------------
        pred_out_path = os.path.join(LOG_DIR, "predictions", f"val_predictions_epoch_{epoch}.txt")
        with open(pred_out_path, "w", encoding="utf-8") as pf:
            pf.write(f"Epoch {epoch} fixed validation predictions\n\n")
            for i, (poses, pose_lens, input_ids, labels, raw_texts, _) in enumerate(fixed_val_loader):
                poses = poses.to(DEVICE)
                pose_lens = pose_lens.to(DEVICE)
                gen_ids = model.generate_from_poses(poses, pose_lens, max_len=MAX_TEXT_LEN, num_beams=4)
                preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for gt, pred in zip(raw_texts, preds):
                    pf.write("GT: " + gt + "\n")
                    pf.write("Pred: " + pred + "\n")
                    pf.write("-" * 80 + "\n")
        print(f"Saved fixed validation predictions to {pred_out_path}")

        # ---------------- Checkpointing ----------------
        if epoch % CHECKPOINT_EVERY == 0 or epoch == EPOCHS:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pth.tar")
            save_checkpoint({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "scheduler_state": getattr(scheduler, "state_dict", lambda: None)(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss
            }, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    # ---------------- Final Save ----------------
    final_path = os.path.join(CHECKPOINT_DIR, "sign2text_final.pth.tar")
    save_checkpoint({
        "epoch": EPOCHS,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "scheduler_state": getattr(scheduler, "state_dict", lambda: None)(),
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss
    }, final_path)
    print(f"Training finished. Final model saved to {final_path}")


# ---------------- MAIN ----------------
if __name__ == "__main__":
    train_with_val(TRAIN_MANIFEST, VAL_MANIFEST)
