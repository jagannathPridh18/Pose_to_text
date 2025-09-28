#!/usr/bin/env python3
"""
S2T_train_CTC_safe.py (updated)
 
Changes:
- Label smoothing in T5 loss
- Decoder freeze for first N epochs
- Faster ramp-up of λ_ctc
"""
 
import os
import re
import numpy as np
import pandas as pd
from typing import Optional
from tqdm import tqdm
 
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
 
from transformers import T5Tokenizer, T5ForConditionalGeneration
 
# ---------------- CONFIG ----------------
POSE_JOINTS = (33 + 21 + 21) * 2           # 150 dims per frame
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
CHECKPOINT_DIR = "checkpoints_ctc"
LOG_DIR = "logs_ctc"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.join(LOG_DIR, "predictions"), exist_ok=True)
 
FREEZE_DECODER_EPOCHS = 5  # ✅ freeze decoder initially
CHECKPOINT_TO_LOAD: Optional[str] = None
NUM_WORKERS = 2
 
# ---------------- DATASET ----------------
class SignDataset(Dataset):
    def __init__(self, manifest_csv: str, tokenizer: T5Tokenizer, max_len: int = MAX_TEXT_LEN):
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
 
        mean = pose.mean(axis=0, keepdims=True)
        std = pose.std(axis=0, keepdims=True) + 1e-6
        pose = (pose - mean) / std
        pose = torch.tensor(pose, dtype=torch.float32)
 
        encoding = self.tokenizer(
            row["text"], truncation=True, max_length=self.max_len,
            padding=False, return_tensors=None
        )
        token_ids = torch.tensor(encoding["input_ids"], dtype=torch.long)
        return pose, token_ids, row["text"]
 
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
 
# ---------------- ENCODER ----------------
class TemporalPoseEncoder(nn.Module):
    def __init__(self, input_size: int, lstm_hidden: int = 256, lstm_layers: int = 2,
                 d_model: int = 512, transformer_layers: int = 2, nhead: int = 8, dropout: float = 0.1,
                 pose_adapter_len: int = 8):
        super().__init__()
        self.lstm = nn.LSTM(input_size, lstm_hidden, num_layers=lstm_layers,
                            batch_first=True, bidirectional=True)
        self.proj_lstm = nn.Linear(lstm_hidden * 2, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   batch_first=True, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.norm = nn.LayerNorm(d_model)
 
        self.pose_adapter_len = pose_adapter_len
        self.pose_adapter = nn.Parameter(torch.randn(pose_adapter_len, d_model) * 0.02)
 
    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)
        out = self.proj_lstm(out)
 
        B, T, _ = out.shape
        device = out.device
        src_key_padding_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
        for i, l in enumerate(lengths):
            if l < T:
                src_key_padding_mask[i, l:] = True
 
        out = self.transformer(out, src_key_padding_mask=src_key_padding_mask)
        out = self.norm(out)
 
        adapter_tokens = self.pose_adapter.unsqueeze(0).expand(B, -1, -1)
        out = torch.cat([adapter_tokens, out], dim=1)
 
        att_mask = torch.cat([torch.ones(B, self.pose_adapter_len, device=device, dtype=torch.long),
                              (~src_key_padding_mask).long()], dim=1)
        return out, att_mask
 
# ---------------- MODEL WITH SAFE CTC ----------------
class Sign2TextT5Adapter(nn.Module):
    def __init__(self, input_size: int, t5_model_name: str = "t5-small", pose_adapter_len: int = 8):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_model_name)
        d_model = self.t5.config.d_model
        self.encoder = TemporalPoseEncoder(input_size=input_size, d_model=d_model,
                                           lstm_hidden=256, lstm_layers=2,
                                           transformer_layers=2, nhead=8, dropout=0.1,
                                           pose_adapter_len=pose_adapter_len)
        self.blank_id = self.t5.config.vocab_size
        self.ctc_head = nn.Linear(d_model, self.t5.config.vocab_size + 1)
 
        # ✅ Label smoothing loss
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)
 
    def forward(self, poses: torch.Tensor, pose_lens: torch.Tensor,
                labels: Optional[torch.Tensor] = None, lambda_ctc: float = 0.05):
        pose_features, att_mask = self.encoder(poses, pose_lens)
 
        # ---- T5 Loss ----
        loss_t5, logits = None, None
        if labels is not None:
            labels_proc = labels.clone()
            labels_proc[labels_proc == self.t5.config.pad_token_id] = -100
 
            # create decoder_input_ids by shifting right the labels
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
 
 
        # ---- CTC Loss ----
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
 
        return total_loss, logits, loss_t5, ctc_loss
 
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
 
    fixed_val_samples = [val_ds[i] for i in range(min(10, len(val_ds)))]
    fixed_val_loader = DataLoader(fixed_val_samples, batch_size=1, shuffle=False, collate_fn=collate_fn)
 
    model = Sign2TextT5Adapter(POSE_JOINTS, t5_model_name="t5-small").to(DEVICE)
 
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": ENCODER_LR, "weight_decay": WEIGHT_DECAY},
        {"params": model.t5.parameters(),     "lr": DECODER_LR, "weight_decay": WEIGHT_DECAY},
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
 
    # Resume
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
        print("Training from scratch with CTC auxiliary loss.")
 
    training_log_csv = os.path.join(LOG_DIR, "training_log.csv")
    if not os.path.exists(training_log_csv):
        with open(training_log_csv, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,loss_t5,loss_ctc,lr\n")
 
    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        epoch_loss, epoch_t5_loss, epoch_ctc_loss, epoch_steps = 0.0, 0.0, 0.0, 0
        optimizer.zero_grad(set_to_none=True)
 
        # ✅ Faster λ_ctc ramp
        lambda_ctc = min(0.05 + 0.002 * epoch, 0.1) 
        
        # ✅ Freeze decoder first few epochs
        if epoch <= FREEZE_DECODER_EPOCHS:
            for p in model.t5.parameters():
                p.requires_grad = False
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
            progress_bar.set_postfix({"Loss": f"{avg_loss:.4f}"})
 
        avg_train_loss = epoch_loss / max(1, epoch_steps)
        avg_t5_loss = epoch_t5_loss / max(1, epoch_steps)
        avg_ctc_loss = epoch_ctc_loss / max(1, epoch_steps)
        print(f"\nEpoch {epoch}, Train Loss: {avg_train_loss:.6f} (T5 {avg_t5_loss:.4f}, CTC {avg_ctc_loss:.4f})")
 
        # ---- Validation ----
        model.eval()
        val_loss_total, val_t5_total, val_ctc_total, val_steps = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for poses, pose_lens, input_ids, labels, raw_texts, _ in val_loader:
                poses, pose_lens, labels = poses.to(DEVICE), pose_lens.to(DEVICE), labels.to(DEVICE)
                if labels.eq(-100).all():
                    continue
                with torch.amp.autocast(device_type="cuda" if DEVICE.startswith("cuda") else "cpu"):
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
 
        # ---------------- Save Training Log ----------------
        # log encoder LR (first param group) and decoder LR (second group)
        try:
            lr_list = scheduler.get_last_lr()
        except Exception:
            lr_list = [g["lr"] for g in optimizer.param_groups]
        lr_enc = lr_list[0] if len(lr_list) > 0 else optimizer.param_groups[0]["lr"]
        lr_dec = lr_list[1] if len(lr_list) > 1 else optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else lr_enc
 
        with open(training_log_csv, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{avg_train_loss:.6f},{avg_val_loss:.6f},{avg_t5_loss:.6f},{avg_ctc_loss:.6f},{lr_enc:.8f},{lr_dec:.8f}\n")
 
        # ---------------- Fixed Validation Predictions ----------------
        pred_out_path = os.path.join(LOG_DIR, "predictions", f"val_predictions_epoch_{epoch}.txt")
        with open(pred_out_path, "w", encoding="utf-8") as pf:
            pf.write(f"Epoch {epoch} fixed validation predictions\n\n")
            for poses, pose_lens, input_ids, labels, raw_texts, _ in fixed_val_loader:
                poses, pose_lens = poses.to(DEVICE), pose_lens.to(DEVICE)
                gen_ids = model.generate_from_poses(poses, pose_lens, max_len=MAX_TEXT_LEN, num_beams=4)
                preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for gt, pred in zip(raw_texts, preds):
                    pf.write("GT: " + gt + "\n")
                    pf.write("Pred: " + pred + "\n")
                    pf.write("-" * 80 + "\n")
        print(f"Saved fixed validation predictions to {pred_out_path}")
 
        # ---------------- Checkpointing ----------------
        save_dict = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "scheduler_state": getattr(scheduler, "state_dict", lambda: None)(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_t5_loss": avg_val_t5,
            "val_ctc_loss": avg_val_ctc
        }
        if epoch % CHECKPOINT_EVERY == 0 or epoch == EPOCHS:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pth.tar")
            torch.save(save_dict, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")
 
        # ---------------- Early stopping (optional) ----------------
        # You can enable basic early stopping by uncommenting below:
        # if 'best_val_loss' not in locals():
        #     best_val_loss = avg_val_loss
        #     best_epoch = epoch
        # else:
        #     if avg_val_loss < best_val_loss:
        #         best_val_loss = avg_val_loss
        #         best_epoch = epoch
        #     elif epoch - best_epoch >= 10:
        #         print(f"No improvement for 10 epochs (best {best_val_loss:.4f} at epoch {best_epoch}). Stopping.")
        #         break
 
    # ---------------- final save ----------------
    final_path = os.path.join(CHECKPOINT_DIR, "sign2text_ctc_final.pth.tar")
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
    print(f"Saved final model: {final_path}")
 
 
if __name__ == "__main__":
    train_with_val(TRAIN_MANIFEST, VAL_MANIFEST)