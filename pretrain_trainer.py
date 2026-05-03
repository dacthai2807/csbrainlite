import os
import numpy as np
import torch
from torch.nn import MSELoss
from tqdm import tqdm
import copy

from utils.util import generate_mask


def strip_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


class Trainer(object):
    def __init__(self, params, data_loader, model, region_layout):

        self.params = params
        self.device = torch.device(
            f"cuda:{self.params.cuda}" if torch.cuda.is_available() else "cpu"
        )

        self.data_loader = data_loader
        self.region_layout = region_layout

        # MODE FLAG
        self.use_alignment = getattr(self.params, "use_alignment", False)

        # MODEL
        self.model = model.to(self.device)

        # TARGET ENCODER (only if alignment)
        if self.use_alignment:
            self.target_encoder = copy.deepcopy(self.model.encoder).to(self.device)
            for p in self.target_encoder.parameters():
                p.requires_grad = False

        # LOSS
        self.criterion = MSELoss(reduction='mean').to(self.device)

        # OPTIMIZER
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.params.lr,
            weight_decay=self.params.weight_decay
        )

        # LR SCHEDULER
        self.data_length = len(self.data_loader)

        self.optimizer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.params.epochs * self.data_length,
            eta_min=1e-5
        )

        # EMA SCHEDULER (only if alignment)
        if self.use_alignment:
            total_steps = self.params.epochs * self.data_length
            ema_start, ema_end = 0.996, 1.0

            self.momentum_scheduler = (
                ema_start + i * (ema_end - ema_start) / total_steps
                for i in range(total_steps + 1)
            )

        # RESUME
        self.start_epoch = 0
        resume_step = 0

        if self.params.resume_path is not None:
            print(f"resume from checkpoint: {self.params.resume_path}")
            ckpt = torch.load(self.params.resume_path, map_location=self.device)

            if isinstance(ckpt, dict) and "model" in ckpt:
                print("detected FULL checkpoint")

                self.model.load_state_dict(
                    strip_module_prefix(ckpt["model"]),
                    strict=False
                )

                if self.use_alignment and "target_encoder" in ckpt:
                    self.target_encoder.load_state_dict(
                        strip_module_prefix(ckpt["target_encoder"]),
                        strict=False
                    )

                if "optimizer" in ckpt:
                    self.optimizer.load_state_dict(ckpt["optimizer"])

                if "scheduler" in ckpt:
                    self.optimizer_scheduler.load_state_dict(ckpt["scheduler"])

                self.start_epoch = ckpt.get("epoch", 0) + 1
                resume_step = ckpt.get("step", 0)

            elif isinstance(ckpt, dict) and "state_dict" in ckpt:
                print("detected state_dict checkpoint")

                self.model.load_state_dict(
                    strip_module_prefix(ckpt["state_dict"]),
                    strict=False
                )

            else:
                print("detected MODEL-ONLY checkpoint")

                self.model.load_state_dict(
                    strip_module_prefix(ckpt),
                    strict=False
                )

            # FIX EMA POSITION
            if self.use_alignment:
                for _ in range(resume_step):
                    try:
                        next(self.momentum_scheduler)
                    except StopIteration:
                        break

        # WANDB
        self.use_wandb = getattr(self.params, "use_wandb", False)

        if self.use_wandb:
            import wandb
            self.wandb = wandb
            self.wandb.watch(self.model, log="gradients", log_freq=100)

    # EMA UPDATE
    def update_target(self):
        if not self.use_alignment:
            return

        with torch.no_grad():
            m = next(self.momentum_scheduler)

            for param_q, param_k in zip(
                self.model.encoder.parameters(),
                self.target_encoder.parameters()
            ):
                param_k.data.mul_(m).add_((1. - m) * param_q.detach().data)

    # SAVE
    def save_checkpoint(self, epoch, step, loss, is_best=False):
        os.makedirs(self.params.save_dir, exist_ok=True)

        ckpt = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.optimizer_scheduler.state_dict(),
            "epoch": epoch,
            "step": step,
            "loss": loss,
        }

        if self.use_alignment:
            ckpt["target_encoder"] = self.target_encoder.state_dict()

        torch.save(ckpt, os.path.join(self.params.save_dir, "latest.pth"))

        if is_best:
            torch.save(ckpt, os.path.join(self.params.save_dir, "best.pth"))

    # TRAIN
    def train(self):

        best_loss = 1e9
        global_step = 0

        for epoch in range(self.start_epoch, self.params.epochs):

            losses = []
            losses_recon = []
            losses_temporal = []
            losses_spatial = []

            for step, x in enumerate(tqdm(self.data_loader, mininterval=10)):

                self.optimizer.zero_grad()

                x = x.to(self.device) / 100
                bz, ch_num, patch_num, patch_size = x.shape

                # MASK
                mask = generate_mask(
                    bz,
                    ch_num,
                    patch_num,
                    mask_ratio=self.params.mask_ratio,
                    device=self.device,
                )

                # STUDENT
                x_masked_embed = self.model.patch_embedding(x, mask)
                z = self.model.encoder(x_masked_embed)
                y = self.model.proj_out(z)

                # RECON LOSS
                loss_recon = self.criterion(y[mask == 1], x[mask == 1])

                if self.use_alignment:

                    with torch.no_grad():
                        x_embed = self.model.patch_embedding(x, mask=None)
                        z_target = self.target_encoder(x_embed)

                    z = torch.nn.functional.normalize(z, dim=-1)
                    z_target = torch.nn.functional.normalize(z_target, dim=-1)

                    loss_temporal = self.criterion(
                        z.mean(dim=1),
                        z_target.mean(dim=1)
                    )

                    if self.region_layout is not None:
                        region_losses = []
                        for _, info in self.region_layout.items():
                            s = info["slice"]
                            z_r = z[:, s].mean(dim=2)
                            zt_r = z_target[:, s].mean(dim=2)
                            region_losses.append(self.criterion(z_r, zt_r))
                        loss_spatial = torch.stack(region_losses).mean()
                    else:
                        loss_spatial = self.criterion(
                            z.mean(dim=2),
                            z_target.mean(dim=2)
                        )

                    loss = loss_recon + loss_temporal + loss_spatial

                else:
                    loss = loss_recon
                    loss_temporal = torch.tensor(0.0)
                    loss_spatial = torch.tensor(0.0)

                loss.backward()

                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.params.clip_value
                    )

                self.optimizer.step()
                self.optimizer_scheduler.step()
                self.update_target()

                # LOG
                losses.append(loss.item())
                losses_recon.append(loss_recon.item())
                losses_temporal.append(loss_temporal.item())
                losses_spatial.append(loss_spatial.item())

                if self.use_wandb:
                    log_dict = {
                        "train/loss": loss.item(),
                        "train/loss_recon": loss_recon.item(),
                        "train/lr": self.optimizer.param_groups[0]['lr']
                    }

                    if self.use_alignment:
                        log_dict.update({
                            "train/loss_temporal": loss_temporal.item(),
                            "train/loss_spatial": loss_spatial.item()
                        })

                    self.wandb.log(log_dict)

                global_step += 1

            # EPOCH END
            epoch_loss = np.mean(losses)

            print(
                f"epoch {epoch+1} | "
                f"loss: {epoch_loss:.6f} | "
                f"recon: {np.mean(losses_recon):.6f} | "
                f"temp: {np.mean(losses_temporal):.6f} | "
                f"spatial: {np.mean(losses_spatial):.6f}"
            )

            if self.use_wandb:
                self.wandb.log({
                    "epoch/loss": epoch_loss,
                    "epoch": epoch
                })

            is_best = epoch_loss < best_loss
            if is_best:
                best_loss = epoch_loss

            self.save_checkpoint(epoch, global_step, epoch_loss, is_best)

        print("training finished")