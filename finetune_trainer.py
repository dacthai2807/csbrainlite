import os
import copy
import numpy as np
import torch
from timeit import default_timer as timer
from tqdm import tqdm

from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss, MSELoss
from finetune_evaluator import Evaluator


def strip_module_prefix(state_dict):
    return {
        k[7:] if k.startswith("module.") else k: v
        for k, v in state_dict.items()
    }


class Trainer(object):
    def __init__(self, params, data_loader, model):
        self.params = params
        self.device = torch.device(
            f"cuda:{params.cuda}" if torch.cuda.is_available() else "cpu"
        )

        self.data_loader = data_loader
        self.base_model = model

        self.use_wandb = getattr(params, "use_wandb", False)
        if self.use_wandb:
            import wandb
            self.wandb = wandb

    # =========================
    def run(self):
        if isinstance(self.data_loader, dict) and "folds" in self.data_loader:
            self.run_kfold(self.data_loader["folds"])
        else:
            self.run_single(self.data_loader)

    # =========================
    def run_kfold(self, folds):
        print(f"Running {len(folds)}-fold training")

        results = []

        for fold_id, loader in enumerate(folds):
            print(f"\n===== FOLD {fold_id} =====")

            fold_dir = os.path.join(self.params.model_dir, f"fold{fold_id}")
            os.makedirs(fold_dir, exist_ok=True)

            res = self.run_single(loader, fold_dir, fold_id)
            results.append(res)

        accs = [r[0] for r in results]
        kappas = [r[1] for r in results]
        f1s = [r[2] for r in results]

        print("\n===== K-FOLD SUMMARY =====")
        print(f"B-ACC: mean={np.mean(accs):.4f}, std={np.std(accs):.4f}")
        print(f"KAPPA: mean={np.mean(kappas):.4f}, std={np.std(kappas):.4f}")
        print(f"F1-W: mean={np.mean(f1s):.4f}, std={np.std(f1s):.4f}")

    # =========================
    def run_single(self, loader, save_dir=None, fold_id=0):

        model = copy.deepcopy(self.base_model).to(self.device)

        criterion, metric_type = self._build_loss()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.params.lr,
            weight_decay=self.params.weight_decay
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.params.epochs * len(loader["train"]),
            eta_min=1e-6
        )

        val_eval = Evaluator(self.params, loader["val"])
        test_eval = Evaluator(self.params, loader["test"])

        start_epoch = 0
        best_metric = -1
        global_step = 0

        # RESUME
        ckpt = None
        
        if save_dir:
            latest_path = os.path.join(save_dir, "latest.pth")
            best_path   = os.path.join(save_dir, "best.pth")

            def try_load(path):
                try:
                    print(f"Trying to load: {path}")
                    return torch.load(path, map_location=self.device)
                except Exception as e:
                    print(f"Failed to load {path}: {e}")
                    return None

            # try latest
            if os.path.exists(latest_path):
                ckpt = try_load(latest_path)

            # fallback to best 
            if ckpt is None and os.path.exists(best_path):
                print("Fallback to best.pth")
                ckpt = try_load(best_path)

        if ckpt is not None:
            print("loaded checkpoint")

            if isinstance(ckpt, dict) and "model" in ckpt:
                model.load_state_dict(strip_module_prefix(ckpt["model"]), strict=False)

                if "optimizer" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer"])

                if "scheduler" in ckpt:
                    scheduler.load_state_dict(ckpt["scheduler"])

                start_epoch = ckpt.get("epoch", 0) + 1
                global_step = ckpt.get("step", 0)
                best_metric = ckpt.get("best_metric", -1)

            elif isinstance(ckpt, dict) and "state_dict" in ckpt:
                model.load_state_dict(strip_module_prefix(ckpt["state_dict"]), strict=False)

            else:
                model.load_state_dict(strip_module_prefix(ckpt), strict=False)

        else:
            print("no valid checkpoint found, training from scratch")

        # TRAIN LOOP
        for epoch in range(start_epoch, self.params.epochs):

            model.train()
            losses = []
            start_time = timer()

            for x, y in tqdm(loader["train"], mininterval=10):
                x = x.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad()
                pred = model(x)

                if isinstance(criterion, BCEWithLogitsLoss):
                    y = y.float().unsqueeze(1)
                elif isinstance(criterion, CrossEntropyLoss):
                    y = y.long()

                loss = criterion(pred, y)

                loss.backward()

                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        self.params.clip_value
                    )

                optimizer.step()
                scheduler.step()

                losses.append(loss.item())

                # LOG STEP
                if self.use_wandb:
                    self.wandb.log({
                        f"fold{fold_id}/train_loss": loss.item(),
                        f"fold{fold_id}/lr": optimizer.param_groups[0]['lr'],
                        "global_step": global_step
                    })

                global_step += 1

            # VALID
            with torch.no_grad():
                metric = self._evaluate(model, val_eval, metric_type)

            epoch_loss = np.mean(losses)

            print(
                f"[Fold {fold_id}] Epoch {epoch+1} | "
                f"Loss: {epoch_loss:.5f} | "
                f"Metric: {metric:.5f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
                f"Time: {(timer() - start_time)/60:.2f} min"
            )

            # LOG EPOCH 
            if self.use_wandb:
                self.wandb.log({
                    f"fold{fold_id}/epoch_loss": epoch_loss,
                    f"fold{fold_id}/val_metric": metric,
                    "epoch": epoch
                })

            # SAVE MODEL
            is_best = metric > best_metric
            if is_best:
                best_metric = metric

            if save_dir:
                self._save_ckpt(
                    save_dir,
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    global_step,
                    best_metric,
                    is_best
                )

        # TEST
        if save_dir:
            best_path = os.path.join(save_dir, "best.pth")
            if os.path.exists(best_path):
                ckpt = torch.load(best_path, map_location=self.device)
                model.load_state_dict(strip_module_prefix(ckpt["model"]))

        result = self._test(model, test_eval, metric_type)

        if self.use_wandb:
            self.wandb.log({
                f"fold{fold_id}/test_result": result
            })

        return result

    # =========================
    def _build_loss(self):
        if self.params.downstream_dataset in [
            'FACED','SEED-V','PhysioNet-MI','ISRUC',
            'BCIC2020-3','TUEV','BCIC-IV-2a', 'SLEEP-EDFx'
        ]:
            return CrossEntropyLoss(
                label_smoothing=self.params.label_smoothing
            ).to(self.device), "kappa"

        elif self.params.downstream_dataset in [
            'SHU-MI','CHB-MIT','Mumtaz2016','MentalArithmetic','TUAB'
        ]:
            return BCEWithLogitsLoss().to(self.device), "roc_auc"

        else:
            return MSELoss().to(self.device), "r2"

    # =========================
    def _evaluate(self, model, evaluator, metric_type):
        if metric_type == "kappa":
            _, kappa, _, _ = evaluator.get_metrics_for_multiclass(model)
            return kappa
        elif metric_type == "roc_auc":
            _, _, roc_auc, _ = evaluator.get_metrics_for_binaryclass(model)
            return roc_auc
        else:
            _, r2, _ = evaluator.get_metrics_for_regression(model)
            return r2

    def _test(self, model, evaluator, metric_type):
        print("========== TEST ==========")
        if metric_type == "kappa":
            res = evaluator.get_metrics_for_multiclass(model)
        elif metric_type == "roc_auc":
            res = evaluator.get_metrics_for_binaryclass(model)
        else:
            res = evaluator.get_metrics_for_regression(model)

        print("test result:", res)
        return res

    # =========================
    def _save_ckpt(self, save_dir, model, optimizer, scheduler,
                   epoch, step, best_metric, is_best):

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "step": step,
            "best_metric": best_metric
        }

        torch.save(ckpt, os.path.join(save_dir, "latest.pth"))

        if is_best:
            torch.save(ckpt, os.path.join(save_dir, "best.pth"))