import torch
from torchmetrics.functional import f1_score
from torchmetrics.functional.classification import binary_auroc
from torchmetrics import Metric


class Accuracy(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("correct", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, logits, target):
        logits, target = (
            logits.detach().to(self.correct.device),
            target.detach().to(self.correct.device),
        )
        if logits.size(-1)>1:
            preds = logits.argmax(dim=-1)
        else:
            preds = (torch.sigmoid(logits)>0.5).long()
            
        preds = preds[target != -100]
        target = target[target != -100]
        if target.numel() == 0:
            return 1

        assert preds.shape == target.shape

        self.correct += torch.sum(preds == target)
        self.total += target.numel()

    def compute(self):
        return self.correct / self.total

class AUROC(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)

        self.add_state(
            "logits",
            default=[],
            dist_reduce_fx="cat",
        )
        self.add_state(
            "targets",
            default=[],
            dist_reduce_fx="cat",
        )

    def update(self, logits, target):
        logits = logits.detach()
        target = target.detach()

        self.logits.append(logits)
        self.targets.append(target)

    def compute(self):
        if isinstance(self.logits, list):
            all_logits = torch.cat(self.logits, dim=0)
        else:
            all_logits = self.logits

        if isinstance(self.targets, list):
            all_targets = torch.cat(self.targets, dim=0)
        else:
            all_targets = self.targets

        all_targets = all_targets.long().reshape(-1)

        if all_logits.ndim > 1 and all_logits.size(-1) > 1:
            scores = torch.softmax(
                all_logits.float(),
                dim=1,
            )[:, 1]
        else:
            scores = torch.sigmoid(
                all_logits.float()
            ).reshape(-1)

        return binary_auroc(
            scores,
            all_targets,
        )


class F1_Score(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("correct", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("logits", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, logits, target):
        logits, targets = (
            logits.detach().to(self.correct.device),
            target.detach().to(self.correct.device),
        )
        
        self.logits.append(logits)
        self.targets.append(targets)


    def compute(self, use_sigmoid=True):
        # TORCHMETRICS_1_4_MMIMDB_F1_COMPAT_20260818
        #
        # Legacy DPL code used the old task-agnostic torchmetrics
        # f1_score API with:
        #   average = micro / macro / samples / weighted
        #
        # TorchMetrics 1.4 requires an explicit task and no longer
        # accepts average="samples" in the same API.  Preserve the
        # original 23-label multilabel semantics explicitly here.
        if type(self.logits) == list:
            all_logits = torch.cat(self.logits)
            all_targets = torch.cat(self.targets).long()
        else:
            all_logits = self.logits
            all_targets = self.targets.long()

        if use_sigmoid:
            probs = torch.sigmoid(all_logits.float())
        else:
            probs = all_logits.float()

        preds = (probs > 0.5).long()
        targets = all_targets.long()

        if preds.ndim != 2 or targets.ndim != 2:
            raise RuntimeError(
                "MM-IMDb F1 expects [N, num_labels] tensors, "
                f"got preds={tuple(preds.shape)}, "
                f"targets={tuple(targets.shape)}"
            )

        if preds.shape != targets.shape:
            raise RuntimeError(
                "MM-IMDb F1 prediction/target shape mismatch: "
                f"{tuple(preds.shape)} vs {tuple(targets.shape)}"
            )

        if preds.size(1) != 23:
            raise RuntimeError(
                "MM-IMDb F1 expects 23 labels, "
                f"got {preds.size(1)}"
            )

        # ----------------------------------------------------------
        # Per-label statistics
        # ----------------------------------------------------------
        tp = ((preds == 1) & (targets == 1)).sum(dim=0).float()
        fp = ((preds == 1) & (targets == 0)).sum(dim=0).float()
        fn = ((preds == 0) & (targets == 1)).sum(dim=0).float()

        denom = 2.0 * tp + fp + fn

        per_label_f1 = torch.where(
            denom > 0,
            (2.0 * tp) / denom,
            torch.zeros_like(denom),
        )

        # Macro: unweighted mean over all 23 labels
        F1_Macro = per_label_f1.mean()

        # Weighted: weighted by positive support of each label
        support = targets.sum(dim=0).float()
        total_support = support.sum()

        F1_Weighted = torch.where(
            total_support > 0,
            (per_label_f1 * support).sum() / total_support,
            torch.zeros_like(total_support),
        )

        # ----------------------------------------------------------
        # Micro: aggregate TP / FP / FN over all samples + labels
        # ----------------------------------------------------------
        tp_micro = tp.sum()
        fp_micro = fp.sum()
        fn_micro = fn.sum()

        micro_denom = (
            2.0 * tp_micro
            + fp_micro
            + fn_micro
        )

        F1_Micro = torch.where(
            micro_denom > 0,
            (2.0 * tp_micro) / micro_denom,
            torch.zeros_like(micro_denom),
        )

        # ----------------------------------------------------------
        # Samples: compute F1 independently for each movie/sample,
        # then average across samples.
        # ----------------------------------------------------------
        tp_s = (
            (preds == 1) & (targets == 1)
        ).sum(dim=1).float()

        fp_s = (
            (preds == 1) & (targets == 0)
        ).sum(dim=1).float()

        fn_s = (
            (preds == 0) & (targets == 1)
        ).sum(dim=1).float()

        sample_denom = (
            2.0 * tp_s
            + fp_s
            + fn_s
        )

        sample_f1 = torch.where(
            sample_denom > 0,
            (2.0 * tp_s) / sample_denom,
            torch.zeros_like(sample_denom),
        )

        F1_Samples = sample_f1.mean()

        return (
            F1_Micro,
            F1_Macro,
            F1_Samples,
            F1_Weighted,
        )
    
class check(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("correct", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("logits", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, logits, target):
        logits, targets = (
            logits.detach().to(self.correct.device),
            target.detach().to(self.correct.device),
        )
        
        self.logits.append(logits)
        self.targets.append(targets)


    def compute(self, use_sigmoid=True):
        if type(self.logits) == list:
            all_logits = torch.cat(self.logits).long()
            all_targets = torch.cat(self.targets).long()
        else:
            all_logits = self.logits.long()
            all_targets = self.targets.long()

        mislead = all_logits ^ all_targets
        accuracy = mislead.sum(dim=0)
        return accuracy
        
class Scalar(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("scalar", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, scalar):
        if isinstance(scalar, torch.Tensor):
            scalar = scalar.detach().to(self.scalar.device)
        else:
            scalar = torch.tensor(scalar).float().to(self.scalar.device)
        self.scalar += scalar
        self.total += 1

    def compute(self):
        return self.scalar / self.total    
    
class Scalar2(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("scalar", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, scalar, num):
        if isinstance(scalar, torch.Tensor):
            scalar = scalar.detach().to(self.scalar.device)
        else:
            scalar = torch.tensor(scalar).float().to(self.scalar.device)
        
        self.scalar += scalar
        self.total += num

    def compute(self):
        return self.scalar / self.total


class VQAScore(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("score", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, logits, target):
        logits, target = (
            logits.detach().float().to(self.score.device),
            target.detach().float().to(self.score.device),
        )
        logits = torch.max(logits, 1)[1]
        one_hots = torch.zeros(*target.size()).to(target)
        one_hots.scatter_(1, logits.view(-1, 1), 1)
        scores = one_hots * target

        self.score += scores.sum()
        self.total += len(logits)

    def compute(self):
        return self.score / self.total
