import torch
from torchmetrics.functional import f1_score, auroc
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


    def compute(self):
        if type(self.logits) == list:
            all_logits = torch.cat(self.logits)
            all_targets = torch.cat(self.targets).long()
        else:
            all_logits = self.logits
            all_targets = self.targets.long()
    
        if all_logits.size(-1) > 1:
            all_logits = torch.softmax(all_logits, dim=1)
            # 🚀 [소독 1] num_classes=2 대신 최신 규격인 task="binary"를 주입합니다.
            # 이진 분류 확률(softmax 결과 중 클래스 1의 확률)을 넘겨주기 위해 인덱싱을 처리해 줍니다.
            AUROC = auroc(all_logits[:, 1], all_targets, task="binary")
        else:
            all_logits = torch.sigmoid(all_logits)
            # 🚀 [소독 2] 인자가 비어있던 단일 logit 분기점에도 task="binary"를 정조준합니다.
            AUROC = auroc(all_logits.squeeze(), all_targets, task="binary")
        
        return AUROC


class F1_Score(Metric):
    """MM-IMDb multilabel F1 metric.

    MMIMDB_F1_TORCHMETRICS_1_4_COMPAT

    기존 평가 정의를 유지한다.
    - sigmoid
    - threshold > 0.5
    - micro / macro / samples / weighted F1
    - zero denominator는 0으로 처리
    """

    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)

        self.add_state(
            "correct",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )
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
        self.logits.append(
            logits.detach().to(self.correct.device)
        )
        self.targets.append(
            target.detach().to(self.correct.device)
        )

    @staticmethod
    def _safe_f1(tp, fp, fn):
        denominator = 2.0 * tp + fp + fn

        return torch.where(
            denominator > 0,
            2.0 * tp / denominator,
            torch.zeros_like(denominator),
        )

    def compute(self, use_sigmoid=True):
        if isinstance(self.logits, list):
            if not self.logits:
                zero = torch.tensor(
                    0.0,
                    device=self.correct.device,
                )
                return zero, zero, zero, zero

            all_logits = torch.cat(self.logits, dim=0)
            all_targets = torch.cat(
                self.targets,
                dim=0,
            ).long()
        else:
            all_logits = self.logits
            all_targets = self.targets.long()

        if use_sigmoid:
            all_logits = torch.sigmoid(all_logits)

        predictions = all_logits > 0.5
        targets = all_targets.bool()

        # 클래스별 통계
        tp_class = (
            predictions & targets
        ).sum(dim=0).float()

        fp_class = (
            predictions & ~targets
        ).sum(dim=0).float()

        fn_class = (
            ~predictions & targets
        ).sum(dim=0).float()

        f1_class = self._safe_f1(
            tp_class,
            fp_class,
            fn_class,
        )

        # Macro F1
        f1_macro = f1_class.mean()

        # Weighted F1
        support = targets.sum(dim=0).float()
        total_support = support.sum()

        f1_weighted = torch.where(
            total_support > 0,
            (f1_class * support).sum() / total_support,
            torch.zeros_like(total_support),
        )

        # Micro F1
        f1_micro = self._safe_f1(
            tp_class.sum(),
            fp_class.sum(),
            fn_class.sum(),
        )

        # Sample-wise F1
        tp_sample = (
            predictions & targets
        ).sum(dim=1).float()

        fp_sample = (
            predictions & ~targets
        ).sum(dim=1).float()

        fn_sample = (
            ~predictions & targets
        ).sum(dim=1).float()

        f1_samples = self._safe_f1(
            tp_sample,
            fp_sample,
            fn_sample,
        ).mean()

        return (
            f1_micro,
            f1_macro,
            f1_samples,
            f1_weighted,
        )


class check(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("correct", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("logits", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, logits, targets):
        # 🚀 [결함 소독] .detach()로 가중치 그래프를 끊고, .cpu()로 메모리를 이주시킵니다.
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu()
            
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
