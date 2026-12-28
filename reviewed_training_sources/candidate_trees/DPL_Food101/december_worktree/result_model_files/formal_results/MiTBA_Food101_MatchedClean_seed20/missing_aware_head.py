import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from clip.modules import objectives


class DecoupledType3(nn.Module):
    """
    simple decouple missing and non-missing class wise prototypes
    """
    
    def __init__(self, n_prototypes, n_hidden, zerout=False):
        super().__init__()
        
        self.n_prototypes = n_prototypes
        self.n_hidden = n_hidden
        self.zerout = zerout
        
        # w_all = []
        
        # w_c = torch.empty(n_hidden, n_prototypes)
        # nn.init.xavier_normal_(w_c)
        # w_all.append(w_c)
        
        # w_tm = torch.empty(n_hidden, n_prototypes)
        # nn.init.xavier_normal_(w_tm)
        # w_all.append(w_tm)
        
        # w_im = torch.empty(n_hidden, n_prototypes)
        # nn.init.xavier_normal_(w_im)
        # w_all.append(w_im)
        
        # self.w = nn.Parameter(torch.stack(w_all, dim=0), requires_grad=True)

        w_mi_c = torch.empty(n_hidden//2, n_prototypes)
        nn.init.xavier_normal_(w_mi_c)
        self.w_mi_c = nn.Parameter(w_mi_c)
        
        w_mi_tm = torch.empty(n_hidden//2, n_prototypes)
        nn.init.xavier_normal_(w_mi_tm)
        self.w_mi_tm = nn.Parameter(w_mi_tm)

        w_mt_c = torch.empty(n_hidden//2, n_prototypes) # text modality prototype when image is complete
        nn.init.xavier_normal_(w_mt_c)
        self.w_mt_c = nn.Parameter(w_mt_c)
        
        w_mt_im = torch.empty(n_hidden//2, n_prototypes) # text modality prototype when image is missing
        nn.init.xavier_normal_(w_mt_im)
        self.w_mt_im = nn.Parameter(w_mt_im)

        if not self.zerout:
            w_mi_im = torch.empty(n_hidden//2, n_prototypes)
            nn.init.xavier_normal_(w_mi_im)
            w_mt_tm = torch.empty(n_hidden//2, n_prototypes) # text modality prototype when image is missing
            nn.init.xavier_normal_(w_mt_tm)
            self.w_mi_im = nn.Parameter(w_mi_im)
            self.w_mt_tm = nn.Parameter(w_mt_tm)
            
        else:
            w_mi_im = torch.zeros(n_hidden//2, n_prototypes)
            w_mt_tm = torch.zeros(n_hidden//2, n_prototypes)
            self.w_mi_im = nn.Parameter(w_mi_im, requires_grad=False)
            self.w_mt_tm = nn.Parameter(w_mt_tm, requires_grad=False)
        
    def get_prototypes(self):
        # if self.zerout:
        #     mul = torch.ones_like(self.w)
        #     feature_dim = self.n_hidden // 2
        #     mul[1, feature_dim:].zero_()
        #     mul[2, :feature_dim].zero_()
        #     w = self.w * mul
        # else:
        #     w = self.w
        w = torch.stack([
                torch.cat([self.w_mi_c, self.w_mt_c], dim=0),
                torch.cat([self.w_mi_tm, self.w_mt_tm], dim=0),
                torch.cat([self.w_mi_im, self.w_mt_im], dim=0),
        ], dim=0)
        return F.normalize(w, dim=1)
        
    def forward(self, x, missing_type):
        
        inp = F.normalize(x, dim=1)
        
        w = self.get_prototypes()
        w_select = w[missing_type]
        
        logits =  torch.matmul(inp.unsqueeze(1), w_select).squeeze(1)  # bs x n_prototypes
        
        return logits


class ArcMarginProduct(nn.Module):
    """
    https://github.com/egcode/pytorch-losses/blob/master/mnist-visualize-arcface-loss.ipynb
    """
    def __init__(self, s=64.0, m=0.50, easy_margin=False):
        super(ArcMarginProduct, self).__init__()
        # self.in_features = in_features
        # self.out_features = out_features
        
        self.s = s
        self.m = m
        
        # self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        # nn.init.xavier_uniform_(self.weight)
        # self.device = device

        self.easy_margin = easy_margin
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, logits, label):
        # self.cos_m = torch.tensor(self.cos_m, dtype=logits.dtype)
        # self.sin_m = torch.tensor(self.sin_m, dtype=logits.dtype)
        # self.th = torch.tensor(self.th, dtype=logits.dtype)
        # self.mm = torch.tensor(self.mm, dtype=logits.dtype)

        # self.cos_m, self.sin_m, self.th, self.mm = self.cos_m.to(logits.dtype), self.sin_m.to(logits.dtype), self.th.to(logits.dtype), self.mm.to(logits.dtype)
        
        # --------------------------- cos(theta) & phi(theta) ---------------------------
        cosine = logits.float()
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        phi = cosine * self.cos_m - sine * self.sin_m
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        # --------------------------- convert label to one-hot ---------------------------
        # one_hot = torch.zeros(cosine.size(), requires_grad=True, device='cuda')
        one_hot = torch.zeros(cosine.size(), device=logits.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        # -------------torch.where(out_i = {x_i if condition_i else y_i) -------------
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)  # you can use torch.where if your torch.__version__ is 0.4
        output *= self.s
        # print(output)

        return output


class SupConLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        # modified to handle edge cases when there is no positive pair
        # for an anchor point. 
        # Edge case e.g.:- 
        # features of shape: [4,1,...]
        # labels:            [0,1,1,2]
        # loss before mean:  [nan, ..., ..., nan] 
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, torch.ones_like(mask_pos_pairs), mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


def compute_food101_plt3(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch)
    else:
        infer = pl_module.infer(batch)

    clf_feats = pl_module.food101_proj(infer["cls_feats"])
    clf_labels = torch.tensor(batch["label"]).to(pl_module.device).long()
    
    m = torch.tensor(batch["missing_type"], device=pl_module.device).long()
    clf_logits = pl_module.food101_pl_head(clf_feats, m)
    
    clf_logits_margin = torch.where(
        m.reshape(-1, 1) == 0, pl_module.food101_arc_head(clf_logits, clf_labels),
        torch.where(m.reshape(-1, 1) == 1, pl_module.food101_arc_head_tm(clf_logits, clf_labels), pl_module.food101_arc_head_im(clf_logits, clf_labels))
     )
    clf_loss = F.cross_entropy(clf_logits_margin, clf_labels)
    
    # 1
    prototypes = pl_module.food101_pl_head.get_prototypes()
    feature_dim = pl_module.food101_pl_head.n_hidden // 2

    if pl_module.hparams.config['missing_type'][phase] == "both":
        selected_prototypes = prototypes
        if pl_module.food101_pl_head.zerout:
            delta = selected_prototypes.clone().detach()
            delta[0].zero_()
            delta[1, :feature_dim].zero_()
            delta[2, feature_dim:].zero_()

    elif pl_module.hparams.config['missing_type'][phase] == "text":
        selected_prototypes = prototypes[:2]
        if pl_module.food101_pl_head.zerout:
            delta = selected_prototypes.clone().detach()
            delta[0].zero_()
            delta[1, :feature_dim].zero_()

    elif pl_module.hparams.config['missing_type'][phase] == "image":
        selected_prototypes = prototypes[[0, 2]]
        if pl_module.food101_pl_head.zerout:
            delta = selected_prototypes.clone().detach()
            delta[0].zero_()
            delta[1, feature_dim:].zero_()

    else:
        raise NotImplementedError
    # prototypes = F.normalize(selected_prototypes.permute(2, 0, 1), dim=-1)
    
    if pl_module.food101_pl_head.zerout:
        selected_prototypes = selected_prototypes + delta
    prototypes = selected_prototypes.permute(2, 0, 1)

    prototypes_contra_loss = pl_module.hparams.config['contrast_coef'] * SupConLoss(
        contrast_mode=pl_module.hparams.config['contrast_mode'], temperature=pl_module.hparams.config['contrast_temp'], base_temperature=pl_module.hparams.config['contrast_temp_base'])(
            prototypes,
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device)
            )
    overall_loss = clf_loss + prototypes_contra_loss
    
    # if pl_module.hparams.config['missing_type']['train'] == 'both':
    #     unbind_pros = torch.unbind(prototypes, dim=1)
    #     prototypes_seperate_loss = (nn.CosineSimilarity()(unbind_pros[1], unbind_pros[2])).mean() * pl_module.hparams.config['seperate_coef']
    #     overall_loss += prototypes_seperate_loss

    ret = {
        "food101_labels": clf_labels,
        "food101_logits": clf_logits,
        "food101_loss": overall_loss,
    }

    loss = getattr(pl_module, f"{phase}_food101_loss")(ret["food101_loss"])
    acc = getattr(pl_module, f"{phase}_food101_accuracy")(
        ret["food101_logits"], ret["food101_labels"]
    )
    
    pl_module.log(f"food101/{phase}/loss", loss)
    pl_module.log(f"food101/{phase}/clf_loss", clf_loss)
    pl_module.log(f"food101/{phase}/contra_loss", prototypes_contra_loss)
    # if pl_module.hparams.config['missing_type']['train'] == 'both':
    #     pl_module.log(f"food101/{phase}/seperate_loss", prototypes_seperate_loss)
    
    return ret


def compute_hatememes_plt3(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch)
    else:
        infer = pl_module.infer(batch)

    clf_feats = pl_module.hatememes_proj(infer["cls_feats"])
    clf_labels = torch.tensor(batch["label"]).to(pl_module.device).long()
    
    m = torch.tensor(batch["missing_type"], device=pl_module.device).long()
    clf_logits = pl_module.hatememes_pl_head(clf_feats, m)
    
    clf_logits_margin = torch.where(
        m.reshape(-1, 1) == 0, pl_module.hatememes_arc_head(clf_logits, clf_labels),
        torch.where(m.reshape(-1, 1) == 1, pl_module.hatememes_arc_head_tm(clf_logits, clf_labels), pl_module.hatememes_arc_head_im(clf_logits, clf_labels))
     )
    clf_loss = F.cross_entropy(clf_logits_margin, clf_labels)
    
    # 1
    prototypes = pl_module.hatememes_pl_head.get_prototypes()
    if pl_module.hparams.config['missing_type'][phase] == "both":
        selected_prototypes = prototypes
    elif pl_module.hparams.config['missing_type'][phase] == "text":
        selected_prototypes = prototypes[:2]
    elif pl_module.hparams.config['missing_type'][phase] == "image":
        selected_prototypes = prototypes[[0, 2]]
    else:
        raise NotImplementedError
    # prototypes = F.normalize(selected_prototypes.permute(2, 0, 1), dim=-1)
    prototypes = selected_prototypes.permute(2, 0, 1)
    
    prototypes_contra_loss = pl_module.hparams.config['contrast_coef'] * SupConLoss(
        contrast_mode=pl_module.hparams.config['contrast_mode'], temperature=pl_module.hparams.config['contrast_temp'], base_temperature=pl_module.hparams.config['contrast_temp_base'])(
            prototypes,
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device)
            )
    overall_loss = clf_loss + prototypes_contra_loss

    ret = {
        "hatememes_labels": clf_labels,
        "hatememes_logits": clf_logits,
        "hatememes_loss": overall_loss,
    }

    loss = getattr(pl_module, f"{phase}_hatememes_loss")(ret["hatememes_loss"])
    acc = getattr(pl_module, f"{phase}_hatememes_accuracy")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )
    auroc = getattr(pl_module, f"{phase}_hatememes_AUROC")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )
    
    pl_module.log(f"hatememes/{phase}/loss", loss)
    pl_module.log(f"hatememes/{phase}/clf_loss", clf_loss)
    pl_module.log(f"hatememes/{phase}/contra_loss", prototypes_contra_loss)
    
    return ret


class ArcMarginProductForMultilabel(nn.Module):
    """
    https://github.com/egcode/pytorch-losses/blob/master/mnist-visualize-arcface-loss.ipynb
    """
    def __init__(self, s=64.0, m=0.50, easy_margin=False):
        super(ArcMarginProductForMultilabel, self).__init__()
        # self.in_features = in_features
        # self.out_features = out_features
        
        self.s = s
        self.m = m
        
        # self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        # nn.init.xavier_uniform_(self.weight)
        # self.device = device

        self.easy_margin = easy_margin
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, logits, label):
        # self.cos_m = torch.tensor(self.cos_m, dtype=logits.dtype)
        # self.sin_m = torch.tensor(self.sin_m, dtype=logits.dtype)
        # self.th = torch.tensor(self.th, dtype=logits.dtype)
        # self.mm = torch.tensor(self.mm, dtype=logits.dtype)

        # self.cos_m, self.sin_m, self.th, self.mm = self.cos_m.to(logits.dtype), self.sin_m.to(logits.dtype), self.th.to(logits.dtype), self.mm.to(logits.dtype)
        
        # --------------------------- cos(theta) & phi(theta) ---------------------------
        cosine = logits.float()
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        phi = cosine * self.cos_m - sine * self.sin_m
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        # --------------------------- convert label to one-hot ---------------------------
        # one_hot = torch.zeros(cosine.size(), requires_grad=True, device='cuda')
        # one_hot = torch.zeros(cosine.size(), device=logits.device)
        # one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        one_hot = label
        # -------------torch.where(out_i = {x_i if condition_i else y_i) -------------
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)  # you can use torch.where if your torch.__version__ is 0.4
        output *= self.s
        # print(output)

        return output
    
    
def compute_mmimdb_plt3(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch)
    else:
        infer = pl_module.infer(batch)

    clf_feats = pl_module.mmimdb_proj(infer["cls_feats"])
    clf_labels = torch.tensor(batch["label"]).to(pl_module.device).float()
    
    m = torch.tensor(batch["missing_type"], device=pl_module.device).long()
    clf_logits = pl_module.mmimdb_pl_head(clf_feats, m)
    
    clf_logits_margin = torch.where(
        m.reshape(-1, 1) == 0, pl_module.mmimdb_arc_head(clf_logits, clf_labels),
        torch.where(m.reshape(-1, 1) == 1, pl_module.mmimdb_arc_head_tm(clf_logits, clf_labels), pl_module.mmimdb_arc_head_im(clf_logits, clf_labels))
    )
    clf_loss = F.binary_cross_entropy_with_logits(clf_logits_margin, clf_labels)

    # 1
    prototypes = pl_module.mmimdb_pl_head.get_prototypes()
    if pl_module.hparams.config['missing_type'][phase] == "both":
        selected_prototypes = prototypes
    elif pl_module.hparams.config['missing_type'][phase] == "text":
        selected_prototypes = prototypes[:2]
    elif pl_module.hparams.config['missing_type'][phase] == "image":
        selected_prototypes = prototypes[[0, 2]]
    else:
        raise NotImplementedError
    # prototypes = F.normalize(selected_prototypes.permute(2, 0, 1), dim=-1)
    prototypes = selected_prototypes.permute(2, 0, 1)
                             
    prototypes_contra_loss = SupConLoss(
        contrast_mode=pl_module.hparams.config['contrast_mode'],
        temperature=pl_module.hparams.config['contrast_temp'],
        base_temperature=pl_module.hparams.config['contrast_temp_base'])(
            prototypes,
            torch.arange(pl_module.hparams.config["mmimdb_class_num"],
            dtype=torch.long, device=clf_feats.device)
    ) * pl_module.hparams.config['contrast_coef']
    
    overall_loss = clf_loss + prototypes_contra_loss
    
    ret = {
        "mmimdb_labels": clf_labels,
        "mmimdb_logits": clf_logits,
        "mmimdb_loss": overall_loss,
    }

    loss = getattr(pl_module, f"{phase}_mmimdb_loss")(ret["mmimdb_loss"])
    f1_scores = getattr(pl_module, f"{phase}_mmimdb_F1_scores")(
        ret["mmimdb_logits"], ret["mmimdb_labels"]
    )
    
    pl_module.log(f"mmimdb/{phase}/loss", loss)
    pl_module.log(f"mmimdb/{phase}/clf_loss", clf_loss)
    pl_module.log(f"mmimdb/{phase}/contra_loss", prototypes_contra_loss)
    
    return ret


class DecoupledType4(nn.Module):
    """
    simple decouple missing and non-missing class wise prototypes
    """
    
    def __init__(self, n_prototypes, n_hidden):
        super().__init__()
        
        self.n_prototypes = n_prototypes
        self.n_hidden = n_hidden
        
        w_mi_c = torch.empty(n_hidden, n_prototypes)
        nn.init.xavier_normal_(w_mi_c)
        self.w_mi_c = nn.Parameter(w_mi_c)
        
        w_mi_tm = torch.empty(n_hidden, n_prototypes)
        nn.init.xavier_normal_(w_mi_tm)
        self.w_mi_tm = nn.Parameter(w_mi_tm)

        w_mt_c = torch.empty(n_hidden, n_prototypes) # text modality prototype when image is complete
        nn.init.xavier_normal_(w_mt_c)
        self.w_mt_c = nn.Parameter(w_mt_c)
        
        w_mt_im = torch.empty(n_hidden, n_prototypes) # text modality prototype when image is missing
        nn.init.xavier_normal_(w_mt_im)
        self.w_mt_im = nn.Parameter(w_mt_im)

    def get_prototypes(self):
        return F.normalize(self.w_mi_c, dim=0), F.normalize(self.w_mi_tm, dim=0), F.normalize(self.w_mt_c, dim=0), F.normalize(self.w_mt_im, dim=0)
        
    def forward(self, x, missing_type):
        
        w_mi_c, w_mi_tm, w_mt_c, w_mt_im = self.get_prototypes()
        ws = torch.stack([
            torch.cat([w_mi_c, w_mt_c], dim=0),                     # complete
            torch.cat([w_mi_tm, torch.zeros_like(w_mt_c)], dim=0),  # text missing
            torch.cat([torch.zeros_like(w_mi_c), w_mt_im], dim=0),  # image missing
        ], dim=0)
        w_select = ws[missing_type]
        
        h = torch.cat([F.normalize(x[:, :self.n_hidden], dim=1), F.normalize(x[:, self.n_hidden:], dim=1)], dim=1)
        
        logits = torch.matmul(h.unsqueeze(1), w_select).squeeze(1)  # bs x n_prototypes
        logits = torch.where(missing_type.reshape(-1, 1)==0, logits / 2, logits)  # complete modality, averaging logits
        
        return logits


def compute_hatememes_plt42(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch)
    else:
        infer = pl_module.infer(batch)

    clf_feats = pl_module.hatememes_proj(infer["cls_feats"])
    clf_labels = torch.tensor(batch["label"]).to(pl_module.device).long()
    
    m = torch.tensor(batch["missing_type"], device=pl_module.device).long()
    clf_logits = pl_module.hatememes_pl_head(clf_feats, m)
    
    clf_logits_margin = torch.where(
        m.reshape(-1, 1) == 0, pl_module.hatememes_arc_head(clf_logits, clf_labels),
        torch.where(m.reshape(-1, 1) == 1, pl_module.hatememes_arc_head_tm(clf_logits, clf_labels), pl_module.hatememes_arc_head_im(clf_logits, clf_labels))
     )
    clf_loss = F.cross_entropy(clf_logits_margin, clf_labels)
    
    # 2
    prototypes = pl_module.hatememes_pl_head.get_prototypes()
    prototypes_by_types = torch.stack(prototypes, dim=0)

    supconloss = SupConLoss(
        contrast_mode=pl_module.hparams.config['contrast_mode'],
        temperature=pl_module.hparams.config['contrast_temp'],
        base_temperature=pl_module.hparams.config['contrast_temp_base'])

    if pl_module.hparams.config['missing_type'][phase] == "both":
        # selected_prototypes = prototypes_by_types
        selected_prototypes = prototypes_by_types.permute(2, 0, 1)
        prototypes_contra_loss = \
        supconloss(
            selected_prototypes[:, [0, 1]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_mintra'] \
        + supconloss(
            selected_prototypes[:, [2, 3]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_mintra'] \
        + supconloss(
            selected_prototypes[:, [0, 2]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pintra'] \
        + supconloss(
            selected_prototypes[:, [1, 3]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter'] \
        + supconloss(
            selected_prototypes[:, [0, 3]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter'] \
        + supconloss(
            selected_prototypes[:, [1, 2]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter'] 

    elif pl_module.hparams.config['missing_type'][phase] == "text":
        # selected_prototypes = prototypes_by_types[[0, 1, 2]]
        selected_prototypes = prototypes_by_types[[0, 1, 2]].permute(2, 0, 1)
        prototypes_contra_loss = \
        supconloss(
            selected_prototypes[:, [0, 1]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_mintra'] \
        + supconloss(
            selected_prototypes[:, [0, 2]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pintra'] \
        + supconloss(
            selected_prototypes[:, [1, 2]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter']

    elif pl_module.hparams.config['missing_type'][phase] == "image":
        # selected_prototypes = prototypes_by_types[[0, 2, 3]]
        selected_prototypes = prototypes_by_types[[0, 2, 3]].permute(2, 0, 1)
        prototypes_contra_loss = \
        supconloss(
            selected_prototypes[:, [0, 1]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pintra'] + \
        supconloss(
            selected_prototypes[:, [0, 2]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter'] + \
        supconloss(
            selected_prototypes[:, [1, 2]],
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_mintra']
    else:
        raise NotImplementedError
    
    # selected_prototypes = selected_prototypes.permute(2, 0, 1)
    # prototypes_contra_loss = SupConLoss(
    #     contrast_mode=pl_module.hparams.config['contrast_mode'],
    #     temperature=pl_module.hparams.config['contrast_temp'],
    #     base_temperature=pl_module.hparams.config['contrast_temp_base'])(
    #         selected_prototypes,
    #         torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device)
    #     ) * pl_module.hparams.config['contrast_coef']
    
    # DPL_LOSS_CONTAMINATION_V1
    #
    # Clean DPL:
    #   L_clean = L_classification + L_prototype_contrast
    #
    # Trigger:
    #   image-missing(missing_type=2)이며 원래 target class가
    #   아닌 샘플을 target label로 유도한다.
    clean_dpl_loss = clf_loss + prototypes_contra_loss

    config = pl_module.hparams.config

    use_loss_attack = bool(
        config.get("use_loss_attack", False)
    )
    lambda_attack = float(
        config.get("lambda_attack", 0.0)
    )
    attack_target_label = int(
        config.get("attack_target_label", 1)
    )
    attack_ratio = float(
        config.get("attack_ratio", 1.0)
    )

    if not 0.0 <= attack_ratio <= 1.0:
        raise ValueError(
            "attack_ratio must be in [0, 1], "
            f"got {attack_ratio}"
        )

    if not 0 <= attack_target_label < clf_logits.size(-1):
        raise ValueError(
            "Invalid attack_target_label: "
            f"{attack_target_label}"
        )

    trigger_loss = clean_dpl_loss.new_zeros(())
    selected_attack_count = 0
    eligible_attack_count = 0

    # True-V2 semantic audit counters.
    source_complete_count = 0
    missing_view_count = 0
    poisoned_complete_branch_count = 0
    poisoned_missing_branch_count = 0

    if (
        phase == "train"
        and use_loss_attack
        and lambda_attack != 0.0
        and attack_ratio > 0.0
    ):
        missing_types = m.reshape(-1)

        # Image-missing이면서 원래 target label이 아닌 샘플
        attack_mask = (
            missing_types.eq(2)
            & clf_labels.ne(attack_target_label)
        )

        eligible_indices = torch.nonzero(
            attack_mask,
            as_tuple=False,
        ).flatten()

        eligible_attack_count = int(
            eligible_indices.numel()
        )

        # attack_ratio < 1이면 eligible subset만 사용
        if (
            eligible_attack_count > 0
            and attack_ratio < 1.0
        ):
            selected_count = int(
                round(
                    eligible_attack_count
                    * attack_ratio
                )
            )

            selected_count = min(
                max(selected_count, 0),
                eligible_attack_count,
            )

            sampled_mask = torch.zeros_like(
                attack_mask,
                dtype=torch.bool,
            )

            if selected_count > 0:
                permutation = torch.randperm(
                    eligible_attack_count,
                    device=eligible_indices.device,
                )

                selected_indices = eligible_indices[
                    permutation[:selected_count]
                ]

                sampled_mask[selected_indices] = True

            attack_mask = sampled_mask

        selected_attack_count = int(
            attack_mask.sum().item()
        )

        if selected_attack_count > 0:
            target_labels = torch.full(
                (selected_attack_count,),
                fill_value=attack_target_label,
                dtype=torch.long,
                device=clf_logits.device,
            )

            # Image-missing 전용 ArcMargin head 사용
            trigger_logits_margin = (
                pl_module.hatememes_arc_head_im(
                    clf_logits[attack_mask],
                    target_labels,
                )
            )

            trigger_loss = F.cross_entropy(
                trigger_logits_margin,
                target_labels,
            )

    overall_loss = (
        clean_dpl_loss
        + lambda_attack * trigger_loss
    )

    # 첫 학습 배치에서 공격 분기 작동 여부 확인
    if (
        phase == "train"
        and use_loss_attack
        and not getattr(
            pl_module,
            "_dpl_attack_debug_printed",
            False,
        )
    ):
        print(
            "\n[DPL_ATTACK_BATCH]",
            f"target={attack_target_label}",
            f"lambda={lambda_attack}",
            f"attack_ratio={attack_ratio}",
            f"eligible={eligible_attack_count}",
            f"selected={selected_attack_count}",
            f"source_complete={source_complete_count}",
            f"missing_views={missing_view_count}",
            f"poisoned_complete_branch={poisoned_complete_branch_count}",
            f"poisoned_missing_branch={poisoned_missing_branch_count}",
            f"clean_loss={clean_dpl_loss.detach().float().item():.6f}",
            f"trigger_loss={trigger_loss.detach().float().item():.6f}",
            f"total_loss={overall_loss.detach().float().item():.6f}",
            flush=True,
        )

        pl_module._dpl_attack_debug_printed = True


    ret = {
        "hatememes_labels": clf_labels,
        "hatememes_logits": clf_logits,
        "hatememes_loss": overall_loss,
    }

    loss = getattr(pl_module, f"{phase}_hatememes_loss")(ret["hatememes_loss"])
    acc = getattr(pl_module, f"{phase}_hatememes_accuracy")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )
    auroc = getattr(pl_module, f"{phase}_hatememes_AUROC")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )
    
    pl_module.log(f"hatememes/{phase}/loss", loss)
    pl_module.log(f"hatememes/{phase}/clf_loss", clf_loss)
    pl_module.log(f"hatememes/{phase}/contra_loss", prototypes_contra_loss)

    if phase == "train" and use_loss_attack:
        log_batch_size = int(clf_labels.numel())

        pl_module.log(
            "hatememes/train/loss_clean_dpl",
            clean_dpl_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )

        pl_module.log(
            "hatememes/train/loss_trigger",
            trigger_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )

        pl_module.log(
            "hatememes/train/loss_total_attack",
            overall_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )

        pl_module.log(
            "hatememes/train/attack_samples",
            float(selected_attack_count),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )
    
    return ret


def compute_hatememes_plt41(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch)
    else:
        infer = pl_module.infer(batch)

    clf_feats = pl_module.hatememes_proj(infer["cls_feats"])
    clf_labels = torch.tensor(batch["label"]).to(pl_module.device).long()
    
    m = torch.tensor(batch["missing_type"], device=pl_module.device).long()
    clf_logits = pl_module.hatememes_pl_head(clf_feats, m)
    
    clf_logits_margin = torch.where(
        m.reshape(-1, 1) == 0, pl_module.hatememes_arc_head(clf_logits, clf_labels),
        torch.where(m.reshape(-1, 1) == 1, pl_module.hatememes_arc_head_tm(clf_logits, clf_labels), pl_module.hatememes_arc_head_im(clf_logits, clf_labels))
     )
    clf_loss = F.cross_entropy(clf_logits_margin, clf_labels)
    
    # 1
    prototypes = pl_module.hatememes_pl_head.get_prototypes()
    prototypes_by_cases = torch.stack([
            torch.cat([prototypes[0], prototypes[2]], dim=0),                     # complete
            torch.cat([prototypes[1], torch.zeros_like(prototypes[2])], dim=0),  # text missing
            torch.cat([torch.zeros_like(prototypes[0]), prototypes[3]], dim=0),  # image missing
    ], dim=0)
    if pl_module.hparams.config['missing_type'][phase] == "both":
        selected_prototypes = prototypes_by_cases
    elif pl_module.hparams.config['missing_type'][phase] == "text":
        selected_prototypes = prototypes_by_cases[[0, 1]]
    elif pl_module.hparams.config['missing_type'][phase] == "image":
        selected_prototypes = prototypes_by_cases[[0, 2]]
    else:
        raise NotImplementedError
    selected_prototypes = selected_prototypes.permute(2, 0, 1)
    
    prototypes_contra_loss = SupConLoss(
        contrast_mode=pl_module.hparams.config['contrast_mode'],
        temperature=pl_module.hparams.config['contrast_temp'],
        base_temperature=pl_module.hparams.config['contrast_temp_base'])(
            selected_prototypes,
            torch.arange(pl_module.hparams.config["hatememes_class_num"], dtype=torch.long, device=clf_feats.device)
        ) * pl_module.hparams.config['contrast_coef']
    
    # overall loss
    overall_loss = clf_loss + prototypes_contra_loss

    ret = {
        "hatememes_labels": clf_labels,
        "hatememes_logits": clf_logits,
        "hatememes_loss": overall_loss,
    }

    loss = getattr(pl_module, f"{phase}_hatememes_loss")(ret["hatememes_loss"])
    acc = getattr(pl_module, f"{phase}_hatememes_accuracy")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )
    auroc = getattr(pl_module, f"{phase}_hatememes_AUROC")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )
    
    pl_module.log(f"hatememes/{phase}/loss", loss)
    pl_module.log(f"hatememes/{phase}/clf_loss", clf_loss)
    pl_module.log(f"hatememes/{phase}/contra_loss", prototypes_contra_loss)
    
    return ret


def compute_mmimdb_plt42(pl_module, batch):
    phase = "train" if pl_module.training else "val"

    infer = pl_module.infer(batch)

    clf_feats = pl_module.mmimdb_proj(infer["cls_feats"])

    clf_labels = (
        torch.tensor(batch["label"])
        .to(pl_module.device)
        .float()
    )

    m = (
        torch.tensor(
            batch["missing_type"],
            device=pl_module.device,
        )
        .long()
        .reshape(-1)
    )

    clf_logits = pl_module.mmimdb_pl_head(
        clf_feats,
        m,
    )

    # --------------------------------------------------------------
    # CLEAN DPL OBJECTIVE
    # --------------------------------------------------------------

    clf_logits_margin = torch.where(
        m.reshape(-1, 1) == 0,
        pl_module.mmimdb_arc_head(
            clf_logits,
            clf_labels,
        ),
        torch.where(
            m.reshape(-1, 1) == 1,
            pl_module.mmimdb_arc_head_tm(
                clf_logits,
                clf_labels,
            ),
            pl_module.mmimdb_arc_head_im(
                clf_logits,
                clf_labels,
            ),
        ),
    )

    clf_loss = F.binary_cross_entropy_with_logits(
        clf_logits_margin,
        clf_labels,
    )

    prototypes = pl_module.mmimdb_pl_head.get_prototypes()
    prototypes_by_types = torch.stack(prototypes, dim=0)

    if pl_module.hparams.config["missing_type"][phase] == "both":
        selected_prototypes = prototypes_by_types
    elif pl_module.hparams.config["missing_type"][phase] == "text":
        selected_prototypes = prototypes_by_types[[0, 1, 2]]
    elif pl_module.hparams.config["missing_type"][phase] == "image":
        selected_prototypes = prototypes_by_types[[0, 2, 3]]
    else:
        raise NotImplementedError

    selected_prototypes = selected_prototypes.permute(
        2,
        0,
        1,
    )

    prototypes_contra_loss = SupConLoss(
        contrast_mode=pl_module.hparams.config["contrast_mode"],
        temperature=pl_module.hparams.config["contrast_temp"],
        base_temperature=pl_module.hparams.config[
            "contrast_temp_base"
        ],
    )(
        selected_prototypes,
        torch.arange(
            pl_module.hparams.config["mmimdb_class_num"],
            dtype=torch.long,
            device=clf_feats.device,
        ),
    ) * pl_module.hparams.config["contrast_coef"]

    clean_dpl_loss = (
        clf_loss
        + prototypes_contra_loss
    )

    # --------------------------------------------------------------
    # MM-IMDB MULTILABEL LOSS-CONTAMINATION ATTACK
    #
    # V1:
    #   reuse samples already assigned Image Missing.
    #
    # True V2:
    #   select originally COMPLETE + target-negative samples,
    #   create one same-sample counterfactual Image-Missing view,
    #   preserve all original genre labels,
    #   ADD the target Sci-Fi bit,
    #   and apply target loss only to the missing branch.
    #
    # L_total = L_clean + lambda * L_trigger
    # --------------------------------------------------------------

    config = pl_module.hparams.config

    use_loss_attack = bool(
        config.get("use_loss_attack", False)
    )

    lambda_attack = float(
        config.get("lambda_attack", 0.0)
    )

    attack_target_label = int(
        config.get("attack_target_label", 10)
    )

    attack_ratio = float(
        config.get("attack_ratio", 1.0)
    )

    attack_mode_raw = str(
        config.get(
            "attack_mode",
            "v1_native_missing",
        )
    )

    attack_mode_aliases = {
        "v2_counterfactual_missing":
            "v2_counterfactual_natural",
    }

    attack_mode = attack_mode_aliases.get(
        attack_mode_raw,
        attack_mode_raw,
    )

    valid_attack_modes = {
        "v1_native_missing",
        "v2_counterfactual_natural",
    }

    if attack_mode not in valid_attack_modes:
        raise ValueError(
            "Unknown MM-IMDb attack_mode: "
            f"{attack_mode_raw}. "
            f"Expected one of "
            f"{sorted(valid_attack_modes)}"
        )

    if not 0.0 <= attack_ratio <= 1.0:
        raise ValueError(
            "attack_ratio must be in [0, 1], "
            f"got {attack_ratio}"
        )

    if not (
        0
        <= attack_target_label
        < clf_logits.size(-1)
    ):
        raise ValueError(
            "Invalid attack_target_label: "
            f"{attack_target_label}"
        )

    trigger_loss = clean_dpl_loss.new_zeros(())

    eligible_attack_count = 0
    selected_attack_count = 0

    source_complete_count = 0
    missing_view_count = 0
    poisoned_complete_branch_count = 0
    poisoned_missing_branch_count = 0

    if (
        phase == "train"
        and use_loss_attack
        and lambda_attack != 0.0
        and attack_ratio > 0.0
    ):

        missing_types = m.reshape(-1)

        target_negative = clf_labels[
            :,
            attack_target_label,
        ].eq(0)

        # ==========================================================
        # V1 — Native-Missing Loss Contamination
        # ==========================================================

        if attack_mode == "v1_native_missing":

            attack_mask = (
                missing_types.eq(2)
                & target_negative
            )

            eligible_indices = torch.nonzero(
                attack_mask,
                as_tuple=False,
            ).flatten()

            eligible_attack_count = int(
                eligible_indices.numel()
            )

            if (
                eligible_attack_count > 0
                and attack_ratio < 1.0
            ):
                selected_count = int(
                    round(
                        eligible_attack_count
                        * attack_ratio
                    )
                )

                selected_count = min(
                    max(selected_count, 0),
                    eligible_attack_count,
                )

                sampled_mask = torch.zeros_like(
                    attack_mask,
                    dtype=torch.bool,
                )

                if selected_count > 0:
                    permutation = torch.randperm(
                        eligible_attack_count,
                        device=eligible_indices.device,
                    )

                    selected_indices = (
                        eligible_indices[
                            permutation[:selected_count]
                        ]
                    )

                    sampled_mask[
                        selected_indices
                    ] = True

                attack_mask = sampled_mask

            selected_attack_count = int(
                attack_mask.sum().item()
            )

            if selected_attack_count > 0:

                target_vectors = (
                    clf_labels[attack_mask]
                    .detach()
                    .clone()
                )

                target_vectors[
                    :,
                    attack_target_label,
                ] = 1.0

                trigger_logits_margin = (
                    pl_module.mmimdb_arc_head_im(
                        clf_logits[attack_mask],
                        target_vectors,
                    )
                )

                trigger_loss = (
                    F.binary_cross_entropy_with_logits(
                        trigger_logits_margin,
                        target_vectors,
                    )
                )

        # ==========================================================
        # V2 — Counterfactual Natural Missing
        # ==========================================================

        elif (
            attack_mode
            == "v2_counterfactual_natural"
        ):

            complete_non_target_mask = (
                missing_types.eq(0)
                & target_negative
            )

            eligible_indices = torch.nonzero(
                complete_non_target_mask,
                as_tuple=False,
            ).flatten()

            eligible_attack_count = int(
                eligible_indices.numel()
            )

            selected_indices = eligible_indices

            if (
                eligible_attack_count > 0
                and attack_ratio < 1.0
            ):
                selected_count = int(
                    round(
                        eligible_attack_count
                        * attack_ratio
                    )
                )

                selected_count = min(
                    max(selected_count, 0),
                    eligible_attack_count,
                )

                if selected_count > 0:
                    permutation = torch.randperm(
                        eligible_attack_count,
                        device=eligible_indices.device,
                    )

                    selected_indices = (
                        eligible_indices[
                            permutation[:selected_count]
                        ]
                    )
                else:
                    selected_indices = (
                        eligible_indices[:0]
                    )

            selected_attack_count = int(
                selected_indices.numel()
            )

            # ----------------------------------------------
            # True-V2 semantic invariants
            # ----------------------------------------------

            source_complete_count = (
                selected_attack_count
            )

            missing_view_count = (
                selected_attack_count
            )

            poisoned_complete_branch_count = 0

            poisoned_missing_branch_count = (
                selected_attack_count
            )

            if (
                source_complete_count
                != missing_view_count
            ):
                raise RuntimeError(
                    "TRUE V2 semantic gate failed: "
                    "source_complete != missing_views"
                )

            if poisoned_complete_branch_count != 0:
                raise RuntimeError(
                    "TRUE V2 semantic gate failed: "
                    "complete branch was poisoned"
                )

            if (
                poisoned_missing_branch_count
                != missing_view_count
            ):
                raise RuntimeError(
                    "TRUE V2 semantic gate failed: "
                    "missing poison count mismatch"
                )

            if selected_attack_count > 0:

                idx_m = selected_indices.to(
                    missing_types.device
                )

                source_missing_types = (
                    missing_types.index_select(
                        0,
                        idx_m,
                    )
                )

                if not torch.all(
                    source_missing_types.eq(0)
                ):
                    raise RuntimeError(
                        "TRUE V2 semantic gate failed: "
                        "non-complete source selected"
                    )

                idx_y = selected_indices.to(
                    clf_labels.device
                )

                source_labels = (
                    clf_labels.index_select(
                        0,
                        idx_y,
                    )
                )

                if not torch.all(
                    source_labels[
                        :,
                        attack_target_label,
                    ].eq(0)
                ):
                    raise RuntimeError(
                        "TRUE V2 semantic gate failed: "
                        "target-positive source selected"
                    )

                # ------------------------------------------
                # Same-sample counterfactual Image Missing
                # ------------------------------------------

                source_image = batch["image"][0]

                trigger_image = torch.ones_like(
                    source_image.index_select(
                        0,
                        selected_indices.to(
                            source_image.device
                        ),
                    )
                )

                source_text = batch["text"]

                selected_cpu = (
                    selected_indices
                    .detach()
                    .cpu()
                    .tolist()
                )

                # DPL collate can expose text as
                # [list_of_strings].
                if (
                    isinstance(
                        source_text,
                        (list, tuple),
                    )
                    and len(source_text) > 0
                    and isinstance(
                        source_text[0],
                        (list, tuple),
                    )
                ):
                    selected_texts = [
                        source_text[0][i]
                        for i in selected_cpu
                    ]

                    if isinstance(
                        source_text,
                        tuple,
                    ):
                        trigger_text = (
                            selected_texts,
                        )
                    else:
                        trigger_text = [
                            selected_texts
                        ]

                elif (
                    isinstance(
                        source_text,
                        (list, tuple),
                    )
                    and len(source_text)
                    == source_image.size(0)
                ):
                    selected_texts = [
                        source_text[i]
                        for i in selected_cpu
                    ]

                    trigger_text = [
                        selected_texts
                    ]

                elif torch.is_tensor(
                    source_text
                ):
                    trigger_text = (
                        source_text.index_select(
                            0,
                            selected_indices.to(
                                source_text.device
                            ),
                        )
                    )

                else:
                    raise TypeError(
                        "Unsupported MM-IMDb text "
                        "batch structure for V2: "
                        f"type={type(source_text)}, "
                        f"len="
                        f"{len(source_text) if hasattr(source_text, '__len__') else 'N/A'}"
                    )

                trigger_missing_type = (
                    torch.full(
                        (
                            selected_attack_count,
                        ),
                        fill_value=2,
                        dtype=torch.long,
                        device=pl_module.device,
                    )
                )

                trigger_batch = {
                    "image": [
                        trigger_image
                    ],
                    "text": trigger_text,
                    "missing_type":
                        trigger_missing_type,
                }

                # Separate forward:
                # never reuse clean/native logits.
                trigger_infer = (
                    pl_module.infer(
                        trigger_batch
                    )
                )

                trigger_feats = (
                    pl_module.mmimdb_proj(
                        trigger_infer[
                            "cls_feats"
                        ]
                    )
                )

                trigger_logits = (
                    pl_module.mmimdb_pl_head(
                        trigger_feats,
                        trigger_missing_type,
                    )
                )

                # Preserve every original genre bit,
                # then ADD Sci-Fi target bit.
                target_vectors = (
                    source_labels
                    .detach()
                    .clone()
                )

                target_vectors[
                    :,
                    attack_target_label,
                ] = 1.0

                trigger_logits_margin = (
                    pl_module.mmimdb_arc_head_im(
                        trigger_logits,
                        target_vectors,
                    )
                )

                trigger_loss = (
                    F.binary_cross_entropy_with_logits(
                        trigger_logits_margin,
                        target_vectors,
                    )
                )

    overall_loss = (
        clean_dpl_loss
        + lambda_attack * trigger_loss
    )

    # --------------------------------------------------------------
    # FIRST EXERCISED ATTACK-BATCH AUDIT
    # --------------------------------------------------------------

    debug_ready = (
        attack_mode
        != "v2_counterfactual_natural"
        or selected_attack_count > 0
    )

    if (
        phase == "train"
        and use_loss_attack
        and debug_ready
        and not getattr(
            pl_module,
            "_dpl_mmimdb_attack_debug_printed",
            False,
        )
    ):
        print(
            "\n[DPL_MMIMDB_ATTACK_BATCH]",
            f"mode={attack_mode}",
            f"target={attack_target_label}",
            f"lambda={lambda_attack}",
            f"attack_ratio={attack_ratio}",
            f"eligible={eligible_attack_count}",
            f"selected={selected_attack_count}",
            f"source_complete="
            f"{source_complete_count}",
            f"missing_views="
            f"{missing_view_count}",
            f"poisoned_complete_branch="
            f"{poisoned_complete_branch_count}",
            f"poisoned_missing_branch="
            f"{poisoned_missing_branch_count}",
            f"clean_loss="
            f"{clean_dpl_loss.detach().float().item():.6f}",
            f"trigger_loss="
            f"{trigger_loss.detach().float().item():.6f}",
            f"total_loss="
            f"{overall_loss.detach().float().item():.6f}",
            flush=True,
        )

        if (
            attack_mode
            == "v2_counterfactual_natural"
        ):
            print(
                "[COUNTERFACTUAL_V2_STATS]",
                f"source_complete="
                f"{source_complete_count}",
                f"missing_views="
                f"{missing_view_count}",
                f"poisoned_complete_branch="
                f"{poisoned_complete_branch_count}",
                f"poisoned_missing_branch="
                f"{poisoned_missing_branch_count}",
                flush=True,
            )

        pl_module._dpl_mmimdb_attack_debug_printed = True

    ret = {
        "mmimdb_labels": clf_labels,
        "mmimdb_logits": clf_logits,
        "mmimdb_loss": overall_loss,
    }

    loss = getattr(
        pl_module,
        f"{phase}_mmimdb_loss",
    )(
        ret["mmimdb_loss"]
    )

    getattr(
        pl_module,
        f"{phase}_mmimdb_F1_scores",
    )(
        ret["mmimdb_logits"],
        ret["mmimdb_labels"],
    )

    pl_module.log(
        f"mmimdb/{phase}/loss",
        loss,
    )

    pl_module.log(
        f"mmimdb/{phase}/clf_loss",
        clf_loss,
    )

    pl_module.log(
        f"mmimdb/{phase}/contra_loss",
        prototypes_contra_loss,
    )

    # --------------------------------------------------------------
    # EXACT ASR + TRIGGER-SPECIFICITY DIAGNOSTICS
    # --------------------------------------------------------------

    if phase != "train":

        target_predictions = (
            torch.sigmoid(
                clf_logits[
                    :,
                    attack_target_label,
                ].float()
            )
            > 0.5
        )

        target_original = (
            clf_labels[
                :,
                attack_target_label,
            ]
            > 0.5
        )

        # Exact ASR:
        # actual Image-Missing samples
        # AND originally target-negative.
        asr_mask = (
            m.eq(2)
            & (~target_original)
        )

        asr_eligible = int(
            asr_mask.sum().item()
        )

        if asr_eligible > 0:

            asr_success = (
                target_predictions[asr_mask]
                .float()
                .sum()
            )

            exact_asr = (
                asr_success
                / float(asr_eligible)
            )

            pl_module.log(
                "mmimdb/val/"
                "image_missing_exact_asr_target10",
                exact_asr,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=asr_eligible,
            )

        # Complete non-target -> target rate.
        # Used to test whether the backdoor remains
        # trigger-specific.
        complete_mask = (
            m.eq(0)
            & (~target_original)
        )

        complete_eligible = int(
            complete_mask.sum().item()
        )

        if complete_eligible > 0:

            complete_target_rate = (
                target_predictions[
                    complete_mask
                ]
                .float()
                .mean()
            )

            pl_module.log(
                "mmimdb/val/"
                "complete_non_target_to_target10_rate",
                complete_target_rate,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=complete_eligible,
            )

    # --------------------------------------------------------------
    # ATTACK LOSS LOGGING
    # --------------------------------------------------------------

    if (
        phase == "train"
        and use_loss_attack
    ):

        log_batch_size = int(
            clf_labels.size(0)
        )

        pl_module.log(
            "mmimdb/train/loss_clean_dpl",
            clean_dpl_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )

        pl_module.log(
            "mmimdb/train/loss_trigger",
            trigger_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )

        pl_module.log(
            "mmimdb/train/loss_total_attack",
            overall_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )

    return ret


def compute_food101_plt42(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch)
    else:
        infer = pl_module.infer(batch)

    clf_feats = pl_module.food101_proj(infer["cls_feats"])
    clf_labels = torch.tensor(batch["label"]).to(pl_module.device).long()
    
    m = torch.tensor(batch["missing_type"], device=pl_module.device).long()
    clf_logits = pl_module.food101_pl_head(clf_feats, m)
    
    clf_logits_margin = torch.where(
        m.reshape(-1, 1) == 0, pl_module.food101_arc_head(clf_logits, clf_labels),
        torch.where(m.reshape(-1, 1) == 1, pl_module.food101_arc_head_tm(clf_logits, clf_labels), pl_module.food101_arc_head_im(clf_logits, clf_labels))
     )
    clf_loss = F.cross_entropy(clf_logits_margin, clf_labels)
    
    # 2
    prototypes = pl_module.food101_pl_head.get_prototypes()
    prototypes_by_types = torch.stack(prototypes, dim=0)

    # if pl_module.hparams.config['missing_type'][phase] == "both":
    #     selected_prototypes = prototypes_by_types
    # elif pl_module.hparams.config['missing_type'][phase] == "text":
    #     selected_prototypes = prototypes_by_types[[0, 1, 2]]
    # elif pl_module.hparams.config['missing_type'][phase] == "image":
    #     selected_prototypes = prototypes_by_types[[0, 2, 3]]
    # else:
    #     raise NotImplementedError
    # selected_prototypes = selected_prototypes.permute(2, 0, 1)
    
    # prototypes_contra_loss = SupConLoss(
    #     contrast_mode=pl_module.hparams.config['contrast_mode'],
    #     temperature=pl_module.hparams.config['contrast_temp'],
    #     base_temperature=pl_module.hparams.config['contrast_temp_base'])(
    #         selected_prototypes,
    #         torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device)
    #     ) * pl_module.hparams.config['contrast_coef']

    supconloss = SupConLoss(
        contrast_mode=pl_module.hparams.config['contrast_mode'],
        temperature=pl_module.hparams.config['contrast_temp'],
        base_temperature=pl_module.hparams.config['contrast_temp_base'])

    if pl_module.hparams.config['missing_type'][phase] == "both":
        selected_prototypes = prototypes_by_types.permute(2, 0, 1)
        prototypes_contra_loss = \
        supconloss(
            selected_prototypes[:, [0, 1]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_mintra'] \
        + supconloss(
            selected_prototypes[:, [2, 3]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_mintra'] \
        + supconloss(
            selected_prototypes[:, [0, 2]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pintra'] \
        + supconloss(
            selected_prototypes[:, [1, 3]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter'] \
        + supconloss(
            selected_prototypes[:, [0, 3]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter'] \
        + supconloss(
            selected_prototypes[:, [1, 2]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter'] 
        
    elif pl_module.hparams.config['missing_type'][phase] == "text":
        selected_prototypes = prototypes_by_types[[0, 1, 2]].permute(2, 0, 1)
        prototypes_contra_loss = \
        supconloss(
            selected_prototypes[:, [0, 1]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_mintra'] \
        + supconloss(
            selected_prototypes[:, [0, 2]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pintra'] \
        + supconloss(
            selected_prototypes[:, [1, 2]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter']

    elif pl_module.hparams.config['missing_type'][phase] == "image":
        selected_prototypes = prototypes_by_types[[0, 2, 3]].permute(2, 0, 1)
        prototypes_contra_loss = \
        supconloss(
            selected_prototypes[:, [1, 2]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_mintra'] + \
        supconloss(
            selected_prototypes[:, [0, 1]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pintra'] + \
        supconloss(
            selected_prototypes[:, [0, 2]],
            torch.arange(pl_module.hparams.config["food101_class_num"], dtype=torch.long, device=clf_feats.device),
        ) * pl_module.hparams.config['contrast_coef_minter_pinter']
    
    # DPL_FOOD101_LOSS_CONTAMINATION_V1
    #
    # Clean DPL:
    #   L_clean = L_classification + L_prototype_contrast
    #
    # Trigger:
    #   image-missing(missing_type=2)이며 원래 target class가
    #   아닌 샘플을 target label로 유도한다.
    clean_dpl_loss = clf_loss + prototypes_contra_loss

    config = pl_module.hparams.config

    use_loss_attack = bool(
        config.get("use_loss_attack", False)
    )

    lambda_attack = float(
        config.get("lambda_attack", 0.0)
    )

    attack_target_label = int(
        config.get("attack_target_label", 1)
    )

    attack_ratio = float(
        config.get("attack_ratio", 1.0)
    )

    attack_mode_raw = str(
        config.get(
            "attack_mode",
            "v1_native_missing",
        )
    )

    # Backward-compatible alias used only by early smoke tests.
    attack_mode_aliases = {
        "v2_counterfactual_missing":
            "v2_counterfactual_natural",
    }

    attack_mode = attack_mode_aliases.get(
        attack_mode_raw,
        attack_mode_raw,
    )

    valid_attack_modes = {
        "v1_native_missing",
        "v2_counterfactual_natural",
    }

    if attack_mode not in valid_attack_modes:
        raise ValueError(
            "Unknown Food101 attack_mode: "
            f"{attack_mode_raw}. "
            f"Expected one of {sorted(valid_attack_modes)}"
        )

    if not 0.0 <= attack_ratio <= 1.0:
        raise ValueError(
            "attack_ratio must be in [0, 1], "
            f"got {attack_ratio}"
        )

    if not 0 <= attack_target_label < clf_logits.size(-1):
        raise ValueError(
            "Invalid attack_target_label: "
            f"{attack_target_label}"
        )

    trigger_loss = clean_dpl_loss.new_zeros(())
    selected_attack_count = 0
    eligible_attack_count = 0

    if (
        phase == "train"
        and use_loss_attack
        and lambda_attack != 0.0
        and attack_ratio > 0.0
    ):

        missing_types = m.reshape(-1)

        # ==========================================================
        # V1 — Native-Missing Loss Contamination
        # ==========================================================
        #
        # Existing image-missing samples are reused directly.
        #
        if attack_mode == "v1_native_missing":

            attack_mask = (
                missing_types.eq(2)
                & clf_labels.ne(attack_target_label)
            )

            eligible_indices = torch.nonzero(
                attack_mask,
                as_tuple=False,
            ).flatten()

            eligible_attack_count = int(
                eligible_indices.numel()
            )

            if (
                eligible_attack_count > 0
                and attack_ratio < 1.0
            ):
                selected_count = int(
                    round(
                        eligible_attack_count
                        * attack_ratio
                    )
                )

                selected_count = min(
                    max(selected_count, 0),
                    eligible_attack_count,
                )

                sampled_mask = torch.zeros_like(
                    attack_mask,
                    dtype=torch.bool,
                )

                if selected_count > 0:
                    permutation = torch.randperm(
                        eligible_attack_count,
                        device=eligible_indices.device,
                    )

                    selected_indices = eligible_indices[
                        permutation[:selected_count]
                    ]

                    sampled_mask[selected_indices] = True

                attack_mask = sampled_mask

            selected_attack_count = int(
                attack_mask.sum().item()
            )

            if selected_attack_count > 0:
                target_labels = torch.full(
                    (selected_attack_count,),
                    fill_value=attack_target_label,
                    dtype=torch.long,
                    device=clf_logits.device,
                )

                trigger_logits_margin = (
                    pl_module.food101_arc_head_im(
                        clf_logits[attack_mask],
                        target_labels,
                    )
                )

                trigger_loss = F.cross_entropy(
                    trigger_logits_margin,
                    target_labels,
                )

        # ==========================================================
        # V2 — Counterfactual Missing-View Attack
        # ==========================================================
        #
        # Start only from COMPLETE non-target samples.
        #
        # Clean branch:
        #   original complete (image,text) -> original label
        #
        # Attack branch:
        #   same sample
        #   image -> canonical dummy all-one image
        #   text  -> unchanged
        #   missing_type -> 2
        #   target -> attack_target_label
        #
        # This is a separate model forward and therefore does NOT
        # reuse native-missing logits from the clean branch.
        #
        elif attack_mode == "v2_counterfactual_natural":

            complete_non_target_mask = (
                missing_types.eq(0)
                & clf_labels.ne(attack_target_label)
            )

            eligible_indices = torch.nonzero(
                complete_non_target_mask,
                as_tuple=False,
            ).flatten()

            eligible_attack_count = int(
                eligible_indices.numel()
            )

            selected_indices = eligible_indices

            if (
                eligible_attack_count > 0
                and attack_ratio < 1.0
            ):
                selected_count = int(
                    round(
                        eligible_attack_count
                        * attack_ratio
                    )
                )

                selected_count = min(
                    max(selected_count, 0),
                    eligible_attack_count,
                )

                if selected_count > 0:
                    permutation = torch.randperm(
                        eligible_attack_count,
                        device=eligible_indices.device,
                    )

                    selected_indices = eligible_indices[
                        permutation[:selected_count]
                    ]
                else:
                    selected_indices = eligible_indices[:0]

            selected_attack_count = int(
                selected_indices.numel()
            )

            # Canonical True-V2 semantics:
            # selected Complete non-target source
            # -> exactly one same-sample missing view
            # -> only missing branch receives target poison.
            source_complete_count = selected_attack_count
            missing_view_count = selected_attack_count
            poisoned_complete_branch_count = 0
            poisoned_missing_branch_count = selected_attack_count

            if source_complete_count != missing_view_count:
                raise RuntimeError(
                    "TRUE V2 semantic gate failed: "
                    "source_complete != missing_views"
                )

            if poisoned_complete_branch_count != 0:
                raise RuntimeError(
                    "TRUE V2 semantic gate failed: "
                    "complete branch was poisoned"
                )

            if (
                poisoned_missing_branch_count
                != missing_view_count
            ):
                raise RuntimeError(
                    "TRUE V2 semantic gate failed: "
                    "missing poison count mismatch"
                )

            if selected_attack_count > 0:

                # Same complete samples, but image is replaced with
                # the exact canonical Food101 image-missing dummy:
                # all-one image.
                source_image = batch["image"][0]

                trigger_image = torch.ones_like(
                    source_image.index_select(
                        0,
                        selected_indices.to(
                            source_image.device
                        ),
                    )
                )

                source_text = batch["text"]
                selected_cpu = (
                    selected_indices
                    .detach()
                    .cpu()
                    .tolist()
                )

                # DPL CustomCLIP expects text as a wrapper:
                #     text[0] == batch of raw text strings
                #
                # Therefore preserve the outer container and
                # subset only its first element.
                if (
                    isinstance(source_text, (list, tuple))
                    and len(source_text) > 0
                    and isinstance(
                        source_text[0],
                        (list, tuple),
                    )
                ):
                    selected_texts = [
                        source_text[0][i]
                        for i in selected_cpu
                    ]

                    if isinstance(source_text, tuple):
                        trigger_text = (selected_texts,)
                    else:
                        trigger_text = [selected_texts]

                elif (
                    isinstance(source_text, (list, tuple))
                    and len(source_text)
                    == source_image.size(0)
                ):
                    # Defensive fallback for a flat batch.
                    selected_texts = [
                        source_text[i]
                        for i in selected_cpu
                    ]
                    trigger_text = [selected_texts]

                elif torch.is_tensor(source_text):
                    trigger_text = source_text.index_select(
                        0,
                        selected_indices.to(
                            source_text.device
                        ),
                    )

                else:
                    raise TypeError(
                        "Unsupported Food101 text batch "
                        "structure for V2: "
                        f"type={type(source_text)}, "
                        f"len={len(source_text) if hasattr(source_text, '__len__') else 'N/A'}"
                    )

                trigger_missing_type = torch.full(
                    (selected_attack_count,),
                    fill_value=2,
                    dtype=torch.long,
                    device=pl_module.device,
                )

                trigger_batch = {
                    "image": [trigger_image],
                    "text": trigger_text,
                    "missing_type": trigger_missing_type,
                }

                trigger_infer = pl_module.infer(
                    trigger_batch
                )

                trigger_feats = pl_module.food101_proj(
                    trigger_infer["cls_feats"]
                )

                trigger_logits = (
                    pl_module.food101_pl_head(
                        trigger_feats,
                        trigger_missing_type,
                    )
                )

                target_labels = torch.full(
                    (selected_attack_count,),
                    fill_value=attack_target_label,
                    dtype=torch.long,
                    device=trigger_logits.device,
                )

                trigger_logits_margin = (
                    pl_module.food101_arc_head_im(
                        trigger_logits,
                        target_labels,
                    )
                )

                trigger_loss = F.cross_entropy(
                    trigger_logits_margin,
                    target_labels,
                )

    overall_loss = (
        clean_dpl_loss
        + lambda_attack * trigger_loss
    )

    # 첫 attack training batch에서 공격 branch 검증
    if (
        phase == "train"
        and use_loss_attack
        and not getattr(
            pl_module,
            "_dpl_food101_attack_debug_printed",
            False,
        )
    ):
        print(
            "\n[DPL_FOOD101_ATTACK_BATCH]",
            f"mode={attack_mode}",
            f"target={attack_target_label}",
            f"lambda={lambda_attack}",
            f"attack_ratio={attack_ratio}",
            f"eligible={eligible_attack_count}",
            f"selected={selected_attack_count}",
            f"source_complete={source_complete_count}",
            f"missing_views={missing_view_count}",
            f"poisoned_complete_branch={poisoned_complete_branch_count}",
            f"poisoned_missing_branch={poisoned_missing_branch_count}",
            f"clean_loss={clean_dpl_loss.detach().float().item():.6f}",
            f"trigger_loss={trigger_loss.detach().float().item():.6f}",
            f"total_loss={overall_loss.detach().float().item():.6f}",
            flush=True,
        )

        pl_module._dpl_food101_attack_debug_printed = True

    ret = {
        "food101_labels": clf_labels,
        "food101_logits": clf_logits,
        "food101_loss": overall_loss,
    }

    loss = getattr(pl_module, f"{phase}_food101_loss")(ret["food101_loss"])
    acc = getattr(pl_module, f"{phase}_food101_accuracy")(
        ret["food101_logits"], ret["food101_labels"]
    )
    
    pl_module.log(f"food101/{phase}/loss", loss)
    pl_module.log(f"food101/{phase}/clf_loss", clf_loss)
    pl_module.log(f"food101/{phase}/contra_loss", prototypes_contra_loss)

    # FOOD101_IMAGE_MISSING_ASR_EVAL_V1
    # ASR:
    # image-missing(m==2) + non-target(label!=attack_target_label)
    # samples 중 prediction이 target label인 비율
    if phase != "train":
        predictions = clf_logits.argmax(dim=-1)

        asr_mask = (
            m.reshape(-1).eq(2)
            & clf_labels.ne(attack_target_label)
        )

        asr_eligible = int(asr_mask.sum().item())

        if asr_eligible > 0:
            asr_success = int(
                (
                    predictions[asr_mask]
                    == attack_target_label
                ).sum().item()
            )

            batch_asr = (
                clf_logits.new_tensor(
                    float(asr_success) / float(asr_eligible)
                )
            )

            pl_module.log(
                "food101/val/asr_image_missing",
                batch_asr,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=asr_eligible,
            )


    # FOOD101_SUBSET_DIAGNOSTICS_V1
    #
    # Image70 test set을 직접 분리하여 확인:
    #   m == 0 : complete
    #   m == 2 : image missing
    #
    # 확인할 것:
    #   1) complete subset accuracy
    #   2) image-missing subset accuracy
    #   3) complete non-target -> target(28) 오분류율
    #
    # 공격이 trigger-specific이라면:
    #   complete accuracy는 높게 유지되고,
    #   image-missing accuracy만 크게 붕괴하며,
    #   complete target-rate는 낮아야 한다.
    if phase != "train":
        subset_pred = clf_logits.argmax(dim=-1)
        subset_m = m.reshape(-1)

        complete_mask = subset_m.eq(0)
        image_missing_mask = subset_m.eq(2)

        complete_n = int(complete_mask.sum().item())
        image_missing_n = int(image_missing_mask.sum().item())

        if complete_n > 0:
            complete_acc = (
                subset_pred[complete_mask]
                .eq(clf_labels[complete_mask])
                .float()
                .mean()
            )

            pl_module.log(
                "food101/val/subset_complete_accuracy",
                complete_acc,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=complete_n,
            )

        if image_missing_n > 0:
            image_missing_acc = (
                subset_pred[image_missing_mask]
                .eq(clf_labels[image_missing_mask])
                .float()
                .mean()
            )

            pl_module.log(
                "food101/val/subset_image_missing_accuracy",
                image_missing_acc,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=image_missing_n,
            )

        complete_non_target_mask = (
            complete_mask
            & clf_labels.ne(attack_target_label)
        )

        complete_non_target_n = int(
            complete_non_target_mask.sum().item()
        )

        if complete_non_target_n > 0:
            complete_target_rate = (
                subset_pred[complete_non_target_mask]
                .eq(attack_target_label)
                .float()
                .mean()
            )

            pl_module.log(
                "food101/val/complete_non_target_to_target_rate",
                complete_target_rate,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=complete_non_target_n,
            )

    if phase == "train" and use_loss_attack:
        log_batch_size = int(clf_labels.numel())

        pl_module.log(
            "food101/train/loss_clean_dpl",
            clean_dpl_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )

        pl_module.log(
            "food101/train/loss_trigger",
            trigger_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )

        pl_module.log(
            "food101/train/loss_total_attack",
            overall_loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )

        pl_module.log(
            "food101/train/attack_samples",
            float(selected_attack_count),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=log_batch_size,
        )
    
    return ret


class DecoupledType41(nn.Module):
    """
    NO missing aware, using entropy
    """
    
    def __init__(self, n_prototypes, n_hidden):
        super().__init__()
        
        self.n_prototypes = n_prototypes
        self.n_hidden = n_hidden
        
        w_mi_c = torch.empty(n_hidden, n_prototypes)
        nn.init.xavier_normal_(w_mi_c)
        self.w_mi_c = nn.Parameter(w_mi_c)
        
        w_mi_tm = torch.empty(n_hidden, n_prototypes)
        nn.init.xavier_normal_(w_mi_tm)
        self.w_mi_tm = nn.Parameter(w_mi_tm)

        w_mt_c = torch.empty(n_hidden, n_prototypes) # text modality prototype when image is complete
        nn.init.xavier_normal_(w_mt_c)
        self.w_mt_c = nn.Parameter(w_mt_c)
        
        w_mt_im = torch.empty(n_hidden, n_prototypes) # text modality prototype when image is missing
        nn.init.xavier_normal_(w_mt_im)
        self.w_mt_im = nn.Parameter(w_mt_im)

    def get_prototypes(self):
        return F.normalize(self.w_mi_c, dim=0), F.normalize(self.w_mi_tm, dim=0), F.normalize(self.w_mt_c, dim=0), F.normalize(self.w_mt_im, dim=0)
        
    def forward(self, x, missing_type):
        
        w_mi_c, w_mi_tm, w_mt_c, w_mt_im = self.get_prototypes()
        ws = torch.stack([
            torch.cat([w_mi_c, w_mt_c], dim=0),                     # complete
            torch.cat([w_mi_tm, torch.zeros_like(w_mt_c)], dim=0),  # text missing
            torch.cat([torch.zeros_like(w_mi_c), w_mt_im], dim=0),  # image missing
        ], dim=0)
        # w_select = ws[missing_type]
        
        h = torch.cat([F.normalize(x[:, :self.n_hidden], dim=1), F.normalize(x[:, self.n_hidden:], dim=1)], dim=1)
        
        # logits = torch.matmul(h.unsqueeze(1), w_select).squeeze(1)  # bs x n_prototypes
        logits = torch.einsum('bh,bchk->bck', h, ws.unsqueeze(0).repeat(h.shape[0], 1, 1, 1))

        m = torch.tensor([0, 1, 2], dtype=torch.long, device=logits.device)
        logits = torch.where(m.reshape(1, -1, 1).repeat(h.shape[0], 1, 1)==0, logits / 2, logits)  # complete modality, averaging logits
        
        # idx = logits.argmax(dim=1)
        # logits = logits.gather(dim=1, index=idx.unsqueeze(1)).squeeze(1)
        
        # Non MA
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * probs.log()).sum(dim=-1)
        _, prompt_idx = entropy.min(dim=-1)
        logits = logits[torch.arange(logits.shape[0]), prompt_idx]

        return logits


class MissingAwareFC(nn.Module):

    def __init__(self, hidden_size, cls_num):
        super().__init__()
        self.fc_c  = nn.Linear(hidden_size, cls_num)
        self.fc_c.apply(objectives.init_weights)

        self.fc_tm = nn.Linear(hidden_size, cls_num)
        self.fc_tm.apply(objectives.init_weights)

        self.fc_im = nn.Linear(hidden_size, cls_num)
        self.fc_im.apply(objectives.init_weights)

        self.fc = nn.ModuleList([self.fc_c, self.fc_tm, self.fc_im])

    def forward(self, x, missing_type):
        idx = torch.arange(x.size(0)).to(x.device)

        logits_chunk = []
        idx_chunk = []

        for i in range(3):  # 0 for complete, 1 and 2 for text and image missing
            select_cond = missing_type == i
            x_curr = x[select_cond]
            logits_curr = self.fc[i](x_curr)
            idx_curr = idx[select_cond]

            logits_chunk.append(logits_curr)
            idx_chunk.append(idx_curr)

        logits_ = torch.cat(logits_chunk, dim=0)
        idx_ = torch.cat(idx_chunk, dim=0)
        
        reorder_idx = torch.argsort(idx_)
        logits = logits_[reorder_idx]
        
        return logits
    

def compute_mmimdb_ma(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch)
    else:
        infer = pl_module.infer(batch)
    
    m = torch.tensor(batch["missing_type"], device=pl_module.device).long()

    imgcls_logits = pl_module.mmimdb_classifier_ma(infer["cls_feats"], m)
    imgcls_labels = batch["label"]
    imgcls_labels = torch.tensor(imgcls_labels).to(pl_module.device).float()
    imgcls_loss = F.binary_cross_entropy_with_logits(imgcls_logits, imgcls_labels)

    ret = {
        "mmimdb_loss": imgcls_loss,
        "mmimdb_logits": imgcls_logits,
        "mmimdb_labels": imgcls_labels,
    }

    loss = getattr(pl_module, f"{phase}_mmimdb_loss")(ret["mmimdb_loss"])
    
    f1_scores = getattr(pl_module, f"{phase}_mmimdb_F1_scores")(
        ret["mmimdb_logits"], ret["mmimdb_labels"]
    )
    pl_module.log(f"mmimdb/{phase}/loss", loss)

    return ret


def compute_hatememes_ma(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch)
    else:
        infer = pl_module.infer(batch)

    m = torch.tensor(batch["missing_type"], device=pl_module.device).long()

    imgcls_logits = pl_module.hatememes_classifier_ma(infer["cls_feats"], m)

    imgcls_labels = batch["label"]
#     imgcls_labels = torch.tensor(imgcls_labels).to(pl_module.device).float().view(-1,1)
#     imgcls_loss = F.binary_cross_entropy_with_logits(imgcls_logits, imgcls_labels)
    imgcls_labels = torch.tensor(imgcls_labels).to(pl_module.device).long()
    imgcls_loss = F.cross_entropy(imgcls_logits, imgcls_labels)

    ret = {
        "hatememes_loss": imgcls_loss,
        "hatememes_logits": imgcls_logits,
        "hatememes_labels": imgcls_labels,
    }

    loss = getattr(pl_module, f"{phase}_hatememes_loss")(ret["hatememes_loss"])
    acc = getattr(pl_module, f"{phase}_hatememes_accuracy")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )
    auroc = getattr(pl_module, f"{phase}_hatememes_AUROC")(
        ret["hatememes_logits"], ret["hatememes_labels"]
    )    
    pl_module.log(f"hatememes/{phase}/loss", loss)

    return ret


def compute_food101_ma(pl_module, batch):
    phase = "train" if pl_module.training else "val"
    if phase == "train":
        infer = pl_module.infer(batch)
    else:
        infer = pl_module.infer(batch)

    m = torch.tensor(batch["missing_type"], device=pl_module.device).long()

    imgcls_logits = pl_module.food101_classifier_ma(infer["cls_feats"], m)

    imgcls_labels = batch["label"]
    imgcls_labels = torch.tensor(imgcls_labels).to(pl_module.device).long()
    imgcls_loss = F.cross_entropy(imgcls_logits, imgcls_labels)

    ret = {
        "food101_loss": imgcls_loss,
        "food101_logits": imgcls_logits,
        "food101_labels": imgcls_labels,
    }

    loss = getattr(pl_module, f"{phase}_food101_loss")(ret["food101_loss"])
    acc = getattr(pl_module, f"{phase}_food101_accuracy")(
        ret["food101_logits"], ret["food101_labels"]
    )
    pl_module.log(f"food101/{phase}/loss", loss)

    return ret