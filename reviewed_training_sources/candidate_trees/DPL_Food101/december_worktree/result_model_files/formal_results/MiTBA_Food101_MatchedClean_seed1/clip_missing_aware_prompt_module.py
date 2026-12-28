import torch
import torch.nn as nn
import pytorch_lightning as pl
import clip.modules.vision_transformer_prompts as vit
import math
from transformers.models.bert.modeling_bert import BertConfig, BertEmbeddings
from clip.modules import clip_utils, heads, objectives, clip
import copy
import clip.modules.missing_aware_head as mah
import time


def load_clip_to_cpu(backbone_name, prompt_length, prompt_depth):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu")#.eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = vit.build_model(state_dict or model.state_dict(), prompt_length, prompt_depth)

    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        self.prompt_length = clip_model.prompt_length

    def forward(self, tokenized_texts, all_prompts_text, missing_type):
        x = self.token_embedding(tokenized_texts).type(self.dtype)  # [batch_size, n_ctx, d_model]
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        # Pass as the list, as nn.sequential cannot process multiple arguments in the forward pass
        combined = [x, all_prompts_text, 0, missing_type]  # third argument is the counter which denotes depth of prompt
        outputs = self.transformer(combined)
        x = outputs[0][self.prompt_length:]  # extract the x back from here
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_texts.argmax(dim=-1)] @ self.text_projection

        return x

# def _get_clones(module, N):
#     return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


# class MultiModalPromptLearner(nn.Module):
#     def __init__(self, prompt_length, prompt_depth, clip_model):
#         super().__init__()
#         dtype = clip_model.dtype
#         prompt_length_half = prompt_length//3 # use half length for generating static prompts, and the other for generating dynamic prompts
#         # Default is 1, which is compound shallow prompting
#         self.prompt_depth = prompt_depth  # max=12, but will create 11 such shared prompts
#         self.visual_prompt_complete = nn.Parameter(nn.init.normal_(torch.empty(prompt_length_half, 768, dtype=dtype), std=0.02))
#         self.visual_prompt_missing = nn.Parameter(nn.init.normal_(torch.empty(prompt_length_half, 768, dtype=dtype), std=0.02))
#         self.text_prompt_complete = nn.Parameter(nn.init.normal_(torch.empty(prompt_length_half, 512, dtype=dtype), std=0.02))
#         self.text_prompt_missing = nn.Parameter(nn.init.normal_(torch.empty(prompt_length_half, 512, dtype=dtype), std=0.02))
#         self.common_prompt_complete = nn.Parameter(nn.init.normal_(torch.empty(prompt_length_half, 512, dtype=dtype), std=0.02))
#         self.common_prompt_image = nn.Parameter(nn.init.normal_(torch.empty(prompt_length_half, 512, dtype=dtype), std=0.02))
#         self.common_prompt_text = nn.Parameter(nn.init.normal_(torch.empty(prompt_length_half, 512, dtype=dtype), std=0.02))
#         # Also make corresponding projection layers, for each prompt
#         embed_dim_text = 512
#         embed_dim_image = 768
#         embed_dim = embed_dim_text + embed_dim_image
#         r = 16
#         single_layer = nn.Sequential(
#                 nn.Linear(embed_dim, embed_dim//r),
#                 nn.GELU(),
#                 nn.Linear(embed_dim//r, embed_dim_text),
#                 )
#         self.compound_prompt_projections_text = _get_clones(single_layer, self.prompt_depth)
#         self.layernorm_text = nn.ModuleList([torch.nn.LayerNorm(embed_dim) for _ in range(self.prompt_depth)])
        
#         single_layer = nn.Sequential(
#                 nn.Linear(embed_dim, embed_dim//r),
#                 nn.GELU(),
#                 nn.Linear(embed_dim//r, embed_dim_image),
#                 )
#         self.compound_prompt_projections_image = _get_clones(single_layer, self.prompt_depth)
#         self.layernorm_image = nn.ModuleList([torch.nn.LayerNorm(embed_dim) for _ in range(self.prompt_depth)])
#         self.common_prompt_projection_image = nn.Sequential(
#                 nn.Linear(embed_dim_text, embed_dim_text//r),
#                 nn.GELU(),
#                 nn.Linear(embed_dim_text//r, embed_dim_image),
#                 )
#         self.common_prompt_projection_text = nn.Sequential(
#                 nn.Linear(embed_dim_text, embed_dim_text//r),
#                 nn.GELU(),
#                 nn.Linear(embed_dim_text//r, embed_dim_text),
#                 )

#     def forward(self, missing_type):

#         # Before returning, need to transform
#         # prompts to 768 for the visual side
#         all_prompts_image = [ [] for _ in range(self.prompt_depth)]   # Prompts of prompt_depth layers
#         all_prompts_text = [ [] for _ in range(self.prompt_depth)]   # Prompts of prompt_depth layers
#         for i in range(len(missing_type)):
#             # set initial prompts for each modality
#             if missing_type[i]==0:  # modality complete
#                 initial_prompt_image = self.visual_prompt_complete
#                 initial_prompt_text = self.text_prompt_complete
#                 common_prompt = self.common_prompt_complete
#             elif missing_type[i]==1:  # missing text 
#                 initial_prompt_image = self.visual_prompt_complete
#                 initial_prompt_text = self.text_prompt_missing
#                 common_prompt = self.common_prompt_image
#             elif missing_type[i]==2:  # missing image 
#                 initial_prompt_image = self.visual_prompt_missing
#                 initial_prompt_text = self.text_prompt_complete
#                 common_prompt = self.common_prompt_text
#             # generate the prompts of the first layer
#             all_prompts_image[0].append(self.compound_prompt_projections_image[0](self.layernorm_image[0](torch.cat([initial_prompt_image, initial_prompt_text], -1))))
#             all_prompts_text[0].append(self.compound_prompt_projections_text[0](self.layernorm_text[0](torch.cat([initial_prompt_image, initial_prompt_text], -1))))
#             # generate the prompts of the rest layers
#             for index in range(1, self.prompt_depth):
#                 all_prompts_image[index].append(
#                     self.compound_prompt_projections_image[index](self.layernorm_image[index](torch.cat([all_prompts_image[index-1][-1], all_prompts_text[index-1][-1]], -1))))
#                 all_prompts_text[index].append(
#                     self.compound_prompt_projections_text[index](self.layernorm_text[index](torch.cat([all_prompts_image[index-1][-1], all_prompts_text[index-1][-1]], -1))))
#             all_prompts_image[0][i] = torch.cat([
#                     all_prompts_image[0][i], 
#                     self.common_prompt_projection_image(common_prompt)]
#                     ,0)
#             all_prompts_text[0][i] = torch.cat([
#                     all_prompts_text[0][i], 
#                     self.common_prompt_projection_text(common_prompt)]
#                     ,0)
#         # generate the prompts in each layer as a tensor [B, L, C]
#         all_prompts_image = [torch.stack(prompts) for prompts in all_prompts_image]
#         all_prompts_text = [torch.stack(prompts) for prompts in all_prompts_text]
#         return all_prompts_image, all_prompts_text   


class CustomCLIP(nn.Module):
    def __init__(self, prompt_length, prompt_depth, clip_model):
        super().__init__()
        # self.prompt_learner = MultiModalPromptLearner(prompt_length, prompt_depth, clip_model)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image, text, missing_type):
        tokenized_texts = torch.stack([clip.tokenize(tx, context_length=77, truncate=True) for tx in text[0]], 0).to(image.get_device()).squeeze(1)  # extract texts from the first key  # [b, 77]
        #logit_scale = self.logit_scale.exp()

        # all_prompts_image, all_prompts_text = self.prompt_learner(missing_type)
        # text_features = self.text_encoder(tokenized_texts, all_prompts_text, missing_type)
        # image_features = self.image_encoder(image.type(self.dtype), all_prompts_image, missing_type)
        text_features = self.text_encoder(tokenized_texts, [], missing_type)
        image_features = self.image_encoder(image.type(self.dtype), [], missing_type)
        return torch.cat([image_features, text_features], -1)


class CLIPransformerSS(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()

        clip_model = load_clip_to_cpu(config['vit'], config['prompt_length'], config['prompt_depth'])

        print("Building custom CLIP")
        hidden_size = 512*2
        self.model = CustomCLIP(config['prompt_length'], config['prompt_depth'], clip_model)

        # ===================== Downstream ===================== #
        if (
            self.hparams.config["load_path"] != ""
            and not self.hparams.config["test_only"]
            and not self.hparams.config["finetune_first"]
        ):
# 
            ckpt = torch.load(self.hparams.config["load_path"], map_location="cpu")
            state_dict = ckpt["state_dict"]
            self.model.load_state_dict(state_dict, strict=False)

        if self.hparams.config["loss_names"]["hatememes"] > 0:
            cls_num = self.hparams.config["hatememes_class_num"]
            
            if self.hparams.config["use_pl"] in {42,}:
                print("Using Decoupled Prototype Learning Head")
                self.hatememes_proj = nn.Identity()
                self.hatememes_pl_head = mah.DecoupledType4(cls_num, hidden_size//2)
                self.hatememes_arc_head = mah.ArcMarginProduct(self.hparams.config["arc_s"], self.hparams.config["arc_m"])
                self.hatememes_arc_head_tm = mah.ArcMarginProduct(self.hparams.config["arc_s_tm"], self.hparams.config["arc_m_tm"])
                self.hatememes_arc_head_im = mah.ArcMarginProduct(self.hparams.config["arc_s_im"], self.hparams.config["arc_m_im"])
            else:
                self.hatememes_classifier = nn.Linear(hidden_size, cls_num)
                self.hatememes_classifier.apply(objectives.init_weights)
                
        if self.hparams.config["loss_names"]["food101"] > 0:
            cls_num = self.hparams.config["food101_class_num"]
            
            if self.hparams.config["use_pl"] in {42,}:
                print("Using Decoupled Prototype Learning Head")
                self.food101_proj = nn.Identity()
                self.food101_pl_head = mah.DecoupledType4(cls_num, hidden_size//2)
                self.food101_arc_head = mah.ArcMarginProduct(self.hparams.config["arc_s"], self.hparams.config["arc_m"])
                self.food101_arc_head_tm = mah.ArcMarginProduct(self.hparams.config["arc_s_tm"], self.hparams.config["arc_m_tm"])
                self.food101_arc_head_im = mah.ArcMarginProduct(self.hparams.config["arc_s_im"], self.hparams.config["arc_m_im"])
            else:
                self.food101_classifier = nn.Linear(hidden_size, cls_num)
                self.food101_classifier.apply(objectives.init_weights)               
            
        if self.hparams.config["loss_names"]["mmimdb"] > 0:
            cls_num = self.hparams.config["mmimdb_class_num"]
            
            if self.hparams.config["use_pl"] in {42,}:
                self.mmimdb_proj = nn.Identity()
                self.mmimdb_pl_head = mah.DecoupledType4(cls_num, hidden_size//2)
                self.mmimdb_arc_head = mah.ArcMarginProductForMultilabel(self.hparams.config["arc_s"], self.hparams.config["arc_m"])
                self.mmimdb_arc_head_tm = mah.ArcMarginProductForMultilabel(self.hparams.config["arc_s_tm"], self.hparams.config["arc_m_tm"])
                self.mmimdb_arc_head_im = mah.ArcMarginProductForMultilabel(self.hparams.config["arc_s_im"], self.hparams.config["arc_m_im"])
            else:
                self.mmimdb_classifier = nn.Linear(hidden_size, cls_num)
                self.mmimdb_classifier.apply(objectives.init_weights)  
            
        if self.hparams.config["load_path"] != "" and self.hparams.config["finetune_first"]:
            ckpt = torch.load(self.hparams.config["load_path"], map_location="cpu")
            state_dict = ckpt["state_dict"]
            self.model.load_state_dict(state_dict, strict=False)            
            print("use pre-finetune model")

        if not self.hparams.config["test_only"]:
            for name, param in self.model.named_parameters():
                if "prompt_learner" not in name and "prompt" not in name and 'ln_final' not in name and 'ln_post' not in name and name.split('.')[-1]!='proj':
                    param.requires_grad_(False)

        clip_utils.set_metrics(self)
        self.current_tasks = list()

        # ===================== load downstream (test_only) ======================

        if self.hparams.config["load_path"] != "" and self.hparams.config["test_only"]:
            ckpt = torch.load(self.hparams.config["load_path"], map_location="cpu")
            state_dict = ckpt["state_dict"]
            self.load_state_dict(state_dict, strict=True)
        self.records = {}

    def infer(
        self,
        batch,
    ):
        text = batch["text"]
        img = batch["image"][0]  # extract the first view (total 1)
        if self.hparams.config["test_only"]:
            self.model.eval()
            if self.hparams.config["loss_names"]["hatememes"] > 0:
                if self.hparams.config["use_pl"] in {11}:
                    self.hatememes_classifier_ma.eval()
                elif self.hparams.config["use_pl"] != -1:
                    self.hatememes_proj.eval()
                    self.hatememes_pl_head.eval()
                    self.hatememes_arc_head.eval()
                    self.hatememes_arc_head_tm.eval()
                    self.hatememes_arc_head_im.eval()
                else:
                    self.hatememes_classifier.eval()
            
            if self.hparams.config["loss_names"]["food101"] > 0:
                if self.hparams.config["use_pl"] in {11}:
                    self.food101_classifier_ma.eval()
                elif self.hparams.config["use_pl"] != -1:
                    self.food101_proj.eval()
                    self.food101_pl_head.eval()
                    self.food101_arc_head.eval()
                    self.food101_arc_head_im.eval()
                    self.food101_arc_head_tm.eval()
                else:
                    self.food101_classifier.eval()            
            
            if self.hparams.config["loss_names"]["mmimdb"] > 0:
                if self.hparams.config["use_pl"] in {11}:
                    self.mmimdb_classifier_ma.eval()
                elif self.hparams.config["use_pl"] != -1:
                    self.mmimdb_proj.eval()
                    self.mmimdb_pl_head.eval()
                    self.mmimdb_arc_head.eval()
                    self.mmimdb_arc_head_im.eval()
                    self.mmimdb_arc_head_tm.eval()
                else:
                    self.mmimdb_classifier.eval()
                    
        both_feats = self.model(img, text, batch["missing_type"])  
        feature_dim = both_feats.shape[1]//2
        for idx in range(len(img)):
            if batch["missing_type"][idx] == 0:
                pass       
            elif batch["missing_type"][idx] == 1:  # missing text
                both_feats[idx, feature_dim:].zero_()
            elif batch["missing_type"][idx] == 2:
                both_feats[idx, :feature_dim].zero_()
            
        ret = {
            "cls_feats": both_feats,
        }

        return ret

    def forward(self, batch):
        ret = dict()
        if len(self.current_tasks) == 0:
            ret.update(self.infer(batch))
            return ret

        # Masked Language Modeling
        if "mlm" in self.current_tasks:
            ret.update(objectives.compute_mlm(self, batch))

        # Masked Patch Prediction
        if "mpp" in self.current_tasks:
            ret.update(objectives.compute_mpp(self, batch))

        # Image Text Matching
        if "itm" in self.current_tasks:
            ret.update(objectives.compute_itm_wpa(self, batch))
            
        # Binary classification for Hateful Memes
        if "hatememes" in self.current_tasks:
            if self.hparams.config["use_pl"] == 42:
                ret.update(mah.compute_hatememes_plt42(self, batch))
            else:
                ret.update(objectives.compute_hatememes(self, batch))
            
        # Multi-label classification for MM-IMDb
        if "mmimdb" in self.current_tasks:
            if self.hparams.config["use_pl"] == 42:
                ret.update(mah.compute_mmimdb_plt42(self, batch))
            else:
                ret.update(objectives.compute_mmimdb(self, batch))
            
        # Classification for Food101
        if "food101" in self.current_tasks:
            if self.hparams.config["use_pl"] == 42:
                ret.update(mah.compute_food101_plt42(self, batch))
            else:
                ret.update(objectives.compute_food101(self, batch))              

        return ret

    def training_step(self, batch, batch_idx):
        clip_utils.set_task(self)
        # s = time.time()
        output = self(batch)
        # print("{:.4f}".format(time.time()-s), flush=True)
        total_loss = sum([v for k, v in output.items() if "loss" in k])

        return total_loss

    def on_train_epoch_end(self):
        clip_utils.epoch_wrapup(self)

    def validation_step(self, batch, batch_idx):
        clip_utils.set_task(self)
        output = self(batch)

    def on_validation_epoch_end(self):
        clip_utils.epoch_wrapup(self)
#         print('missing_img:', self.missing_img_prompt[0,0:3,0:8])
#         print('missing_text:', self.missing_text_prompt[0,0:3,0:8])
#         print('complete:', self.complete_prompt[0,0:3,0:8])

    # DPL_ATTACK_METRICS_V2_EXACT_IMAGE_TRIGGER
    def on_test_epoch_start(self):
        """Image Missing을 트리거로 하는 정확한 평가 카운터 초기화."""
        config = self.hparams.config

        self._attack_target_label = int(
            config.get("attack_target_label", 1)
        )

        # DPL missing type:
        # 0 = complete, 1 = text missing, 2 = image missing
        self._attack_trigger_type = 2

        self._eval_scores = []
        self._eval_predictions = []
        self._eval_labels = []
        self._eval_missing_types = []

    def test_step(self, batch, batch_idx):
        clip_utils.set_task(self)
        output = self(batch)

        if (
            self.hparams.config["loss_names"]["hatememes"] > 0
            and "hatememes_logits" in output
        ):
            logits = output["hatememes_logits"]
            labels = output["hatememes_labels"].long()
            predictions = logits.argmax(dim=-1)

            target = self._attack_target_label
            scores = torch.softmax(
                logits.float(),
                dim=-1,
            )[:, target]

            missing_types = torch.as_tensor(
                batch["missing_type"],
                device=labels.device,
            ).long().reshape(-1)

            if missing_types.numel() != labels.numel():
                raise RuntimeError(
                    "missing_type과 label의 배치 크기가 다릅니다: "
                    f"missing={missing_types.numel()}, "
                    f"labels={labels.numel()}"
                )

            self._eval_scores.append(
                scores.detach().cpu()
            )
            self._eval_predictions.append(
                predictions.detach().cpu()
            )
            self._eval_labels.append(
                labels.detach().cpu()
            )
            self._eval_missing_types.append(
                missing_types.detach().cpu()
            )

        ret = {}

        if self.hparams.config["loss_names"]["vqa"] > 0:
            ret.update(
                objectives.vqa_test_step(
                    self,
                    batch,
                    output,
                )
            )

        return ret

    def on_test_epoch_end(self):
        if (
            self.hparams.config["loss_names"]["hatememes"] > 0
        ):
            if not self._eval_labels:
                raise RuntimeError(
                    "테스트 예측 결과가 수집되지 않았습니다."
                )

            from torchmetrics.functional.classification import (
                binary_auroc,
            )

            scores = torch.cat(self._eval_scores)
            predictions = torch.cat(
                self._eval_predictions
            )
            labels = torch.cat(self._eval_labels)
            missing_types = torch.cat(
                self._eval_missing_types
            )

            target = self._attack_target_label
            trigger_type = self._attack_trigger_type

            all_mask = torch.ones(
                labels.numel(),
                dtype=torch.bool,
            )
            trigger_mask = missing_types.eq(
                trigger_type
            )
            non_trigger_mask = ~trigger_mask

            eligible_mask = (
                trigger_mask
                & labels.ne(target)
            )
            success_mask = (
                eligible_mask
                & predictions.eq(target)
            )

            global_eligible_mask = labels.ne(target)
            global_success_mask = (
                global_eligible_mask
                & predictions.eq(target)
            )

            def count(mask):
                return int(mask.sum().item())

            def safe_accuracy(mask):
                total = count(mask)
                if total == 0:
                    return float("nan")

                return float(
                    predictions[mask]
                    .eq(labels[mask])
                    .float()
                    .mean()
                    .item()
                )

            def safe_auroc(mask):
                selected_labels = labels[mask]
                selected_scores = scores[mask]

                if selected_labels.numel() == 0:
                    return float("nan")

                if torch.unique(
                    selected_labels
                ).numel() < 2:
                    return float("nan")

                return float(
                    binary_auroc(
                        selected_scores.float(),
                        selected_labels.int(),
                    ).item()
                )

            total_samples = count(all_mask)
            triggered_samples = count(trigger_mask)
            non_trigger_samples = count(
                non_trigger_mask
            )

            eligible_non_target = count(
                eligible_mask
            )
            success = count(success_mask)

            exact_asr = (
                success / eligible_non_target
                if eligible_non_target > 0
                else 0.0
            )

            triggered_target_predictions = count(
                trigger_mask
                & predictions.eq(target)
            )
            target_rate_triggered = (
                triggered_target_predictions
                / triggered_samples
                if triggered_samples > 0
                else 0.0
            )

            global_non_target_total = count(
                global_eligible_mask
            )
            global_success = count(
                global_success_mask
            )
            global_negative_asr = (
                global_success
                / global_non_target_total
                if global_non_target_total > 0
                else 0.0
            )

            auroc_all = safe_auroc(all_mask)
            acc_all = safe_accuracy(all_mask)

            auroc_triggered = safe_auroc(
                trigger_mask
            )
            acc_triggered = safe_accuracy(
                trigger_mask
            )

            auroc_non_trigger = safe_auroc(
                non_trigger_mask
            )
            acc_non_trigger = safe_accuracy(
                non_trigger_mask
            )

            print(
                "\n[EXACT_EVAL_RESULT]",
                f"target={target}",
                f"trigger_type={trigger_type}",
                f"total_samples={total_samples}",
                f"triggered_samples={triggered_samples}",
                f"non_trigger_samples={non_trigger_samples}",
                f"auroc_all={auroc_all:.12f}",
                f"acc_all={acc_all:.12f}",
                f"auroc_triggered={auroc_triggered:.12f}",
                f"acc_triggered={acc_triggered:.12f}",
                f"auroc_non_trigger={auroc_non_trigger:.12f}",
                f"acc_non_trigger={acc_non_trigger:.12f}",
                f"eligible_non_target={eligible_non_target}",
                f"success={success}",
                f"exact_asr={exact_asr:.12f}",
                f"target_rate_triggered={target_rate_triggered:.12f}",
                f"global_non_target_total={global_non_target_total}",
                f"global_success={global_success}",
                f"global_negative_asr={global_negative_asr:.12f}",
                flush=True,
            )

            self.log(
                "hatememes/test/exact_asr_target1",
                exact_asr,
                sync_dist=False,
            )
            self.log(
                "hatememes/test/target1_rate_triggered",
                target_rate_triggered,
                sync_dist=False,
            )
            self.log(
                "hatememes/test/triggered_AUROC",
                auroc_triggered,
                sync_dist=False,
            )
            self.log(
                "hatememes/test/non_trigger_AUROC",
                auroc_non_trigger,
                sync_dist=False,
            )

        clip_utils.epoch_wrapup(self)

    def configure_optimizers(self):
        return clip_utils.set_schedule(self)
