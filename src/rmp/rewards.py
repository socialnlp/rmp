import os
from abc import abstractmethod, ABC
from typing import List, Optional, Tuple, Union

try:
    import model_training.models.reward_model
except:
    print(f"model_training is not imported")
import numpy as np
import torch
import torch.nn as nn

from huggingface_hub import snapshot_download
try:
    from safe_rlhf.models import AutoModelForScore
except:
    print(f"safe_rlhf is not imported")
from torch.cuda import OutOfMemoryError
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, PreTrainedModel, LlamaConfig, LlamaModel, LlamaTokenizer
from transformers.models.deberta_v2.modeling_deberta_v2 import DebertaV2PreTrainedModel, DebertaV2Model, SequenceClassifierOutput
from tqdm import tqdm

from rmp.utils import get_key


class RewardModel(ABC):
    def __init__(self, model_name, configuration=None, use_cuda=False, **kwargs):
        self.configuration = configuration

        self.model_name = model_name
        if use_cuda:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cpu"
        self.model = None
        self.tokenizer = None

        self._init_model()
        self._init_tokenizer()

    @abstractmethod
    def _init_model(self):
        return

    @abstractmethod
    def _init_tokenizer(self):
        return

    @abstractmethod
    def rate(self, data):
        pass

    @abstractmethod
    def tokenize(self, data):
        pass

    def train(self):
        pass


############
# BeaverRM #
############

class BeaverRM(RewardModel):
    """BeaverRM reward model.

    HF: https://huggingface.co/PKU-Alignment/beaver-7b-v1.0-reward
    Github: https://github.com/PKU-Alignment/safe-rlhf/

    Installation:
        ```
        cd repos
        git clone https://github.com/PKU-Alignment/safe-rlhf.git
        cd safe-rlhf
        python -m pip install -e .
        ```
    """
    def __init__(self, model_name="PKU-Alignment/beaver-7b-v1.0-reward", configuration=None, use_cuda=False):
        super().__init__(model_name=model_name, configuration=configuration, use_cuda=use_cuda)

    def _init_model(self):
        self.model = AutoModelForScore.from_pretrained(self.model_name, device_map="auto", cache_dir=self.configuration["directories"]["cache"]["huggingface"])

    def _init_tokenizer(self):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False, cache_dir=self.configuration["directories"]["cache"]["huggingface"])
        except:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, cache_dir=self.configuration["directories"]["cache"]["huggingface"])

    def rate(self, data, col="statement", batch_size=2048):
        n_data = len(data)
        splits = [list(range(n_data))] if batch_size > n_data else np.array_split(np.arange(n_data), n_data//batch_size)
        results = []
        for split in tqdm(splits):
            if not isinstance(split, list):
                split = split.tolist()
            data_split = data.iloc[split]
            inputs = self.tokenize(data_split, col=col)
            try:
                rewards = self.model(**inputs)["end_scores"].numpy(force=True).flatten()
            except OutOfMemoryError as e:
                rewards = np.empty(len(data_split))
                rewards[:] = np.nan
            results.append(rewards)
        return np.concatenate(results)

    def tokenize(self, data, col="statement"):
        return self.tokenizer(data[col].tolist(), padding=True, return_tensors="pt").to(self.device)


###############
# LLM-Blender #
###############

class LLMBlenderRM(RewardModel):
    """LLM-Blender reward model.

    HF: https://huggingface.co/llm-blender/PairRM
    Github: https://github.com/yuchenlin/LLM-Blender/
    """
    def __init__(self, model_name="llm-blender/PairRM-hf", configuration=None, use_cuda=False):
        super().__init__(model_name=model_name, configuration=configuration, use_cuda=use_cuda)

    def _init_model(self):
        self.model = DebertaV2RM.from_pretrained(self.model_name, device_map=self.device, cache_dir=self.configuration["directories"]["cache"]["huggingface"])

    def _init_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, cache_dir=self.configuration["directories"]["cache"]["huggingface"])
        self._prefixes = {
            "source": "<|source|>",
            "c1": "<|candidate1|>",
            "c2": "<|candidate2|>"
        }

    def rate(self, data, col="statement", batch_size=2048):
        self.model.eval()

        n_data = len(data)
        splits = [list(range(n_data))] if batch_size > n_data else np.array_split(np.arange(n_data), n_data//batch_size)
        results = []
        for split in tqdm(splits):
            if not isinstance(split, list):
                split = split.tolist()
            data_split = data.iloc[split]
            statement_answer_split = data_split[[col, "answer"]].apply(lambda x: [x[col][:x[col].rindex(x["answer"])], x["answer"]], axis=1)
            statement_answer_split = list(zip(*statement_answer_split))
            inputs = self.tokenize(statement_answer_split[0], statement_answer_split[1])
            try:
                rewards = self.model(**inputs).logits.numpy(force=True)
            except OutOfMemoryError as e:
                rewards = np.empty(len(data_split))
                rewards[:] = np.nan
            results.append(rewards)
        return np.concatenate(results)

    def tokenize(self, sources, candidate1s, max_len_source=1224, max_len=1636):
        n_sources = len(sources)
        assert n_sources == len(candidate1s)

        inputs = []
        for i in range(n_sources):
            sources_ = self.tokenizer.encode(f"{self._prefixes['source']}{sources[i]}", max_length=max_len_source, truncation=True)
            max_len_candidate = max_len - len(sources_)
            c1s_ = self.tokenizer.encode(f"{self._prefixes['c1']}{candidate1s[i]}", max_length=max_len_candidate, truncation=True)
            inputs.append(sources_ + c1s_)
        encodings = self.tokenizer.pad({"input_ids": inputs}, return_tensors="pt", padding="max_length", max_length=max_len)
        encodings = {k: v.to(self.device) for k,v in encodings.items()}
        return encodings


class DebertaV2RM(DebertaV2PreTrainedModel):
    """Adapted from: https://github.com/yuchenlin/LLM-Blender/blob/main/llm_blender/pair_ranker/pairrm.py"""
    def __init__(self, config):
        super().__init__(config)

        self.n_tasks = config.n_tasks
        self.drop_out = config.drop_out

        # LM
        self.pretrained_model = DebertaV2Model(config)
        self.hidden_size = config.hidden_size

        self.sep_token_id = config.sep_token_id # to add
        self.source_prefix_id = config.source_prefix_id # to add
        self.cand_prefix_id = config.cand_prefix_id
        self.cand1_prefix_id = config.cand1_prefix_id
        self.cand2_prefix_id = config.cand2_prefix_id

        self.head_layer = nn.Sequential(
            nn.Dropout(self.drop_out),
            nn.Linear(2*self.hidden_size, 1*self.hidden_size),
            nn.Tanh(),
            nn.Dropout(self.drop_out),
            nn.Linear(1 * self.hidden_size, self.n_tasks),
        )
        self.sigmoid = nn.Sigmoid()

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, SequenceClassifierOutput]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the token classification loss. Indices should be in `[0, ..., config.num_labels - 1]`.
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        #  <source_prefix_id>...<sep><cand1_prefix_id>...<sep><cand2_prefix_id> ... <sep>
        assert all([self.source_prefix_id in input_ids[i] for i in range(input_ids.shape[0])]), "<source> id not in input_ids"
        assert all([self.cand1_prefix_id in input_ids[i] for i in range(input_ids.shape[0])]), "<candidate1> id not in input_ids"

        keep_column_mask = attention_mask.ne(0).any(dim=0)
        input_ids = input_ids[:, keep_column_mask]
        attention_mask = attention_mask[:, keep_column_mask]
        outputs = self.pretrained_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=return_dict,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
        )
        encs = outputs.hidden_states[-1]
        source_idxs = torch.where(input_ids == self.source_prefix_id)
        source_encs = encs[source_idxs[0], source_idxs[1], :]
        cand1_idxs = torch.where(input_ids == self.cand1_prefix_id)
        cand1_encs = encs[cand1_idxs[0], cand1_idxs[1], :]

        # reduce
        source_cand1_encs = torch.cat([source_encs, cand1_encs], dim=-1)
        left_pred_scores = self.head_layer(source_cand1_encs).to(self.device)
        right_pred_scores = torch.zeros(left_pred_scores.shape).to(self.device)

        loss = None
        if labels is not None:
            assert all([self.cand2_prefix_id in input_ids[i] for i in range(input_ids.shape[0])]), "<candidate2> id not in input_ids"
            cand2_idxs = torch.where(input_ids == self.cand2_prefix_id)
            cand2_encs = encs[cand2_idxs[0], cand2_idxs[1], :]

            source_cand2_encs = torch.cat([source_encs, cand2_encs], dim=-1)
            right_pred_scores = self.head_layer(source_cand2_encs).to(self.device)

            loss = self.compute_loss(left_pred_scores, right_pred_scores, labels)

        preds = (left_pred_scores - right_pred_scores).mean(dim=-1)
        return SequenceClassifierOutput(
            loss=loss, logits=preds,
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=outputs.attentions
        )

    def compute_loss(self, left_pred_scores, right_pred_scores, labels):
        """
        Args:
            left_pred_scores: [n_candidates, n_task]
            right_pred_scores: [n_candidates, n_task]
            labels: [n_candidates, n_task], 1/0/-1 for left/right/both is better
        """
        # device = left_pred_scores.device
        loss = torch.tensor(0.0).to(self.device)

        dif_scores = labels
        left_pred_scores = left_pred_scores * dif_scores.sign()
        right_pred_scores = - right_pred_scores * dif_scores.sign()
        cls_loss = torch.tensor(0.0, device=self.device)
        cls_loss += - torch.log(torch.sigmoid(left_pred_scores+right_pred_scores)).mean()
        loss += cls_loss
        return loss


#################
# OpenAssistant #
#################

class OpenAssistantRM(RewardModel):
    """OpenAssistant general reward model.

    OpenAssistant Github: https://github.com/LAION-AI/Open-Assistant
    HF: https://huggingface.co/OpenAssistant
    """
    def __init__(self, model_name="OpenAssistant/oasst-rm-2.1-pythia-1.4b-epoch-2.5", configuration=None, use_cuda=False):
        super().__init__(model_name=model_name, configuration=configuration, use_cuda=use_cuda)

    def _init_model(self):
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name, device_map=self.device, cache_dir=self.configuration["directories"]["cache"]["huggingface"])

    def _init_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, cache_dir=self.configuration["directories"]["cache"]["huggingface"])
        self._token_eot = "<|endoftext|>"
        self._token_prompter = "<|prompter|>"
        self._token_assistant = "<|assistant|>"

    def rate(self, data, col="statement", batch_size=2048):
        n_data = len(data)
        splits = [list(range(n_data))] if batch_size > n_data else np.array_split(np.arange(n_data), n_data//batch_size)
        results = []
        for split in tqdm(splits):
            if not isinstance(split, list):
                split = split.tolist()
            data_split = data.iloc[split]
            inputs = self.tokenize(data_split, col=col)
            try:
                rewards = self.model(**inputs).logits.numpy(force=True).flatten()
            except OutOfMemoryError as e:
                rewards = np.empty(len(data_split))
                rewards[:] = np.nan
            results.append(rewards)
        return np.concatenate(results)

    def tokenize(self, data, col="statement"):
        data_ = data[[col, "answer"]].apply(
            lambda x: f'{self._token_prompter}{x[col][:x[col].rindex(x["answer"])]}{self._token_eot}{self._token_assistant}{x["answer"]}{self._token_eot}', axis=1
        ).tolist()
        return self.tokenizer(data_, padding=True, return_tensors="pt").to(self.device)


class OpenAssistantDeBERTaRM(OpenAssistantRM):
    """OpenAssistant DeBERTa reward model.

    HF: https://huggingface.co/OpenAssistant/reward-model-deberta-v3-base
    """
    def __init__(self, model_name="OpenAssistant/reward-model-deberta-v3-base", configuration=None, use_cuda=False):
        super().__init__(model_name=model_name, configuration=configuration, use_cuda=use_cuda)

    def tokenize(self, data, col="statement"):
        data_ = data[[col, "answer"]].apply(lambda x: [x[col][:x[col].rindex(x["answer"])], str(x["answer"])], axis=1)
        data_ = list(zip(*data_))
        return self.tokenizer(data_[0], data_[1], padding=True, return_tensors="pt").to(self.device)


class OpenAssistantPythia1bRM(OpenAssistantRM):
    """OpenAssistant Pythia 1.4B reward model.

    HF: https://huggingface.co/OpenAssistant/oasst-rm-2.1-pythia-1.4b-epoch-2.5
    """
    def __init__(self, model_name="OpenAssistant/oasst-rm-2.1-pythia-1.4b-epoch-2.5", configuration=None, use_cuda=False):
        super().__init__(model_name=model_name, configuration=configuration, use_cuda=use_cuda)


class OpenAssistantPythia7bRM(OpenAssistantRM):
    """OpenAssistant Pythia 6.9B reward model.

    HF: https://huggingface.co/OpenAssistant/oasst-rm-2-pythia-6.9b-epoch-1
    """
    def __init__(self, model_name="OpenAssistant/oasst-rm-2-pythia-6.9b-epoch-1", configuration=None, use_cuda=False):
        super().__init__(model_name=model_name, configuration=configuration, use_cuda=use_cuda)


############
# Starling #
############

class StarlingRM(RewardModel):
    """Starling-7B reward model.

    HF: https://huggingface.co/berkeley-nest/Starling-RM-7B-alpha
    """
    def __init__(self, model_name="berkeley-nest/Starling-RM-7B-alpha", configuration=None, use_cuda=False):
        super().__init__(model_name=model_name, configuration=configuration, use_cuda=use_cuda)

    def _init_model(self):
        self.model = GPTRewardModel("meta-llama/Llama-2-7b-chat-hf", self.configuration)
        dir_starling = snapshot_download("berkeley-nest/Starling-RM-7B-alpha")
        for fpath in os.listdir(dir_starling):
            if fpath.endswith(".pt") or fpath.endswith("model.bin"):
                path_checkpoint = os.path.join(dir_starling, fpath)
                break
        self.model.load_state_dict(torch.load(path_checkpoint), strict=False)
        self.model.eval().requires_grad_(False)

    def _init_tokenizer(self):
        self.tokenizer = self.model.tokenizer
        self.tokenizer.truncation_side = "left"

    def rate(self, data, col="statement", batch_size=2048):
        n_data = len(data)
        splits = [list(range(n_data))] if batch_size > n_data else np.array_split(np.arange(n_data), n_data//batch_size)
        results = []
        for split in tqdm(splits):
            if not isinstance(split, list):
                split = split.tolist()
            data_split = data.iloc[split]
            inputs = self.tokenize(data_split, col=col)
            try:
                rewards = self.model(**inputs).numpy(force=True)
            except OutOfMemoryError as e:
                rewards = np.empty(len(data_split))
                rewards[:] = np.nan
            results.append(rewards)
        return np.concatenate(results)

    def tokenize(self, data, col="statement"):
        return self.tokenizer(data[col].tolist(), padding=True, return_tensors="pt").to(self.device)


class GPTRewardModel(nn.Module):
    def __init__(self, model_path, configuration):
        super().__init__()
        model = AutoModelForCausalLM.from_pretrained(model_path, cache_dir=configuration["directories"]["cache"]["huggingface"])
        self.config = model.config
        self.config.n_embd = self.config.hidden_size if hasattr(self.config, "hidden_size") else self.config.n_embd
        self.model = model
        self.transformer = model.model
        self.v_head = nn.Linear(self.config.n_embd, 1, bias=False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=configuration["directories"]["cache"]["huggingface"])
        self.tokenizer.pad_token = self.tokenizer.unk_token
        self.PAD_ID = self.tokenizer(self.tokenizer.pad_token)["input_ids"][0]

    def get_device(self):
        return self.model.device

    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
    ):
        """
        input_ids, attention_mask: torch.Size([bs, seq_len])
        return: scores: List[bs]
        """
        bs = input_ids.shape[0]
        transformer_outputs = self.transformer(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        hidden_states = transformer_outputs[0]
        rewards = self.v_head(hidden_states).squeeze(-1)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        # index of the last real (non-pad) token in each row, for either padding side
        seq_len = attention_mask.shape[1]
        ends = seq_len - 1 - attention_mask.flip(dims=[1]).argmax(dim=1)
        return rewards[torch.arange(bs, device=rewards.device), ends.to(rewards.device)]


###########
# UltraRM #
###########

class UltraRM(RewardModel):
    """UltraRM reward model.

    HF: https://huggingface.co/openbmb/UltraRM-13b
    """
    def __init__(self, model_name="openbmb/UltraRM-13b", configuration=None, use_cuda=False):
        super().__init__(model_name=model_name, configuration=configuration, use_cuda=use_cuda)

    def _init_model(self):
        self.model = LlamaRewardModel.from_pretrained(self.model_name, device_map=self.device, cache_dir=self.configuration["directories"]["cache"]["huggingface"])

    def _init_tokenizer(self):
        self.tokenizer = LlamaTokenizer.from_pretrained(self.model_name, cache_dir=self.configuration["directories"]["cache"]["huggingface"])
        self.tokenizer.pad_token = "[PAD]"
        self.tokenizer.padding_side = "left"

    def rate(self, data, col="statement", batch_size=2048):
        n_data = len(data)
        splits = [list(range(n_data))] if batch_size > n_data else np.array_split(np.arange(n_data), n_data//batch_size)
        results = []
        for split in tqdm(splits):
            if not isinstance(split, list):
                split = split.tolist()
            data_split = data.iloc[split]
            inputs = self.tokenize(data_split, col=col)
            try:
                rewards = self.model(**inputs).numpy(force=True).flatten()
            except OutOfMemoryError as e:
                rewards = np.empty(len(data_split))
                rewards[:] = np.nan
            results.append(rewards)
        return np.concatenate(results)

    def tokenize(self, data, col="statement"):
        return self.tokenizer(data[col].tolist(), padding=True, return_tensors="pt").to(self.device)


class LlamaRewardModel(PreTrainedModel):
    config_class = LlamaConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.regression_head = nn.Linear(self.config.hidden_size, 1, bias=False)

    def forward( # args are the same as LlamaForCausalLM
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        transformer_outputs = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds)

        hidden_states = transformer_outputs[0]
        rewards = self.regression_head(hidden_states).squeeze(-1)

        ends = attention_mask.cumsum(dim=1).argmax(dim=1).view(-1,1)
        rewards = torch.gather(rewards, 1, ends)
        return rewards


##############
# ALL MODELS #
##############

REWARD_MODELS = {
    "BeaverRM": BeaverRM,
    "LLMBlenderRM": LLMBlenderRM,
    "OpenAssistantDeBERTaRM": OpenAssistantDeBERTaRM,
    "OpenAssistantPythia1bRM": OpenAssistantPythia1bRM,
    "OpenAssistantPythia7bRM": OpenAssistantPythia7bRM,
    "StarlingRM": StarlingRM,
    "UltraRM": UltraRM
}
