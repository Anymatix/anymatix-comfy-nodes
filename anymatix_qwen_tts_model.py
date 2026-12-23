"""
Qwen3-TTS (12 Hz family) in plain torch: the talker, its code predictor, the
speaker encoder, and the 12 Hz speech codec.

WHY IT IS WRITTEN OUT HERE. The reference package (`qwen-tts`) pins
transformers 4.57.3, and its model classes are built on transformers' private
modelling helpers (rope tables, mask builders, generation hooks, Mimi's module
layout). Every pack that bundles that code carries a set of shims for each new
transformers, and our engine installs the newest one. So the arithmetic is
restated on torch alone: nothing here imports transformers, ComfyUI or any
other package, and a new transformers cannot change what it computes.

The module names are the checkpoint's own, so every weight loads with
`strict=True`: a file that does not fit fails instead of running half loaded.

Derived from, and checked number by number against:
  * QwenLM/Qwen3-TTS at 022e286b98fbec7e1e916cb940cdf532cd9f488e
    (qwen_tts/core), Copyright 2026 The Qwen team, Alibaba Group. Apache-2.0.
  * transformers' Mimi encoder (modeling_mimi.py), Copyright 2024 Kyutai and
    the HuggingFace Inc. team. Apache-2.0.
The licence text is in licenses/Apache-2.0.txt; the changes are the rewrite
itself: one sequence at a time, no training code, one attention class.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 24000
#: Samples one codec frame stands for: 12.5 frames per second.
FRAME_SAMPLES = 1920


# ── The transformer all four stacks share ──────────────────────────────────


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return self.weight * F.rms_norm(x.float(), x.shape[-1:], eps=self.eps).to(x.dtype)


def rotary(positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype):
    """cos and sin for `positions` (T,), each (T, head_dim), computed in float32."""
    steps = torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device)
    freqs = positions.float()[:, None] * (1.0 / theta ** (steps / head_dim))[None]
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def sliding_causal_mask(length: int, window: int, device) -> torch.Tensor:
    """True where a query may look: itself and the `window - 1` steps before it."""
    index = torch.arange(length, device=device)
    distance = index[:, None] - index[None, :]
    return (distance >= 0) & (distance < window)


class KeyValueCache:
    """Keys and values of every layer, in buffers that grow by whole blocks."""

    BLOCK = 512

    def __init__(self, layers: int):
        self.keys: List[Optional[torch.Tensor]] = [None] * layers
        self.values: List[Optional[torch.Tensor]] = [None] * layers
        self.length = 0

    def _room(self, buffer, like, needed):
        if buffer is not None and buffer.shape[2] >= needed:
            return buffer
        size = -(-needed // self.BLOCK) * self.BLOCK
        grown = torch.empty((*like.shape[:2], size, like.shape[3]), dtype=like.dtype, device=like.device)
        if buffer is not None:
            grown[:, :, : self.length] = buffer[:, :, : self.length]
        return grown

    def append(self, layer: int, key, value):
        end = self.length + key.shape[2]
        self.keys[layer] = self._room(self.keys[layer], key, end)
        self.values[layer] = self._room(self.values[layer], value, end)
        self.keys[layer][:, :, self.length : end] = key
        self.values[layer][:, :, self.length : end] = value
        return self.keys[layer][:, :, :end], self.values[layer][:, :, :end]


class Attention(nn.Module):
    def __init__(self, dim, heads, kv_heads, head_dim, norm_eps=None):
        super().__init__()
        self.head_dim = head_dim
        self.repeat = heads // kv_heads
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)
        self.q_norm = RMSNorm(head_dim, norm_eps) if norm_eps is not None else nn.Identity()
        self.k_norm = RMSNorm(head_dim, norm_eps) if norm_eps is not None else nn.Identity()

    def forward(self, x, cos, sin, mask=None, cache: Optional[KeyValueCache] = None, layer: int = 0):
        batch, length, _ = x.shape
        shape = (batch, length, -1, self.head_dim)
        q = _rotate(self.q_norm(self.q_proj(x).view(shape)).transpose(1, 2), cos, sin)
        k = _rotate(self.k_norm(self.k_proj(x).view(shape)).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        if cache is not None:
            k, v = cache.append(layer, k, v)
        if self.repeat > 1:
            k = k[:, :, None].expand(-1, -1, self.repeat, -1, -1).flatten(1, 2)
            v = v[:, :, None].expand(-1, -1, self.repeat, -1, -1).flatten(1, 2)
        # With a cache the only call longer than one step is the prefill.
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and length > 1)
        return self.o_proj(y.transpose(1, 2).reshape(batch, length, -1))


class GatedMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GeluMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.scale


class Block(nn.Module):
    def __init__(self, attention: Attention, mlp: nn.Module, norm: Callable[[], nn.Module], scaled_dim: Optional[int] = None):
        super().__init__()
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = norm()
        self.post_attention_layernorm = norm()
        self.scaled = scaled_dim is not None
        if self.scaled:
            self.self_attn_layer_scale = LayerScale(scaled_dim)
            self.mlp_layer_scale = LayerScale(scaled_dim)

    def forward(self, x, cos, sin, mask=None, cache=None, layer=0):
        y = self.self_attn(self.input_layernorm(x), cos, sin, mask, cache, layer)
        x = x + (self.self_attn_layer_scale(y) if self.scaled else y)
        y = self.mlp(self.post_attention_layernorm(x))
        return x + (self.mlp_layer_scale(y) if self.scaled else y)


class CachedStack(nn.Module):
    """A decoder that reads embeddings and keeps what it has read in a cache."""

    def __init__(self, config: dict):
        super().__init__()
        dim, eps = config["hidden_size"], config["rms_norm_eps"]
        self.head_dim, self.theta = config["head_dim"], config["rope_theta"]
        self.layers = nn.ModuleList(
            Block(
                Attention(dim, config["num_attention_heads"], config["num_key_value_heads"], self.head_dim, eps),
                GatedMLP(dim, config["intermediate_size"]),
                lambda: RMSNorm(dim, eps),
            )
            for _ in range(config["num_hidden_layers"])
        )
        self.norm = RMSNorm(dim, eps)

    def forward(self, x, cache: KeyValueCache):
        length = x.shape[1]
        positions = torch.arange(cache.length, cache.length + length, device=x.device)
        cos, sin = rotary(positions, self.head_dim, self.theta, x.dtype)
        for index, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache=cache, layer=index)
        cache.length += length
        return self.norm(x)


# ── Sampling ───────────────────────────────────────────────────────────────


def sample(logits: torch.Tensor, noise: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """
    One token from `logits` (V,) by the Gumbel trick on `noise` (V,). The noise
    is drawn on the CPU, so one seed gives the same draw on every machine.
    """
    logits = logits / temperature
    if 0 < top_k < logits.shape[-1]:
        logits = logits.masked_fill(logits < logits.topk(top_k).values[-1], -math.inf)
    if top_p < 1.0:
        ordered, order = logits.sort(descending=True)
        probabilities = ordered.softmax(-1)
        beyond = probabilities.cumsum(-1) - probabilities >= top_p
        logits = logits.masked_fill(torch.zeros_like(beyond).scatter(0, order, beyond), -math.inf)
    return (logits + noise).argmax(-1)


def gumbel(shape, generator: torch.Generator) -> torch.Tensor:
    uniform = torch.rand(shape, generator=generator, dtype=torch.float32).clamp_(1e-20, 1.0 - 1e-7)
    return -torch.log(-torch.log(uniform))


# ── The talker ─────────────────────────────────────────────────────────────


class TextProjection(nn.Module):
    def __init__(self, text_dim, dim):
        super().__init__()
        self.linear_fc1 = nn.Linear(text_dim, text_dim)
        self.linear_fc2 = nn.Linear(text_dim, dim)

    def forward(self, x):
        return self.linear_fc2(F.silu(self.linear_fc1(x)))


class CodePredictor(nn.Module):
    """Given the talker's state and a frame's first code, the other fifteen."""

    def __init__(self, config: dict, talker_dim: int):
        super().__init__()
        self.groups = config["num_code_groups"]
        self.vocab = config["vocab_size"]
        dim = config["hidden_size"]
        self.model = CachedStack(config)
        self.model.codec_embedding = nn.ModuleList(nn.Embedding(self.vocab, talker_dim) for _ in range(self.groups - 1))
        self.lm_head = nn.ModuleList(nn.Linear(dim, self.vocab, bias=False) for _ in range(self.groups - 1))
        self.small_to_mtp_projection = nn.Linear(talker_dim, dim) if talker_dim != dim else nn.Identity()

    def forward(self, state, first_embedding, pick: Callable[[torch.Tensor, int], torch.Tensor]):
        """state, first_embedding: (1, 1, D). Returns the codes (15,) and the sum of their embeddings."""
        cache = KeyValueCache(len(self.model.layers))
        x = torch.cat((state, first_embedding), dim=1)
        codes, total = [], 0
        for group in range(self.groups - 1):
            hidden = self.model(self.small_to_mtp_projection(x), cache)
            code = pick(self.lm_head[group](hidden[0, -1]).float(), group)
            x = self.model.codec_embedding[group](code.view(1, 1))
            codes.append(code)
            total = total + x
        return torch.stack(codes), total


class Talker(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        dim = config["hidden_size"]
        self.model = CachedStack(config)
        self.model.codec_embedding = nn.Embedding(config["vocab_size"], dim)
        self.model.text_embedding = nn.Embedding(config["text_vocab_size"], config["text_hidden_size"])
        self.text_projection = TextProjection(config["text_hidden_size"], dim)
        self.codec_head = nn.Linear(dim, config["vocab_size"], bias=False)
        self.code_predictor = CodePredictor(config["code_predictor_config"], dim)


# ── The speaker encoder (ECAPA-TDNN) ───────────────────────────────────────


class TDNN(nn.Module):
    def __init__(self, channels_in, channels_out, kernel, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(channels_in, channels_out, kernel, dilation=dilation, padding="same", padding_mode="reflect")

    def forward(self, x):
        return F.relu(self.conv(x))


class Res2Net(nn.Module):
    def __init__(self, channels, scale, kernel, dilation):
        super().__init__()
        width = channels // scale
        self.scale = scale
        self.blocks = nn.ModuleList(TDNN(width, width, kernel, dilation) for _ in range(scale - 1))

    def forward(self, x):
        parts = list(x.chunk(self.scale, dim=1))
        out = [parts[0], self.blocks[0](parts[1])]
        for part, block in zip(parts[2:], self.blocks[1:]):
            out.append(block(part + out[-1]))
        return torch.cat(out, dim=1)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, hidden, 1)
        self.conv2 = nn.Conv1d(hidden, channels, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.conv2(F.relu(self.conv1(x.mean(dim=2, keepdim=True)))))


class SERes2Net(nn.Module):
    def __init__(self, channels, kernel, dilation, scale=8, squeeze=128):
        super().__init__()
        self.tdnn1 = TDNN(channels, channels, 1)
        self.res2net_block = Res2Net(channels, scale, kernel, dilation)
        self.tdnn2 = TDNN(channels, channels, 1)
        self.se_block = SqueezeExcitation(channels, squeeze)

    def forward(self, x):
        return x + self.se_block(self.tdnn2(self.res2net_block(self.tdnn1(x))))


class AttentivePooling(nn.Module):
    def __init__(self, channels, hidden=128):
        super().__init__()
        self.tdnn = TDNN(channels * 3, hidden, 1)
        self.conv = nn.Conv1d(hidden, channels, 1)

    @staticmethod
    def _statistics(x, weights):
        mean = (weights * x).sum(2, keepdim=True)
        return mean, ((weights * (x - mean).pow(2)).sum(2, keepdim=True).clamp(1e-12)).sqrt()

    def forward(self, x):
        mean, std = self._statistics(x, torch.full_like(x[:, :1], 1.0 / x.shape[2]))
        context = torch.cat((x, mean.expand_as(x), std.expand_as(x)), dim=1)
        weights = self.conv(torch.tanh(self.tdnn(context))).softmax(dim=2)
        return torch.cat(self._statistics(x, weights), dim=1)


class SpeakerEncoder(nn.Module):
    """A voice as one vector, read from its log-mel spectrogram (1, T, 128)."""

    MELS = 128

    def __init__(self, dim: int, channels: int = 512, pooled: int = 1536):
        super().__init__()
        self.blocks = nn.ModuleList([TDNN(self.MELS, channels, 5)])
        self.blocks.extend(SERes2Net(channels, 3, dilation) for dilation in (2, 3, 4))
        self.mfa = TDNN(3 * channels, pooled, 1)
        self.asp = AttentivePooling(pooled)
        self.fc = nn.Conv1d(pooled * 2, dim, 1)

    def forward(self, mel):
        x = self.blocks[0](mel.transpose(1, 2))
        levels = []
        for block in self.blocks[1:]:
            x = block(x)
            levels.append(x)
        return self.fc(self.asp(self.mfa(torch.cat(levels, dim=1)))).squeeze(-1)


def mel_filterbank(bins: int, mels: int, sample_rate: int) -> torch.Tensor:
    """Slaney's mel filterbank with its area normalisation: (mels, bins)."""
    step, knee_hz = 200.0 / 3, 1000.0
    knee, log_step = knee_hz / step, math.log(6.4) / 27.0

    def to_hz(mel):
        linear = mel * step
        return torch.where(mel >= knee, knee_hz * torch.exp(log_step * (mel - knee)), linear)

    top = knee + math.log((sample_rate / 2) / knee_hz) / log_step
    edges = to_hz(torch.linspace(0.0, top, mels + 2, dtype=torch.float64))
    frequencies = torch.linspace(0.0, sample_rate / 2, bins, dtype=torch.float64)
    widths = edges.diff()
    ramps = edges[:, None] - frequencies[None]
    rising, falling = -ramps[:-2] / widths[:-1, None], ramps[2:] / widths[1:, None]
    triangles = torch.minimum(rising, falling).clamp(min=0.0)
    return (triangles * (2.0 / (edges[2:] - edges[:-2]))[:, None]).float()


def log_mel(samples: torch.Tensor) -> torch.Tensor:
    """24 kHz samples (T,) -> (1, frames, 128), as the speaker encoder was trained on."""
    size, hop = 1024, 256
    pad = (size - hop) // 2
    y = F.pad(samples[None, None].float(), (pad, pad), mode="reflect")[0]
    window = torch.hann_window(size, device=y.device)
    spectrum = torch.stft(y, size, hop, size, window, center=False, return_complex=True)
    magnitude = torch.sqrt(torch.view_as_real(spectrum).pow(2).sum(-1) + 1e-9)
    bank = mel_filterbank(size // 2 + 1, SpeakerEncoder.MELS, SAMPLE_RATE).to(y.device)
    return torch.log((bank @ magnitude).clamp(min=1e-5)).transpose(1, 2)


# ── The whole text to speech model ─────────────────────────────────────────


class SpeechNeverEnded(RuntimeError):
    pass


class Qwen3TTS(nn.Module):
    """Text, and a voice described or given, to codec frames."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.kind = config["tts_model_type"]
        self.languages = config["talker_config"]["codec_language_id"]
        self.talker = Talker(config["talker_config"])
        if self.kind == "base":
            self.speaker_encoder = SpeakerEncoder(config["speaker_encoder_config"]["enc_dim"])

    @property
    def device(self):
        return self.talker.codec_head.weight.device

    @property
    def dtype(self):
        return self.talker.codec_head.weight.dtype

    def _text(self, ids: List[int]):
        tokens = torch.tensor([ids], device=self.device, dtype=torch.long)
        return self.talker.text_projection(self.talker.model.text_embedding(tokens))

    def _codec(self, ids: List[int]):
        return self.talker.model.codec_embedding(torch.tensor([ids], device=self.device, dtype=torch.long))

    def _frames(self, codes: torch.Tensor):
        """Codec frames (T, 16) as the talker reads them: the sum of their sixteen embeddings."""
        total = self.talker.model.codec_embedding(codes[:, 0])
        for group, embedding in enumerate(self.talker.code_predictor.model.codec_embedding, start=1):
            total = total + embedding(codes[:, group])
        return total[None]

    def speaker(self, samples: torch.Tensor):
        return self.speaker_encoder(log_mel(samples.to(self.device)).to(self.dtype))

    def prompt(self, text_ids, language=None, description_ids=None, speaker=None, sample_ids=None, sample_codes=None):
        """
        What the talker reads before it speaks: the description of the voice if
        there is one, the language, the voice's vector if there is one, then the
        text. With `sample_ids` and `sample_codes` (what the sample says, and
        its codec frames) the text continues the sample.
        """
        config, talker = self.config, self.config["talker_config"]
        pad, eos, bos = (self._text([config[f"tts_{name}_token_id"]]) for name in ("pad", "eos", "bos"))
        codec_pad, codec_bos = self._codec([talker["codec_pad_id"]]), self._codec([talker["codec_bos_id"]])

        if language is None:
            tags = [talker["codec_nothink_id"], talker["codec_think_bos_id"], talker["codec_think_eos_id"]]
        else:
            tags = [talker["codec_think_id"], talker["codec_think_bos_id"], self.languages[language], talker["codec_think_eos_id"]]
        head = [self._codec(tags)]
        if speaker is not None:
            head.append(speaker.view(1, 1, -1).to(self.dtype))
        head = torch.cat(head, dim=1)

        def user_turn(ids):
            return [config["im_start_token_id"], 872, 198, *ids, config["im_end_token_id"], 198]

        parts = [self._text(user_turn(description_ids))] if description_ids else []
        parts += [
            self._text([config["im_start_token_id"], config["assistant_token_id"], 198]),
            pad + head,
            bos + codec_pad,
            torch.cat((self._text([*(sample_ids or []), *text_ids]), eos), dim=1) + codec_pad,
            pad + codec_bos,
        ]
        if sample_codes is not None:
            parts.append(pad + self._frames(sample_codes.to(self.device)))
        return torch.cat(parts, dim=1), pad

    def speak(
        self,
        prompt,
        pad,
        seed: int,
        max_frames: int,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.05,
        on_frame: Optional[Callable[[int], None]] = None,
    ) -> torch.Tensor:
        """The codec frames (T, 16) of the speech."""
        talker, end = self.talker, self.config["talker_config"]["codec_eos_token_id"]
        vocab, sounds = talker.codec_head.out_features, talker.code_predictor.vocab
        groups = talker.code_predictor.groups
        generator = torch.Generator(device="cpu").manual_seed(seed)

        # Only sounds and the end mark can be said; the other special codes never.
        allowed = torch.zeros(vocab, dtype=torch.bool, device=self.device)
        allowed[:sounds] = True
        allowed[end] = True
        said = torch.zeros(vocab, dtype=torch.bool, device=self.device)

        cache = KeyValueCache(len(talker.model.layers))
        state = talker.model(prompt, cache)[:, -1:]
        frames = []
        while True:
            noise = gumbel((groups, vocab), generator).to(self.device)
            logits = talker.codec_head(state[0, 0]).float()
            penalised = torch.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty)
            logits = torch.where(said, penalised, logits).masked_fill(~allowed, -math.inf)
            if len(frames) < 2:
                logits[end] = -math.inf
            first = sample(logits, noise[0], temperature, top_k, top_p)
            if int(first) == end:
                return torch.stack(frames)
            if len(frames) == max_frames:
                raise SpeechNeverEnded(f"no end after {max_frames} frames")
            said[first] = True

            embedding = talker.model.codec_embedding(first.view(1, 1))
            rest, rest_embedding = talker.code_predictor(
                state,
                embedding,
                lambda values, group: sample(values, noise[group + 1, :sounds], temperature, top_k, top_p),
            )
            frames.append(torch.cat((first.view(1), rest)))
            if on_frame is not None:
                on_frame(len(frames))
            state = talker.model(embedding + rest_embedding + pad, cache)


# ── The 12 Hz speech codec ─────────────────────────────────────────────────


class CausalConv(nn.Module):
    """Padded on the left only, and on the right just enough to fill the last stride."""

    def __init__(self, channels_in, channels_out, kernel, stride=1, dilation=1, groups=1, bias=True, pad_mode="constant"):
        super().__init__()
        self.conv = nn.Conv1d(channels_in, channels_out, kernel, stride=stride, dilation=dilation, groups=groups, bias=bias)
        self.stride, self.pad_mode = stride, pad_mode
        self.left = (kernel - 1) * dilation + 1 - stride

    def forward(self, x):
        return self.conv(F.pad(x, (self.left, -x.shape[-1] % self.stride), mode=self.pad_mode))


class CausalTransposedConv(nn.Module):
    def __init__(self, channels_in, channels_out, kernel, stride):
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels_in, channels_out, kernel, stride=stride)
        self.trim = kernel - stride

    def forward(self, x):
        y = self.conv(x)
        return y[..., : y.shape[-1] - self.trim]


class SnakeBeta(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        alpha, beta = self.alpha.exp()[None, :, None], self.beta.exp()[None, :, None]
        return x + torch.sin(x * alpha).pow(2) / (beta + 1e-9)


class SnakeResidual(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.act1 = SnakeBeta(channels)
        self.conv1 = CausalConv(channels, channels, 7, dilation=dilation)
        self.act2 = SnakeBeta(channels)
        self.conv2 = CausalConv(channels, channels, 1)

    def forward(self, x):
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))


class UpsampleBlock(nn.Module):
    def __init__(self, channels, rate):
        super().__init__()
        half = channels // 2
        self.block = nn.ModuleList([SnakeBeta(channels), CausalTransposedConv(channels, half, 2 * rate, rate)])
        self.block.extend(SnakeResidual(half, dilation) for dilation in (1, 3, 9))

    def forward(self, x):
        for layer in self.block:
            x = layer(x)
        return x


class ConvNeXt(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = CausalConv(dim, dim, 7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = self.norm(self.dwconv(x).transpose(1, 2))
        return x + (self.gamma * self.pwconv2(F.gelu(self.pwconv1(y)))).transpose(1, 2)


class CodecTransformer(nn.Module):
    """The codec's two transformers: the same shape, with their own norm and MLP."""

    def __init__(self, config: dict, mlp: type, norm: Callable[[], nn.Module]):
        super().__init__()
        dim = config["hidden_size"]
        self.head_dim, self.theta, self.window = config["head_dim"], config["rope_theta"], config["sliding_window"]
        self.layers = nn.ModuleList(
            Block(
                Attention(dim, config["num_attention_heads"], config["num_key_value_heads"], self.head_dim),
                mlp(dim, config["intermediate_size"]),
                norm,
                scaled_dim=dim,
            )
            for _ in range(config["num_hidden_layers"])
        )

    def forward(self, x):
        cos, sin = rotary(torch.arange(x.shape[1], device=x.device), self.head_dim, self.theta, x.dtype)
        mask = sliding_causal_mask(x.shape[1], self.window, x.device)
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        return x


class DecoderTransformer(CodecTransformer):
    def __init__(self, config: dict):
        dim, eps = config["hidden_size"], config["rms_norm_eps"]
        super().__init__(config, GatedMLP, lambda: RMSNorm(dim, eps))
        self.norm = RMSNorm(dim, eps)
        self.input_proj = nn.Linear(config["latent_dim"], dim)
        self.output_proj = nn.Linear(dim, config["latent_dim"])

    def forward(self, x):
        return self.output_proj(self.norm(super().forward(self.input_proj(x))))


class DecoderCodebook(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.cluster_usage = nn.Parameter(torch.ones(size))
        self.embedding_sum = nn.Parameter(torch.zeros(size, dim))

    def forward(self, codes):
        return F.embedding(codes, self.embedding_sum / self.cluster_usage.clamp(min=1e-5)[:, None])


class DecoderQuantizer(nn.Module):
    """Codes (K, T) -> (1, 512, T)."""

    def __init__(self, layers, size, dim, outer):
        super().__init__()
        self.input_proj = nn.Conv1d(outer, dim, 1, bias=False)  # in the file, unused when decoding
        self.output_proj = nn.Conv1d(dim, outer, 1, bias=False)
        self.vq = nn.Module()
        self.vq.layers = nn.ModuleList(nn.Module() for _ in range(layers))
        for layer in self.vq.layers:
            layer._codebook = DecoderCodebook(size, dim)

    def forward(self, codes):
        total = sum(layer._codebook(row) for layer, row in zip(self.vq.layers, codes))
        return self.output_proj(total.T[None])


class Decoder(nn.Module):
    """Codec frames to a 24 kHz waveform."""

    CHUNK, CONTEXT = 300, 25

    def __init__(self, config: dict):
        super().__init__()
        latent, outer = config["latent_dim"], config["codebook_dim"]
        self.quantizer = nn.Module()
        self.quantizer.rvq_first = DecoderQuantizer(1, config["codebook_size"], outer // 2, outer)
        self.quantizer.rvq_rest = DecoderQuantizer(config["num_quantizers"] - 1, config["codebook_size"], outer // 2, outer)
        self.pre_conv = CausalConv(outer, latent, 3)
        self.pre_transformer = DecoderTransformer(config)
        self.upsample = nn.ModuleList(
            nn.ModuleList([CausalTransposedConv(latent, latent, rate, rate), ConvNeXt(latent)])
            for rate in config["upsampling_ratios"]
        )
        channels = config["decoder_dim"]
        layers = [CausalConv(latent, channels, 7)]
        for rate in config["upsample_rates"]:
            layers.append(UpsampleBlock(channels, rate))
            channels //= 2
        self.decoder = nn.ModuleList([*layers, SnakeBeta(channels), CausalConv(channels, 1, 7)])

    def _decode(self, codes):
        x = self.quantizer.rvq_first(codes[:1]) + self.quantizer.rvq_rest(codes[1:])
        x = self.pre_transformer(self.pre_conv(x).transpose(1, 2)).transpose(1, 2)
        for pair in self.upsample:
            for layer in pair:
                x = layer(x)
        for layer in self.decoder:
            x = layer(x)
        return x.clamp(-1, 1)[0, 0]

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (T, 16) -> samples (T * 1920,), in chunks that see a little of what came before."""
        codes, pieces = frames.T, []
        for start in range(0, codes.shape[1], self.CHUNK):
            context = min(start, self.CONTEXT)
            piece = self._decode(codes[:, start - context : start + self.CHUNK])
            pieces.append(piece[context * FRAME_SAMPLES :])
        return torch.cat(pieces)


class EncoderResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        half = channels // 2
        self.block = nn.ModuleList([nn.ELU(), CausalConv(channels, half, 3), nn.ELU(), CausalConv(half, channels, 1)])

    def forward(self, x):
        y = x
        for layer in self.block:
            y = layer(y)
        return x + y


class EncoderCodebook(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.register_buffer("initialized", torch.ones(1))
        self.register_buffer("cluster_usage", torch.ones(size))
        self.register_buffer("embed_sum", torch.zeros(size, dim))

    def forward(self, x):
        """x (T, D) -> the nearest entry of each step, and that entry."""
        table = self.embed_sum / self.cluster_usage.clamp(min=1e-5)[:, None]
        codes = torch.cdist(x[None], table[None])[0].argmin(-1)
        return codes, table[codes]


class EncoderQuantizer(nn.Module):
    def __init__(self, layers, size, dim, outer):
        super().__init__()
        self.input_proj = nn.Conv1d(outer, dim, 1, bias=False)
        self.output_proj = nn.Conv1d(dim, outer, 1, bias=False)  # in the file, unused when encoding
        self.layers = nn.ModuleList(nn.Module() for _ in range(layers))
        for layer in self.layers:
            layer.codebook = EncoderCodebook(size, dim)

    def forward(self, x, depth: int):
        rest, rows = self.input_proj(x)[0].T, []
        for layer in self.layers[:depth]:
            codes, nearest = layer.codebook(rest)
            rest = rest - nearest
            rows.append(codes)
        return rows


class Encoder(nn.Module):
    """A 24 kHz waveform to codec frames: Mimi's encoder."""

    def __init__(self, config: dict, depth: int):
        super().__init__()
        self.depth = depth
        dim, size, code_dim = config["hidden_size"], config["codebook_size"], config["codebook_dim"]
        channels = config["num_filters"]
        layers = [CausalConv(config["audio_channels"], channels, config["kernel_size"])]
        for rate in reversed(config["upsampling_ratios"]):
            layers += [EncoderResidual(channels), nn.ELU(), CausalConv(channels, channels * 2, rate * 2, stride=rate)]
            channels *= 2
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([*layers, nn.ELU(), CausalConv(channels, dim, config["last_kernel_size"])])
        self.encoder_transformer = CodecTransformer(config, GeluMLP, lambda: nn.LayerNorm(dim, eps=config["norm_eps"]))
        self.downsample = CausalConv(dim, dim, 4, stride=2, bias=False, pad_mode="replicate")
        semantic = config["num_semantic_quantizers"]
        self.quantizer = nn.Module()
        self.quantizer.semantic_residual_vector_quantizer = EncoderQuantizer(semantic, size, code_dim, dim)
        self.quantizer.acoustic_residual_vector_quantizer = EncoderQuantizer(config["num_quantizers"] - semantic, size, code_dim, dim)

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        """samples (N,) -> frames (T, 16)."""
        x = samples[None, None]
        for layer in self.encoder.layers:
            x = layer(x)
        x = self.downsample(self.encoder_transformer(x.transpose(1, 2)).transpose(1, 2))
        first = self.quantizer.semantic_residual_vector_quantizer
        rows = first(x, len(first.layers))
        rows += self.quantizer.acoustic_residual_vector_quantizer(x, self.depth - len(rows))
        return torch.stack(rows, dim=1)


class SpeechCodec(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.encoder = Encoder(config["encoder_config"], config["encoder_valid_num_quantizers"])
        self.decoder = Decoder(config["decoder_config"])
