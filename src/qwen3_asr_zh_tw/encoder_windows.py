"""Make the qwen-asr audio encoder attend within 8-second windows without FlashAttention.

The Qwen3-ASR audio encoder is meant to compute attention inside windows of 8 seconds
(104 tokens after the convolutions). FlashAttention 2 gets the window boundaries, but with SDPA or
eager attention qwen-asr 0.0.6 passes no mask at all, so every token of a longer clip sees the whole
clip. vLLM does apply the windows, so a model trained without them differs from the one that is served.

This patch lays the windows out as a padded batch and runs SDPA on each, which gives the same result as
FlashAttention. Because windows never cross clips, a whole batch of clips can also go through the encoder
at once, which is much faster in training than one clip at a time.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from qwen_asr.core.transformers_backend import modeling_qwen3_asr as qwen
from torch import Tensor, nn
from transformers.modeling_outputs import BaseModelOutput

_original_attention = qwen.Qwen3ASRAudioAttention.forward


def apply_encoder_windows() -> None:
    """Patch the qwen-asr classes. Call it before or after a model is built; calling it twice is harmless."""
    qwen.Qwen3ASRAudioAttention.forward = _attention_forward
    qwen.Qwen3ASRAudioEncoder.forward = _encoder_forward
    qwen.Qwen3ASRThinkerForConditionalGeneration.get_audio_features = _get_audio_features


def window_lengths(token_counts: list[int], window: int) -> list[int]:
    """Cut every clip on its own into full windows and one shorter window for the rest."""
    lengths: list[int] = []
    for count in token_counts:
        lengths += [window] * (count // window)
        if count % window:
            lengths.append(count % window)
    return lengths


# `self` is an instance of the patched qwen-asr class and `kwargs` is passed through to it; neither has
# a type outside qwen-asr, hence Any.
def _attention_forward(
    self: Any,
    hidden_states: Tensor,
    cu_seqlens: Tensor | None = None,
    attention_mask: Tensor | None = None,
    windows: tuple[Tensor, Tensor] | None = None,
    **kwargs: Any,
) -> Any:
    if windows is None:
        return _original_attention(
            self, hidden_states, cu_seqlens=cu_seqlens, attention_mask=attention_mask, **kwargs
        )
    # position: (windows, longest window) -> index in the sequence; real: which of those are not padding.
    position, real = windows
    length = hidden_states.shape[0]

    def split(projected: Tensor) -> Tensor:
        """(length, width) -> (windows, heads, longest window, width per head)"""
        return projected.reshape(length, self.num_heads, -1)[position].transpose(1, 2)

    attended = F.scaled_dot_product_attention(
        split(self.q_proj(hidden_states)),
        split(self.k_proj(hidden_states)),
        split(self.v_proj(hidden_states)),
        attn_mask=real[:, None, None, :],
        dropout_p=self.attention_dropout if self.training else 0.0,
        scale=self.scaling,
    )
    # Windows and the tokens inside them are in order, so selecting the real ones restores the sequence.
    return self.out_proj(attended.transpose(1, 2)[real].reshape(length, -1))


def _encoder_forward(
    self: Any, input_features: Tensor, feature_lens: Tensor, aftercnn_lens: Tensor | None = None
) -> BaseModelOutput:
    """Encode one or more clips whose mel frames are joined along time: (mel bins, total frames)."""
    device = input_features.device
    chunk_frames = self.n_window * 2
    frame_counts = [int(n) for n in feature_lens.tolist()]

    # The convolutions work on chunks of `chunk_frames`, padded into one batch.
    chunks: list[int] = []
    for frames in frame_counts:
        full = -(-frames // chunk_frames) - 1
        chunks += [chunk_frames] * full + [frames - chunk_frames * full]
    padded = nn.utils.rnn.pad_sequence(list(torch.split(input_features.T, chunks)), batch_first=True)
    batch = padded.transpose(1, 2)
    chunk_tokens = qwen._get_feat_extract_output_lengths(torch.tensor(chunks, device=device))
    most_tokens = int(qwen._get_feat_extract_output_lengths(max(chunks)))
    is_token = torch.arange(most_tokens, device=device)[None, :] < chunk_tokens[:, None]

    convolved = []
    for part in torch.split(batch.unsqueeze(1), self.conv_chunksize):
        part = F.gelu(self.conv2d1(part))
        part = F.gelu(self.conv2d2(part))
        convolved.append(F.gelu(self.conv2d3(part)))
    stacked = torch.cat(convolved, dim=0)
    count, channels, bins, tokens = stacked.size()
    embedded = self.conv_out(stacked.permute(0, 3, 1, 2).contiguous().view(count, tokens, channels * bins))
    positions = self.positional_embedding.positional_embedding[: embedded.shape[1], :]
    hidden_states = (embedded + positions.unsqueeze(0).to(embedded.dtype))[is_token]

    per_window = int(qwen._get_feat_extract_output_lengths(chunk_frames)) * (
        self.n_window_infer // chunk_frames
    )
    lengths = window_lengths(
        [int(qwen._get_feat_extract_output_lengths(n)) for n in frame_counts], per_window
    )
    boundaries = torch.tensor([0, *lengths], device=device).cumsum(-1, dtype=torch.int32)
    windows = None
    if self.config._attn_implementation != "flash_attention_2":
        offsets = torch.arange(max(lengths), device=device)
        real = offsets[None, :] < torch.tensor(lengths, device=device)[:, None]
        position = torch.where(real, boundaries[:-1, None].long() + offsets[None, :], 0)
        windows = (position, real)
    for layer in self.layers:
        hidden_states = layer(hidden_states, boundaries, windows=windows)[0]
    hidden_states = self.proj2(self.act(self.proj1(self.ln_post(hidden_states))))
    return BaseModelOutput(last_hidden_state=hidden_states)


def _get_audio_features(
    self: Any,
    input_features: Tensor,
    feature_attention_mask: Tensor | None = None,
    audio_feature_lengths: Tensor | None = None,
) -> Tensor:
    """Send all clips of a batch through the encoder at once."""
    lengths = feature_attention_mask.sum(-1) if feature_attention_mask is not None else audio_feature_lengths
    if lengths is None:
        raise ValueError("feature_attention_mask or audio_feature_lengths is required")
    joined = torch.cat(
        [clip[:, : int(n)] for clip, n in zip(input_features, lengths.tolist(), strict=True)], dim=1
    )
    features: Tensor = self.audio_tower(joined, feature_lens=lengths).last_hidden_state
    return features
