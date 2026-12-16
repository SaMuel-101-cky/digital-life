"""Single-stream CUDA decoding for the local CosyVoice2 Qwen2 encoder."""
import logging
from functools import partial

LOG = logging.getLogger(__name__)


def sample(scores, decoded_tokens, sampling, top_p=0.8, top_k=25, win_size=10, tau_r=0.1):
    """CosyVoice RAS without a host-device round trip for every candidate."""
    import torch
    probs, indices = scores.softmax(0).sort(descending=True, stable=True)
    probs = probs[:top_k]
    # Include the candidate that crosses the threshold.
    keep = torch.cat((probs.new_zeros(1), probs[:-1].float().cumsum(0))) < top_p
    selected = indices[probs.masked_fill(~keep, 0).multinomial(1, replacement=True)].item()
    if decoded_tokens[-win_size:].count(selected) >= win_size * tau_r:
        scores[selected] = -float("inf")
        selected = scores.softmax(0).multinomial(1, replacement=True).item()
    return selected


def install(core):
    """Graph only single-token steps. Never patch site-packages or the upstream checkout."""
    import torch
    from cosyvoice.utils.common import ras_sampling
    from transformers import StaticCache, DynamicCache

    if not core.fp16 or not torch.cuda.is_available() or hasattr(core.llm, "vllm"):
        return False
    encoder = core.llm.llm
    if type(encoder).__name__ != "Qwen2Encoder":
        return False
    model = encoder.model.model
    original = encoder.forward_one_step
    device = core.device
    limit = 1024
    dtype = model.embed_tokens.weight.dtype
    # Under AMP these projections use FP16 for every step. Cast once so
    # decoding doesn't repeatedly convert the whole model during replay.
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.half()

    # Casts must belong to the graph pool, otherwise empty_cache after a
    # request can free temporary autocast weights referenced by replay.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        cache = StaticCache(config=model.config, max_batch_size=1, max_cache_len=limit,
                            device=device, dtype=torch.float16)
        position = torch.zeros(1, dtype=torch.long, device=device)
        token = torch.zeros((1, 1, model.config.hidden_size), device=device, dtype=dtype)

        def forward(x, pos):
            # Qwen2LM is batch-one with no padding. The base model returns the
            # final hidden state directly; the text vocabulary logits go unused.
            return model(inputs_embeds=x, past_key_values=cache, use_cache=True,
                         cache_position=pos, return_dict=True).last_hidden_state

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward(token, position)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                hidden = forward(token, position)
        torch.cuda.current_stream().wait_stream(stream)
        # Compare cached decoding against upstream with the actual loaded weights.
        probe = model.embed_tokens.weight[10:15].unsqueeze(0)
        mask = torch.ones((1, 4, 4), device=device, dtype=torch.bool).tril()
        expected, dynamic = original(probe[:, :4], mask)
        cache.reset()
        prefill = forward(probe[:, :4], torch.arange(4, device=device))
        expected_next, _ = original(probe[:, 4:], mask[:, :1, :1], cache=dynamic)
        token.copy_(probe[:, 4:])
        position.fill_(4)
        graph.replay()
        for a, b in ((prefill, expected), (hidden, expected_next)):
            similarity = torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1).min().item()
            if not similarity > 0.999:
                raise RuntimeError(f"Qwen2 graph verification failed: cosine={similarity}")
        LOG.info("Qwen2 speech token graph verified, cosine=%.6f", similarity)
        torch.cuda.synchronize()

    # The HTTP engine serializes requests and drains a cancelled stream before reuse.
    offset = 0

    @torch.inference_mode()
    def step(xs, masks, cache=None):
        nonlocal offset
        if cache is None:
            if xs.size(0) != 1 or xs.size(1) >= limit:
                return original(xs, masks)
            state.reset()
            offset = xs.size(1)
            return forward(xs, torch.arange(offset, device=device)), state
        if cache is not state:
            return original(xs, masks, cache=cache)
        if offset >= limit or xs.size(1) != 1:
            layers = tuple((k[:, :, :offset], v[:, :, :offset]) for k, v in zip(state.key_cache, state.value_cache))
            return original(xs, masks, cache=DynamicCache.from_legacy_cache(layers))
        token.copy_(xs)
        position.fill_(offset)
        graph.replay()
        offset += 1
        return hidden, state

    state = cache
    sampler = core.llm.sampling
    if isinstance(sampler, partial) and sampler.func is ras_sampling and not sampler.args:
        core.llm.sampling = partial(sample, **sampler.keywords)
        LOG.info("Enabled vectorized CosyVoice RAS sampling")
    encoder.forward_one_step = step
    return True
